#define _GNU_SOURCE
#include "resolve.h"
#include "http.h"
#include "catalog.h"
#include "vendor/json.h"
#include <ctype.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define META_LIMIT (8u << 20)
typedef struct {
    volatile sig_atomic_t *stop;
    atomic_int *cancel;
    size_t size;
    char *data;
    int cooldown;
} metadata;

static int stopped(void *ctx) {
    metadata *m = ctx;
    return m->cancel ? atomic_load(m->cancel) : *m->stop;
}

static int collect(void *ctx, const void *data, size_t size) {
    metadata *m = ctx;
    if (size > META_LIMIT - m->size) return -1;
    memcpy(m->data + m->size, data, size);
    m->size += size;
    return 0;
}

static json_value_t *field(json_value_t *obj, const char *key) {
    json_object_t *o = obj ? json_value_as_object(obj) : NULL;
    for (json_object_element_t *e = o ? o->start : NULL; e; e = e->next)
        if (!strcmp(e->name->string, key)) return e->value;
    return NULL;
}

static const char *string(json_value_t *obj, const char *key) {
    json_value_t *v = field(obj, key);
    json_string_t *s = v ? json_value_as_string(v) : NULL;
    return s && strlen(s->string) == s->string_size ? s->string : "";
}

static json_array_element_t *items(json_value_t *v) {
    json_array_t *a = v ? json_value_as_array(v) : NULL;
    return a ? a->start : NULL;
}

static json_value_t *request(const char *url, const char *token, metadata *m, char *error) {
    xellm_hf_http_request req = {.token = token, .ctx = m, .cancel = stopped, .body = collect};
    xellm_hf_http_response r = {0};
    if (xellm_hf_http_get(url, &req, &r, error, 256)) return NULL;
    if (r.status == 429 && r.retry_after > 0) {
        m->cooldown = r.retry_after;
        snprintf(error, 256, "Hub rate limit, retry in %d seconds", m->cooldown);
        return NULL;
    }
    if (r.status != 200) {
        snprintf(error, 256, "Hub HTTP %d%s", r.status,
                 r.status == 401 || r.status == 403 ? " (check HF_TOKEN and repository access)" : "");
        return NULL;
    }
    json_value_t *v = json_parse(m->data, m->size);
    if (!v) snprintf(error, 256, "invalid Hub metadata");
    return v;
}

int hf_search(const char *query, const char *token, atomic_int *cancel, int *retry_after, char repos[20][HF_REPO_LEN],
              char error[256]) {
    *retry_after = 0;
    if (strlen(query) < 2 || strlen(query) > 255) {
        snprintf(error, 256, "Type at least two characters");
        return -1;
    }
    char url[1024] = "/api/models?filter=gguf&limit=20&search=";
    char *dst = url + strlen(url);
    for (const unsigned char *p = (const unsigned char *)query; *p; ++p)
        dst += sprintf(dst, "%%%02X", *p);
    metadata m = {.cancel = cancel, .data = malloc(META_LIMIT)};
    if (!m.data) return -1;
    json_value_t *root = request(url, token, &m, error);
    *retry_after = m.cooldown;
    free(m.data);
    if (!root) return -1;
    int n = 0;
    for (json_array_element_t *e = items(root); e && n < 20; e = e->next) {
        const char *repo = string(e->value, "id");
        if (hf_valid_repo(repo)) strcpy(repos[n++], repo);
    }
    free(root);
    return n;
}

/* The revision API with blobs=true returns the commit and LFS metadata together. */
static json_value_t *listing(const char *repo, const char *rev, const char *token, volatile sig_atomic_t *stop,
                             int offline, char *error) {
    char url[1024], root[PATH_MAX], path[PATH_MAX];
    if (!hf_valid_repo(repo) || !hf_valid_path(rev) || strchr(rev, '/') || strlen(rev) > 128 ||
        hf_cache_root(root, sizeof root) ||
        snprintf(path, sizeof path, "%s/.xellm/%s/%s.json", root, repo, rev) >= (int)sizeof path) {
        snprintf(error, 256, "invalid Hub repo, revision or cache location");
        return NULL;
    }
    metadata m = {.stop = stop, .data = malloc(META_LIMIT)};
    if (!m.data) return NULL;
    json_value_t *result = NULL;
    if (!offline && !(hf_hex(rev, 40) && !access(path, R_OK))) {
        snprintf(url, sizeof url, "/api/models/%s/revision/%s?blobs=true", repo, rev);
        result = request(url, token, &m, error);
    }
    int fetched = result != NULL;
    if (!result && !*stop) {
        FILE *fp = fopen(path, "rb");
        if (fp) {
            m.size = fread(m.data, 1, META_LIMIT, fp);
            fclose(fp);
            result = json_parse(m.data, m.size);
        }
    }
    const char *sha = string(result, "sha");
    if (!hf_hex(sha, 40) || (hf_hex(rev, 40) && strcmp(rev, sha)) || !items(field(result, "siblings"))) {
        free(result);
        result = NULL;
        if (!*error) snprintf(error, 256, "no %smetadata for %.160s", offline ? "cached " : "", repo);
    } else if (fetched) {
        char tmp[PATH_MAX];
        if (!hf_mkdir_parent(path) && snprintf(tmp, sizeof tmp, "%s.XXXXXX", path) < (int)sizeof tmp) {
            int fd = mkstemp(tmp);
            if (fd >= 0) {
                if (write(fd, m.data, m.size) == (ssize_t)m.size && rename(tmp, path) == 0) {
                    if (strcmp(rev, sha) &&
                        snprintf(tmp, sizeof tmp, "%s/.xellm/%s/%s.json", root, repo, sha) < (int)sizeof tmp)
                        link(path, tmp);
                } else
                    unlink(tmp);
                close(fd);
            }
        }
    }
    free(m.data);
    return result;
}

static int role_of(const char *path) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    size_t n = strlen(base);
    if (n < 6 || strcasecmp(base + n - 5, ".gguf") || strcasestr(base, "imatrix") || strcasestr(base, "dflash") ||
        strcasestr(base, "eagle") || strcasestr(base, "_old."))
        return -1;
    if (strcasestr(base, "mmproj")) return HF_VISION;
    if (!strncasecmp(base, "mtp-", 4) || strcasestr(base, "-assistant-")) return HF_MTP;
    if (!strncasecmp(base, "dspark-", 7) || strcasestr(base, "-dspark-")) return HF_DSPARK;
    return HF_MODEL;
}

/* Extract the full variant suffix, retaining QAD-/UD- and embedded -mtp. */
static int quant_of(const char *path, char name[64]) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    if (strlen(base) < 6) return 0;
    size_t end = strlen(base) - 5;
    if (end > 15 && !strncmp(base + end - 9, "-of-", 4)) end -= 15;
    for (const char *p = base; p < base + end; ++p) {
        if (p != base && p[-1] != '-' && p[-1] != '.') continue;
        if (strncasecmp(p, "UD-", 3) && strncasecmp(p, "QAD-", 4) && strncasecmp(p, "BF16", 4) &&
            strncasecmp(p, "F16", 3) && strncasecmp(p, "NVFP4", 5) && strncasecmp(p, "PTQ", 3) &&
            strncasecmp(p, "IQ", 2) && !(toupper((unsigned char)*p) == 'Q' && isdigit((unsigned char)p[1])))
            continue;
        size_t len = base + end - p;
        if (len >= 64) continue;
        memcpy(name, p, len);
        name[len] = 0;
        return 1;
    }
    return 0;
}

int hf_list_quants(const char *repo, const char *token, volatile sig_atomic_t *stop, char names[64][64],
                   char error[256]) {
    json_value_t *root = listing(repo, "main", token, stop, 0, error);
    if (!root) return -1;
    int n = 0;
    for (json_array_element_t *e = items(field(root, "siblings")); e && n < 64; e = e->next) {
        const char *path = string(e->value, "rfilename");
        if (!hf_valid_path(path) || role_of(path) != HF_MODEL || !quant_of(path, names[n])) continue;
        int i = 0;
        while (i < n && strcasecmp(names[i], names[n]))
            ++i;
        if (i == n) ++n;
    }
    free(root);
    return n;
}

static int fail(hf_plan *p, const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    vsnprintf(p->error, sizeof p->error, format, ap);
    va_end(ap);
    return -1;
}

int hf_prepare_spec(hf_transfer *f, const char *root, const char *repo, const char *commit,
                    const hf_file_spec *spec) {
    if (strlen(spec->path) >= sizeof f->path || !hf_hex(spec->sha256, 64) ||
        !hf_hex(commit, 40) || !hf_valid_repo(repo)) return -1;
    strcpy(f->repo, repo);
    strcpy(f->commit, commit);
    strcpy(f->path, spec->path);
    strcpy(f->sha256, spec->sha256);
    f->size = spec->size;
    return hf_prepare(f, root);
}

static int add(hf_plan *p, const char *repo, const char *sha, hf_file_spec spec, enum hf_role role) {
    for (int i = 0; i < p->count; ++i)
        if (!strcmp(repo, p->files[i].repo) && !strcmp(sha, p->files[i].commit) &&
            !strcmp(spec.path, p->files[i].path))
            return 0;
    if (p->count >= HF_MAX_FILES || hf_prepare_spec(&p->files[p->count], p->root, repo, sha, &spec))
        return fail(p, "invalid or missing GGUF metadata for %.180s", spec.path);
    p->roles[p->count++] = role;
    if (role == HF_MODEL) ++p->main_count;
    return 0;
}

static enum hf_role extra_role(const hf_extra *extra) {
    if (!strcmp(extra->flag, "vision")) return HF_VISION;
    return !strcmp(extra->flag, "mtp") ? HF_MTP : HF_DSPARK;
}

static int wanted(const hf_plan *p, enum hf_role role) {
    return role == HF_VISION ? p->vision : role == HF_MTP ? p->mtp : p->dspark;
}

static int cached_set(const char *root, const char *repo, const char *commit,
                      const hf_file_spec *files, int count) {
    for (int i = 0; i < count; ++i) {
        hf_transfer f = {0};
        if (hf_prepare_spec(&f, root, repo, commit, &files[i]) || atomic_load(&f.state) != HF_DONE)
            return 0;
    }
    return 1;
}

/* Select a whole revision before planning any transfers. Explicit pins always win. */
hf_variant_source hf_select_source(const char *root, const hf_model_entry *model,
                                   const hf_variant *v, const char *revision) {
    hf_variant_source current = {model->commit, v->files};
    if (!v->previous_commit) return current;
    hf_variant_source previous = {v->previous_commit, v->previous_files};
    if (revision) return !strcmp(revision, previous.commit) ? previous : current;
    if (cached_set(root, model->repo, current.commit, current.files, v->count)) return current;
    return cached_set(root, model->repo, previous.commit, previous.files, v->count) ? previous : current;
}

static int from_catalog(hf_plan *p, const hf_model_entry *m, const char *tag, const char *revision) {
    int i = 0;
    if (tag)
        while (i < m->n_variants && strcasecmp(m->variants[i].name, tag))
            ++i;
    if (i == m->n_variants || !m->variants[i].files)
        return fail(p, "unsupported variant %.64s for %.128s", tag ? tag : "", m->repo);
    const hf_variant *v = &m->variants[i];
    hf_variant_source source = hf_select_source(p->root, m, v, revision);
    for (int j = 0; j < v->count; ++j)
        if (add(p, m->repo, source.commit, source.files[j], HF_MODEL)) return -1;
    int vision = 0;
    for (int j = 0; j < m->n_extras; ++j) {
        const hf_extra *e = &m->extras[j];
        enum hf_role role = extra_role(e);
        if (role == HF_VISION && p->explicit_vision) continue;
        if (!e->required && !wanted(p, role)) continue;
        if (add(p, m->repo, m->commit, e->file, role)) return -1;
        if (role == HF_VISION) vision = 1;
    }
    if (p->vision && !vision) return fail(p, "no supported projector in %.180s", m->repo);
    return 0;
}

static int add_remote(hf_plan *p, json_value_t *root, const char *repo, json_value_t *item, int role) {
    json_value_t *lfs = field(item, "lfs"), *size = field(lfs, "size");
    json_number_t *n = size ? json_value_as_number(size) : NULL;
    hf_file_spec f = {string(item, "rfilename"), n ? strtoull(n->number, NULL, 10) : 0, string(lfs, "sha256")};
    return add(p, repo, string(root, "sha"), f, role);
}

static int from_listing(hf_plan *p, json_value_t *root, const char *repo, const char *tag, const char *file,
                        enum hf_role requested) {
    json_array_element_t *files = items(field(root, "siblings"));
    json_value_t *best = NULL, *extras[4] = {0};
    int rank = 100, ties = 0;
    for (json_array_element_t *e = files; e; e = e->next) {
        const char *path = string(e->value, "rfilename");
        int role = role_of(path);
        if (role < 0 || !hf_valid_path(path)) continue;
        char q[64] = "";
        quant_of(path, q);
        if (role != HF_MODEL) {
            if (!extras[role] || !strcasecmp(q, "Q8_0")) extras[role] = e->value;
        }
        if (requested == HF_DRAFT ? (role != HF_DSPARK && role != HF_MTP) : role != (int)requested) continue;
        if (file && strcmp(file, path)) continue;
        if (tag && strcasecmp(tag, q)) continue;
        size_t len = strlen(path);
        if (!file && len > 20 && !strncmp(path + len - 14, "-of-", 4) && strncmp(path + len - 20, "-00001", 6))
            continue;
        int score = file || tag                   ? 0
                    : !strcasecmp(q, "Q4_K_M")    ? 1
                    : !strcasecmp(q, "Q4_K")      ? 2
                    : !strcasecmp(q, "Q8_0")      ? 3
                    : !strcasecmp(q, "UD-Q4_K_M") ? 4
                                                  : 5;
        if (score < rank) {
            best = e->value;
            rank = score;
            ties = 0;
        } else if (score == rank)
            ++ties;
    }
    if (!best || ties)
        return fail(p, "%s GGUF selection in %.155s, specify a quant or --hf-file",
                    ties ? "ambiguous" : "no matching", repo);
    const char *path = string(best, "rfilename");
    if (requested != HF_MODEL) return add_remote(p, root, repo, best, role_of(path));
    size_t len = strlen(path);
    if (len > 20 && !strncmp(path + len - 14, "-of-", 4)) {
        int n = atoi(path + len - 10);
        if (n < 1 || n > HF_MAX_FILES || len >= HF_PATH_LEN) return fail(p, "invalid shard count");
        for (int i = 1; i <= n; ++i) {
            char wanted[HF_PATH_LEN];
            snprintf(wanted, sizeof wanted, "%.*s-%05d-of-%05d.gguf", (int)len - 20, path, i, n);
            json_array_element_t *e = files;
            while (e && strcmp(string(e->value, "rfilename"), wanted))
                e = e->next;
            if (!e) return fail(p, "missing shard %.200s", wanted);
            if (add_remote(p, root, repo, e->value, HF_MODEL)) return -1;
        }
    } else if (add_remote(p, root, repo, best, HF_MODEL))
        return -1;
    if (p->vision && !extras[HF_VISION]) return fail(p, "no projector in %.180s", repo);
    for (int role = HF_VISION; role <= HF_DSPARK; ++role)
        if (extras[role] && wanted(p, role) && add_remote(p, root, repo, extras[role], role)) return -1;
    return 0;
}

int hf_resolve(hf_plan *p, const char *repo_quant, const char *revision, const char *file,
               enum hf_role requested) {
    char input[HF_PATH_LEN + HF_REPO_LEN + 64];
    if (strlen(repo_quant) >= sizeof input) return fail(p, "Hub model name too long");
    strcpy(input, repo_quant);
    char *slash = strchr(input, '/');
    char *filename = slash ? strchr(slash + 1, '/') : NULL;
    if (filename) {
        if (file) return fail(p, "specify a single repository filename");
        *filename++ = 0;
        file = filename;
    }
    char *ref = strchr(input, '@');
    if (ref) {
        if (revision) return fail(p, "specify a single revision");
        *ref++ = 0;
        revision = ref;
    }
    repo_quant = input;
    const char *tag = strchr(repo_quant, ':');
    size_t len = tag ? (size_t)(tag - repo_quant) : strlen(repo_quant);
    if (len >= HF_REPO_LEN || (tag && (!tag[1] || file || strlen(tag + 1) >= 64)))
        return fail(p, "expected OWNER/REPO with either :QUANT or --hf-file");
    char repo[HF_REPO_LEN];
    memcpy(repo, repo_quant, len);
    repo[len] = 0;
    if (tag) ++tag;
    if (!hf_valid_repo(repo)) return fail(p, "invalid Hub repository (expected OWNER/REPO)");
    if (file && !hf_valid_path(file)) return fail(p, "invalid GGUF path");
    const hf_model_entry *known = NULL;
    for (int i = 0; i < hf_catalog_count; ++i) {
        const hf_model_entry *m = &hf_catalog[i];
        if (strcasecmp(m->repo, repo)) continue;
        known = m;
        int current = !revision || !strcmp(revision, m->commit);
        if (requested == HF_MODEL) {
            if (current && !file) return from_catalog(p, m, tag, revision);
            for (int j = 0; j < m->n_variants; ++j) {
                const hf_variant *v = &m->variants[j];
                if (!current && (!v->previous_commit || strcmp(revision, v->previous_commit))) continue;
                if (!file && (tag ? !strcasecmp(tag, v->name) : j == 0))
                    return from_catalog(p, m, v->name, revision);
                for (int k = 0; file && k < v->count; ++k)
                    if (!strcmp(v->files[k].path, file)) return from_catalog(p, m, v->name, revision);
            }
        } else if (current) {
            for (int j = 0; j < m->n_extras; ++j) {
                const hf_extra *e = &m->extras[j];
                enum hf_role role = extra_role(e);
                if ((requested == HF_VISION) != (role == HF_VISION)) continue;
                char q[64];
                if (file && strcmp(e->file.path, file)) continue;
                if (tag && (!quant_of(e->file.path, q) || strcasecmp(tag, q))) continue;
                return add(p, m->repo, m->commit, e->file, role);
            }
        }
        strcpy(repo, m->repo);
        break;
    }
    json_value_t *root = listing(repo, revision ? revision : "main", p->token, p->stop, p->offline, p->error);
    if (!root && known && revision && !strcmp(revision, "main") && !*p->stop) {
        fprintf(stderr, "Hub listing unavailable, using the pinned catalog for %s\n", repo);
        p->error[0] = 0;
        return hf_resolve(p, repo_quant, known->commit, file, requested);
    }
    if (!root) return -1;
    if (known && !tag && !file && requested == HF_MODEL) tag = known->variants[0].name;
    if (known && !file && !strcmp(string(root, "sha"), known->commit) && requested == HF_MODEL) {
        for (int i = 0; i < known->n_variants; ++i) {
            if (known->variants[i].count && !strcasecmp(known->variants[i].name, tag)) {
                free(root);
                return from_catalog(p, known, tag, known->commit);
            }
        }
    }
    int rc = from_listing(p, root, repo, tag, file, requested);
    free(root);
    return rc;
}
