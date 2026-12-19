/* A pending selection is immutable even if the Hub branch advances.
 * Only store validated Hub identities. Rebuild local paths from the active cache root. */
#include "resolve.h"
#include <inttypes.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int job_path(hf_plan *p, const hf_selection *selection) {
    EVP_MD_CTX *context = EVP_MD_CTX_new();
    if (!context) return -1;
    const char *keys[] = {selection->model, selection->projector, selection->draft, selection->revision,
                          selection->file};
    unsigned char flags[] = {p->vision, p->explicit_vision, p->mtp, p->dspark};
    unsigned char digest[EVP_MAX_MD_SIZE];
    int ok = EVP_DigestInit_ex(context, EVP_sha256(), NULL);
    for (size_t i = 0; ok && i < sizeof keys / sizeof keys[0]; ++i) {
        const char *s = keys[i] ? keys[i] : "";
        ok = EVP_DigestUpdate(context, s, strlen(s) + 1);
    }
    ok = ok && EVP_DigestUpdate(context, flags, sizeof flags) && EVP_DigestFinal_ex(context, digest, NULL);
    EVP_MD_CTX_free(context);
    if (!ok) return -1;
    char key[65];
    for (int i = 0; i < 32; ++i)
        snprintf(key + 2 * i, 3, "%02x", digest[i]);
    return snprintf(p->job, sizeof p->job, "%s/.xellm/jobs/%s", p->root, key) < (int)sizeof p->job ? 0 : -1;
}

static int restore(hf_plan *p, const hf_selection *selection) {
    FILE *fp = fopen(p->job, "r");
    if (!fp) return 0;
    int count = 0, pending = 0;
    if (fscanf(fp, "xellm-1 %d", &count) == 1 && count > 0 && count <= HF_MAX_FILES) {
        for (int i = 0; i < count; ++i) {
            hf_transfer *f = &p->files[i];
            int role;
            if (fscanf(fp, "%d %191s %40s %511s %" SCNu64 " %64s", &role, f->repo, f->commit, f->path, &f->size,
                       f->sha256) != 6 ||
                role < HF_MODEL || role > HF_DSPARK || (role == HF_MODEL && i != p->main_count) ||
                hf_prepare(f, p->root))
                break;
            p->roles[p->count++] = role;
            if (role == HF_MODEL) ++p->main_count;
            if (atomic_load(&f->state) != HF_DONE) ++pending;
        }
    }
    fclose(fp);
    if (pending && p->count == count && !!p->main_count == !!selection->model) return 1;
    p->count = p->main_count = 0;
    return 0;
}

int hf_plan_resolve(hf_plan *p, const hf_selection *s) {
    if (job_path(p, s)) {
        snprintf(p->error, sizeof p->error, "cannot determine download manifest path");
        return -1;
    }
    if (restore(p, s)) return 0;
    if (s->model && hf_resolve(p, s->model, s->revision, s->file, HF_MODEL)) return -1;
    if (s->projector && hf_resolve(p, s->projector, NULL, NULL, HF_VISION)) return -1;
    if (s->draft && hf_resolve(p, s->draft, NULL, NULL, HF_DRAFT)) return -1;
    return 0;
}

int hf_plan_save(const hf_plan *p) {
    char tmp[PATH_MAX];
    if (hf_mkdir_parent(p->job) || snprintf(tmp, sizeof tmp, "%s.XXXXXX", p->job) >= (int)sizeof tmp) return -1;
    int fd = mkstemp(tmp);
    if (fd < 0) return -1;
    FILE *fp = fdopen(fd, "w");
    if (!fp) {
        close(fd);
        unlink(tmp);
        return -1;
    }
    fprintf(fp, "xellm-1 %d\n", p->count);
    for (int i = 0; i < p->count; ++i) {
        const hf_transfer *f = &p->files[i];
        fprintf(fp, "%d %s %s %s %" PRIu64 " %s\n", p->roles[i], f->repo, f->commit, f->path, f->size, f->sha256);
    }
    int failed = ferror(fp);
    if (fclose(fp) || failed || rename(tmp, p->job)) {
        unlink(tmp);
        return -1;
    }
    return 0;
}
