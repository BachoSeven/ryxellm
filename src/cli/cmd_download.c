#define _GNU_SOURCE
#include "cmd_download.h"
#include "cli_commands.h"
#include "download_picker.h"
#include "hf/resolve.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static volatile sig_atomic_t interrupted;
static void interrupt_download(int sig) { interrupted = sig; }

typedef struct {
    hf_plan *plan;
    atomic_int next, stop, workers, failure;
    int count;
    uint64_t limit;
} download_batch;

static void *worker(void *arg) {
    download_batch *b = arg;
    while (!atomic_load(&b->stop)) {
        int i = atomic_fetch_add(&b->next, 1);
        if (i >= b->count) break;
        hf_transfer *f = &b->plan->files[i];
        if (hf_fetch(f, b->limit, b->plan->token, &b->stop)) {
            if (!atomic_exchange(&b->stop, 1)) atomic_store(&b->failure, i + 1);
            break;
        }
    }
    atomic_fetch_sub(&b->workers, 1);
    return NULL;
}

static int run_batch(hf_plan *plan, xellm_download_ui *ui, xellm_download_snapshot *view,
                     xellm_download_file *files, int count, uint64_t limit) {
    static const char *const states[] = {"queued", "waiting", "checking", NULL, "retrying", "verifying", "done"};
    download_batch b = {.plan = plan, .count = count, .limit = limit};
    int pending = 0;
    for (int i = 0; i < count; ++i) {
        hf_transfer *f = &plan->files[i];
        if (atomic_load(&f->state) != HF_DONE && (!limit || atomic_load(&f->downloaded) < limit)) ++pending;
    }
    if (!pending) return 0;
    pthread_t threads[2];
    int n = 0;
    double prev = cli_now();
    for (; n < 2 && n < pending; ++n) {
        atomic_fetch_add(&b.workers, 1);
        if (pthread_create(&threads[n], NULL, worker, &b)) {
            atomic_fetch_sub(&b.workers, 1);
            break;
        }
    }
    if (!n) {
        snprintf(plan->error, sizeof plan->error, "could not start a download worker");
        return 1;
    }
    int paused = 0;
    while (atomic_load(&b.workers)) {
        double now = cli_now(), dt = now - prev;
        for (int i = 0; i < plan->count; ++i) {
            hf_transfer *f = &plan->files[i];
            xellm_download_file *row = &files[i];
            uint64_t bytes = atomic_load(&f->downloaded);
            int state = atomic_load(&f->state);
            if (dt > 0.02 && bytes >= row->downloaded && state == HF_ACTIVE) {
                double w = dt / (dt + 1.5);
                row->speed += w * ((bytes - row->downloaded) / dt - row->speed);
            } else if (state != HF_ACTIVE)
                row->speed = 0;
            row->downloaded = bytes;
            row->state = states[state];
        }
        prev = now;
        xellm_download_ui_transfer(ui, view);
        if (interrupted || xellm_download_ui_cancel(ui, 100)) {
            paused = 1;
            atomic_store(&b.stop, 1);
            break;
        }
    }
    for (int i = 0; i < n; ++i)
        pthread_join(threads[i], NULL);
    if (paused || interrupted) return 130;
    int failed = atomic_load(&b.failure);
    if (failed) {
        hf_transfer *f = &plan->files[failed - 1];
        snprintf(plan->error, sizeof plan->error, "%.90s: %.150s", f->path, f->error);
        return 1;
    }
    return 0;
}

static int check_model(hf_plan *p) {
    const char *paths[HF_MAX_FILES];
    uint64_t sizes[HF_MAX_FILES];
    for (int i = 0; i < p->main_count; ++i) {
        hf_transfer *f = &p->files[i];
        paths[i] = atomic_load(&f->state) != HF_DONE ? f->partial
                   : access(f->snapshot, R_OK) == 0  ? f->snapshot
                                                     : f->blob;
        sizes[i] = f->size;
    }
    gguf_file g;
    if (gguf_open_prefixes(&g, paths, sizes, p->main_count, p->error, sizeof p->error)) return 1;
    xellm_config cfg;
    int rc = xellm_plan_from_tensors(g.tensors, (int)g.n_tensors, &cfg, p->error, sizeof p->error);
    gguf_close(&g);
    return rc != 0;
}

static int download(hf_plan *p, xellm_download_ui *ui, const char *title, hf_local_paths *paths) {
    char *targets[] = {paths->model, paths->vision, paths->mtp, paths->dspark};
    char shard[HF_MAX_FILES][32];
    xellm_download_file rows[HF_MAX_FILES] = {0};
    xellm_download_snapshot view = {.title = title, .files = rows, .count = p->count};
    int pending = 0, uncached = 0;
    for (int i = 0; i < p->count; ++i) {
        hf_transfer *f = &p->files[i];
        int cached = atomic_load(&f->state) == HF_DONE;
        if (!cached && p->offline) {
            snprintf(p->error, sizeof p->error, "offline, missing %.210s", f->path);
            return 1;
        }
        if (!cached) ++uncached;
        if (!cached && p->roles[i] == HF_MODEL) pending = 1;
        const char *label = strrchr(f->path, '/');
        label = label ? label + 1 : f->path;
        if (p->main_count > 1 && p->roles[i] == HF_MODEL) {
            snprintf(shard[i], sizeof shard[i], "Shard %d", i + 1);
            label = shard[i];
        }
        if (p->roles[i] == HF_VISION) label = "Vision projector";
        if (p->roles[i] == HF_MTP) label = "MTP drafter";
        if (p->roles[i] == HF_DSPARK) label = "DSpark drafter";
        rows[i] = (xellm_download_file){.name = label, .size = f->size, .downloaded = atomic_load(&f->downloaded)};
    }
    if (uncached && hf_plan_save(p)) {
        snprintf(p->error, sizeof p->error, "cannot save pending job: %s", strerror(errno));
        return 1;
    }
    if (pending) {
        view.status = "Checking GGUF";
        int rc = run_batch(p, ui, &view, rows, p->main_count, 16ull << 20);
        if (rc) return rc;
        if (check_model(p)) {
            if (!strstr(p->error, "truncated") && !strstr(p->error, "overruns") &&
                !strstr(p->error, "bad tensor header"))
                return 1;
            rc = run_batch(p, ui, &view, rows, p->main_count, 32ull << 20);
            if (rc) return rc;
            if (check_model(p)) return 1;
        }
    }
    view.status = NULL;
    int rc = run_batch(p, ui, &view, rows, p->count, 0);
    if (rc) return rc;
    for (int i = 0; i < p->count; ++i) {
        hf_transfer *f = &p->files[i];
        if (hf_publish(f)) {
            snprintf(p->error, sizeof p->error, "cannot publish %.140s: %.80s", f->path, strerror(errno));
            return 1;
        }
        char *target = targets[p->roles[i]];
        if (!*target) strcpy(target, f->snapshot);
    }
    if (uncached) {
        unlink(p->job);
        xellm_download_ui_clear(ui);
        fprintf(stderr, "Downloaded and verified %d file%s.\n", uncached, uncached == 1 ? "" : "s");
    }
    return 0;
}

static void quote(const char *s) {
    int safe = (*s != '\0');
    for (const unsigned char *p = (const unsigned char *)s; *p && safe; p++) {
        if (!isalnum(*p) && !strchr("/:._-+=@", (int)*p)) safe = 0;
    }
    if (safe) {
        fputs(s, stderr);
        return;
    }
    fputc('\'', stderr);
    for (; *s; ++s) {
        if (*s == '\'')
            fputs("'\\''", stderr);
        else
            fputc(*s, stderr);
    }
    fputc('\'', stderr);
}

static void resume(const hf_plan *p, const char *program) {
    uint64_t done = 0, total = 0;
    for (int i = 0; i < p->count; ++i) {
        done += atomic_load(&p->files[i].downloaded);
        total += p->files[i].size;
    }
    fprintf(stderr, "Paused at %.1f%%. Resume with\n", 100. * done / total);
    quote(program);
    fputs(" download", stderr);
    if (p->main_count)
        fprintf(stderr, " --revision %s --hf-file %s", p->files[0].commit, p->files[0].path);
    for (int i = p->main_count; i < p->count; ++i) {
        const hf_transfer *f = &p->files[i];
        fprintf(stderr, " %s %s@%s/%s", p->roles[i] == HF_VISION ? "--hf-mmproj" : "--hf-draft", f->repo,
                f->commit, f->path);
    }
    if (p->main_count)
        fprintf(stderr, " %s", p->files[0].repo);
    fputc('\n', stderr);
}

static void show_plan(const hf_plan *p) {
    uint64_t total = 0, left = 0;
    for (int i = 0; i < p->count; ++i) {
        const hf_transfer *f = &p->files[i];
        uint64_t have = atomic_load(&f->downloaded);
        static const char *const labels[] = {"model", "vision", "MTP", "DSpark"};
        printf("%-7s %s@%s  %s  %" PRIu64 " bytes  (%" PRIu64 " present)\n", labels[p->roles[i]], f->repo,
               f->commit, f->path, f->size, have);
        total += f->size;
        if (have < f->size) left += f->size - have;
    }
    printf("Total %" PRIu64 " bytes, %" PRIu64 " remaining\n", total, left);
}

int cli_download(xellm_cli_opts *o, unsigned cmd, hf_local_paths *paths, const char *program) {
    int standalone = cmd == CMD_DOWNLOAD;
    const char *repo = o->hf_repo ? o->hf_repo : standalone ? o->model_path : NULL;
    if (!repo && (o->hf_file || o->hf_revision)) {
        fprintf(stderr, "error: --hf-file and --revision need a Hub model\n");
        return 2;
    }
    if (o->hf_draft && (o->mtp_file || o->dspark_file)) {
        fprintf(stderr, "error: choose a local drafter or --hf-draft\n");
        return 2;
    }
    int picker = !repo && !o->model_path && (cmd == CMD_CHAT || (!o->hf_draft && !o->hf_mmproj));
    if (picker && !xellm_download_ui_interactive()) {
        fprintf(stderr, "error: the picker needs a terminal. Specify a model, e.g. xellm %s LiquidAI/LFM3-1.7B-GGUF\n",
                standalone ? "download" : "chat");
        return 2;
    }
    char root[PATH_MAX], choice[256];
    if (hf_cache_root(root, sizeof root)) {
        fprintf(stderr, "error: set HF_HUB_CACHE to a writable directory\n");
        return 1;
    }
    memset(paths, 0, sizeof *paths);
    hf_plan *p = calloc(1, sizeof *p);
    if (!p) return 1;
    interrupted = 0;
    struct sigaction action = {.sa_handler = interrupt_download}, previous, term;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, &previous);
    sigaction(SIGTERM, &action, &term);
    int rc = 1, started = 0;
    xellm_download_ui *ui = xellm_download_ui_open();
    if (!ui) goto finish;
    p->root = root;
    p->token = getenv("HF_TOKEN");
    p->offline = o->hf_offline;
    p->stop = &interrupted;
    if (picker) {
        picker_mode mode = {.offline = p->offline, .chat = cmd == CMD_CHAT,
                            .image = o->n_images && !o->mmproj && !o->hf_mmproj};
        int selected = cli_pick_download(ui, root, mode, p->token, p->stop, choice,
                                         &o->hf_vision, &o->mtp, &o->dspark);
        if (selected) {
            rc = selected > 0 ? 130 : 1;
            goto finish;
        }
        xellm_download_ui_clear(ui);
        snprintf(paths->hf_spec, sizeof paths->hf_spec, "%s", choice);
        repo = choice;
    }
    p->explicit_vision = o->mmproj || o->hf_mmproj;
    p->vision = !p->explicit_vision && (o->hf_vision || o->n_images || cmd == CMD_OCR);
    p->mtp = o->mtp && !o->mtp_file && !o->hf_draft;
    p->dspark = o->dspark && !o->dspark_file && !o->hf_draft;
    hf_selection selection = {.model = repo,
                              .projector = o->hf_mmproj,
                              .draft = o->hf_draft,
                              .revision = o->hf_revision,
                              .file = o->hf_file};
    if (hf_plan_resolve(p, &selection)) goto finish;
    if (interrupted) {
        rc = 130;
        goto finish;
    }
    if (o->hf_dry_run) {
        xellm_download_ui_clear(ui);
        show_plan(p);
        rc = 0;
        goto finish;
    }
    started = 1;
    rc = download(p, ui, repo ? repo : o->hf_draft ? o->hf_draft : o->hf_mmproj, paths);
finish:
    xellm_download_ui_close(ui);
    sigaction(SIGINT, &previous, NULL);
    sigaction(SIGTERM, &term, NULL);
    if (interrupted) rc = 130;
    if (rc == 130 && p->count && started)
        resume(p, program);
    else if (rc && p->error[0])
        fprintf(stderr, "download: %s\n", p->error);
    if (!rc && !o->hf_dry_run) {
        if (*paths->model) o->model_path = paths->model;
        if (*paths->vision) o->mmproj = paths->vision;
        if (*paths->mtp) {
            o->mtp_file = paths->mtp;
            o->mtp = 1;
        }
        if (*paths->dspark) {
            o->dspark_file = paths->dspark;
            o->dspark = 1;
        }
        if (picker && cmd == CMD_CHAT) {
            if (o->mtp || o->dspark) o->ngram = 1;
            o->resume_model = *paths->hf_spec ? paths->hf_spec : (*paths->model ? paths->model : NULL);
            o->resume_vision = (*paths->vision != '\0');
        }
        if (standalone)
            puts(*paths->model    ? paths->model
                 : *paths->vision ? paths->vision
                 : *paths->mtp    ? paths->mtp
                                  : paths->dspark);
    }
    free(p);
    return rc;
}
