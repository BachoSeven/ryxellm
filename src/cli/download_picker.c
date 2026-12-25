#include "download_picker.h"
#include "hf/catalog.h"
#include "hf/resolve.h"
#include "hf/store.h"

#include <limits.h>
#include <pthread.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/statvfs.h>

enum { SEARCH_LIMIT = 20, QUANT_LIMIT = 64, DETAIL_SIZE = 160 };

typedef struct {
    uint64_t size;
    uint64_t cached;
    uint64_t partial;
} file_amount;

typedef struct {
    file_amount *variants;
    file_amount *extras;
    int downloaded;
} model_amounts;

typedef struct {
    const hf_model_entry *model;
    const char *repo;
    int resume_variant;
} model_choice;

typedef struct {
    xellm_download_row *rows;
    model_choice *choices;
    char (*details)[DETAIL_SIZE];
    model_amounts *amounts;
    size_t local_count;
} picker_catalog;

typedef struct {
    uint64_t checked;
    size_t selected;
    size_t first;
    int visited;
} review_position;

static file_amount measure(const char *root, const char *repo, const char *commit,
                           const hf_file_spec *files, int count) {
    file_amount total = {0};
    for (int i = 0; i < count; i++) {
        hf_transfer transfer = {0};
        total.size += files[i].size;
        if (hf_prepare_spec(&transfer, root, repo, commit, &files[i])) continue;
        uint64_t saved = atomic_load(&transfer.downloaded);
        if (atomic_load(&transfer.state) == HF_DONE) total.cached += saved;
        else if (saved <= transfer.size) total.partial += saved;
    }
    return total;
}

static file_amount add_amount(file_amount a, file_amount b) {
    return (file_amount){a.size + b.size, a.cached + b.cached, a.partial + b.partial};
}

static int required_extra(const hf_extra *extra, picker_mode mode) {
    return extra->required || (mode.image && !strcmp(extra->flag, "vision"));
}

static file_amount required_amount(const hf_model_entry *model, const model_amounts *amounts,
                                   int variant, picker_mode mode, int resume) {
    file_amount total = amounts->variants[variant];
    if (!total.size) return total;
    for (int i = 0; i < model->n_extras; i++) {
        if (required_extra(&model->extras[i], mode) || (resume && amounts->extras[i].partial))
            total = add_amount(total, amounts->extras[i]);
    }
    return total;
}

static double gib(uint64_t bytes) {
    return (double)bytes / 1073741824.0;
}

static void source_label(const hf_model_entry *model, char *detail, size_t size) {
    int owner = (int)(strchr(model->repo, '/') - model->repo);
    int has_vision = 0, has_mtp = 0, has_dspark = 0;
    for (int i = 0; i < model->n_extras; i++) {
        const char *flag = model->extras[i].flag;
        if (!strcmp(flag, "vision")) has_vision = 1;
        else if (!strcmp(flag, "mtp")) has_mtp = 1;
        else if (!strcmp(flag, "dspark")) has_dspark = 1;
    }
    int mtp_included = strstr(model->name, "MTP") || strstr(model->variants[0].name, "-mtp");
    snprintf(detail, size, "%.*s%s%s%s", owner, model->repo,
             has_vision ? " · Vision" : "",
             mtp_included ? " · MTP included" : has_mtp ? " · MTP" : "",
             has_dspark ? " · DSpark" : "");
}

static void catalog_free(picker_catalog *catalog) {
    if (catalog->amounts) {
        for (int i = 0; i < hf_catalog_count; i++) {
            free(catalog->amounts[i].variants);
            free(catalog->amounts[i].extras);
        }
    }
    free(catalog->amounts);
    free(catalog->rows);
    free(catalog->choices);
    free(catalog->details);
}

static void model_row(picker_catalog *catalog, size_t at, const hf_model_entry *model,
                      int variant, int disabled) {
    catalog->choices[at] = (model_choice){model, model->repo, variant};
    catalog->rows[at] = (xellm_download_row){
        .label = model->name, .keywords = model->repo, .detail = catalog->details[at], .disabled = disabled,
    };
}

static int complete(file_amount amount) {
    return amount.size && amount.cached == amount.size;
}

static void add_source(picker_catalog *catalog, int index, picker_mode mode) {
    const hf_model_entry *model = &hf_catalog[index];
    const model_amounts *amounts = &catalog->amounts[index];
    size_t at = catalog->local_count++;
    int disabled = mode.offline && !amounts->downloaded;
    model_row(catalog, at, model, -1, disabled);
    char source[96];
    source_label(model, source, sizeof source);
    char *detail = catalog->details[at];
    if (!amounts->downloaded) {
        snprintf(detail, DETAIL_SIZE, "%s · %s", disabled ? "Unavailable offline" : "Available", source);
        return;
    }
    size_t used = snprintf(detail, DETAIL_SIZE, "Downloaded · ");
    int first = 1;
    for (int v = 0; v < model->n_variants && used < DETAIL_SIZE; ++v) {
        if (!complete(required_amount(model, amounts, v, mode, 0))) continue;
        used += snprintf(detail + used, DETAIL_SIZE - used, "%s%s", first ? "" : ", ", model->variants[v].name);
        first = 0;
    }
    if (used < DETAIL_SIZE) snprintf(detail + used, DETAIL_SIZE - used, " · %s", source);
}

static int catalog_load(picker_catalog *catalog, const char *root, picker_mode mode) {
    size_t capacity = (size_t)hf_catalog_count + SEARCH_LIMIT;
    for (int i = 0; i < hf_catalog_count; i++) capacity += hf_catalog[i].n_variants;
    catalog->rows = calloc(capacity, sizeof *catalog->rows);
    catalog->choices = calloc(capacity, sizeof *catalog->choices);
    catalog->details = calloc(capacity, sizeof *catalog->details);
    catalog->amounts = calloc((size_t)hf_catalog_count, sizeof *catalog->amounts);
    if (!catalog->rows || !catalog->choices || !catalog->details || !catalog->amounts)
        return -1;
    for (int i = 0; i < hf_catalog_count; i++) {
        const hf_model_entry *model = &hf_catalog[i];
        model_amounts *amounts = &catalog->amounts[i];
        amounts->variants = calloc((size_t)model->n_variants, sizeof *amounts->variants);
        if (model->n_extras)
            amounts->extras = calloc((size_t)model->n_extras, sizeof *amounts->extras);
        if (!amounts->variants || (model->n_extras && !amounts->extras)) return -1;
        for (int e = 0; e < model->n_extras; e++)
            amounts->extras[e] = measure(root, model->repo, model->commit, &model->extras[e].file, 1);
        for (int v = 0; v < model->n_variants; v++) {
            const hf_variant *variant = &model->variants[v];
            if (!variant->files) continue;
            hf_variant_source source = hf_select_source(root, model, variant, NULL);
            amounts->variants[v] = measure(root, model->repo, source.commit, source.files, variant->count);
            if (complete(required_amount(model, amounts, v, mode, 0))) amounts->downloaded++;
        }
        if (amounts->downloaded) add_source(catalog, i, mode);
    }
    if (!mode.offline && !mode.chat) {
        for (int i = 0; i < hf_catalog_count; ++i) {
            const hf_model_entry *model = &hf_catalog[i];
            model_amounts *amounts = &catalog->amounts[i];
            for (int v = 0; v < model->n_variants; ++v) {
                file_amount total = required_amount(model, amounts, v, mode, 1);
                if (!total.partial || !(amounts->variants[v].cached || amounts->variants[v].partial)) continue;
                size_t at = catalog->local_count++;
                model_row(catalog, at, model, v, 0);
                snprintf(catalog->details[at], DETAIL_SIZE, "Resume · %s · %.1f%%",
                         model->variants[v].name, 100.0 * (total.cached + total.partial) / total.size);
            }
        }
    }
    for (int i = 0; i < hf_catalog_count; ++i)
        if (!catalog->amounts[i].downloaded) add_source(catalog, i, mode);
    return 0;
}

static int pick(xellm_download_ui *ui, xellm_download_picker *picker,
                const volatile sig_atomic_t *stop) {
    int selection;
    do {
        if (*stop) return XELLM_DOWNLOAD_INTERRUPT;
        selection = xellm_download_ui_pick(ui, picker, 100);
    } while (selection == XELLM_DOWNLOAD_AGAIN);
    return selection;
}

static int known_family(const char *repo) {
    static const char *const families[] = {
        "lfm3", "gemma-4", "qwen3.5", "qwen4", "inkling", "lightonocr", "bonsai",
    };
    const char *name = strchr(repo, '/');
    if (!name) return 0;
    char lower[HF_REPO_LEN];
    size_t len = strlen(++name);
    if (len >= sizeof lower) return 0;
    for (size_t i = 0; i <= len; i++)
        lower[i] = name[i] >= 'A' && name[i] <= 'Z' ? (char)(name[i] + ('a' - 'A')) : name[i];
    for (size_t i = 0; i < sizeof families / sizeof families[0]; i++) {
        if (strstr(lower, families[i])) return 1;
    }
    return 0;
}

static void loading(xellm_download_ui *ui, const char *message) {
    xellm_download_ui_message(ui, message, "Ctrl-C Cancel");
}

typedef struct {
    pthread_t thread;
    atomic_int cancel, done;
    int running, hits, retry_after;
    double next_request;
    const char *token;
    char query[256], repos[SEARCH_LIMIT][HF_REPO_LEN], notice[256];
} hub_search;

static void *search_worker(void *arg) {
    hub_search *job = arg;
    job->hits = hf_search(job->query, job->token, &job->cancel, &job->retry_after,
                          job->repos, job->notice);
    atomic_store(&job->done, 1);
    return NULL;
}

static double now_seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void append_results(xellm_download_picker *picker, picker_catalog *catalog, hub_search *job) {
    for (int i = 0; i < job->hits; i++) {
        const char *repo = job->repos[i];
        if (!known_family(repo)) continue;
        int duplicate = 0;
        for (size_t j = 0; j < picker->count; j++)
            duplicate |= !strcasecmp(repo, catalog->choices[j].repo);
        if (duplicate) continue;
        size_t at = picker->count++;
        catalog->choices[at] = (model_choice){NULL, repo, -1};
        catalog->rows[at] = (xellm_download_row){
            .label = repo, .detail = "Hugging Face · Unverified", .keywords = job->query,
        };
    }
    picker->footer = job->notice;
    picker->refresh = 1;
}

/* Keep one request in flight. Only the UI thread touches the visible rows. */
static int pick_model(xellm_download_ui *ui, xellm_download_picker *menu, picker_catalog *catalog,
                      hub_search *job, volatile sig_atomic_t *stop) {
    char previous[sizeof menu->query];
    strcpy(previous, menu->query);
    double due = strlen(previous) >= 2 && strcmp(previous, job->query) ? now_seconds() + 0.35 : 0;
    int result;
    for (;;) {
        result = *stop ? XELLM_DOWNLOAD_INTERRUPT : xellm_download_ui_pick(ui, menu, 75);
        if (result != XELLM_DOWNLOAD_AGAIN) break;
        double now = now_seconds();
        if (strcmp(previous, menu->query)) {
            strcpy(previous, menu->query);
            menu->count = catalog->local_count;
            menu->footer = NULL;
            menu->refresh = 1;
            if (job->running) atomic_store(&job->cancel, 1);
            size_t start = strspn(previous, " ");
            due = strlen(previous + start) >= 2 ? now + 0.35 : 0;
        }
        if (job->running && atomic_load(&job->done)) {
            pthread_join(job->thread, NULL);
            job->running = 0;
            if (job->retry_after) job->next_request = now + job->retry_after;
            if (!atomic_load(&job->cancel)) append_results(menu, catalog, job);
        }
        if (!due || job->running || now < due || now < job->next_request) continue;
        due = 0;
        strcpy(job->query, previous);
        job->notice[0] = 0;
        atomic_store(&job->cancel, 0);
        atomic_store(&job->done, 0);
        job->running = !pthread_create(&job->thread, NULL, search_worker, job);
        job->next_request = now + 2;
        menu->footer = job->running ? "Searching Hugging Face…" : "Hub search unavailable";
        menu->refresh = 1;
    }
    if (job->running) {
        atomic_store(&job->cancel, 1);
        pthread_join(job->thread, NULL);
        job->running = 0;
        job->query[0] = 0;
        menu->footer = NULL;
    }
    return result;
}

static int quant_menu(xellm_download_ui *ui, const hf_model_entry *model,
                      const model_amounts *amounts, picker_mode mode, int initial,
                      size_t *first, volatile sig_atomic_t *stop) {
    char title[256], detail[QUANT_LIMIT][DETAIL_SIZE];
    xellm_download_row rows[QUANT_LIMIT] = {0};
    snprintf(title, sizeof title, "%s   2/3   %s · %s", mode.chat ? "Chat" : "Download", model->name, model->repo);
    int order[QUANT_LIMIT], count = 0;
    for (int bucket = 0; bucket < 3; ++bucket) {
        for (int v = 0; v < model->n_variants && count < QUANT_LIMIT; ++v) {
            int supported = model->variants[v].files != NULL;
            int done = supported && complete(required_amount(model, amounts, v, mode, 0));
            int b = !supported ? 2 : (done ? 0 : 1);
            if (b == bucket) order[count++] = v;
        }
    }
    size_t recommended = 0;
    int found = 0;
    for (int i = 0; i < count; ++i) {
        int v = order[i];
        const hf_variant *variant = &model->variants[v];
        file_amount total = required_amount(model, amounts, v, mode, 0);
        if (initial == v) recommended = (size_t)i;
        int disabled = !variant->files || (mode.offline && total.cached != total.size);
        if (!disabled && !found) {
            if (initial < 0) recommended = (size_t)i;
            found = 1;
        }
        if (!variant->files) snprintf(detail[i], DETAIL_SIZE, "Unsupported");
        else if (disabled) snprintf(detail[i], DETAIL_SIZE, "Unavailable offline");
        else if (total.cached == total.size)
            snprintf(detail[i], DETAIL_SIZE, "Downloaded · %.2f GiB", gib(total.size));
        else if (total.cached || total.partial)
            snprintf(detail[i], DETAIL_SIZE, "%.2f GiB · %.1f%% saved", gib(total.size),
                     100.0 * (total.cached + total.partial) / total.size);
        else
            snprintf(detail[i], DETAIL_SIZE, "Available · %.2f GiB%s", gib(total.size),
                     v == 0 ? " · Recommended" : "");
        rows[i] = (xellm_download_row){
            .label = variant->name, .detail = detail[i], .disabled = disabled,
        };
    }
    xellm_download_picker menu = {
        .title = title, .rows = rows,
        .count = (size_t)count,
        .selected = recommended,
        .first = *first,
        .footer = found ? NULL : "Choose another source",
    };
    int choice = pick(ui, &menu, stop);
    *first = menu.first;
    return choice < 0 ? choice : order[choice];
}

static double available_gib(const char *root) {
    char current[PATH_MAX];
    if (snprintf(current, sizeof current, "%s", root) >= (int)sizeof current) return -1;
    struct statvfs fs;
    for (;;) {
        if (!statvfs(*current ? current : "/", &fs))
            return (double)fs.f_bavail * fs.f_frsize / 1073741824.0;
        char *slash = strrchr(current, '/');
        if (!slash) break;
        *slash = '\0';
    }
    return -1;
}

static int review(xellm_download_ui *ui, const char *root, const hf_model_entry *model,
                  const model_amounts *amounts, int variant, picker_mode mode, int resume,
                  const char *external_repo, const char *external_quant,
                  review_position *position, volatile sig_atomic_t *stop,
                  int *vision, int *mtp, int *dspark) {
    char title[352], footer[192] = {0}, details[QUANT_LIMIT][DETAIL_SIZE];
    xellm_download_row rows[QUANT_LIMIT] = {0};
    int extras = model ? model->n_extras : 0;
    if (extras > QUANT_LIMIT - 3) return XELLM_DOWNLOAD_BACK;
    const char *name = model ? model->name : external_repo;
    const char *quant = model ? model->variants[variant].name : external_quant;
    snprintf(title, sizeof title, "%s   3/3   %s · %s", mode.chat ? "Chat" : "Download", name, quant);
    file_amount weights = model ? amounts->variants[variant] : (file_amount){0};
    if (model)
        snprintf(details[0], DETAIL_SIZE, "%s · %.2f GiB", complete(weights) ? "Downloaded" : "Required", gib(weights.size));
    else
        snprintf(details[0], DETAIL_SIZE, "Unverified · metadata only");
    rows[0] = (xellm_download_row){
        .label = "Model weights", .detail = details[0],
        .checkbox = 1, .checked = 1, .disabled = 1,
    };
    for (int i = 0; i < extras; i++) {
        const hf_extra *extra = &model->extras[i];
        file_amount amount = amounts->extras[i];
        int required = required_extra(extra, mode);
        int disabled = required || (mode.offline && !complete(amount));
        int implied = !strcmp(extra->flag,"vision") ? *vision : !strcmp(extra->flag,"mtp") ? *mtp : *dspark;
        snprintf(details[i + 1], DETAIL_SIZE, "%s · %.2f GiB",
                 complete(amount) ? "Downloaded" : required ? "Required" : disabled ? "Unavailable offline" : "Optional",
                 gib(amount.size));
        rows[i + 1] = (xellm_download_row){ .label = extra->label,
            .detail = details[i + 1], .checkbox = 1, .disabled = disabled,
            .checked = position->visited ? (int)((position->checked >> i) & 1) :
                                           (required || (resume && amount.partial) || (!disabled && implied)),
        };
    }
    size_t action = 1 + (size_t)extras;
    if (model && (strstr(model->name, "MTP") || strstr(quant, "-mtp") || strstr(model->name, "Qwen4"))) {
        rows[action++] = (xellm_download_row){
            .label = "MTP included", .detail = "0 extra bytes",
            .checkbox = 1, .checked = 1, .disabled = 1,
        };
    }
    xellm_download_picker menu = { .title = title, .footer = footer, .rows = rows,
        .count = action + 1, .selected = position->visited ? position->selected : action,
        .first = position->first,
    };
    double available = available_gib(root);
    for (;;) {
        file_amount total = weights;
        for (int i = 0; i < extras; i++) {
            if (rows[i + 1].checked) total = add_amount(total, amounts->extras[i]);
        }
        if (mode.chat)
            rows[action].label = complete(total) ? "Start chat" : "Download and start chat";
        else
            rows[action].label = complete(total) ? "Use cached files" : "Download selected files";
        if (model) {
            int len = snprintf(footer, sizeof footer,
                "%.2f GiB total · %.2f saved · %.2f left", gib(total.size),
                gib(total.cached + total.partial), gib(total.size - total.cached - total.partial));
            if (available >= 0 && len > 0 && len < (int)sizeof footer)
                snprintf(footer + len, sizeof footer - (size_t)len, " · %.2f free", available);
        } else {
            snprintf(footer, sizeof footer, "Compatibility will be checked before transfer");
        }
        int selection = pick(ui, &menu, stop);
        if (selection == XELLM_DOWNLOAD_TOGGLE) {
            rows[menu.selected].checked = !rows[menu.selected].checked;
        } else {
            position->visited = 1;
            position->selected = menu.selected;
            position->first = menu.first;
            position->checked = 0;
            for (int i = 0; i < extras; i++)
                position->checked |= (uint64_t)rows[i + 1].checked << i;
            if (selection == (int)action) {
                for (int i = 0; i < extras; i++) {
                    int checked = rows[i + 1].checked;
                    const char *flag = model->extras[i].flag;
                    if (!strcmp(flag, "vision")) *vision = checked;
                    else if (!strcmp(flag, "mtp")) *mtp = checked;
                    else if (!strcmp(flag, "dspark")) *dspark = checked;
                }
            }
            return selection;
        }
    }
}

static int external_menu(xellm_download_ui *ui, const char *root, const char *repo, picker_mode mode,
                         const char *token, volatile sig_atomic_t *stop,
                         char repo_quant[256], int *vision, int *mtp, int *dspark) {
    char quants[QUANT_LIMIT][64], notice[256], title[256];
    snprintf(title, sizeof title, "%s   2/3   %s", mode.chat ? "Chat" : "Download", repo);
    int count;
    for (;;) {
        notice[0] = '\0';
        loading(ui, "Loading pinned file listing…");
        count = hf_list_quants(repo, token, stop, quants, notice);
        if (*stop) return 1;
        xellm_download_ui_clear(ui);
        if (count > 0) break;
        xellm_download_row retry = { .label = "Retry loading quantizations" };
        xellm_download_picker menu = { .title = title, .rows = &retry, .count = 1,
            .footer = notice[0] ? notice : "No complete GGUF variants found",
        };
        int choice = pick(ui, &menu, stop);
        if (choice == XELLM_DOWNLOAD_INTERRUPT) return 1;
        if (choice == XELLM_DOWNLOAD_BACK) return 2;
    }
    if (count > QUANT_LIMIT) count = QUANT_LIMIT;
    xellm_download_row rows[QUANT_LIMIT] = {0};
    for (int i = 0; i < count; i++) {
        rows[i] = (xellm_download_row){ .label = quants[i], .detail = "Unverified" };
    }
    xellm_download_picker menu = { .title = title, .rows = rows, .count = (size_t)count };
    review_position position = {0};
    int previous = -1;
    for (;;) {
        int choice = pick(ui, &menu, stop);
        if (choice == XELLM_DOWNLOAD_INTERRUPT) return 1;
        if (choice == XELLM_DOWNLOAD_BACK) return 2;
        if (choice != previous) position = (review_position){0};
        previous = choice;
        xellm_download_ui_clear(ui);
        int confirmed = review(ui, root, NULL, NULL, 0, mode, 0, repo, quants[choice],
                               &position, stop, vision, mtp, dspark);
        if (confirmed == XELLM_DOWNLOAD_INTERRUPT) return 1;
        if (confirmed >= 0) {
            int len = snprintf(repo_quant, 256, "%s:%s", repo, quants[choice]);
            return len >= 0 && len < 256 ? 0 : -1;
        }
        xellm_download_ui_clear(ui);
    }
}

static int curated_menu(xellm_download_ui *ui, const char *root, const model_choice *choice,
                        const model_amounts *amounts, picker_mode mode, volatile sig_atomic_t *stop,
                        char repo_quant[256], int *vision, int *mtp, int *dspark) {
    int variant = choice->resume_variant;
    int resume = variant >= 0;
    size_t first = 0;
    review_position position = {0};
    for (;;) {
        if (!resume) {
            int selected = quant_menu(ui, choice->model, amounts, mode, variant,
                                      &first, stop);
            if (selected == XELLM_DOWNLOAD_INTERRUPT) return 1;
            if (selected == XELLM_DOWNLOAD_BACK) return 2;
            if (selected != variant) position = (review_position){0};
            variant = selected;
        }
        xellm_download_ui_clear(ui);
        int confirmed = review(ui, root, choice->model, amounts, variant, mode, resume,
                               NULL, NULL, &position, stop, vision, mtp, dspark);
        if (confirmed == XELLM_DOWNLOAD_INTERRUPT) return 1;
        if (confirmed >= 0) {
            int len = snprintf(repo_quant, 256, "%s:%s", choice->repo,
                               choice->model->variants[variant].name);
            return len >= 0 && len < 256 ? 0 : -1;
        }
        if (resume) return 2;
        xellm_download_ui_clear(ui);
    }
}

int cli_pick_download(xellm_download_ui *ui, const char *root, picker_mode mode,
                      const char *token, volatile sig_atomic_t *stop,
                      char repo_quant[256], int *vision, int *mtp, int *dspark) {
    picker_catalog catalog = {0};
    int result = catalog_load(&catalog, root, mode);
    if (result < 0) {
        catalog_free(&catalog);
        return result;
    }
    hub_search job = {.token = token};
    xellm_download_picker menu = {
        .title = mode.chat ? "Chat   1/3   Model" : "Download   1/3   Model",
        .hint = mode.offline ? "Find a model…  Type to filter" : "Find a model…  Type to search the catalog and Hugging Face",
        .rows = catalog.rows, .count = catalog.local_count,
        .back_label = "Cancel",
    };
    for (;;) {
        int selection = mode.offline ? pick(ui, &menu, stop) : pick_model(ui, &menu, &catalog, &job, stop);
        if (selection == XELLM_DOWNLOAD_INTERRUPT || selection == XELLM_DOWNLOAD_BACK) {
            result = 1;
            break;
        }
        const model_choice *choice = &catalog.choices[selection];
        xellm_download_ui_clear(ui);
        if (choice->model) {
            const model_amounts *amounts = &catalog.amounts[choice->model - hf_catalog];
            result = curated_menu(ui, root, choice, amounts, mode, stop,
                                  repo_quant, vision, mtp, dspark);
        } else {
            result = external_menu(ui, root, choice->repo, mode, token, stop,
                                   repo_quant, vision, mtp, dspark);
        }
        if (result != 2) break;
        xellm_download_ui_clear(ui);
    }
    xellm_download_ui_clear(ui);
    catalog_free(&catalog);
    return result;
}
