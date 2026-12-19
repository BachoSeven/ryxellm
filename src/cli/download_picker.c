#include "download_picker.h"
#include "hf/catalog.h"
#include "hf/resolve.h"
#include "hf/store.h"

#include <limits.h>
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

static file_amount measure(const char *root, const hf_model_entry *model,
                           const hf_file_spec *files, int count) {
    file_amount total = {0};
    for (int i = 0; i < count; i++) {
        hf_transfer transfer = {0};
        transfer.size = files[i].size;
        snprintf(transfer.repo, sizeof transfer.repo, "%s", model->repo);
        snprintf(transfer.commit, sizeof transfer.commit, "%s", model->commit);
        snprintf(transfer.path, sizeof transfer.path, "%s", files[i].path);
        snprintf(transfer.sha256, sizeof transfer.sha256, "%s", files[i].sha256);
        total.size += transfer.size;
        if (hf_prepare(&transfer, root)) continue;
        uint64_t saved = atomic_load(&transfer.downloaded);
        if (atomic_load(&transfer.state) == HF_DONE) total.cached += saved;
        else if (saved <= transfer.size) total.partial += saved;
    }
    return total;
}

static file_amount add_amount(file_amount a, file_amount b) {
    return (file_amount){a.size + b.size, a.cached + b.cached, a.partial + b.partial};
}

static int saved_extra(const hf_extra *extra, file_amount amount, int resume) {
    return extra->required || (resume && amount.partial > 0);
}

static file_amount required_amount(const hf_model_entry *model, const model_amounts *amounts,
                                   int variant, int resume) {
    file_amount total = amounts->variants[variant];
    for (int i = 0; i < model->n_extras; i++) {
        if (saved_extra(&model->extras[i], amounts->extras[i], resume))
            total = add_amount(total, amounts->extras[i]);
    }
    return total;
}

static double gib(uint64_t bytes) {
    return (double)bytes / 1073741824.0;
}

static void source_label(const hf_model_entry *model, char detail[DETAIL_SIZE]) {
    int owner = (int)(strchr(model->repo, '/') - model->repo);
    const char *feature = "";
    if (model->n_extras) {
        const char *flag = model->extras[0].flag;
        if (!strcmp(flag, "vision")) feature = " · Vision";
        else if (!strcmp(flag, "mtp")) feature = " · MTP";
        else if (!strcmp(flag, "dspark")) feature = " · DSpark";
    }
    if (strstr(model->name, "MTP") || strstr(model->variants[0].name, "-mtp"))
        feature = " · MTP included";
    snprintf(detail, DETAIL_SIZE, "%.*s%s", owner, model->repo, feature);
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
        .label = model->name, .detail = catalog->details[at], .disabled = disabled,
    };
}

static int catalog_load(picker_catalog *catalog, const char *root, int offline) {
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
            amounts->extras[e] = measure(root, model, &model->extras[e].file, 1);
        for (int v = 0; v < model->n_variants; v++) {
            const hf_variant *variant = &model->variants[v];
            if (!variant->files) continue;
            amounts->variants[v] = measure(root, model, variant->files, variant->count);
            file_amount total = required_amount(model, amounts, v, 1);
            if (!offline && total.partial &&
                (amounts->variants[v].cached || amounts->variants[v].partial)) {
                size_t at = catalog->local_count++;
                model_row(catalog, at, model, v, 0);
                snprintf(catalog->details[at], DETAIL_SIZE, "Resume · %s · %.1f%%",
                         variant->name, 100.0 * (total.cached + total.partial) / total.size);
            }
        }
    }
    for (int i = 0; i < hf_catalog_count; i++) {
        const hf_model_entry *model = &hf_catalog[i];
        int usable = !offline;
        for (int v = 0; offline && v < model->n_variants; v++) {
            file_amount total = required_amount(model, &catalog->amounts[i], v, 0);
            if (total.size && total.cached == total.size) usable = 1;
        }
        size_t at = catalog->local_count++;
        model_row(catalog, at, model, -1, !usable);
        source_label(model, catalog->details[at]);
        if (!usable) {
            size_t len = strlen(catalog->details[at]);
            snprintf(catalog->details[at] + len, DETAIL_SIZE - len, " · Unavailable offline");
        }
    }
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

static void search(xellm_download_ui *ui, xellm_download_picker *picker,
                   picker_catalog *catalog, const char *token, volatile sig_atomic_t *stop,
                   char repos[SEARCH_LIMIT][HF_REPO_LEN], char notice[256]) {
    loading(ui, "Download   1/3   Searching Hugging Face…");
    notice[0] = '\0';
    int hits = hf_search(picker->query, token, stop, repos, notice);
    picker->count = catalog->local_count;
    for (int i = 0; i < hits && i < SEARCH_LIMIT; i++) {
        if (!known_family(repos[i]) || !hf_valid_repo(repos[i])) continue;
        int duplicate = 0;
        for (size_t j = 0; j < picker->count; j++)
            duplicate |= !strcasecmp(repos[i], catalog->choices[j].repo);
        if (duplicate) continue;
        size_t at = picker->count++;
        catalog->choices[at] = (model_choice){NULL, repos[i], -1};
        catalog->rows[at] = (xellm_download_row){
            .label = repos[i], .detail = "Hugging Face · Unverified",
        };
    }
    if (picker->count == catalog->local_count && !notice[0])
        snprintf(notice, 256, "No additional results for supported families");
    picker->footer = notice;
    picker->selected = catalog->local_count;
    picker->first = 0;
    xellm_download_ui_clear(ui);
}

static int quant_menu(xellm_download_ui *ui, const hf_model_entry *model,
                      const model_amounts *amounts, int offline, int initial,
                      size_t *first, volatile sig_atomic_t *stop) {
    char title[256], detail[QUANT_LIMIT][DETAIL_SIZE];
    xellm_download_row rows[QUANT_LIMIT] = {0};
    snprintf(title, sizeof title, "Download   2/3   %s · %s", model->name, model->repo);
    size_t recommended = 0;
    int found = 0;
    for (int i = 0; i < model->n_variants && i < QUANT_LIMIT; i++) {
        const hf_variant *variant = &model->variants[i];
        file_amount total = required_amount(model, amounts, i, 0);
        int disabled = !variant->files || (offline && total.cached != total.size);
        if (!disabled && !found) {
            recommended = (size_t)i;
            found = 1;
        }
        if (!variant->files) snprintf(detail[i], DETAIL_SIZE, "Unsupported");
        else if (disabled) snprintf(detail[i], DETAIL_SIZE, "Unavailable offline");
        else if (total.cached == total.size)
            snprintf(detail[i], DETAIL_SIZE, "%.2f GiB · Cached", gib(total.size));
        else if (total.cached || total.partial)
            snprintf(detail[i], DETAIL_SIZE, "%.2f GiB · %.1f%% saved", gib(total.size),
                     100.0 * (total.cached + total.partial) / total.size);
        else
            snprintf(detail[i], DETAIL_SIZE, "%.2f GiB%s", gib(total.size),
                     i == 0 ? " · Recommended" : "");
        rows[i] = (xellm_download_row){
            .label = variant->name, .detail = detail[i], .disabled = disabled,
        };
    }
    xellm_download_picker menu = {
        .title = title, .rows = rows,
        .count = model->n_variants < QUANT_LIMIT ? (size_t)model->n_variants : QUANT_LIMIT,
        .selected = initial < 0 ? recommended : (size_t)initial,
        .first = *first,
        .footer = found ? NULL : "Choose another source",
    };
    int choice = pick(ui, &menu, stop);
    *first = menu.first;
    return choice;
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
                  const model_amounts *amounts, int variant, int offline, int resume,
                  const char *external_repo, const char *external_quant,
                  review_position *position, volatile sig_atomic_t *stop,
                  int *vision, int *mtp, int *dspark) {
    char title[352], footer[192] = {0}, details[QUANT_LIMIT][DETAIL_SIZE];
    xellm_download_row rows[QUANT_LIMIT] = {0};
    int extras = model ? model->n_extras : 0;
    if (extras > QUANT_LIMIT - 3) return XELLM_DOWNLOAD_BACK;
    const char *name = model ? model->name : external_repo;
    const char *quant = model ? model->variants[variant].name : external_quant;
    snprintf(title, sizeof title, "Download   3/3   %s · %s", name, quant);
    file_amount weights = model ? amounts->variants[variant] : (file_amount){0};
    if (model)
        snprintf(details[0], DETAIL_SIZE, "Required · %.2f GiB", gib(weights.size));
    else
        snprintf(details[0], DETAIL_SIZE, "Unverified · metadata only");
    rows[0] = (xellm_download_row){
        .label = "Model weights", .detail = details[0],
        .checkbox = 1, .checked = 1, .disabled = 1,
    };
    for (int i = 0; i < extras; i++) {
        const hf_extra *extra = &model->extras[i];
        file_amount amount = amounts->extras[i];
        int disabled = extra->required || (offline && amount.cached != amount.size);
        int implied = !strcmp(extra->flag,"vision") ? *vision : !strcmp(extra->flag,"mtp") ? *mtp : *dspark;
        snprintf(details[i + 1], DETAIL_SIZE, "%s · %.2f GiB",
                 extra->required ? "Required" : disabled ? "Unavailable offline" : "Optional",
                 gib(amount.size));
        rows[i + 1] = (xellm_download_row){ .label = extra->label,
            .detail = details[i + 1], .checkbox = 1, .disabled = disabled,
            .checked = position->visited ? (int)((position->checked >> i) & 1) :
                                           (saved_extra(extra, amount, resume) || (!disabled && implied)),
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
        rows[action].label = total.size && total.size == total.cached ?
                             "Use cached files" : "Download selected files";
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
                *vision = *mtp = *dspark = 0;
                for (int i = 0; i < extras; i++) {
                    if (!rows[i + 1].checked) continue;
                    const char *flag = model->extras[i].flag;
                    if (!strcmp(flag, "vision")) *vision = 1;
                    else if (!strcmp(flag, "mtp")) *mtp = 1;
                    else if (!strcmp(flag, "dspark")) *dspark = 1;
                }
            }
            return selection;
        }
    }
}

static int external_menu(xellm_download_ui *ui, const char *root, const char *repo,
                         const char *token, volatile sig_atomic_t *stop,
                         char repo_quant[256], int *vision, int *mtp, int *dspark) {
    char quants[QUANT_LIMIT][64], notice[256], title[256];
    snprintf(title, sizeof title, "Download   2/3   %s", repo);
    int count;
    for (;;) {
        notice[0] = '\0';
        loading(ui, "Download   2/3   Loading pinned file listing…");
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
        int confirmed = review(ui, root, NULL, NULL, 0, 0, 0, repo, quants[choice],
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
                        const model_amounts *amounts, int offline, volatile sig_atomic_t *stop,
                        char repo_quant[256], int *vision, int *mtp, int *dspark) {
    int variant = choice->resume_variant;
    int resume = variant >= 0;
    size_t first = 0;
    review_position position = {0};
    for (;;) {
        if (!resume) {
            int selected = quant_menu(ui, choice->model, amounts, offline, variant,
                                      &first, stop);
            if (selected == XELLM_DOWNLOAD_INTERRUPT) return 1;
            if (selected == XELLM_DOWNLOAD_BACK) return 2;
            if (selected != variant) position = (review_position){0};
            variant = selected;
        }
        xellm_download_ui_clear(ui);
        int confirmed = review(ui, root, choice->model, amounts, variant, offline, resume,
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

int cli_pick_download(xellm_download_ui *ui, const char *root, int offline,
                      const char *token, volatile sig_atomic_t *stop,
                      char repo_quant[256], int *vision, int *mtp, int *dspark) {
    picker_catalog catalog = {0};
    int result = catalog_load(&catalog, root, offline);
    if (result < 0) {
        catalog_free(&catalog);
        return result;
    }
    char repos[SEARCH_LIMIT][HF_REPO_LEN], notice[256];
    xellm_download_picker menu = {
        .title = "Download   1/3   Model", .hint = "Find a model…  Type to filter",
        .rows = catalog.rows, .count = catalog.local_count,
        .allow_search = !offline, .back_label = "Cancel",
    };
    for (;;) {
        int selection = pick(ui, &menu, stop);
        if (selection == XELLM_DOWNLOAD_INTERRUPT || selection == XELLM_DOWNLOAD_BACK) {
            result = 1;
            break;
        }
        if (selection == XELLM_DOWNLOAD_SEARCH) {
            search(ui, &menu, &catalog, token, stop, repos, notice);
            continue;
        }
        const model_choice *choice = &catalog.choices[selection];
        xellm_download_ui_clear(ui);
        if (choice->model) {
            const model_amounts *amounts = &catalog.amounts[choice->model - hf_catalog];
            result = curated_menu(ui, root, choice, amounts, offline, stop,
                                  repo_quant, vision, mtp, dspark);
        } else {
            result = external_menu(ui, root, choice->repo, token, stop,
                                   repo_quant, vision, mtp, dspark);
        }
        if (result != 2) break;
        xellm_download_ui_clear(ui);
    }
    xellm_download_ui_clear(ui);
    catalog_free(&catalog);
    return result;
}
