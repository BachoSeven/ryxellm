/* Build with cc -std=c11 tools/download_mock.c src/ui/download_ui.c -lm -o /tmp/download_mock */
#define _POSIX_C_SOURCE 200809L

#include "../src/ui/download_ui.h"

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { STEPS = 1000, MIB = 1024 * 1024 };

static volatile sig_atomic_t interrupted;

static void on_interrupt(int signal_number) {
    (void)signal_number;
    interrupted = 1;
}

typedef struct {
    uint64_t downloaded[2];
    double rates[2];
} mock_step;

static double monotonic_time(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1e9;
}

static void simulate(mock_step *steps, const xellm_download_file *files,
                     int count, double seconds) {
    double speeds[STEPS], sum = 0, done[2] = {0};
    for (int i = 0; i < STEPS; i++) {
        double dip = (i - 285) / 34.0;
        speeds[i] = 1 + .32 * sin(i * .044) + .16 * sin(i * .109)
            + .10 * cos(i * .18) - .62 * exp(-dip * dip);
        sum += speeds[i];
    }
    double total = (double)files[0].size + files[1].size;
    for (int i = 0; i < STEPS; i++) {
        double budget = speeds[i] * total / sum;
        double remaining[2] = { files[0].size - done[0], files[1].size - done[1] };
        double share = .58 + .10 * sin(i * .024) + .035 * cos(i * .098);
        double first = fmin(remaining[0], count == 1 ? budget :
                            fmax(budget * share, budget - remaining[1]));
        double transfer[2] = {first, fmin(remaining[1], budget - first)};
        for (int f = 0; f < count; f++) {
            double amount = i == STEPS - 1 ? remaining[f] : transfer[f];
            done[f] = fmin(files[f].size, done[f] + amount);
            steps[i + 1].downloaded[f] = (uint64_t)done[f];
            steps[i + 1].rates[f] = amount * STEPS / seconds;
        }
    }
}

static void set_step(xellm_download_file *files, int count, mock_step step) {
    for (int f = 0; f < count; f++) {
        files[f].downloaded = step.downloaded[f];
        files[f].speed = step.rates[f];
        files[f].state = files[f].downloaded == files[f].size ? "Complete" : NULL;
    }
}

static void shell_quote(const char *s) {
    fputc('\'', stderr);
    for (; *s; s++) {
        if (*s == '\'') fputs("'\\''", stderr);
        else fputc(*s, stderr);
    }
    fputc('\'', stderr);
}

static int mock_picker(xellm_download_ui *ui) {
    const xellm_download_row models[] = {
        { .label = "LFM3-VL 2B", .detail = "LiquidAI · Vision" },
        { .label = "Qwen4 35B A3B", .detail = "unsloth" },
    };
    const xellm_download_row quants[] = {
        { .label = "Recommended", .detail = "Compatible" },
        { .label = "Other quantization", .detail = "Unsupported", .disabled = 1 },
    };
    xellm_download_row extras[] = {
        { .label = "Model weights", .detail = "Required",
          .disabled = 1, .checkbox = 1, .checked = 1 },
        { .label = "Example extra", .detail = "Optional", .checkbox = 1 },
        { .label = "Download selected files" },
    };
    xellm_download_picker steps[] = {
        { .title = "Download   1/3   Model", .hint = "Find a model…  Type to filter",
          .rows = models, .count = 2, .back_label = "Cancel", .allow_search = 1 },
        { .title = "Download   2/3   Quantization", .rows = quants, .count = 2 },
        { .title = "Download   3/3   Extras", .rows = extras, .count = 3,
          .selected = 2 },
    };
    int page = 0;
    int single = 0;
    while (!interrupted) {
        int choice = xellm_download_ui_pick(ui, &steps[page], 100);
        if (choice == XELLM_DOWNLOAD_INTERRUPT) return -1;
        if (choice == XELLM_DOWNLOAD_BACK) {
            if (!page) return -1;
            xellm_download_ui_clear(ui);
            page--;
        } else if (choice == XELLM_DOWNLOAD_SEARCH) {
            steps[page].footer = "This offline mock only includes fixture models";
        } else if (choice == XELLM_DOWNLOAD_TOGGLE) {
            extras[steps[page].selected].checked = !extras[steps[page].selected].checked;
        } else if (choice >= 0) {
            if (!page) {
                single = choice == 0;
                steps[1].title = single ? "Download   2/3   LFM3-VL 2B" :
                                          "Download   2/3   Qwen4 35B A3B";
                steps[2].title = single ? "Download   3/3   LFM3-VL 2B · QAD-Q4_0" :
                                          "Download   3/3   Qwen4 35B A3B · UD-IQ4_XS";
            }
            if (++page == 3) return single;
            xellm_download_ui_clear(ui);
        }
    }
    return -1;
}

int main(int argc, char **argv) {
    int single = 0, snapshot = 0, resume = 0, picker = 0, quadrants = 1;
    double seconds = 30;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--single")) single = 1;
        else if (!strcmp(argv[i], "--snapshot")) snapshot = 1;
        else if (!strcmp(argv[i], "--picker")) picker = 1;
        else if (!strcmp(argv[i], "--quadrants")) quadrants = 1;
        else if (!strcmp(argv[i], "--no-quadrants")) quadrants = 0;
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) {
            char *end;
            seconds = strtod(argv[++i], &end);
            if (*end || !(seconds > 0 && seconds < 86400)) return 2;
        } else if (!strncmp(argv[i], "--resume-at=", 12) ||
                   (!strcmp(argv[i], "--resume-at") && i + 1 < argc)) {
            const char *value = argv[i][11] == '=' ? argv[i] + 12 : argv[++i];
            char *end;
            long step = strtol(value, &end, 10);
            if (end == value || *end || step < 0 || step >= STEPS) return 2;
            resume = (int)step;
        } else {
            fputs("Usage: download_mock [--single] [--snapshot] [--picker]"
                  " [--seconds N] [--resume-at=STEP] [--no-quadrants]\n", stderr);
            return 2;
        }
    }
    struct sigaction action = { .sa_handler = on_interrupt };
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, NULL);
    sigaction(SIGTERM, &action, NULL);
    xellm_download_ui *ui = xellm_download_ui_open();
    if (!ui) return 1;
    xellm_download_ui_quadrants(ui, quadrants);
    if (picker) {
        single = mock_picker(ui);
        if (single < 0) {
            xellm_download_ui_close(ui);
            return 130;
        }
    }
    int count = single ? 1 : 2;
    xellm_download_file files[2] = {
        { .name = single ? "LFM3-VL" : "Shard 1",
          .size = (uint64_t)(single ? 1001 : 9830) * MIB },
        { .name = "Shard 2", .size = single ? 0 : (uint64_t)8602 * MIB },
    };
    xellm_download_snapshot view = {
        .title = single ? "LFM3-VL-2B  ·  QAD-Q4_0" : "Qwen4-35B-A3B  ·  UD-IQ4_XS",
        .files = files, .count = (size_t)count,
    };
    mock_step steps[STEPS + 1] = {0};
    simulate(steps, files, count, seconds);
    const char *term = getenv("TERM");
    if (snapshot || !isatty(STDERR_FILENO) || (term && !strcmp(term, "dumb"))) {
        int last = resume ? resume : 672;
        for (int step = 0; step < last; step++) {
            set_step(files, count, steps[step]);
            xellm_download_ui_sample(ui, &view);
        }
        set_step(files, count, steps[last]);
        xellm_download_ui_clear(ui);
        xellm_download_ui_preview(ui, &view);
        xellm_download_ui_close(ui);
        return 0;
    }
    int step = resume;
    double start = monotonic_time();
    while (!interrupted) {
        double position = resume + STEPS * (monotonic_time() - start) / seconds;
        int next = position >= STEPS ? STEPS : (int)position;
        for (; step < next; step++) {
            set_step(files, count, steps[step]);
            xellm_download_ui_sample(ui, &view);
        }
        set_step(files, count, steps[step]);
        xellm_download_ui_transfer(ui, &view);
        if (step == STEPS || xellm_download_ui_cancel(ui, 80)) break;
    }
    xellm_download_ui_close(ui);
    if (step < STEPS) {
        double progress = 100.0 * (steps[step].downloaded[0] + steps[step].downloaded[1])
            / (files[0].size + files[1].size);
        fprintf(stderr, "Paused at %.1f%%\n", progress);
        shell_quote(argv[0]);
        fprintf(stderr, "%s%s --seconds %.9g --resume-at=%d\n",
                single ? " --single" : "", quadrants ? "" : " --no-quadrants",
                seconds, step);
        return 130;
    }
    fprintf(stderr, "Complete · %s\n", view.title);
    return 0;
}
