#define _XOPEN_SOURCE 700

#include "download_ui.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <locale.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

enum { MAX_WIDTH = 84, HISTORY_BINS = 4 * MAX_WIDTH };

enum { KEY_WAIT = -1, KEY_EOF = -2, KEY_INTERRUPT = -3, KEY_IGNORE = -4,
       KEY_UP = 256, KEY_DOWN, KEY_LEFT, KEY_RIGHT };

struct xellm_download_ui {
    struct termios terminal;
    locale_t locale;
    int input;
    int live;
    int raw;
    int color;
    int rows;
    int picker_drawn, picker_cols, picker_lines;
    int last_percent;
    int quadrants;
    int have_sample;
    long double previous_done;
    long double previous_total;
    double smooth_rate;
    double rates[HISTORY_BINS];
    unsigned samples[HISTORY_BINS];
};

int xellm_download_ui_interactive(void) {
    return isatty(STDIN_FILENO) && isatty(STDERR_FILENO);
}

static void enable_raw(xellm_download_ui *ui) {
    if (!ui->input || ui->raw || tcgetattr(STDIN_FILENO, &ui->terminal) != 0) return;
    struct termios raw = ui->terminal;
    raw.c_lflag &= ~(ICANON | ECHO);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    ui->raw = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
}

xellm_download_ui *xellm_download_ui_open(void) {
    xellm_download_ui *ui = calloc(1, sizeof *ui);
    if (!ui) return NULL;
    ui->locale = newlocale(LC_CTYPE_MASK, "C.UTF-8", (locale_t)0);
    ui->last_percent = -1;
    ui->quadrants = 1;
    ui->input = xellm_download_ui_interactive();
    const char *term = getenv("TERM");
    ui->live = isatty(STDERR_FILENO) && (!term || strcmp(term, "dumb"));
    ui->color = ui->live && !getenv("NO_COLOR");
    if (ui->live) {
        enable_raw(ui);
        fputs("\033[?25l", stderr);
        fflush(stderr);
    }
    return ui;
}

void xellm_download_ui_clear(xellm_download_ui *ui) {
    if (!ui) return;
    if (ui->rows) {
        fprintf(stderr, "\r\033[%dA\033[J", ui->rows);
        fflush(stderr);
        ui->rows = 0;
    }
    ui->picker_drawn = 0;
}

void xellm_download_ui_close(xellm_download_ui *ui) {
    if (!ui) return;
    xellm_download_ui_clear(ui);
    if (ui->raw) tcsetattr(STDIN_FILENO, TCSANOW, &ui->terminal);
    if (ui->live) fputs("\033[0m\033[?25h", stderr);
    fflush(stderr);
    if (ui->locale) freelocale(ui->locale);
    free(ui);
}

static void dimensions(int *cols, int *rows) {
    struct winsize size = {0};
    ioctl(STDERR_FILENO, TIOCGWINSZ, &size);
    *cols = size.ws_col ? size.ws_col : 80;
    *rows = size.ws_row ? size.ws_row : 24;
}

static void style(const xellm_download_ui *ui, const char *code) {
    if (ui->color) fprintf(stderr, "\033[%sm", code);
}

static void line(xellm_download_ui *ui) {
    fputs(!ui->live ? "\n" : ui->picker_drawn ? "\033[K\r\n" : "\r\n", stderr);
    if (ui->live) ui->rows++;
}

static void spaces(int count) {
    while (count-- > 0) fputc(' ', stderr);
}

/* Text from the catalog and Hub must not change terminal state or row count. */
static int safe_text(const char *s, int limit, int emit) {
    mbstate_t state = {0};
    int columns = 0;
    size_t remaining = s ? strlen(s) : 0;
    while (remaining && columns < limit) {
        wchar_t ch;
        size_t n = mbrtowc(&ch, s, remaining, &state);
        int width = 1;
        int safe = n != (size_t)-1 && n != (size_t)-2 && n != 0;
        if (safe) {
            width = wcwidth(ch);
            safe = width > 0 && !iswcntrl(ch) && ch != 0x2028 && ch != 0x2029;
        } else {
            n = 1;
            memset(&state, 0, sizeof state);
        }
        if (!safe) width = 1;
        if (columns + width > limit) break;
        if (emit) {
            if (safe) fwrite(s, 1, n, stderr);
            else fputc('?', stderr);
        }
        columns += width;
        s += n;
        remaining -= n;
    }
    return columns;
}

void xellm_download_ui_message(xellm_download_ui *ui, const char *title,
                               const char *detail) {
    if (!ui) return;
    int cols, rows;
    dimensions(&cols, &rows);
    int width = cols > 3 ? cols - 3 : cols - 1;
    locale_t old = ui->locale ? uselocale(ui->locale) : (locale_t)0;
    xellm_download_ui_clear(ui);
    if (cols > 3) fputs("  ", stderr);
    style(ui, "1;38;2;30;100;210");
    safe_text(title, width, 1);
    style(ui, "0");
    line(ui);
    if (detail && rows > 2) {
        if (cols > 3) fputs("  ", stderr);
        safe_text(detail, width, 1);
        line(ui);
    }
    fflush(stderr);
    if (old) uselocale(old);
}

static int read_byte(int timeout_ms) {
    struct pollfd input = { .fd = STDIN_FILENO, .events = POLLIN };
    int result = poll(&input, 1, timeout_ms);
    if (result == 0) return KEY_WAIT;
    if (result < 0) return errno == EINTR ? KEY_INTERRUPT : KEY_EOF;
    if (!(input.revents & POLLIN)) return KEY_EOF;
    unsigned char key;
    ssize_t n = read(STDIN_FILENO, &key, 1);
    if (n == 1) return key;
    return n < 0 && errno == EINTR ? KEY_INTERRUPT : KEY_EOF;
}

static int read_key(int timeout_ms) {
    int key = read_byte(timeout_ms);
    if (key != '\033') return key;
    int next = read_byte(35);
    if (next == KEY_INTERRUPT) return next;
    if (next != '[' && next != 'O') return '\033';
    /* Consume the entire CSI sequence, including modifiers. */
    for (int i = 0; i < 24; i++) {
        next = read_byte(35);
        if (next == KEY_INTERRUPT) return next;
        if (next < 0) break;
        if (next == 'A') return KEY_UP;
        if (next == 'B') return KEY_DOWN;
        if (next == 'C') return KEY_RIGHT;
        if (next == 'D') return KEY_LEFT;
        if (next >= 0x40 && next <= 0x7e) break;
    }
    return KEY_IGNORE;
}

int xellm_download_ui_cancel(xellm_download_ui *ui, int timeout_ms) {
    if (!ui || !ui->input) {
        return poll(NULL, 0, timeout_ms) < 0 && errno == EINTR;
    }
    enable_raw(ui);
    int key = read_key(timeout_ms);
    return key == 'q' || key == '\033' || key == KEY_EOF || key == KEY_INTERRUPT
        || key == 3;
}

static int contains(const char *text, const char *query) {
    if (!text) return 0;
    size_t len = strlen(query);
    for (; *text; text++) {
        if (!strncasecmp(text, query, len)) return 1;
    }
    return 0;
}

static int matches(const xellm_download_row *row, const char *query) {
    return !*query || contains(row->label, query) || contains(row->detail, query) ||
           contains(row->keywords, query);
}

static size_t visible_row(const xellm_download_picker *picker, size_t index) {
    for (size_t i = 0; i < picker->count; i++) {
        if (matches(&picker->rows[i], picker->query) && index-- == 0) return i;
    }
    return picker->count;
}

static size_t visible_index(const xellm_download_picker *picker, size_t row) {
    size_t position = 0;
    for (size_t i = 0; i < row && i < picker->count; i++)
        position += matches(&picker->rows[i], picker->query);
    return position;
}

static void picker_row(xellm_download_ui *ui, const xellm_download_row *row,
                       size_t number, int selected, int width) {
    if (ui->raw) fputs(selected ? "› " : "  ", stderr);
    else fprintf(stderr, "%zu. ", number + 1);
    style(ui, row->disabled ? "2" : selected ? "1;38;2;30;100;210" : "0");
    int used = ui->raw ? 2 : number >= 9 ? 4 : 3;
    if (row->checkbox && width >= 9) {
        fputs(row->checked ? "✓ " : "□ ", stderr);
        used += 2;
    }
    const char *detail = row->detail;
    int reserve = safe_text(row->label, (width - used) / 2, 0);
    int detail_width = safe_text(detail, width - used - reserve - 2, 0);
    int name_width = width - used - (detail_width ? detail_width + 2 : 0);
    int name_used = safe_text(row->label, name_width, 1);
    if (detail_width) {
        spaces(name_width - name_used + 2);
        safe_text(detail, detail_width, 1);
    }
    style(ui, "0");
    line(ui);
}

static void picker_frame(xellm_download_ui *ui, xellm_download_picker *picker,
                         size_t count, size_t position) {
    int cols = ui->picker_cols, screen = ui->picker_lines;
    int width = cols - 1;
    if (width > MAX_WIDTH) width = MAX_WIDTH;
    int footer_rows = picker->footer && *picker->footer ? 1 : 0;
    int filter_rows = picker->hint ? 1 : 0;
    int viewport = screen - 8 - footer_rows - filter_rows;
    if (viewport > 20) viewport = 20;
    if (ui->live) fputs("\033[?2026h", stderr);
    if (ui->rows) {
        fprintf(stderr, "\r\033[%dA", ui->rows);
        ui->rows = 0;
    }
    ui->picker_drawn = 1;
    if (ui->raw && (width < 21 || viewport < 1)) {
        safe_text("Enlarge terminal · Esc to go back", width, 1);
        line(ui);
        fputs("\033[J", stderr);
        if (ui->live) fputs("\033[?2026l", stderr);
        fflush(stderr);
        return;
    }
    style(ui, "1;38;2;30;100;210");
    safe_text(picker->title, width, 1);
    style(ui, "0");
    line(ui);
    if (filter_rows) {
        safe_text(picker->query[0] ? picker->query : picker->hint, width, 1);
        line(ui);
    }
    line(ui);
    if (!count) {
        fputs("No matching choices", stderr);
        line(ui);
    } else if (!ui->raw) {
        for (size_t i = 0; i < count; i++) {
            size_t row = visible_row(picker, i);
            picker_row(ui, &picker->rows[row],
                       i, 0, width);
        }
    } else {
        if (picker->first > position) picker->first = position;
        if (position - picker->first >= (size_t)viewport)
            picker->first = position + 1 - (size_t)viewport;
        size_t end = picker->first + (size_t)viewport;
        if (end > count) end = count;
        for (size_t i = picker->first; i < end; i++) {
            size_t row = visible_row(picker, i);
            picker_row(ui, &picker->rows[row],
                       i, i == position, width);
        }
        if (picker->first || end < count) {
            fputs("… more", stderr);
            line(ui);
        }
    }
    line(ui);
    if (footer_rows) {
        safe_text(picker->footer, width, 1);
        line(ui);
    }
    style(ui, "2");
    if (ui->raw) {
        char controls[128];
        snprintf(controls, sizeof controls, "↑↓ Move  Enter Choose%s  Esc %s",
                 picker->hint ? "" : "  Space Toggle",
                 picker->back_label ? picker->back_label : "Back");
        safe_text(controls, width, 1);
    } else {
        safe_text("Number to choose, /text to filter, empty line to go back",
                  width, 1);
    }
    style(ui, "0");
    line(ui);
    if (ui->live) fputs("\033[J\033[?2026l", stderr);
    fflush(stderr);
}

static int choose(xellm_download_picker *picker, size_t row, int toggle) {
    if (row >= picker->count) return XELLM_DOWNLOAD_AGAIN;
    picker->selected = row;
    if (picker->rows[row].disabled) return XELLM_DOWNLOAD_AGAIN;
    if (picker->rows[row].checkbox) return XELLM_DOWNLOAD_TOGGLE;
    return toggle || row > INT_MAX ? XELLM_DOWNLOAD_AGAIN : (int)row;
}

static int picker_number(xellm_download_ui *ui, xellm_download_picker *picker,
                         size_t count, int timeout_ms) {
    int key = read_byte(timeout_ms);
    if (key == KEY_WAIT) return XELLM_DOWNLOAD_AGAIN;
    ui->picker_drawn = 0;
    if (key == KEY_INTERRUPT || key == 3) return XELLM_DOWNLOAD_INTERRUPT;
    if (key == KEY_EOF || key == '\n' || key == '\033') return XELLM_DOWNLOAD_BACK;
    char input[sizeof picker->query + 1];
    size_t len = 0;
    while (key >= 0 && key != '\n') {
        if (len + 1 < sizeof input && key >= ' ' && key != 127)
            input[len++] = (char)key;
        key = read_byte(timeout_ms);
    }
    if (key == KEY_INTERRUPT) return XELLM_DOWNLOAD_INTERRUPT;
    input[len] = '\0';
    if (input[0] == '/' && picker->hint) {
        strcpy(picker->query, input + 1);
        picker->first = picker->selected = 0;
        return XELLM_DOWNLOAD_AGAIN;
    }
    char *end;
    unsigned long number = strtoul(input, &end, 10);
    if (end != input && !*end && number && number <= count)
        return choose(picker, visible_row(picker, number - 1), 0);
    return XELLM_DOWNLOAD_AGAIN;
}

int xellm_download_ui_pick(xellm_download_ui *ui, xellm_download_picker *picker,
                           int timeout_ms) {
    if (!ui || !ui->input) return XELLM_DOWNLOAD_BACK;
    size_t count = visible_index(picker, picker->count);
    size_t position = visible_index(picker, picker->selected);
    if (count && position >= count) position = count - 1;
    picker->selected = visible_row(picker, position);
    int cols, lines;
    dimensions(&cols, &lines);
    if (!ui->picker_drawn || picker->refresh || cols != ui->picker_cols || lines != ui->picker_lines) {
        ui->picker_cols = cols;
        ui->picker_lines = lines;
        picker->refresh = 0;
        locale_t old = ui->locale ? uselocale(ui->locale) : (locale_t)0;
        picker_frame(ui, picker, count, position);
        if (old) uselocale(old);
    }
    if (!ui->raw) return picker_number(ui, picker, count, timeout_ms);
    int key = read_key(timeout_ms);
    if (key == KEY_WAIT) return XELLM_DOWNLOAD_AGAIN;
    picker->refresh = 1;
    if (key == KEY_INTERRUPT || key == 3) return XELLM_DOWNLOAD_INTERRUPT;
    if (key == KEY_EOF || key == '\033' || key == KEY_LEFT) return XELLM_DOWNLOAD_BACK;
    if (key == '\n' || key == '\r' || key == KEY_RIGHT || key == ' ') {
        size_t row = picker->selected;
        if (!picker->hint || key != ' ' ||
            (row < picker->count && picker->rows[row].checkbox))
            return choose(picker, row, key == ' ');
    }
    if (key == KEY_UP && position) picker->selected = visible_row(picker, position - 1);
    if (key == KEY_DOWN && position + 1 < count)
        picker->selected = visible_row(picker, position + 1);
    if (picker->hint) {
        size_t len = strlen(picker->query);
        if (len && (key == 127 || key == '\b')) {
            while (--len && ((unsigned char)picker->query[len] & 0xc0) == 0x80) { }
            picker->query[len] = '\0';
            picker->selected = picker->first = 0;
        } else if (key >= ' ' && key <= 255 && key != 127 &&
                   len + 1 < sizeof picker->query) {
            picker->query[len] = (char)key;
            picker->query[len + 1] = '\0';
            picker->selected = picker->first = 0;
        }
    }
    return XELLM_DOWNLOAD_AGAIN;
}

typedef struct {
    long double done;
    long double total;
    double rate;
} transfer_totals;

static transfer_totals total_bytes(const xellm_download_snapshot *snapshot) {
    transfer_totals result = {0};
    for (size_t i = 0; i < snapshot->count; i++) {
        const xellm_download_file *file = &snapshot->files[i];
        result.total += file->size;
        result.done += file->downloaded > file->size ? file->size : file->downloaded;
        if (file->speed > 0 && file->speed <= (double)UINT64_MAX)
            result.rate += file->speed;
    }
    return result;
}

static double fraction(long double done, long double total) {
    return total ? (double)(done / total) : 0;
}

static void sample(xellm_download_ui *ui, transfer_totals totals) {
    if (!ui->have_sample || totals.total != ui->previous_total ||
        totals.done < ui->previous_done) {
        memset(ui->samples, 0, sizeof ui->samples);
        ui->have_sample = 1;
        ui->previous_total = totals.total;
        ui->smooth_rate = 0;
    } else if (totals.done > ui->previous_done && totals.rate > 0) {
        int first = (int)(fraction(ui->previous_done, totals.total) * HISTORY_BINS);
        int last = (int)(fraction(totals.done, totals.total) * HISTORY_BINS);
        for (int i = first; i <= last && i < HISTORY_BINS; i++) {
            if (!ui->samples[i]) ui->rates[i] = 0;
            ui->rates[i] += (totals.rate - ui->rates[i]) / ++ui->samples[i];
        }
    }
    if (!totals.rate) ui->smooth_rate = 0;
    else if (!ui->smooth_rate) ui->smooth_rate = totals.rate;
    else if (totals.done > ui->previous_done)
        ui->smooth_rate += .25 * (totals.rate - ui->smooth_rate);
    ui->previous_done = totals.done;
}

void xellm_download_ui_sample(xellm_download_ui *ui,
                              const xellm_download_snapshot *snapshot) {
    if (ui) sample(ui, total_bytes(snapshot));
}

void xellm_download_ui_quadrants(xellm_download_ui *ui, int enabled) {
    if (ui) ui->quadrants = enabled;
}

static void pair_line(xellm_download_ui *ui, const char *left, const char *right,
                      int width) {
    int right_width = safe_text(right, width, 0);
    int left_width = safe_text(left, width, 0);
    fputs("  ", stderr);
    style(ui, "1;38;2;30;100;210");
    safe_text(left, width, 1);
    style(ui, "0");
    if (right_width) {
        if (left_width + right_width + 2 > width) {
            line(ui);
            fputs("  ", stderr);
        } else {
            spaces(width - left_width - right_width);
        }
        safe_text(right, width, 1);
    }
    line(ui);
}

static int clip_level(int level) {
    if (level < 0) return 0;
    if (level > 2) return 2;
    return level;
}

static void plot(xellm_download_ui *ui, int width, int height) {
    static const char *const quadrants[3][3] = {
        {" ", "▗", "▐"}, {"▖", "▄", "▟"}, {"▌", "▙", "█"}
    };
    static const char *const blocks[] = {" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    double speed[2 * MAX_WIDTH] = {0}, ceiling = 1;
    int levels[2 * MAX_WIDTH];
    int columns = ui->quadrants ? 2 * width : width;
    int steps = ui->quadrants ? 2 : 8;
    for (int col = 0; col < columns; col++) {
        int count = 0;
        int end = (col + 1) * HISTORY_BINS / columns;
        for (int i = col * HISTORY_BINS / columns; i < end; i++) {
            if (ui->samples[i]) speed[col] += (ui->rates[i] - speed[col]) / ++count;
        }
        if (speed[col] * 1.12 > ceiling) ceiling = speed[col] * 1.12;
    }
    for (int col = 0; col < columns; col++)
        levels[col] = (int)(speed[col] * steps * height / ceiling + .5);
    for (int row = height - 1; row >= 0; row--) {
        fputs("  ", stderr);
        style(ui, "38;2;30;100;210;48;5;254");
        for (int col = 0; col < width; col++) {
            if (ui->quadrants) {
                int left = clip_level(levels[2 * col] - 2 * row);
                int right = clip_level(levels[2 * col + 1] - 2 * row);
                fputs(quadrants[left][right], stderr);
            } else {
                int level = levels[col] - steps * row;
                fputs(blocks[level < 0 ? 0 : level > steps ? steps : level], stderr);
            }
        }
        style(ui, "0");
        line(ui);
    }
    const char *ticks[MAX_WIDTH];
    char labels[MAX_WIDTH + 1];
    for (int i = 0; i < width; i++) ticks[i] = "─";
    memset(labels, ' ', (size_t)width);
    labels[width] = '\0';
    for (int i = 0; i <= 8; i++) {
        int col = (i * (width - 1) + 4) / 8;
        ticks[col] = i == 0 ? "└" : i == 8 ? "┘" : i % 2 ? "┴" : "┬";
        if (i % 2 == 0) {
            char label[12];
            int len = snprintf(label, sizeof label, "%d%%", i * 100 / 8);
            int start = col - len / 2;
            if (start < 0) start = 0;
            if (start > width - len) start = width - len;
            memcpy(labels + start, label, (size_t)len);
        }
    }
    fputs("  ", stderr);
    style(ui, "2");
    for (int i = 0; i < width; i++) fputs(ticks[i], stderr);
    line(ui);
    fprintf(stderr, "  %s", labels);
    style(ui, "0");
    line(ui);
}

static void meter(xellm_download_ui *ui, double progress, int width) {
    static const char *const tips[] = {"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
    int eighths = (int)(progress * width * 8);
    int full = eighths / 8;
    int tip = eighths % 8;
    style(ui, "38;2;30;100;210;48;5;254");
    for (int i = 0; i < full; i++) fputs("█", stderr);
    fputs(tips[tip], stderr);
    while (full++ + !!tip < width) fputs(ui->color ? " " : "░", stderr);
    style(ui, "0");
}

static void file_line(xellm_download_ui *ui, const xellm_download_file *file,
                      int width, int name_width) {
    double progress = fraction(file->downloaded > file->size ? file->size :
                               file->downloaded, file->size);
    int status_width = 19;
    char rate[40], status[72];
    const char *state = file->state;
    if (!state && file->size && file->downloaded >= file->size) state = "Complete";
    if (!state) {
        if (file->speed > 0)
            snprintf(rate, sizeof rate, "%.0f MiB/s", file->speed / 1048576.0);
        else
            snprintf(rate, sizeof rate, "—");
        state = rate;
    }
    snprintf(status, sizeof status, "%.1f%%  %s", progress * 100, state);
    fputs("  ", stderr);
    int used = safe_text(file->name, name_width, 1);
    spaces(name_width - used + 2);
    meter(ui, progress, width - name_width - status_width - 4);
    spaces(2 + status_width - safe_text(status, status_width, 0));
    safe_text(status, status_width, 1);
    line(ui);
}

static void transfer_frame(xellm_download_ui *ui,
                           const xellm_download_snapshot *snapshot,
                           transfer_totals totals, int width, int screen) {
    double progress = fraction(totals.done, totals.total);
    const char *status = snapshot->status ? snapshot->status :
                         progress < 1 ? "Downloading" : "Complete";
    char amount[80], state[96], speed[72];
    const char *title = snapshot->title ? snapshot->title : "Download";
    snprintf(amount, sizeof amount, "%.2Lf / %.2Lf GiB",
             totals.done / 1073741824.0L, totals.total / 1073741824.0L);
    snprintf(state, sizeof state, "%s %.1f%%", status, progress * 100);
    speed[0] = '\0';
    if (progress < 1) {
        long double eta = totals.rate > 0 ? (totals.total - totals.done) / totals.rate : 0;
        if (eta > 0 && eta < 360000) {
            long seconds = (long)(eta + 0.999L);
            snprintf(speed, sizeof speed, "%.0f MiB/s  ETA %02ld:%02ld",
                     totals.rate / 1048576.0, seconds / 60, seconds % 60);
        } else {
            snprintf(speed, sizeof speed, "— MiB/s  ETA —");
        }
    }
    if (width < 34 || screen < 11) {
        safe_text("Enlarge terminal · q to pause", width, 1);
        line(ui);
        return;
    }
    pair_line(ui, title, amount, width);
    pair_line(ui, state, speed, width);
    line(ui);
    int graph_height = screen >= 16 ? 4 : 3;
    plot(ui, width, graph_height);
    if (snapshot->count > 1 && screen > ui->rows + 3) {
        line(ui);
        int name_width = width - 29;
        int longest = 0;
        if (name_width > width / 3) name_width = width / 3;
        for (size_t i = 0; i < snapshot->count; i++) {
            int len = safe_text(snapshot->files[i].name, name_width, 0);
            if (len > longest) longest = len;
        }
        size_t available = (size_t)(screen - ui->rows - 3);
        size_t count = snapshot->count;
        if (count > available) count = available;
        for (size_t i = 0; i < count; i++)
            file_line(ui, &snapshot->files[i], width, longest);
        if (count < snapshot->count) {
            fprintf(stderr, "  … %zu more files", snapshot->count - count);
            line(ui);
        }
    }
    if (progress < 1) {
        style(ui, "2");
        fputs("  Press q to pause and exit", stderr);
        style(ui, "0");
        line(ui);
    }
}

void xellm_download_ui_transfer(xellm_download_ui *ui,
                                const xellm_download_snapshot *snapshot) {
    if (!ui) return;
    transfer_totals totals = total_bytes(snapshot);
    sample(ui, totals);
    totals.rate = ui->smooth_rate;
    locale_t old = ui->locale ? uselocale(ui->locale) : (locale_t)0;
    if (ui->live) {
        int cols, rows;
        dimensions(&cols, &rows);
        int width = cols - 4;
        fputs("\033[?2026h", stderr);
        if (ui->rows) {
            fprintf(stderr, "\r\033[%dA", ui->rows);
            ui->rows = 0;
        }
        ui->picker_drawn = 1;
        transfer_frame(ui, snapshot, totals, width > MAX_WIDTH ? MAX_WIDTH : width, rows);
        fputs("\033[J\033[?2026l", stderr);
    } else {
        int percent = (int)(100 * fraction(totals.done, totals.total));
        if (ui->last_percent < 0 || percent - ui->last_percent >= 5 ||
            (percent == 100 && ui->last_percent != percent)) {
            safe_text(snapshot->status ? snapshot->status : "Downloading", 72, 1);
            fprintf(stderr, " %d%%  (%.2Lf / %.2Lf GiB)\n", percent,
                    totals.done / 1073741824.0L, totals.total / 1073741824.0L);
            ui->last_percent = percent;
        }
    }
    fflush(stderr);
    if (old) uselocale(old);
}

void xellm_download_ui_preview(xellm_download_ui *ui,
                               const xellm_download_snapshot *snapshot) {
    if (!ui) return;
    transfer_totals totals = total_bytes(snapshot);
    sample(ui, totals);
    locale_t old = ui->locale ? uselocale(ui->locale) : (locale_t)0;
    int color = ui->color;
    int live = ui->live;
    ui->color = ui->live = 0;
    transfer_frame(ui, snapshot, totals, 72, 24);
    ui->color = color;
    ui->live = live;
    if (old) uselocale(old);
}
