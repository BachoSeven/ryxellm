#ifndef XELLM_DOWNLOAD_UI_H
#define XELLM_DOWNLOAD_UI_H

#include <stddef.h>
#include <stdint.h>

typedef struct xellm_download_ui xellm_download_ui;

typedef struct {
    const char *label;
    const char *detail;
    int disabled;
    int checkbox;
    int checked;
} xellm_download_row;

typedef struct {
    const char *title;
    const char *hint;
    const char *footer;
    const xellm_download_row *rows;
    size_t count;
    size_t selected;
    size_t first;
    char query[256];
    int allow_search;
    const char *back_label;
} xellm_download_picker;

enum {
    XELLM_DOWNLOAD_BACK = -1,
    XELLM_DOWNLOAD_SEARCH = -2,
    XELLM_DOWNLOAD_TOGGLE = -3,
    XELLM_DOWNLOAD_AGAIN = -4,
    XELLM_DOWNLOAD_INTERRUPT = -5
};

typedef struct {
    const char *name;
    uint64_t size;
    uint64_t downloaded;
    double speed;
    const char *state;
} xellm_download_file;

typedef struct {
    const char *title;
    const char *status;
    const xellm_download_file *files;
    size_t count;
} xellm_download_snapshot;

/* Display always goes to stderr. The picker needs both stdin and stderr TTYs. */
int xellm_download_ui_interactive(void);
xellm_download_ui *xellm_download_ui_open(void);
void xellm_download_ui_clear(xellm_download_ui *ui);
void xellm_download_ui_close(xellm_download_ui *ui);

/* Picker state belongs to the caller. A toggle identifies picker->selected. */
int xellm_download_ui_pick(xellm_download_ui *ui, xellm_download_picker *picker,
                           int timeout_ms);
void xellm_download_ui_message(xellm_download_ui *ui, const char *title,
                               const char *detail);
/* Returns 1 on q, Escape, EOF or an interrupted read, and 0 otherwise. */
int xellm_download_ui_cancel(xellm_download_ui *ui, int timeout_ms);

/* Snapshots describe total bytes including cached bytes. Rates are bytes/sec. */
void xellm_download_ui_transfer(xellm_download_ui *ui,
                                const xellm_download_snapshot *snapshot);

/* Record a snapshot for the graph without repainting. */
void xellm_download_ui_sample(xellm_download_ui *ui,
                              const xellm_download_snapshot *snapshot);
void xellm_download_ui_quadrants(xellm_download_ui *ui, int enabled);

/* Fixed-width unstyled render for the standalone mock's snapshot mode. */
void xellm_download_ui_preview(xellm_download_ui *ui,
                               const xellm_download_snapshot *snapshot);

#endif
