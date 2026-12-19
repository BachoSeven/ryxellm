#ifndef XELLM_CLI_DOWNLOAD_PICKER_H
#define XELLM_CLI_DOWNLOAD_PICKER_H

#include "download_ui.h"

#include <signal.h>

typedef struct {
    int offline, chat, image;
} picker_mode;

int cli_pick_download(xellm_download_ui *ui, const char *root, picker_mode mode,
                      const char *token, volatile sig_atomic_t *stop,
                      char repo_quant[256], int *vision, int *mtp, int *dspark);

#endif
