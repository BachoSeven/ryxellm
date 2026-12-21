#ifndef XELLM_CMD_DOWNLOAD_H
#define XELLM_CMD_DOWNLOAD_H
#include "cli_opts.h"
#include <limits.h>

typedef struct {
    char model[PATH_MAX], vision[PATH_MAX], mtp[PATH_MAX], dspark[PATH_MAX];
    char hf_spec[256];
} hf_local_paths;

int cli_download(xellm_cli_opts *o, unsigned cmd, hf_local_paths *paths, const char *program);
#endif
