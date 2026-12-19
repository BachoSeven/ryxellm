#ifndef XELLM_HF_HTTP_H
#define XELLM_HF_HTTP_H

#include <stddef.h>
#include <stdint.h>

/* Supply a Hub request target beginning with '/' or a full Hub HTTPS URL. */
#define XELLM_HF_HTTP_URL_MAX 16384

typedef struct {
    int status;
    int64_t content_length; /* -1 when absent */
    int64_t range_first, range_last, range_total; /* -1 when absent */
    int64_t linked_size; /* -1 when absent */
    int retry_after; /* seconds, -1 when absent */
    char linked_etag[128];
    char etag[128];
    char repo_commit[64];
    char link[XELLM_HF_HTTP_URL_MAX];
} xellm_hf_http_response;

typedef struct {
    const char *token;
    const char *range; /* e.g. "bytes=1048576-". NULL for a full GET. */
    void *ctx;
    int (*cancel)(void *ctx);
    /* Return 0 to stream, positive to skip the body, or negative to abort. */
    int (*headers)(void *ctx, const xellm_hf_http_response *response);
    int (*body)(void *ctx, const void *bytes, size_t size); /* nonzero aborts */
} xellm_hf_http_request;

enum {
    XELLM_HF_HTTP_OK,
    XELLM_HF_HTTP_IO,
    XELLM_HF_HTTP_INVALID,
    XELLM_HF_HTTP_CANCELLED,
    XELLM_HF_HTTP_CALLBACK
};

/* Follows HTTPS redirects. HTTP error status is available in response. */
int xellm_hf_http_get(const char *url, const xellm_hf_http_request *request,
                      xellm_hf_http_response *response, char *err, size_t errsz);

#endif
