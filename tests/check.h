#ifndef XELLM_CHECK_H
#define XELLM_CHECK_H
#include <stdio.h>
#include <stdlib.h>
static int g_fail = 0, g_pass = 0;
#define CHECK(cond) do { if (cond) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)
#define CHECK_MSG(cond, ...) do { if (cond) g_pass++; else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } while (0)
#define DONE(name) do { printf("%s: %d passed, %d failed\n", name, g_pass, g_fail); return g_fail ? 1 : 0; } while (0)
#endif
