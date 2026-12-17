#ifndef XELLM_ARENA_H
#define XELLM_ARENA_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t   off;
    size_t   cap;
} xellm_arena;

static inline xellm_arena xellm_arena_init(void *base, size_t cap) {
    xellm_arena a = { (uint8_t *)base, 0, cap };
    return a;
}

static inline size_t xellm_arena_align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

static inline void *xellm_arena_alloc(xellm_arena *a, size_t size, size_t align) {
    if (align < 1) align = 1;
    size_t off = xellm_arena_align_up(a->off, align);
    if (!a->base) {
        a->off = off + size;
        return NULL;
    }
    if (off + size > a->cap) return NULL;
    void *p = a->base + off;
    a->off = off + size;
    return p;
}

static inline size_t xellm_arena_size(const xellm_arena *a) {
    return a->off;
}

#define XELLM_ARENA_ALLOC_ALIGN(a, count, T, align) \
    ((T *)xellm_arena_alloc((a), (size_t)(count) * sizeof(T), (align)))

#define XELLM_ARENA_ALLOC(a, count, T) \
    XELLM_ARENA_ALLOC_ALIGN((a), (count), T, _Alignof(T))

#endif
