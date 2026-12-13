#ifndef LFM_ARENA_H
#define LFM_ARENA_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *base;
    size_t   off;
    size_t   cap;
} lfm_arena;

static inline lfm_arena lfm_arena_init(void *base, size_t cap) {
    lfm_arena a = { (uint8_t *)base, 0, cap };
    return a;
}

static inline size_t lfm_arena_align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

static inline void *lfm_arena_alloc(lfm_arena *a, size_t size, size_t align) {
    if (align < 1) align = 1;
    size_t off = lfm_arena_align_up(a->off, align);
    if (!a->base) {
        a->off = off + size;
        return NULL;
    }
    if (off + size > a->cap) return NULL;
    void *p = a->base + off;
    a->off = off + size;
    return p;
}

static inline size_t lfm_arena_size(const lfm_arena *a) {
    return a->off;
}

#define LFM_ARENA_ALLOC_ALIGN(a, count, T, align) \
    ((T *)lfm_arena_alloc((a), (size_t)(count) * sizeof(T), (align)))

#define LFM_ARENA_ALLOC(a, count, T) \
    LFM_ARENA_ALLOC_ALIGN((a), (count), T, _Alignof(T))

#endif
