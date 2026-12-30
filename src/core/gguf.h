/* Minimal, bounds-checked GGUF v3 reader (mmap). Treats the file as untrusted. */
#ifndef XELLM_GGUF_H
#define XELLM_GGUF_H
#include <stddef.h>
#include <stdint.h>

enum { GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q5_0 = 6, GT_Q5_1 = 7, GT_Q8_0 = 8,
       GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14, GT_IQ4_NL = 20, GT_IQ4_XS = 23,
       GT_I32 = 26, GT_BF16 = 30, GT_NVFP4 = 40,
       GT_P5_1 = 64, GT_U27_1 = 66, GT_T3_2 = 67, GT_U81_1 = 68, /* T-Qwen4: 5, 27, 3 and 81 levels */
       GT_PTQ1_0 = 143 };
enum { GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL,
       GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64 };

#define GGUF_MAX_DIMS 4

typedef struct {
    char     name[96];
    int      type;                 /* GT_* */
    int      n_dims;
    int64_t  ne[GGUF_MAX_DIMS];    /* ne[0] = contiguous (input) dimension */
    uint64_t offset;               /* relative to data section */
    const void *data;              /* absolute pointer into the mapping */
    size_t   nbytes;
    uint16_t shard;                /* shard index in gguf_file.shards */
} gguf_tensor;

typedef struct {
    const uint8_t *map;
    size_t         size;
    int            fd;
    size_t         data_off;
} gguf_shard;

typedef struct {
    const char *key; uint32_t key_len;
    int type;                      /* GV_* */
    int arr_type; uint64_t arr_n;  /* arrays only */
    const uint8_t *val;            /* points at payload (after type / array header) */
} gguf_kv;

typedef struct {
    const uint8_t *map; size_t size; int fd;
    uint32_t version;
    uint64_t n_tensors, n_kv;
    gguf_kv *kv;
    gguf_tensor *tensors;
    size_t data_off;
    uint32_t alignment;
    gguf_shard *shards;
    int n_shards;
} gguf_file;

/* Returns 0 on success; on failure fills err and returns nonzero. */
int  gguf_open(gguf_file *g, const char *path, char *err, size_t errcap);
/* Opens available metadata from ordered shard prefixes. All tensor data pointers
 * are NULL. Bounds are checked against full_sizes, one declared size per path. */
int gguf_open_prefixes(gguf_file *g, const char *const *paths, const uint64_t *full_sizes,
                       int count, char *err, size_t errcap);
void gguf_close(gguf_file *g);

const gguf_kv *gguf_find_kv(const gguf_file *g, const char *key);
int  gguf_get_u32(const gguf_file *g, const char *key, uint32_t *out);
int  gguf_get_bool(const gguf_file *g, const char *key, int *out);
int  gguf_get_f32(const gguf_file *g, const char *key, float *out);
int  gguf_get_str(const gguf_file *g, const char *key, char *out, size_t cap);
/* Copies up to max_n integers from an integer/bool array KV; returns total element count or -1. */
int  gguf_get_i32_arr(const gguf_file *g, const char *key, int32_t *out, int max_n);
int  gguf_get_u64_arr(const gguf_file *g, const char *key, uint64_t *out, int max_n);
const gguf_tensor *gguf_find_tensor(const gguf_file *g, const char *name);

/* bytes for n elements (n must be a multiple of the block size) */
size_t gguf_row_bytes(int type, int64_t n);
int    gguf_type_block(int type);          /* elements per block, 0 if unsupported */
const char *gguf_type_name(int type);

#endif
