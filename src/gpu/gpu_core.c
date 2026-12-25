#include "gpu_int.h"

#if defined(XELLM_HAVE_GPU)
#include "gpu_spv.h"
#if defined(XELLM_HAVE_NGEN)
#include "ngen_q4_1_elf.h"
#include "ngen_q8_0_elf.h"
#include "ngen_ptq1_0_elf.h"
#endif

xellm_gpu_ze g_ze;
static pthread_once_t g_ze_once = PTHREAD_ONCE_INIT;

static const struct {
    size_t off;
    const char *name;
    uint32_t gx;
    uint8_t fast;
    uint8_t xmx;
} g_krn_table[] = {
#define X_ENTRY(field, cl_name, gx, mk, xmx) { offsetof(struct xellm_gpu, field), cl_name, gx, mk, xmx },
    XELLM_GPU_KERNELS(X_ENTRY)
#undef X_ENTRY
};

static int env_explicitly_off(void) {
    const char *s = getenv("XELLM_GPU");
    if (!s || !*s) return 0;
    return !strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no");
}

static void ze_global_init(void) {
    if (env_explicitly_off()) return;
#if defined(__SANITIZE_ADDRESS__)
    const char *s = getenv("XELLM_GPU");
    if (!s || strcasecmp(s, "force") != 0) return;
#endif
    void *lib = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;
    g_ze.lib = lib;
#define LOAD(fn) do { *(void **)(&g_ze.fn) = dlsym(lib, "ze" #fn); if (!g_ze.fn) return; } while (0)
    LOAD(Init); LOAD(DriverGet); LOAD(DeviceGet); LOAD(DeviceGetProperties);
    LOAD(ContextCreate); LOAD(ContextMakeMemoryResident); LOAD(MemAllocHost); LOAD(MemFree);
    LOAD(ModuleCreate); LOAD(CommandListCreateImmediate); LOAD(CommandListDestroy);
    LOAD(CommandListAppendLaunchKernel); LOAD(CommandListAppendBarrier); LOAD(CommandListHostSynchronize);
    LOAD(KernelCreate); LOAD(KernelDestroy); LOAD(KernelSetGroupSize); LOAD(KernelSetArgumentValue);
#undef LOAD
    *(void **)(&g_ze.EventPoolCreate) = dlsym(lib, "zeEventPoolCreate");
    *(void **)(&g_ze.EventPoolDestroy) = dlsym(lib, "zeEventPoolDestroy");
    *(void **)(&g_ze.EventCreate) = dlsym(lib, "zeEventCreate");
    *(void **)(&g_ze.EventDestroy) = dlsym(lib, "zeEventDestroy");
    *(void **)(&g_ze.EventHostReset) = dlsym(lib, "zeEventHostReset");
    *(void **)(&g_ze.EventHostSynchronize) = dlsym(lib, "zeEventHostSynchronize");
    *(void **)(&g_ze.EventQueryKernelTimestamp) = dlsym(lib, "zeEventQueryKernelTimestamp");
    *(void **)(&g_ze.EventQueryStatus) = dlsym(lib, "zeEventQueryStatus");
    *(void **)(&g_ze.CommandListAppendSignalEvent) = dlsym(lib, "zeCommandListAppendSignalEvent");

    if (g_ze.Init(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS) return;
    uint32_t ndrv = 0;
    if (g_ze.DriverGet(&ndrv, NULL) != ZE_RESULT_SUCCESS || ndrv == 0) return;
    if (ndrv > 8) ndrv = 8;
    ze_driver_handle_t drvs[8];
    if (g_ze.DriverGet(&ndrv, drvs) != ZE_RESULT_SUCCESS) return;

    ze_driver_handle_t picked_drv = NULL;
    ze_device_handle_t picked_dev = NULL;
    for (uint32_t d = 0; d < ndrv && !picked_dev; d++) {
        uint32_t ndev = 0;
        if (g_ze.DeviceGet(drvs[d], &ndev, NULL) != ZE_RESULT_SUCCESS || ndev == 0) continue;
        if (ndev > 8) ndev = 8;
        ze_device_handle_t devs[8];
        if (g_ze.DeviceGet(drvs[d], &ndev, devs) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t i = 0; i < ndev; i++) {
            ze_device_properties_t prop = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
            if (g_ze.DeviceGetProperties(devs[i], &prop) != ZE_RESULT_SUCCESS) continue;
            if (prop.type == ZE_DEVICE_TYPE_GPU && prop.vendorId == 0x8086) {
                picked_drv = drvs[d];
                picked_dev = devs[i];
                break;
            }
        }
    }
    if (!picked_dev) return;

    ze_context_desc_t cdesc = { .stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC };
    ze_context_handle_t ctx = NULL;
    if (g_ze.ContextCreate(picked_drv, &cdesc, &ctx) != ZE_RESULT_SUCCESS) return;

    ze_module_desc_t mdesc_base = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(xellm_gpu_base_spv),
        .pInputModule = xellm_gpu_base_spv,
        .pBuildFlags = "-cl-std=CL2.0 -ze-opt-large-register-file"
    };
    ze_module_handle_t mod_base = NULL;
    if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_base, &mod_base, NULL) != ZE_RESULT_SUCCESS) return;

    ze_module_desc_t mdesc_base_fast = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(xellm_gpu_base_spv),
        .pInputModule = xellm_gpu_base_spv,
        .pBuildFlags = "-cl-std=CL2.0"
    };
    ze_module_handle_t mod_base_fast = NULL;
    if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_base_fast, &mod_base_fast, NULL) != ZE_RESULT_SUCCESS)
        mod_base_fast = mod_base;

    ze_module_desc_t mdesc_xmx = {
        .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
        .format = ZE_MODULE_FORMAT_IL_SPIRV,
        .inputSize = sizeof(xellm_gpu_xmx_spv),
        .pInputModule = xellm_gpu_xmx_spv,
        .pBuildFlags = "-cl-std=CL2.0 -ze-opt-large-register-file"
    };
    ze_module_handle_t mod_xmx = NULL;
    ze_module_handle_t mod_xmx_fast = NULL;
    if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_xmx, &mod_xmx, NULL) == ZE_RESULT_SUCCESS) {
        ze_module_desc_t mdesc_xmx_fast = {
            .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
            .format = ZE_MODULE_FORMAT_IL_SPIRV,
            .inputSize = sizeof(xellm_gpu_xmx_spv),
            .pInputModule = xellm_gpu_xmx_spv,
            .pBuildFlags = "-cl-std=CL2.0"
        };
        if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_xmx_fast, &mod_xmx_fast, NULL) != ZE_RESULT_SUCCESS)
            mod_xmx_fast = mod_xmx;
        g_ze.has_xmx = 1;
    }

    g_ze.drv = picked_drv;
    g_ze.dev = picked_dev;
    g_ze.ctx = ctx;
    g_ze.mod_base = mod_base;
    g_ze.mod_base_fast = mod_base_fast;
    g_ze.mod_xmx = mod_xmx;
    g_ze.mod_xmx_fast = mod_xmx_fast;
    g_ze.mod_ngen = NULL;
    g_ze.use_ngen = 0;
#if defined(XELLM_HAVE_NGEN)
    {
        const char *en = getenv("XELLM_NGEN");
        int want_ngen = en ? (atoi(en) != 0) : 1;
        ze_device_properties_t dprop = { .stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES };
        if (want_ngen && g_ze.DeviceGetProperties(picked_dev, &dprop) == ZE_RESULT_SUCCESS &&
            dprop.deviceId == 0x7d51u) {
            ze_module_desc_t mdesc_ngen = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q4_1_elf),
                .pInputModule = xellm_ngen_q4_1_elf
            };
            ze_module_handle_t mod_ngen = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ngen, &mod_ngen, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen = mod_ngen;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_ngen32 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q4_1_32_elf),
                .pInputModule = xellm_ngen_q4_1_32_elf
            };
            ze_module_handle_t mod_ngen32 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ngen32, &mod_ngen32, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_q4_1_32 = mod_ngen32;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_ngen0 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q4_0_elf),
                .pInputModule = xellm_ngen_q4_0_elf
            };
            ze_module_handle_t mod_ngen0 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ngen0, &mod_ngen0, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_q4_0 = mod_ngen0;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_ngen0_32 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q4_0_32_elf),
                .pInputModule = xellm_ngen_q4_0_32_elf
            };
            ze_module_handle_t mod_ngen0_32 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ngen0_32, &mod_ngen0_32, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_q4_0_32 = mod_ngen0_32;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_q8_64 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q8_0_64_elf),
                .pInputModule = xellm_ngen_q8_0_64_elf
            };
            ze_module_handle_t mod_q8_64 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_q8_64, &mod_q8_64, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_q8_0_64 = mod_q8_64;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_q8_32 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_q8_0_32_elf),
                .pInputModule = xellm_ngen_q8_0_32_elf
            };
            ze_module_handle_t mod_q8_32 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_q8_32, &mod_q8_32, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_q8_0_32 = mod_q8_32;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_ptq64 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_ptq1_0_64_elf),
                .pInputModule = xellm_ngen_ptq1_0_64_elf
            };
            ze_module_handle_t mod_ptq64 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ptq64, &mod_ptq64, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_ptq1_0_64 = mod_ptq64;
                g_ze.use_ngen = 1;
            }
            ze_module_desc_t mdesc_ptq32 = {
                .stype = ZE_STRUCTURE_TYPE_MODULE_DESC,
                .format = ZE_MODULE_FORMAT_NATIVE,
                .inputSize = sizeof(xellm_ngen_ptq1_0_32_elf),
                .pInputModule = xellm_ngen_ptq1_0_32_elf
            };
            ze_module_handle_t mod_ptq32 = NULL;
            if (g_ze.ModuleCreate(ctx, picked_dev, &mdesc_ptq32, &mod_ptq32, NULL) == ZE_RESULT_SUCCESS) {
                g_ze.mod_ngen_ptq1_0_32 = mod_ptq32;
                g_ze.use_ngen = 1;
            }
        }
    }
#endif
    g_ze.ok  = 1;
}

int xellm_gpu_available(void) {
    pthread_once(&g_ze_once, ze_global_init);
    return g_ze.ok;
}

void *xellm_gpu_alloc_host(size_t size, size_t align, int *is_gpu) {
    if (is_gpu) *is_gpu = 0;
    size_t sz = size ? size : 64;
    if (xellm_gpu_available()) {
        size_t ze_align = align < 64 ? 64 : (align > 65536 ? 65536 : align);
        ze_host_mem_alloc_desc_t hd = {
            .stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            .flags = ZE_HOST_MEM_ALLOC_FLAG_BIAS_CACHED
        };
        void *p = NULL;
        if (g_ze.MemAllocHost(g_ze.ctx, &hd, sz, ze_align, &p) == ZE_RESULT_SUCCESS && p) {
            if (sz >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
            if (sz >= (1u << 20)) (void)g_ze.ContextMakeMemoryResident(g_ze.ctx, g_ze.dev, p, sz);
            if (is_gpu) *is_gpu = 1;
            return p;
        }
    }
    void *p = NULL;
    size_t ca = align < 64 ? 64 : align;
    if (sz >= (2u << 20) && ca < (2u << 20)) ca = (2u << 20);
    if (posix_memalign(&p, ca, sz)) return NULL;
    if (sz >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
    return p;
}

void xellm_gpu_free_host(void *ptr, int is_gpu) {
    if (!ptr) return;
    if (is_gpu && g_ze.ok) {
        (void)g_ze.MemFree(g_ze.ctx, ptr);
    } else {
        free(ptr);
    }
}

xellm_gpu *xellm_gpu_new(void) {
    if (!xellm_gpu_available()) return NULL;
    xellm_gpu *g = calloc(1, sizeof *g);
    if (!g) return NULL;
    {
        const char *e2 = getenv("XELLM_GPU_GU_2D");
        g->gu_2d = e2 ? atoi(e2) : 1;
        const char *em = getenv("XELLM_GPU_GU_2D_MIN");
        g->gu_2d_min = em ? atoi(em) : 1;
        const char *nq8 = getenv("XELLM_NGEN_Q8");
        g->ngen_q8 = nq8 ? (atoi(nq8) != 0) : 0;
    }
    ze_command_queue_desc_t qd = {
        .stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        .flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
        .mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS
    };
    if (g_ze.CommandListCreateImmediate(g_ze.ctx, g_ze.dev, &qd, &g->cl) != ZE_RESULT_SUCCESS) {
        free(g); return NULL;
    }
    for (size_t i = 0; i < sizeof(g_krn_table) / sizeof(g_krn_table[0]); i++) {
        if (g_krn_table[i].xmx && !g_ze.has_xmx) continue;
        ze_module_handle_t mod = g_krn_table[i].xmx
            ? (g_krn_table[i].fast ? g_ze.mod_xmx_fast : g_ze.mod_xmx)
            : (g_krn_table[i].fast ? g_ze.mod_base_fast : g_ze.mod_base);
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = g_krn_table[i].name };
        ze_kernel_handle_t *dst = (ze_kernel_handle_t *)((char *)g + g_krn_table[i].off);
        if (g_ze.KernelCreate(mod, &kd, dst) != ZE_RESULT_SUCCESS ||
            g_ze.KernelSetGroupSize(*dst, g_krn_table[i].gx, 1, 1) != ZE_RESULT_SUCCESS) {
            xellm_gpu_free(g);
            return NULL;
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q4_1" };
        if (g_ze.KernelCreate(g_ze.mod_ngen, &kd, &g->krn_q4_1_ngen_64) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q4_1_ngen_64, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q4_1_ngen_64);
                g->krn_q4_1_ngen_64 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_q4_1_32) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q4_1_32" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_q4_1_32, &kd, &g->krn_q4_1_ngen_32) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q4_1_ngen_32, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q4_1_ngen_32);
                g->krn_q4_1_ngen_32 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_q4_0) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q4_0" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_q4_0, &kd, &g->krn_q4_0_ngen_64) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q4_0_ngen_64, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q4_0_ngen_64);
                g->krn_q4_0_ngen_64 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_q4_0_32) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q4_0_32" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_q4_0_32, &kd, &g->krn_q4_0_ngen_32) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q4_0_ngen_32, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q4_0_ngen_32);
                g->krn_q4_0_ngen_32 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_q8_0_64) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q8_0_64" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_q8_0_64, &kd, &g->krn_q8_0_ngen_64) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q8_0_ngen_64, 128, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q8_0_ngen_64);
                g->krn_q8_0_ngen_64 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_q8_0_32) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_q8_0_32" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_q8_0_32, &kd, &g->krn_q8_0_ngen_32) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_q8_0_ngen_32, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_q8_0_ngen_32);
                g->krn_q8_0_ngen_32 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_ptq1_0_64) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_ptq1_0_64" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_ptq1_0_64, &kd, &g->krn_ptq1_0_ngen_64) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_ptq1_0_ngen_64, 128, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_ptq1_0_ngen_64);
                g->krn_ptq1_0_ngen_64 = NULL;
            }
        }
    }
    if (g_ze.use_ngen && g_ze.mod_ngen_ptq1_0_32) {
        ze_kernel_desc_t kd = { .stype = ZE_STRUCTURE_TYPE_KERNEL_DESC, .pKernelName = "ngen_gemm_ptq1_0_32" };
        if (g_ze.KernelCreate(g_ze.mod_ngen_ptq1_0_32, &kd, &g->krn_ptq1_0_ngen_32) == ZE_RESULT_SUCCESS) {
            if (g_ze.KernelSetGroupSize(g->krn_ptq1_0_ngen_32, 64, 1, 1) != ZE_RESULT_SUCCESS) {
                g_ze.KernelDestroy(g->krn_ptq1_0_ngen_32);
                g->krn_ptq1_0_ngen_32 = NULL;
            }
        }
    }
    if (g_ze.EventPoolCreate && g_ze.EventPoolDestroy && g_ze.EventCreate &&
        g_ze.EventDestroy && g_ze.EventHostReset && g_ze.EventQueryStatus &&
        g_ze.CommandListAppendSignalEvent) {
        ze_event_pool_desc_t epd = {
            .stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
            .flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
            .count = XELLM_MAX_LAYERS + 2
        };
        if (g_ze.EventPoolCreate(g_ze.ctx, &epd, 1, &g_ze.dev, &g->ev_pool) == ZE_RESULT_SUCCESS) {
            for (int i = 0; i < XELLM_MAX_LAYERS; i++) {
                ze_event_desc_t ed = {
                    .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                    .index = (uint32_t)i,
                    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                    .wait = ZE_EVENT_SCOPE_FLAG_HOST
                };
                if (g_ze.EventCreate(g->ev_pool, &ed, &g->ev[i]) != ZE_RESULT_SUCCESS)
                    g->ev[i] = NULL;
            }
            for (int i = 0; i < 2; i++) {
                ze_event_desc_t ed = {
                    .stype = ZE_STRUCTURE_TYPE_EVENT_DESC,
                    .index = (uint32_t)(XELLM_MAX_LAYERS + i),
                    .signal = ZE_EVENT_SCOPE_FLAG_HOST,
                    .wait = ZE_EVENT_SCOPE_FLAG_HOST
                };
                if (g_ze.EventCreate(g->ev_pool, &ed, &g->moe_ev[i]) != ZE_RESULT_SUCCESS)
                    g->moe_ev[i] = NULL;
            }
        }
    }
    return g;
}

void xellm_gpu_free(xellm_gpu *g) {
    if (!g) return;
    if (g->krn_q4_1_ngen_64) g_ze.KernelDestroy(g->krn_q4_1_ngen_64);
    if (g->krn_q4_1_ngen_32) g_ze.KernelDestroy(g->krn_q4_1_ngen_32);
    if (g->krn_q4_0_ngen_64) g_ze.KernelDestroy(g->krn_q4_0_ngen_64);
    if (g->krn_q4_0_ngen_32) g_ze.KernelDestroy(g->krn_q4_0_ngen_32);
    if (g->krn_q8_0_ngen_64) g_ze.KernelDestroy(g->krn_q8_0_ngen_64);
    if (g->krn_q8_0_ngen_32) g_ze.KernelDestroy(g->krn_q8_0_ngen_32);
    if (g->krn_ptq1_0_ngen_64) g_ze.KernelDestroy(g->krn_ptq1_0_ngen_64);
    if (g->krn_ptq1_0_ngen_32) g_ze.KernelDestroy(g->krn_ptq1_0_ngen_32);
    for (size_t i = 0; i < sizeof(g_krn_table) / sizeof(g_krn_table[0]); i++) {
        ze_kernel_handle_t k = *(ze_kernel_handle_t *)((char *)g + g_krn_table[i].off);
        if (k) g_ze.KernelDestroy(k);
    }
    if (g->compact_weights) g_ze.MemFree(g_ze.ctx, g->compact_weights);
    if (g->head_event) g_ze.EventDestroy(g->head_event);
    if (g->head_event_pool) g_ze.EventPoolDestroy(g->head_event_pool);
    for (int i = 0; i < XELLM_MAX_LAYERS; i++) {
        if (g->ev[i] && g_ze.EventDestroy) g_ze.EventDestroy(g->ev[i]);
    }
    for (int i = 0; i < 2; i++) {
        if (g->moe_ev[i] && g_ze.EventDestroy) g_ze.EventDestroy(g->moe_ev[i]);
    }
    if (g->ev_pool && g_ze.EventPoolDestroy) g_ze.EventPoolDestroy(g->ev_pool);
    if (g->cl) g_ze.CommandListDestroy(g->cl);
    free(g);
}
void xellm_gpu_events_reset(xellm_gpu *g, int n) {
    if (!g) return;
    if (n < 0) n = 0;
    if (n > XELLM_MAX_LAYERS) n = XELLM_MAX_LAYERS;
    g->ev_count = n;
    if (!g->ev_pool || !g_ze.EventHostReset) return;
    for (int i = 0; i < n; i++) {
        if (g->ev[i]) (void)g_ze.EventHostReset(g->ev[i]);
    }
}

void xellm_gpu_signal_layer(xellm_gpu *g, int layer) {
    if (!g || layer < 0 || layer >= XELLM_MAX_LAYERS || !g->ev[layer] || !g_ze.CommandListAppendSignalEvent) return;
    (void)g_ze.CommandListAppendSignalEvent(g->cl, g->ev[layer]);
}

int xellm_gpu_completed_layers(xellm_gpu *g, int n) {
    if (!g || !g->ev_pool || !g_ze.EventQueryStatus) return 0;
    if (n > XELLM_MAX_LAYERS) n = XELLM_MAX_LAYERS;
    int done = 0;
    for (int i = 0; i < n; i++) {
        if (!g->ev[i]) break;
        if (g_ze.EventQueryStatus(g->ev[i]) == ZE_RESULT_SUCCESS) done = i + 1;
        else break;
    }
    return done;
}

int xellm_gpu_sync(xellm_gpu *g) {
    if (!g) return -1;
    return g_ze.CommandListHostSynchronize(g->cl, UINT64_MAX) == ZE_RESULT_SUCCESS ? 0 : -1;
}

int xellm_gpu_sync_cb(xellm_gpu *g, void (*cb)(void *user, int cur_layer, int n_layers), void *user,
                    const volatile sig_atomic_t *abort_flag) {
    if (!g) return -1;
    if (cb && g->ev_pool && g->ev_count > 0 && g_ze.EventHostSynchronize) {
        int n = g->ev_count;
        for (int i = 0; i < n; i++) {
            if (!g->ev[i]) break;
            if (abort_flag && *abort_flag) return -2;
            ze_result_t r;
            while ((r = g_ze.EventHostSynchronize(g->ev[i], 50000000ULL)) == ZE_RESULT_NOT_READY) {
                if (abort_flag && *abort_flag) return -2;
            }
            if (r != ZE_RESULT_SUCCESS) return -1;
            cb(user, i + 1, n);
        }
    }
    if (abort_flag && *abort_flag) return -2;
    return xellm_gpu_sync(g);
}

int xellm_gpu_barrier(xellm_gpu *g) {
    /* Immediate command list is created with ZE_COMMAND_QUEUE_FLAG_IN_ORDER. */
    (void)g;
    return 0;
}

void xellm_gpu_moe_signal(xellm_gpu *g, int slot) {
    if (!g || (unsigned)slot >= 2 || !g->moe_ev[slot] || !g_ze.CommandListAppendSignalEvent) return;
    if (g_ze.EventHostReset) (void)g_ze.EventHostReset(g->moe_ev[slot]);
    (void)g_ze.CommandListAppendSignalEvent(g->cl, g->moe_ev[slot]);
}

int xellm_gpu_moe_wait(xellm_gpu *g, int slot) {
    if (!g) return -1;
    if ((unsigned)slot < 2 && g->moe_ev[slot] && g_ze.EventHostSynchronize) {
        return g_ze.EventHostSynchronize(g->moe_ev[slot], UINT64_MAX) == ZE_RESULT_SUCCESS ? 0 : -1;
    }
    return xellm_gpu_sync(g);
}


#else /* !XELLM_HAVE_GPU */
int xellm_gpu_available(void) { return 0; }

void *xellm_gpu_alloc_host(size_t size, size_t align, int *is_gpu) {
    if (is_gpu) *is_gpu = 0;
    void *p = NULL;
    size_t sz = size ? size : 64, ca = align < 64 ? 64 : align;
    if (posix_memalign(&p, ca, sz)) return NULL;
    if (ca >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
    return p;
}

void xellm_gpu_free_host(void *ptr, int is_gpu) {
    (void)is_gpu;
    free(ptr);
}

#include "gen/gpu_stubs.inc"
#endif /* XELLM_HAVE_GPU */

int xellm_gpu_env_mode(void) {
    const char *s = getenv("XELLM_GPU");
    if (s && *s) {
        if (!strcmp(s, "0") || !strcasecmp(s, "off") || !strcasecmp(s, "false") || !strcasecmp(s, "no")) return 0;
        if (!strcmp(s, "3") || !strcasecmp(s, "pipeline")) return 3;
        if (!strcmp(s, "2") || !strcasecmp(s, "force") || !strcasecmp(s, "always")) return 2;
        return 1;
    }
    if (getenv("XELLM_KERNEL")) return 0;
    return 1;
}

int xellm_gpu_min_n(void) {
    const char *s = getenv("XELLM_GPU_MIN_N");
    if (s && *s) {
        int v = atoi(s);
        if (v >= 1) return v;
    }
    return XELLM_GPU_MIN_N;
}
