CC      ?= gcc
INC_FLAGS = -Isrc -Isrc/core -Isrc/models -Isrc/models/common -Isrc/gpu -Isrc/vision -Isrc/agent -Isrc/agent/tools -Isrc/ui -Isrc/serve -Isrc/cli
# -ffp-contract=off: fma only where written explicitly (fmaf / intrinsics), so results are reproducible
CFLAGS  ?= -O3 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread
CFLAGS  += $(INC_FLAGS)
KV_HASH_DEPS = src/core/kv_tq4.h src/core/kv_tq4.c src/core/kv_cache.h src/core/kv_cache.c src/core/session.c src/core/ops_attn.c
KV_CODE_HASH := $(shell sha256sum $(KV_HASH_DEPS) 2>/dev/null | sha256sum | cut -c1-16)
LDLIBS  = -lm -pthread -lreadline -ldl
GPU        ?= auto
GPU_DEVICE ?= 0x7d51
HAVE_GPU_SDK := $(shell command -v ocloc >/dev/null 2>&1 && test -f /usr/include/level_zero/ze_api.h && echo 1 || echo 0)
ifeq ($(GPU),1)
  USE_GPU := 1
else ifeq ($(GPU),auto)
  USE_GPU := $(HAVE_GPU_SDK)
else
  USE_GPU := 0
endif
SRC     = src/core/gguf.c src/core/quant.c src/core/quant_repack.c src/core/quant_gemm.c src/core/pool.c \
          src/gpu/gpu_core.c src/gpu/gpu_dispatch.c src/gpu/gpu_dispatch_ext.c \
          src/models/registry.c src/models/common/gdn.c src/models/common/moe_gpu.c src/models/common/mtp_nextn.c src/models/common/chat_base.c \
          src/models/lfm/lfm.c src/models/gemma4/gemma4.c src/models/qwen35/qwen35.c \
          src/models/qwen4/qwen4_ops.c src/models/qwen4/qwen4_fwd.c src/models/qwen4/qwen4_fmt.c \
          src/models/inkling2/inkling2_ops.c src/models/inkling2/inkling2_fwd.c src/models/inkling2/inkling2_fmt.c \
          src/core/model.c src/core/model_plan.c src/core/model_repack.c src/core/ops_mm.c src/core/ops_attn.c src/core/kv_tq4.c src/core/kv_cache.c src/core/engine.c src/core/session.c \
          src/core/dspark.c src/core/tok.c src/core/stb_impl.c src/agent/memtree.c \
          src/agent/tools/tools.c src/agent/tools/parse.c src/agent/tools/vfs.c src/agent/tools/diff.c \
          src/agent/tools/read.c src/agent/tools/write.c src/agent/tools/edit.c src/agent/tools/glob.c \
          src/agent/tools/grep.c src/agent/tools/mem_tools.c src/agent/tools/gemma4_dsl.c \
          src/serve/serve.c src/serve/serve_http.c src/serve/serve_openai.c src/vision/vision.c src/vision/vision_gpu.c src/core/gen_stream.c \
          src/ui/term.c src/ui/md.c src/ui/tool_card.c src/ui/streamer.c
CLI_SRC = src/ui/slash.c src/ui/live_tui.c src/ui/chat_worker.c src/ui/chat.c src/ui/debug_ui.c \
          src/cli/cli_opts.c src/cli/cli_runtime.c src/cli/cmd_bench.c src/cli/cmd_cache.c src/ui/ocr_output.c src/ui/terminal_image.c
ALL_HDRS := $(shell find src -name '*.h' -o -name '*.inc')
CLI_LDLIBS = -lpng
OBJ       = $(SRC:src/%.c=build/%.o)
SYNTH_OBJ = build/core/synth.o
CLI_OBJ   = $(CLI_SRC:src/%.c=build/%.o)
TESTS   = tests/test_layout tests/test_pool tests/test_quant tests/test_gguf tests/test_tok tests/test_engine tests/test_kv_cache tests/test_reference tests/test_tools tests/test_memtree tests/test_streamer tests/test_serve tests/test_spec tests/test_vision tests/test_qwen4
BENCHES = bench/bench_bonsai_mtp bench/bench_ptq bench/bench_kernels bench/bench_attn_flash bench/bench_spec_decode bench/bench_long_ctx bench/bench_qwen4_quants bench/bench_qwen4_layers bench/bench_gate_up

all: bin/xellm tools/mkgguf

GEN_GPU_STUBS = build/gen/gpu_stubs.inc

$(GEN_GPU_STUBS): tools/gen_gpu_stubs.py src/gpu/gpu.h
	@mkdir -p build/gen
	python3 tools/gen_gpu_stubs.py src/gpu/gpu.h $@

ifeq ($(USE_GPU),1)
LDLIBS  += -lze_loader
CL_SRCS = $(wildcard src/gpu/cl/*.cl)
GEN_CL  = build/gen/gemm_q.cl build/gen/attn_xmx.cl build/gen/elementwise_norm.cl

$(GEN_CL): tools/gen_cl.py $(wildcard src/gpu/cl/*.tmpl.cl)
	@mkdir -p build/gen
	python3 tools/gen_cl.py

build/gpu_base.spv: $(CL_SRCS) $(GEN_CL)
	@mkdir -p build
	ocloc compile -file src/gpu/cl/gpu_base.cl -device xe-lp -spv_only -options "-cl-std=CL2.0 -I build/gen -I src/gpu/cl" -out_dir build -output gpu_base -output_no_suffix >/dev/null

build/gpu_xmx.spv: $(CL_SRCS) $(GEN_CL)
	@mkdir -p build
	ocloc compile -file src/gpu/cl/gpu_xmx.cl -device $(GPU_DEVICE) -spv_only -options "-cl-std=CL2.0 -I build/gen -I src/gpu/cl" -out_dir build -output gpu_xmx -output_no_suffix >/dev/null

build/gpu_spv.h: build/gpu_base.spv build/gpu_xmx.spv
	python3 -c 'import sys; out=open(sys.argv[3],"w"); [out.write("static const unsigned char " + n + "[] = {" + ",".join(str(b) for b in open(p,"rb").read()) + "};\n") for n,p in [("xellm_gpu_base_spv",sys.argv[1]),("xellm_gpu_xmx_spv",sys.argv[2])]]' build/gpu_base.spv build/gpu_xmx.spv $@

build/gpu/%.o: src/gpu/%.c build/gpu_spv.h $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -DXELLM_HAVE_GPU -Ibuild -c $< -o $@
else
build/gpu/%.o: src/gpu/%.c $(GEN_GPU_STUBS) $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Ibuild -c $< -o $@
endif

build/core/kv_cache.o: $(KV_HASH_DEPS)
build/core/kv_cache.o: CFLAGS += -DXELLM_KV_CODE_HASH=0x$(if $(KV_CODE_HASH),$(KV_CODE_HASH),0)ULL

build/%.o: src/%.c $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

bin/xellm: src/cli/main.c $(OBJ) $(CLI_OBJ)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(CLI_LDLIBS)

tools/mkgguf: tools/mkgguf.c $(OBJ) $(SYNTH_OBJ)
	$(CC) $(CFLAGS) -Isrc -o $@ $^ $(LDLIBS)

LLAMA_SYCL     ?=
LLAMA_SRC      ?= $(shell test -f "$(LLAMA_SYCL)/CMakeCache.txt" && sed -n 's/^CMAKE_HOME_DIRECTORY:[^=]*=//p' "$(LLAMA_SYCL)/CMakeCache.txt" | head -n1)
SYCL_BIN       := $(shell test -f "$(LLAMA_SYCL)/libllama.so" && echo "$(LLAMA_SYCL)" || echo "$(LLAMA_SYCL)/bin")
ONEAPI_SETVARS ?= /opt/intel/oneapi/setvars.sh

tools/sycl_diverge: tools/sycl_diverge.c $(OBJ)
	@test -n "$(LLAMA_SYCL)" || { echo "error: pass LLAMA_SYCL=/path/to/llama.cpp/build-sycl-full"; exit 2; }
	@test -f "$(LLAMA_SRC)/include/llama.h" || { echo "error: set LLAMA_SRC=/path/to/llama.cpp (include/llama.h not found)"; exit 2; }
	@bash -ec '\
	  set +u; \
	  [ -f "$(ONEAPI_SETVARS)" ] && source "$(ONEAPI_SETVARS)" --force >/dev/null 2>&1 || true; \
	  $(CC) $(CFLAGS) -Wno-strict-prototypes -Isrc -I"$(LLAMA_SRC)/include" -I"$(LLAMA_SRC)/ggml/include" -c $< -o build/sycl_diverge.o; \
	  ld -r build/sycl_diverge.o $(OBJ) -o build/sycl_diverge_bundle.o; \
	  objcopy -G main build/sycl_diverge_bundle.o; \
	  RFLAGS="-Wl,-rpath,$(SYCL_BIN)"; \
	  IFS=: read -ra _dirs <<< "$${LD_LIBRARY_PATH:-}"; \
	  for _d in "$${_dirs[@]}"; do [ -d "$$_d" ] && RFLAGS="$$RFLAGS -Wl,-rpath,$$_d -L$$_d"; done; \
	  exec $(CC) $(CFLAGS) -o $@ build/sycl_diverge_bundle.o $(LDLIBS) -L"$(SYCL_BIN)" $$RFLAGS -Wl,--allow-shlib-undefined -lllama -lggml -lggml-base'

tests/%: tests/%.c tests/check.h $(OBJ) $(SYNTH_OBJ)
	$(CC) $(CFLAGS) -o $@ $< $(OBJ) $(SYNTH_OBJ) $(LDLIBS)

bench/%: bench/%.c $(OBJ) $(SYNTH_OBJ)
	$(CC) $(CFLAGS) -Isrc -o $@ $< $(OBJ) $(SYNTH_OBJ) $(LDLIBS)

check: all $(TESTS)
	@set -e; for t in $(TESTS); do ./$$t; done
	@python3 -m unittest tests/test_review_chat.py

# Same tests under ASan+UBSan (slower; uses the tiny synthetic model)
check-asan: $(GEN_GPU_STUBS)
	@mkdir -p build-asan
	@set -e; for t in $(notdir $(TESTS)); do \
		$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -ffp-contract=off \
		  -std=gnu11 -Wall -Wextra -pthread $(INC_FLAGS) -Ibuild -o build-asan/$$t tests/$$t.c $(SRC) src/core/synth.c -lm -ldl; \
		./build-asan/$$t; done

bench: $(BENCHES) bin/xellm tools/mkgguf
	./bench/bench_kernels
	@test -f build/synth-full.gguf || ./tools/mkgguf build/synth-full.gguf full
	./bin/xellm bench build/synth-full.gguf --pp 128 --tg 32 --depth 0,1024,4096 -t 2 --batch 128

clean:
	rm -rf build build-asan build-cov bin xellm tools/mkgguf tools/sycl_diverge $(TESTS) $(BENCHES)

COV_DIR    = build-cov
COV_CFLAGS = -O2 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread $(INC_FLAGS) --coverage -fprofile-abs-path
COV_OBJ    = $(SRC:src/%.c=$(COV_DIR)/%.o)
COV_CLIOBJ = $(CLI_SRC:src/%.c=$(COV_DIR)/%.o)

ifeq ($(USE_GPU),1)
$(COV_DIR)/gpu/%.o: src/gpu/%.c build/gpu_spv.h $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) -DXELLM_HAVE_GPU -Ibuild -c $< -o $@
else
$(COV_DIR)/gpu/%.o: src/gpu/%.c $(GEN_GPU_STUBS) $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) -Ibuild -c $< -o $@
endif

$(COV_DIR)/%.o: src/%.c $(ALL_HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) -c $< -o $@

bin/xellm-cov: $(COV_DIR)/cli/main.o $(COV_OBJ) $(COV_CLIOBJ)
	@mkdir -p bin
	$(CC) $(COV_CFLAGS) -o $@ $^ $(LDLIBS) $(CLI_LDLIBS)

coverage-bin: bin/xellm-cov

coverage-reset:
	find $(COV_DIR) -name '*.gcda' -delete 2>/dev/null || true

check-cov: bin/xellm-cov
	@mkdir -p $(COV_DIR)/tests
	@set -e; for t in $(notdir $(TESTS)); do \
		$(CC) $(COV_CFLAGS) -o $(COV_DIR)/tests/$$t tests/$$t.c $(COV_OBJ) $(LDLIBS); \
		./$(COV_DIR)/tests/$$t; done

.PHONY: all check check-asan bench clean coverage-bin coverage-reset check-cov
