CC      ?= gcc
INC_FLAGS = -Isrc -Isrc/core -Isrc/models -Isrc/models/common -Isrc/gpu -Isrc/amd -Isrc/vision -Isrc/agent -Isrc/agent/tools -Isrc/ui -Isrc/serve -Isrc/cli
# -ffp-contract=off: fma only where written explicitly (fmaf / intrinsics), so results are reproducible
CFLAGS  ?= -O3 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread
override CFLAGS += $(INC_FLAGS)
KV_HASH_DEPS = src/core/kv_tq4.h src/core/kv_tq4.c $(sort $(wildcard src/core/kv_cache*.[ch])) src/core/session.c src/core/ops_attn.c
KV_CODE_HASH := $(shell sha256sum $(KV_HASH_DEPS) 2>/dev/null | sha256sum | cut -c1-16)
LDLIBS  = -lm -pthread -lreadline -ldl
HF ?= auto
ifeq ($(HF),auto)
  USE_HF := $(shell printf '#include <openssl/ssl.h>\nint main(void){return !TLS_client_method();}' | $(CC) -x c - -lssl -lcrypto -o /dev/null 2>/dev/null && echo 1 || echo 0)
else
  USE_HF := $(HF)
endif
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
# Keep the interactive UI and command handlers out of the standalone engine.
UI_COMMON = src/ui/term.c src/ui/md.c src/ui/md_terminal.c src/ui/md_think.c src/ui/tool_card.c src/ui/streamer.c
SRC = $(filter-out src/core/synth.c,$(wildcard src/core/*.c)) \
      $(wildcard src/gpu/*.c src/amd/*.c src/models/*.c src/models/*/*.c src/vision/*.c) \
      $(wildcard src/agent/*.c src/agent/tools/*.c src/serve/*.c) \
      src/vendor/picohttpparser.c $(UI_COMMON)
CLI_SRC = $(filter-out $(UI_COMMON),$(wildcard src/ui/*.c src/cli/*.c))
CLI_LDLIBS = -lpng
ifeq ($(USE_HF),1)
CLI_SRC += $(wildcard src/hf/*.c)
CLI_LDLIBS += -lssl -lcrypto
else
CLI_SRC := $(filter-out src/cli/cmd_download.c src/cli/download_picker.c src/ui/download_ui.c,$(CLI_SRC))
endif
OBJ       = $(SRC:src/%.c=build/%.o)
CORE_OBJ  = $(filter build/core/%,$(OBJ))
GPU_OBJ   = $(filter build/gpu/%,$(OBJ))
MODELS_OBJ = $(filter build/models/%,$(OBJ))
VISION_OBJ = $(filter build/vision/%,$(OBJ))
AGENT_OBJ = $(filter build/agent/%,$(OBJ))
SERVE_OBJ = $(filter build/serve/%,$(OBJ)) build/vendor/picohttpparser.o
UI_OBJ    = $(filter build/ui/%,$(OBJ))
AMD_OBJ   = $(filter build/amd/%,$(OBJ))
ENGINE_OBJ = $(CORE_OBJ) $(GPU_OBJ) $(AMD_OBJ) $(MODELS_OBJ)
SYNTH_OBJ = build/core/synth.o
CLI_OBJ   = $(CLI_SRC:src/%.c=build/%.o)
TESTS   = tests/test_layout tests/test_pool tests/test_quant tests/test_gguf tests/test_tok tests/test_engine tests/test_kv_cache tests/test_mem_watch tests/test_reference tests/test_tools tests/test_memtree tests/test_streamer tests/test_chat_prefill tests/test_serve tests/test_spec tests/test_vision tests/test_qwen4
BENCHES = bench/bench_bonsai_mtp bench/bench_ptq bench/bench_kernels bench/bench_attn_flash bench/bench_spec_decode bench/bench_long_ctx bench/bench_qwen4_quants bench/bench_qwen4_layers bench/bench_gate_up

all: bin/xellm tools/mkgguf

# AMD iGPU engine: a shared library that xellm loads when a model needs it. Built when ROCm is found at ROCM_PATH.
AMD       ?= auto
AMD_ARCH  ?= gfx1103
ROCM_PATH ?= /opt/rocm
HIP_DEVICE_LIB_PATH ?= $(ROCM_PATH)/amdgcn/bitcode
ROCM_CXX  ?= $(ROCM_PATH)/lib/llvm/bin/clang++
ifeq ($(AMD),auto)
  USE_AMD := $(shell test -x $(ROCM_CXX) && test -f $(ROCM_PATH)/include/hip/hip_runtime.h && echo 1 || echo 0)
else
  USE_AMD := $(AMD)
endif
ifeq ($(USE_AMD),1)
all: bin/libxellm_amd.so
endif
HIPFLAGS = -x hip --offload-arch=$(AMD_ARCH) --rocm-path=$(ROCM_PATH) --rocm-device-lib-path=$(HIP_DEVICE_LIB_PATH) \
           -O3 -std=c++20 -march=native -mwavefrontsize64 -mcumode -fconstexpr-steps=400000000 -fPIC -Wall -Wextra
# RPATH, not RUNPATH: it also has to find the libraries that ROCm's own libraries need
AMD_RPATH = $(foreach d,$(wildcard $(ROCM_PATH)/lib $(ROCM_PATH)/lib/llvm/lib $(ROCM_PATH)/../../usr/lib),-Wl,-rpath,$(realpath $(d)))
bin/libxellm_amd.so: src/amd/qwen4.hip.cpp src/amd/amd_common.hip.h src/amd/amd.h src/amd/qwen4.h
	@mkdir -p bin
	$(ROCM_CXX) $(HIPFLAGS) -shared $< -o $@ -L$(ROCM_PATH)/lib -lamdhip64 -lpthread -Wl,--disable-new-dtags $(AMD_RPATH)

GEN_GPU_STUBS = build/gen/gpu_stubs.inc

$(GEN_GPU_STUBS): tools/gen_gpu_stubs.py src/gpu/gpu.h
	@mkdir -p build/gen
	python3 tools/gen_gpu_stubs.py src/gpu/gpu.h $@

ifeq ($(USE_GPU),1)
LDLIBS  += -lze_loader
CL_SRCS = $(wildcard src/gpu/cl/*.cl)
GEN_CL  = build/gen/gemm_q.cl build/gen/attn_xmx.cl build/gen/elementwise_norm.cl

$(GEN_CL) &: tools/gen_cl.py $(wildcard src/gpu/cl/*.tmpl.cl)
	@mkdir -p build/gen
	python3 tools/gen_cl.py

build/gpu_base.spv: $(CL_SRCS) $(GEN_CL)
	@mkdir -p build
	ocloc compile -file src/gpu/cl/gpu_base.cl -device xe-lp -spv_only -options "-cl-std=CL2.0 -I build/gen -I src/gpu/cl" -out_dir build -output gpu_base -output_no_suffix >/dev/null

build/gpu_xmx.spv: build/gpu.config $(CL_SRCS) $(GEN_CL)
	@mkdir -p build
	ocloc compile -file src/gpu/cl/gpu_xmx.cl -device $(GPU_DEVICE) -spv_only -options "-cl-std=CL2.0 -I build/gen -I src/gpu/cl" -out_dir build -output gpu_xmx -output_no_suffix >/dev/null

build/gpu_spv.h: build/gpu_base.spv build/gpu_xmx.spv
	python3 -c 'import sys; out=open(sys.argv[3],"w"); [out.write("static const unsigned char " + n + "[] = {" + ",".join(str(b) for b in open(p,"rb").read()) + "};\n") for n,p in [("xellm_gpu_base_spv",sys.argv[1]),("xellm_gpu_xmx_spv",sys.argv[2])]]' build/gpu_base.spv build/gpu_xmx.spv $@

GPU_DEPS = build/gpu_spv.h
GPU_FLAGS = -DXELLM_HAVE_GPU
NGEN ?= auto
NGEN_DIR ?= src/vendor/ngen
HAVE_NGEN := $(shell test -f $(NGEN_DIR)/ngen.hpp && command -v g++ >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(NGEN),1)
  USE_NGEN := 1
else ifeq ($(NGEN),auto)
  USE_NGEN := $(HAVE_NGEN)
else
  USE_NGEN := 0
endif
ifeq ($(USE_NGEN),1)
build/gen/ngen_q4_0.elf build/gen/ngen_q4_0_32.elf build/gen/ngen_q4_1.elf build/gen/ngen_q4_1_32.elf &: tools/gen_ngen_q4_1.cpp
	@mkdir -p build/gen
	g++ -O2 -std=c++17 -fno-operator-names -I$(NGEN_DIR) $< -o build/gen/gen_ngen_q4_1
	./build/gen/gen_ngen_q4_1 q4_0 64 build/gen/ngen_q4_0.elf
	./build/gen/gen_ngen_q4_1 q4_0 32 build/gen/ngen_q4_0_32.elf
	./build/gen/gen_ngen_q4_1 q4_1 64 build/gen/ngen_q4_1.elf
	./build/gen/gen_ngen_q4_1 q4_1 32 build/gen/ngen_q4_1_32.elf

build/ngen_q4_1_elf.h: build/gen/ngen_q4_0.elf build/gen/ngen_q4_0_32.elf build/gen/ngen_q4_1.elf build/gen/ngen_q4_1_32.elf
	python3 -c 'import sys; out=open(sys.argv[5],"w"); [out.write("static const unsigned char " + n + "[] = {" + ",".join(str(b) for b in open(p,"rb").read()) + "};\n") for n,p in [("xellm_ngen_q4_0_elf",sys.argv[1]),("xellm_ngen_q4_0_32_elf",sys.argv[2]),("xellm_ngen_q4_1_elf",sys.argv[3]),("xellm_ngen_q4_1_32_elf",sys.argv[4])]]' build/gen/ngen_q4_0.elf build/gen/ngen_q4_0_32.elf build/gen/ngen_q4_1.elf build/gen/ngen_q4_1_32.elf $@

build/gen/ngen_q8_0_64.elf build/gen/ngen_q8_0_32.elf &: tools/gen_ngen_q8_0.cpp
	@mkdir -p build/gen
	g++ -O2 -std=c++17 -fno-operator-names -I$(NGEN_DIR) $< -o build/gen/gen_ngen_q8_0
	./build/gen/gen_ngen_q8_0 64 build/gen/ngen_q8_0_64.elf
	./build/gen/gen_ngen_q8_0 32 build/gen/ngen_q8_0_32.elf

build/ngen_q8_0_elf.h: build/gen/ngen_q8_0_64.elf build/gen/ngen_q8_0_32.elf
	python3 -c 'import sys; out=open(sys.argv[3],"w"); [out.write("static const unsigned char " + n + "[] = {" + ",".join(str(b) for b in open(p,"rb").read()) + "};\n") for n,p in [("xellm_ngen_q8_0_64_elf",sys.argv[1]),("xellm_ngen_q8_0_32_elf",sys.argv[2])]]' build/gen/ngen_q8_0_64.elf build/gen/ngen_q8_0_32.elf $@

build/gen/ngen_ptq1_0_64.elf build/gen/ngen_ptq1_0_32.elf &: tools/gen_ngen_ptq1_0.cpp
	@mkdir -p build/gen
	g++ -O2 -std=c++17 -fno-operator-names -I$(NGEN_DIR) $< -o build/gen/gen_ngen_ptq1_0
	./build/gen/gen_ngen_ptq1_0 64 build/gen/ngen_ptq1_0_64.elf
	./build/gen/gen_ngen_ptq1_0 32 build/gen/ngen_ptq1_0_32.elf

build/ngen_ptq1_0_elf.h: build/gen/ngen_ptq1_0_64.elf build/gen/ngen_ptq1_0_32.elf
	python3 -c 'import sys; out=open(sys.argv[3],"w"); [out.write("static const unsigned char " + n + "[] = {" + ",".join(str(b) for b in open(p,"rb").read()) + "};\n") for n,p in [("xellm_ngen_ptq1_0_64_elf",sys.argv[1]),("xellm_ngen_ptq1_0_32_elf",sys.argv[2])]]' build/gen/ngen_ptq1_0_64.elf build/gen/ngen_ptq1_0_32.elf $@

GPU_DEPS += build/ngen_q4_1_elf.h build/ngen_q8_0_elf.h build/ngen_ptq1_0_elf.h
GPU_FLAGS += -DXELLM_HAVE_NGEN
endif
else
GPU_DEPS = $(GEN_GPU_STUBS)
endif

# Re-evaluate on each invocation, preserving timestamps when settings match.
VERSION ?= $(shell git describe --always --tags 2>/dev/null || echo unknown)
.PHONY: FORCE
FORCE:
build/compiler.config: private SETTINGS := $(CC) $(CFLAGS)
build/gpu.config: private SETTINGS := $(USE_GPU) $(GPU_DEVICE)
build/version.config: private SETTINGS := $(VERSION) $(USE_GPU) $(USE_HF)
build/compiler.config build/gpu.config build/version.config: FORCE
	@mkdir -p build
	@printf '%s\n' '$(subst ','"'"',$(SETTINGS))' > $@.tmp
	@cmp -s $@.tmp $@ && rm -f $@.tmp || mv $@.tmp $@

COV_DIR = build-cov
CLI_CONFIG_OBJ = $(foreach d,build $(COV_DIR),$(d)/cli/main.o $(d)/cli/cli_opts.o)
$(CLI_CONFIG_OBJ): build/version.config
$(CLI_CONFIG_OBJ): private EXTRA_FLAGS = -DXELLM_VERSION='"$(VERSION)"' -DXELLM_BUILD_GPU=$(USE_GPU) -DXELLM_BUILD_HF=$(USE_HF)
build/core/kv_cache.o $(COV_DIR)/core/kv_cache.o: $(KV_HASH_DEPS)
build/core/kv_cache.o $(COV_DIR)/core/kv_cache.o: private EXTRA_FLAGS = -DXELLM_KV_CODE_HASH=0x$(KV_CODE_HASH)ULL
build/gpu/%.o $(COV_DIR)/gpu/%.o: private EXTRA_FLAGS = $(GPU_FLAGS) -Ibuild
$(GPU_OBJ) $(GPU_OBJ:build/%=$(COV_DIR)/%): build/gpu.config $(GPU_DEPS)

build/%.o: src/%.c build/compiler.config
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(EXTRA_FLAGS) -MMD -MP -c $< -o $@

bin/xellm: $(OBJ) $(CLI_OBJ)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS) $(CLI_LDLIBS)

bin/download-mock: tools/download_mock.c build/ui/download_ui.o
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $^ -lm

tools/mkgguf: tools/mkgguf.c $(OBJ) $(SYNTH_OBJ)
	$(CC) $(CFLAGS) -MMD -MP -MF build/mkgguf.d -o $@ $< $(OBJ) $(SYNTH_OBJ) $(LDLIBS)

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

# Per-test subsystem object lists so editing e.g. src/ui/ or src/agent/ only relinks & reruns affected tests
tests/test_pool: build/core/pool.o
tests/test_layout tests/test_quant tests/test_gguf tests/test_tok tests/test_engine \
tests/test_kv_cache tests/test_mem_watch tests/test_reference tests/test_spec tests/test_qwen4: $(ENGINE_OBJ) $(SYNTH_OBJ)
tests/test_vision: $(ENGINE_OBJ) $(VISION_OBJ) $(SYNTH_OBJ)
tests/test_tools tests/test_memtree: $(ENGINE_OBJ) $(AGENT_OBJ) $(SYNTH_OBJ)
tests/test_streamer: $(ENGINE_OBJ) $(AGENT_OBJ) $(UI_OBJ) $(SYNTH_OBJ)
tests/test_chat_prefill: $(ENGINE_OBJ) $(VISION_OBJ) $(AGENT_OBJ) $(UI_OBJ) build/ui/chat_prefill.o build/ui/chat_events.o $(SYNTH_OBJ)
tests/test_serve: $(ENGINE_OBJ) $(VISION_OBJ) $(AGENT_OBJ) $(SERVE_OBJ) $(SYNTH_OBJ)

tests/amd/test_backend: $(ENGINE_OBJ)

tests/%: tests/%.c tests/check.h
	$(CC) $(CFLAGS) -MMD -MP -MF build/$(@F).d -o $@ $< $(filter %.o,$^) $(LDLIBS)

bench/%: bench/%.c $(OBJ) $(SYNTH_OBJ)
	$(CC) $(CFLAGS) -MMD -MP -MF build/$(@F).d -o $@ $< $(OBJ) $(SYNTH_OBJ) $(LDLIBS)

TEST_STAMPS = $(patsubst tests/%,build/test-stamps/%.passed,$(TESTS)) build/test-stamps/test_review_chat.passed

build/test-stamps/%.passed: tests/%
	@mkdir -p build/test-stamps
	@./$<
	@touch $@

build/test-stamps/test_review_chat.passed: tests/test_review_chat.py tools/review_chat.py
	@mkdir -p build/test-stamps
	@python3 -m unittest tests/test_review_chat.py
	@touch $@

check: all $(TEST_STAMPS)

check-all:
	@rm -rf build/test-stamps
	@$(MAKE) check

# AMD backend on a real model (not part of check: needs the GPU and a T-Qwen4 file): make check-amd MODEL=FILE.gguf [TOKENS=FILE]
check-amd: tests/amd/test_backend bin/libxellm_amd.so
	@test -f "$(MODEL)" || { echo "usage: make check-amd MODEL=T-Qwen4.gguf"; exit 2; }
	flock /tmp/xellm-bench.lock env XELLM_AMD_USAGE=0 XELLM_AMD_LIB=$(CURDIR)/bin/libxellm_amd.so ./$< "$(MODEL)" $(TOKENS)

# Same tests under ASan+UBSan (slower; uses the tiny synthetic model)
check-asan: $(GEN_GPU_STUBS)
	@mkdir -p build-asan
	@set -e; for t in $(notdir $(TESTS)); do \
		extra=""; test "$$t" = "test_chat_prefill" && extra="src/ui/chat_prefill.c src/ui/chat_events.c"; \
		$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -ffp-contract=off \
		  -std=gnu11 -Wall -Wextra -pthread $(INC_FLAGS) -Ibuild -o build-asan/$$t tests/$$t.c $(SRC) $$extra src/core/synth.c -lm -ldl; \
		./build-asan/$$t; done

bench: $(BENCHES) bin/xellm tools/mkgguf
	flock /tmp/xellm-bench.lock ./bench/bench_kernels
	@test -f build/synth-full.gguf || ./tools/mkgguf build/synth-full.gguf full
	flock /tmp/xellm-bench.lock ./bin/xellm bench build/synth-full.gguf --pp 128 --tg 32 --depth 0,1024,4096 -t 2 --batch 128

clean:
	rm -rf build build-asan build-cov bin xellm tools/mkgguf tools/sycl_diverge tests/amd/test_backend $(TESTS) $(BENCHES)

COV_CFLAGS = -O2 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread $(INC_FLAGS) --coverage -fprofile-abs-path
COV_OBJ    = $(SRC:src/%.c=$(COV_DIR)/%.o)
COV_CLIOBJ = $(CLI_SRC:src/%.c=$(COV_DIR)/%.o)

$(COV_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(COV_CFLAGS) $(EXTRA_FLAGS) -MMD -MP -c $< -o $@

bin/xellm-cov: $(COV_OBJ) $(COV_CLIOBJ)
	@mkdir -p bin
	$(CC) $(COV_CFLAGS) -o $@ $^ $(LDLIBS) $(CLI_LDLIBS)

-include $(patsubst %.o,%.d,$(OBJ) $(CLI_OBJ) $(SYNTH_OBJ) $(COV_OBJ) $(COV_CLIOBJ))
-include $(wildcard build/*.d)

coverage-bin: bin/xellm-cov

coverage-reset:
	find $(COV_DIR) -name '*.gcda' -delete 2>/dev/null || true

check-cov: bin/xellm-cov
	@mkdir -p $(COV_DIR)/tests
	@set -e; for t in $(notdir $(TESTS)); do \
		extra=""; test "$$t" = "test_chat_prefill" && extra="$(COV_DIR)/ui/chat_prefill.o $(COV_DIR)/ui/chat_events.o"; \
		$(CC) $(COV_CFLAGS) -o $(COV_DIR)/tests/$$t tests/$$t.c $(COV_OBJ) $$extra $(LDLIBS); \
		./$(COV_DIR)/tests/$$t; done

.PHONY: all check check-all check-amd check-asan bench clean coverage-bin coverage-reset check-cov
