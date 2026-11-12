CC      ?= gcc
# -ffp-contract=off: fma only where written explicitly (fmaf / intrinsics), so results are reproducible
CFLAGS  ?= -O3 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread
LDLIBS  = -lm -pthread -lreadline -ldl
GPU     ?= auto
HAVE_GPU_SDK := $(shell command -v ocloc >/dev/null 2>&1 && test -f /usr/include/level_zero/ze_api.h && echo 1 || echo 0)
ifeq ($(GPU),1)
  USE_GPU := 1
else ifeq ($(GPU),auto)
  USE_GPU := $(HAVE_GPU_SDK)
else
  USE_GPU := 0
endif
HAVE_PNG := $(shell test -f /usr/include/png.h && echo 1 || echo 0)
HAVE_JPEG := $(shell test -f /usr/include/jpeglib.h && echo 1 || echo 0)
ifeq ($(HAVE_PNG),1)
  CFLAGS += -DLFMX_HAVE_PNG
  LDLIBS += -lpng
endif
ifeq ($(HAVE_JPEG),1)
  CFLAGS += -DLFMX_HAVE_JPEG
  LDLIBS += -ljpeg
endif
SRC     = src/gguf.c src/quant.c src/pool.c src/gpu.c src/model.c src/ops.c src/engine.c src/tok.c src/synth.c src/tools.c src/serve.c src/vision.c
OBJ     = $(SRC:src/%.c=build/%.o)
TESTS   = tests/test_layout tests/test_quant tests/test_gguf tests/test_tok tests/test_engine tests/test_reference tests/test_tools tests/test_streamer tests/test_serve tests/test_spec tests/test_vision
BENCHES = bench/bench_kernels bench/bench_attn_flash bench/bench_spec_decode bench/bench_long_ctx

all: bin/lfmolith tools/mkgguf

ifeq ($(USE_GPU),1)
LDLIBS  += -lze_loader
build/gpu.spv: src/gpu.cl
	@mkdir -p build
	ocloc compile -file src/gpu.cl -device 0x7d51 -spv_only -options "-cl-std=CL2.0" -out_dir build -output gpu -output_no_suffix >/dev/null

build/gpu_spv.h: build/gpu.spv
	python3 -c 'import sys; d=open(sys.argv[1],"rb").read(); open(sys.argv[2],"w").write("static const unsigned char lfm_gpu_spv[] = {" + ",".join(str(b) for b in d) + "};\n")' $< $@

build/gpu.o: src/gpu.c build/gpu_spv.h $(wildcard src/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) -DLFMX_HAVE_GPU -Ibuild -c src/gpu.c -o $@
endif

build/%.o: src/%.c $(wildcard src/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

bin/lfmolith: src/main.c $(OBJ)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tools/mkgguf: tools/mkgguf.c $(OBJ)
	$(CC) $(CFLAGS) -Isrc -o $@ $^ $(LDLIBS)

tests/%: tests/%.c tests/check.h $(OBJ)
	$(CC) $(CFLAGS) -o $@ $< $(OBJ) $(LDLIBS)

bench/%: bench/%.c $(OBJ)
	$(CC) $(CFLAGS) -Isrc -o $@ $< $(OBJ) $(LDLIBS)

check: all $(TESTS)
	@set -e; for t in $(TESTS); do ./$$t; done
	@python3 -m unittest tests/test_review_chat.py

# Same tests under ASan+UBSan (slower; uses the tiny synthetic model)
check-asan:
	@mkdir -p build-asan
	@set -e; for t in $(notdir $(TESTS)); do \
		$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -ffp-contract=off \
		  -std=gnu11 -Wall -Wextra -pthread -o build-asan/$$t tests/$$t.c $(SRC) -lm -ldl; \
		./build-asan/$$t; done

bench: $(BENCHES) bin/lfmolith tools/mkgguf
	./bench/bench_kernels
	@test -f build/synth-full.gguf || ./tools/mkgguf build/synth-full.gguf full
	./bin/lfmolith bench build/synth-full.gguf --pp 128 --tg 32 --depth 0,1024,4096 -t 2 --batch 128

clean:
	rm -rf build build-asan bin lfmx tools/mkgguf $(TESTS) $(BENCHES)

.PHONY: all check check-asan bench clean
