CC      ?= gcc
# -ffp-contract=off: fma only where written explicitly (fmaf / intrinsics), so results are reproducible
CFLAGS  ?= -O3 -march=native -ffp-contract=off -std=gnu11 -Wall -Wextra -pthread
LDLIBS  = -lm -pthread -lreadline
SRC     = src/gguf.c src/quant.c src/pool.c src/model.c src/ops.c src/engine.c src/tok.c src/synth.c src/tools.c
OBJ     = $(SRC:src/%.c=build/%.o)
TESTS   = tests/test_layout tests/test_quant tests/test_gguf tests/test_tok tests/test_engine tests/test_reference tests/test_tools tests/test_streamer
BENCHES = bench/bench_kernels

all: bin/lfmolith tools/mkgguf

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

# Same tests under ASan+UBSan (slower; uses the tiny synthetic model)
check-asan:
	@mkdir -p build-asan
	@set -e; for t in $(notdir $(TESTS)); do \
		$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -ffp-contract=off \
		  -std=gnu11 -Wall -Wextra -pthread -o build-asan/$$t tests/$$t.c $(SRC) -lm; \
		./build-asan/$$t; done

bench: $(BENCHES) bin/lfmolith tools/mkgguf
	./bench/bench_kernels
	@test -f build/synth-full.gguf || ./tools/mkgguf build/synth-full.gguf full
	./bin/lfmolith bench build/synth-full.gguf --pp 128 --tg 32 --depth 0,1024,4096 -t 2 --batch 128

clean:
	rm -rf build build-asan bin lfmx tools/mkgguf $(TESTS) $(BENCHES)

.PHONY: all check check-asan bench clean
