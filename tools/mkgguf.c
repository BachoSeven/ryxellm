/* mkgguf OUT.gguf [full|tiny] [seed]  -- synthetic random-weight GGUF with the real LFM3-1.7B layout */
#include "synth.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s OUT.gguf [full|tiny] [seed]\n", argv[0]); return 2; }
    synth_spec sp = (argc > 2 && !strcmp(argv[2], "tiny")) ? synth_spec_tiny() : synth_spec_lfm3_1p7b();
    if (argc > 3) sp.seed = (uint32_t)strtoul(argv[3], NULL, 10);
    char err[256];
    if (synth_write(argv[1], &sp, err, sizeof err)) { fprintf(stderr, "error: %s\n", err); return 1; }
    printf("wrote %s\n", argv[1]);
    return 0;
}
