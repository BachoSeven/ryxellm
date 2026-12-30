#define _GNU_SOURCE
#include "cli_commands.h"
#include "gpu.h"
#if XELLM_BUILD_HF
#include "cmd_download.h"
#endif
#include "pool.h"
#include <locale.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int cmd_info(xellm_model *m, const xellm_cli_opts *o) {
    (void)o;
    xellm_model_describe(m, stdout);
    return 0;
}

static int cmd_doctor(int argc, char **argv);

static int cmd_chat_cli(xellm_model *m, const xellm_cli_opts *o, chat_load_bar *progress) {
    xellm_chat_cfg cfg;
    cli_build_chat_cfg(o, &cfg);
    return cmd_chat(m, &cfg, progress);
}

typedef struct {
    const char *name;
    const char *subcommand;
    const char *alias;
    unsigned mask;
    const char *usage;
    const char *summary;
    const char *example;
    const char *details;
    int (*direct)(int argc, char **argv);
    int (*model)(xellm_model *m, const xellm_cli_opts *o);
    int (*with_progress)(xellm_model *m, const xellm_cli_opts *o, chat_load_bar *progress);
    void (*help)(FILE *f);
} cli_command;

static const cli_command g_commands[] = {
#if XELLM_BUILD_HF
    { .name = "download", .mask = CMD_DOWNLOAD,
      .usage = "download [options] [OWNER/REPO[:QUANT]]",
      .summary = "Pick or resume a Hugging Face GGUF download",
      .example = "download LiquidAI/LFM3-VL-2B-GGUF:QAD-Q4_0 --with-vision" },
#endif
    { .name = "info", .mask = CMD_INFO, .model = cmd_info,
      .usage = "info [options] MODEL.gguf",
      .summary = "Inspect GGUF architecture, layer schedule, and tensors",
      .example = "info MODEL.gguf" },
    { .name = "run", .mask = CMD_RUN, .model = cmd_run,
      .usage = "run [options] MODEL.gguf [MMPROJ.gguf] (-p PROMPT | --ids ID,...)",
      .summary = "Generate a completion from text or token IDs",
      .example = "run MODEL.gguf -p 'Hello' -n 128" },
    { .name = "ocr", .mask = CMD_OCR, .with_progress = cmd_ocr,
      .usage = "ocr MODEL.gguf [MMPROJ.gguf] --image PAGE [options]",
      .summary = "Extract Markdown, layout, and figures with LightOnOCR-3-4B",
      .example = "ocr LightOnOCR-3-4B.gguf --image page.png > page.md" },
    { .name = "chat", .mask = CMD_CHAT, .with_progress = cmd_chat_cli,
#if XELLM_BUILD_HF
      .usage = "chat [options] [MODEL.gguf | OWNER/REPO[:QUANT]] [MMPROJ.gguf]",
      .summary = "Start a chat with a local model, a Hub model or the interactive picker",
      .example = "chat unsloth/gemma-4-12B-it-qat-GGUF --spec",
#else
      .usage = "chat [options] MODEL.gguf [MMPROJ.gguf]",
      .summary = "Start an interactive terminal chat with /undo, /think, and /help",
      .example = "chat MODEL.gguf --tools read",
#endif
      .details =
          "\nREPL Slash Commands:\n"
          "  /reset, /clear       Clear conversation history back to system prompt\n"
          "  /undo                Rewind last turn (exact conv + KV checkpoint restore)\n"
          "  /display [mode]      Set/cycle display mode (compact, standard, full) [Ctrl-O]\n"
          "  /think [level|N]     Show or set reasoning effort / max token budget\n"
          "  /spec [on|off]       Toggle all speculative decoding (/dspark or /mtp, and /ngram)\n"
          "  /ngram [on|off]      Toggle prompt-lookup n-gram speculative decoding\n"
          "  /mtp [on|off]        Toggle Multi-Token Prediction speculative decoding\n"
          "  /dspark [on|off]     Toggle DSpark speculative decoding\n"
          "  /raw [on|off]        Toggle raw tool calling / thinking output\n"
          "  /image <path|clipboard|list|clear> Stage image(s) for next message [Ctrl-V]\n"
          "  /help                Show REPL commands\n"
          "  /exit, /quit         Exit REPL (Ctrl+C interrupts current generation)\n" },
    { .name = "serve", .mask = CMD_SERVE, .model = cmd_serve,
      .usage = "serve [options] MODEL.gguf [MMPROJ.gguf]",
      .summary = "Serve OpenAI-compatible chat and text completions",
      .example = "serve MODEL.gguf --port 8080",
      .details = "\n"
          "Endpoints:\n"
          "  GET  /v1/models             List the loaded model ID\n"
          "  POST /v1/chat/completions   Chat completions (JSON & SSE stream=true)\n"
          "  POST /v1/completions        Raw text completions (JSON & SSE stream=true)\n"
          "  POST /v1/responses/input_tokens Count input tokens (OpenAI standard)\n"
          "  POST /tokenize, /count_tokens Tokenize text or calculate token counts\n"
          "  GET  /health, /v1/health    Health check endpoint\n" },
    { .name = "bench", .mask = CMD_BENCH, .model = cmd_bench,
      .usage = "bench [options] MODEL.gguf",
      .summary = "Measure prompt processing and token generation throughput",
      .example = "bench MODEL.gguf --pp 512 --tg 128" },
    { .name = "logits", .mask = CMD_LOGITS, .model = cmd_logits,
      .usage = "logits [options] MODEL.gguf",
      .summary = "Dump token IDs or float32 logits for parity checks",
      .example = "logits MODEL.gguf -p 'Hello' --dump-tokens" },
    { .name = "cache", .direct = cmd_cache, .help = usage_cache,
      .summary = "Inspect or clear the persistent key-value cache" },
    { .name = "debug", .direct = cmd_debug, .help = usage_debug,
      .summary = "Preview terminal rendering or collect throughput telemetry" },
    { .name = "debug", .subcommand = "tps", .alias = "speed",
      .mask = CMD_DEBUG_TPS, .model = cmd_debug_tps,
      .usage = "debug tps [options] MODEL.gguf (-p PROMPT | --ids ID,...)",
      .summary = "Print prompt processing and token generation throughput as CSV",
      .example = "debug tps MODEL.gguf -p 'Hello' -n 128" },
    { .name = "doctor", .direct = cmd_doctor, .usage = "doctor",
      .summary = "Report CPU kernel, worker count, and Intel GPU availability",
      .example = "doctor" },
};

static void usage_main(FILE *f) {
    fputs("xellm - GGUF inference on x86-64 CPUs and Intel GPUs\n\n"
          "Usage: xellm <command> [options]\n"
          "       xellm help [command]\n"
          "       xellm --version\n\n"
          "Commands:\n", f);
    for (size_t i = 0; i < sizeof(g_commands) / sizeof(g_commands[0]); i++) {
        const cli_command *cmd = &g_commands[i];
        if (!cmd->subcommand) fprintf(f, "  %-7s %s\n", cmd->name, cmd->summary);
    }
    fputs("\nExamples:\n"
#if XELLM_BUILD_HF
          "  xellm chat\n"
          "  xellm chat LiquidAI/LFM3-1.7B-GGUF\n"
#endif
          "  xellm chat MODEL.gguf\n"
          "  xellm run MODEL.gguf -p 'Hello' -n 128\n"
          "  xellm ocr LightOnOCR-3-4B.gguf --image page.png > page.md\n"
          "  xellm serve MODEL.gguf --port 8080\n\n"
          "Environment:\n"
          "  XELLM_KERNEL=ref|avx2|vnni    Override the CPU dot-product kernel\n"
          "  XELLM_GPU=auto|0|1|force      Control Intel Level Zero XMX acceleration\n\n"
          "Run 'xellm <command> --help' for command options.\n", f);
}

static void usage_command(const cli_command *cmd, FILE *f) {
    if (cmd->help) {
        cmd->help(f);
        return;
    }
    fprintf(f, "Usage: xellm %s\n\n%s.\n", cmd->usage, cmd->summary);
#if XELLM_BUILD_HF
    if (cmd->mask == CMD_CHAT) {
        fputs("\nChoosing a model:\n"
              "  xellm chat                         Pick a model and quant, downloaded first\n"
              "  xellm chat --offline               Pick from cached models without networking\n"
              "  xellm chat ./model.gguf            Open a local file\n"
              "  xellm chat LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M --with-vision\n"
              "\nExisting paths take priority. Missing .gguf paths stay local. For a Hub repo,\n"
              "omit :QUANT to use its recommended variant. --hf and --hf-model force Hub lookup.\n"
              "Use --spec for automatic drafting or --mtp / --dspark for one method.\n"
              "--image or --with-vision selects the matching projector. Override these choices\n"
              "with --hf-draft or --hf-mmproj. When piping input, specify a model.\n", f);
    }
#endif
    cli_print_help_options(f, cmd->mask);
    if (cmd->details) fputs(cmd->details, f);
    if (cmd->example) fprintf(f, "\nExample: xellm %s\n", cmd->example);
}

static const cli_command *find_command(int argc, char **argv, int *consumed) {
    const cli_command *command = NULL;
    *consumed = 1;
    for (size_t i = 0; i < sizeof(g_commands) / sizeof(g_commands[0]); i++) {
        const cli_command *cmd = &g_commands[i];
        if (strcmp(cmd->name, argv[0])) continue;
        if (!cmd->subcommand) {
            command = cmd;
        } else if (argc > 1 && (!strcmp(cmd->subcommand, argv[1]) ||
                               (cmd->alias && !strcmp(cmd->alias, argv[1])))) {
            *consumed = 2;
            return cmd;
        }
    }
    return command;
}

static int cmd_doctor(int argc, char **argv) {
    if (argc > 2) {
        fprintf(stderr, "error: unexpected doctor argument '%s'\n", argv[2]);
        return 2;
    }
    const char *kernel;
    quant_pick_q4_kernel(&kernel);
    printf("xellm %s\nCPU kernel: %s\nCPU workers (auto): %d\nCPU WAITPKG: %s\n",
           XELLM_VERSION, kernel, pool_default_threads(), pool_has_waitpkg() ? "yes" : "no");
    printf("Intel Level Zero build: %s\n", XELLM_BUILD_GPU ? "enabled" : "disabled");
    printf("Hugging Face downloads: %s\n", XELLM_BUILD_HF ? "enabled" : "disabled (rebuild with HF=1)");
    if (XELLM_BUILD_GPU) {
        const char *status = !xellm_gpu_env_mode() ? "disabled by configuration"
                           : xellm_gpu_available() ? "available" : "unavailable";
        printf("Intel Level Zero runtime: %s\n", status);
    }
    return 0;
}

static int run_model_command(const cli_command *cmd, const xellm_cli_opts *o) {
    if (o->gpu == 0) setenv("XELLM_GPU", "0", 0);
    int is_chat = cmd->mask == CMD_CHAT;
    int is_ocr = cmd->mask == CMD_OCR;
    chat_load_bar lb;
    const int chat_tty = is_chat && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
    chat_load_bar_init(&lb, o->model_path, is_ocr ? stderr : stdout,
                       is_ocr ? "xellm ocr" : "xellm chat",
                       chat_tty || (is_ocr && ocr_terminal(STDERR_FILENO, o)));
    if (is_ocr) chat_load_bar_update(&lb, 0, "reading gguf");
    xellm_model m;
    char err[512];
    if (xellm_model_open_ex2(&m, o->model_path, err, sizeof err,
                            lb.enabled ? chat_load_model_cb : NULL, &lb, o->repack_exps)) {
        chat_load_bar_clear(&lb);
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    xellm_cli_opts opts = *o;
    if (m.amd_only && !o->spec_chosen) opts.mtp = 1;      /* its draft layer is always loaded: drafting costs no memory */
    int rc = cmd->with_progress ? cmd->with_progress(&m, &opts, &lb) : cmd->model(&m, &opts);
    xellm_model_close(&m);
    return rc;
}

int main(int argc, char **argv) {
    setlocale(LC_ALL, "");
    setlocale(LC_NUMERIC, "C"); /* Stable decimal points in options, CSV and JSON. */
    if (argc < 2) {
        usage_main(stderr);
        return 2;
    }
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("xellm %s (GPU build: %s)\n", XELLM_VERSION, XELLM_BUILD_GPU ? "enabled" : "disabled");
        return 0;
    }

    int help = is_help(argv[1]) || !strcmp(argv[1], "help");
    int start = help ? 2 : 1;
    if (start == argc) {
        usage_main(stdout);
        return 0;
    }
    int consumed;
    const cli_command *cmd = find_command(argc - start, argv + start, &consumed);
    if (!cmd) {
        fprintf(stderr, "error: unknown command '%s'\n", argv[start]);
        usage_main(stderr);
        return 2;
    }
    start += consumed;
    if (help || (start < argc && is_help(argv[start]))) {
        usage_command(cmd, stdout);
        return 0;
    }
    if (cmd->direct) return cmd->direct(argc, argv);

    xellm_cli_opts o;
    int result = cli_parse_model_opts(cmd->mask, argc - start, argv + start, &o);
    if (result != 0) {
        usage_command(cmd, result > 0 ? stdout : stderr);
        return result > 0 ? 0 : 2;
    }
    o.resume_argc = argc - start;
    o.resume_argv = (const char *const *)(argv + start);
#if XELLM_BUILD_HF
    hf_local_paths paths;
    if (cmd->mask == CMD_DOWNLOAD || !o.model_path || o.hf_mmproj || o.hf_draft) {
        int rc = cli_download(&o, cmd->mask, &paths, argv[0]);
        if (rc || cmd->mask == CMD_DOWNLOAD) return rc;
    }
#endif
    return run_model_command(cmd, &o);
}
