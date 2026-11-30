/* [[benchmark]] mode: run a fixed suite of 100 prompts, each generating a fixed
 * number of tokens, and report the median generate-only throughput. Shared by the
 * host REPL (llm/host/chat.c) and the ring-0 REPL (llm/gpuos/gpuos_llm.c).
 *
 * `out` is the caller's line printer (printf wrapper on host, gpuos_console_puts
 * in ring 0). Returns the median tok/s. */
#ifndef LLM_BENCHMARK_H
#define LLM_BENCHMARK_H

#include "forward.h"
#include "tokenizer.h"

int llm_benchmark(llama_t *m, tokenizer_t *tk, void (*out)(const char *));

#endif /* LLM_BENCHMARK_H */
