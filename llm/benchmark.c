/* [[benchmark]] mode — see benchmark.h. */
#include "benchmark.h" /* pulls forward.h -> nv/nvcompute.h (nvcompute_read_clock) */
#include <stdio.h>
#include <string.h>
#include <time.h>

#define BENCH_GEN 32 /* tokens generated per prompt (gen-only timing) */

/* A fixed, varied suite of 100 short single-turn prompts. */
static const char *PROMPTS[] = {
    "What is the capital of France?",
    "Explain gravity in one sentence.",
    "Write a haiku about the ocean.",
    "What is 17 times 23?",
    "Name three primary colors.",
    "Who wrote Romeo and Juliet?",
    "Translate 'good morning' into Spanish.",
    "What is the boiling point of water in Celsius?",
    "List the planets of the solar system.",
    "Define the word 'ephemeral'.",
    "What causes rain?",
    "Give me a synonym for 'happy'.",
    "What is the largest ocean on Earth?",
    "Summarize photosynthesis briefly.",
    "What year did World War II end?",
    "Write a one-line joke about computers.",
    "What is the square root of 144?",
    "Name a famous painting by Van Gogh.",
    "How many continents are there?",
    "What is the chemical symbol for gold?",
    "Describe a cat in five words.",
    "What is the speed of light?",
    "Who painted the Mona Lisa?",
    "What is an adjective?",
    "Convert 100 Fahrenheit to Celsius.",
    "Name the longest river in the world.",
    "What is machine learning?",
    "Give a tip for better sleep.",
    "What is the tallest mountain on Earth?",
    "Spell the word 'necessary'.",
    "What is a prime number?",
    "Who discovered gravity?",
    "Name three fruits that are red.",
    "What does CPU stand for?",
    "Write a motivational quote.",
    "What is the freezing point of water?",
    "How do birds fly?",
    "What is the capital of Japan?",
    "Explain recursion simply.",
    "What is the opposite of 'ancient'?",
    "Name a programming language.",
    "What is the smallest planet?",
    "Give me a fun fact about octopuses.",
    "What is 256 divided by 8?",
    "Who was the first president of the USA?",
    "Define 'photosynthesis'.",
    "What is the currency of Japan?",
    "Write a short rhyming couplet.",
    "What gas do plants absorb?",
    "Name three types of clouds.",
    "What is the capital of Italy?",
    "Explain what a black hole is.",
    "What is 9 factorial?",
    "Give a synonym for 'fast'.",
    "What is the hardest natural material?",
    "Name a constellation.",
    "What is the largest mammal?",
    "How many bones are in the human body?",
    "What is the capital of Egypt?",
    "Write a two-line poem about rain.",
    "What is binary code?",
    "Who invented the telephone?",
    "What is the main language spoken in Brazil?",
    "Name a renewable energy source.",
    "What is the chemical formula for water?",
    "Describe autumn in one sentence.",
    "What is 15 percent of 200?",
    "Who wrote the theory of relativity?",
    "Name three kitchen utensils.",
    "What is the capital of Canada?",
    "Explain what DNA is.",
    "What is the opposite of 'expand'?",
    "Give a tip for learning a language.",
    "What is the largest desert on Earth?",
    "Name a woodwind instrument.",
    "What is 2 to the power of 10?",
    "Who painted the Starry Night?",
    "What is the capital of Germany?",
    "Explain what a compiler does.",
    "Name three ocean animals.",
    "What is the smallest prime number?",
    "Write a greeting for a birthday card.",
    "What is the capital of Australia?",
    "How does a rainbow form?",
    "What is the atomic number of carbon?",
    "Give a synonym for 'smart'.",
    "Name three board games.",
    "What is the capital of Russia?",
    "Explain what gravity does to light.",
    "What is 1000 minus 377?",
    "Who wrote Hamlet?",
    "Name a famous scientist.",
    "What is the capital of Spain?",
    "Describe the taste of lemon.",
    "What is an algorithm?",
    "Name three types of weather.",
    "What is the capital of China?",
    "Write a one-sentence bedtime story.",
    "What is the powerhouse of the cell?",
    "Give a fun fact about space.",
};

#define NPROMPTS ((int)(sizeof(PROMPTS) / sizeof((PROMPTS)[0])))

static int append_enc(int *ids, int n, int cap, tokenizer_t *tk, const char *s, int *tmp)
{
    int c = tok_encode(tk, s, tmp, 1024);
    for (int i = 0; i < c && n < cap; i++)
        ids[n++] = tmp[i];
    return n;
}

static void isort(int *a, int n)
{
    for (int i = 1; i < n; i++)
    {
        int v = a[i], j = i - 1;
        while (j >= 0 && a[j] > v)
        {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

static uint64_t ns_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

int llm_benchmark(llama_t *m, tokenizer_t *tk, void (*out)(const char *))
{
    int SH = tok_special(tk, "<|start_header_id|>");
    int EH = tok_special(tk, "<|end_header_id|>");
    int EOT = tok_special(tk, "<|eot_id|>");
    int BOS = tok_special(tk, "<|begin_of_text|>");
    int ids[256], tmp[1024], tps10[NPROMPTS]; /* tok/s in tenths, to expose variance */
    char buf[192];
    int valid = 0;
    uint64_t bench_t0 = ns_now();

    snprintf(buf, sizeof buf, "\n[benchmark] running %d prompts x %d tokens...\n", NPROMPTS,
             BENCH_GEN);
    out(buf);

    for (int p = 0; p < NPROMPTS; p++)
    {
        int n = 0, pos = 0, next = -1, i;
        /* single-turn chat template */
        ids[n++] = BOS;
        ids[n++] = SH;
        n = append_enc(ids, n, 256, tk, "user", tmp);
        ids[n++] = EH;
        n = append_enc(ids, n, 256, tk, "\n\n", tmp);
        n = append_enc(ids, n, 256, tk, PROMPTS[p], tmp);
        ids[n++] = EOT;
        ids[n++] = SH;
        n = append_enc(ids, n, 256, tk, "assistant", tmp);
        ids[n++] = EH;
        n = append_enc(ids, n, 256, tk, "\n\n", tmp);

        /* prefill (not timed) */
        for (i = 0; i < n; i++)
        {
            next = llama_decode(m, ids[i], pos++);
            if (next < 0)
                break;
        }
        if (next < 0)
        {
            tps10[p] = 0;
            continue;
        }

        /* generate BENCH_GEN tokens, timed (gen-only); output discarded */
        uint64_t t0 = ns_now();
        int gen = 0;
        for (; gen < BENCH_GEN; gen++)
        {
            next = llama_decode(m, next, pos++);
            if (next < 0)
                break;
        }
        uint64_t dt = ns_now() - t0;
        tps10[p] = (dt && gen) ? (int)((uint64_t)gen * 10000000000ull / dt) : 0;
        if (tps10[p] > 0)
            valid++;

        if ((p + 1) % 10 == 0)
        {
            uint32_t gpc = 0, dram = 0; /* sample clocks to see if they hold under load */
            nvcompute_read_clock(m->cc, &gpc, &dram);
            snprintf(buf, sizeof buf, "[benchmark] %d/%d  (last %d.%d tok/s)  gpc=%u dram=%u MHz\n",
                     p + 1, NPROMPTS, tps10[p] / 10, tps10[p] % 10, gpc, dram);
            out(buf);
        }
    }

    /* stats (in tenths of tok/s) */
    int sorted[NPROMPTS];
    memcpy(sorted, tps10, sizeof sorted);
    isort(sorted, NPROMPTS);
    int med = sorted[NPROMPTS / 2];
    int lo = sorted[0], hi = sorted[NPROMPTS - 1];
    long sum = 0;
    for (int i = 0; i < NPROMPTS; i++)
        sum += tps10[i];
    int mean = (int)(sum / NPROMPTS);
    int total_ms = (int)((ns_now() - bench_t0) / 1000000ull);

    snprintf(
        buf, sizeof buf,
        "\n[benchmark] median %d.%d tok/s  (mean %d.%d, min %d.%d, max %d.%d; %d/%d prompts, %d "
        "tok each, %dms total)\n",
        med / 10, med % 10, mean / 10, mean % 10, lo / 10, lo % 10, hi / 10, hi % 10, valid,
        NPROMPTS, BENCH_GEN, total_ms);
    out(buf);
    return med / 10;
}
