#define _GNU_SOURCE
#include "engine.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t ns_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void test_crc_and_page(void) {
    optane_page4k_t p;
    memset(&p, 0, sizeof(p));
    p.hdr.magic = OPTANE_PAGE_MAGIC;
    p.hdr.version = OPTANE_PAGE_VERSION;
    p.hdr.page_type = OPTANE_PAGE_NGRAM;
    p.hdr.ngram_hash = 0x1122334455667788ULL;
    p.hdr.entry_count = 1;
    p.body.conts[0].hit_count = 5;
    p.body.conts[0].token_len = 3;
    p.body.conts[0].tokens[0] = 101;
    p.body.conts[0].tokens[1] = 202;
    p.body.conts[0].tokens[2] = 303;
    p.hdr.crc32c = optane_page4k_checksum(&p);
    assert(optane_page4k_verify(&p));

    /* Flip 1 bit and verify corruption is caught */
    p.body.conts[0].tokens[2] ^= 1;
    assert(!optane_page4k_verify(&p));
    printf("[PASS] test_crc_and_page (sizeof(Page4K) = %zu)\n", sizeof(p));
}

static void test_ram_index(void) {
    optane_ram_index_t *idx = optane_ram_index_create(1024);
    assert(idx != NULL);
    for (uint32_t i = 1; i <= 500; i++) {
        assert(optane_ram_index_put(idx, (uint64_t)i * 2654435761ULL, i));
    }
    assert(optane_ram_index_count(idx) == 500);
    for (uint32_t i = 1; i <= 500; i++) {
        uint32_t pid = 0;
        assert(optane_ram_index_get(idx, (uint64_t)i * 2654435761ULL, &pid));
        assert(pid == i);
    }
    uint32_t missing = 0;
    assert(!optane_ram_index_get(idx, 999999999ULL, &missing));
    optane_ram_index_destroy(idx);
    printf("[PASS] test_ram_index (500 1-hop keys)\n");
}

static void test_backend_end_to_end(const char *label, optane_pagestore_t *store, bool expect_hot256) {
    assert(store != NULL);
    optane_ngram_engine_t *eng = optane_ngram_engine_create(store, 2048, 4);
    assert(eng != NULL);

    /* Simulated repeated code/config token sequence (n-gram order 4) */
    const int32_t corpus[] = {
        10, 20, 30, 40, 100, 101, 102, 103, 104, 105,
        10, 20, 30, 40, 100, 101, 102, 103, 104, 105,
        10, 20, 30, 40, 100, 101, 102, 103, 104, 105,
        10, 20, 30, 40, 999, 998
    };
    assert(optane_ngram_engine_ingest(eng, corpus, sizeof(corpus) / sizeof(corpus[0]), 6) == 0);
    assert(optane_ngram_engine_flush(eng) == 0);

    /* 1-token horizon prefetch for context [10, 20, 30, 40] */
    const int32_t ctx[] = {10, 20, 30, 40};
    assert(optane_ngram_engine_prefetch(eng, ctx, 4, 42) == 0);

    /* Native MTP proposes [100, 101, 555, 556] -> shared prefix [100, 101] deduplicated, novel [555, 556] merged */
    const int32_t mtp[] = {100, 101, 555, 556};
    optane_hybrid_draft_t draft;
    assert(optane_ngram_engine_propose_hybrid(eng, ctx, 4, mtp, 4, 2, &draft) == 0);

    assert(draft.used_hot256 == expect_hot256);
    assert(draft.ngram_hits == 3);
    assert(draft.count == 8); /* 6 Optane n-gram tokens + 2 novel MTP tokens */
    assert(draft.tokens[0] == 100 && draft.source[0] == 1);
    assert(draft.tokens[5] == 105 && draft.source[5] == 1);
    assert(draft.tokens[6] == 555 && draft.source[6] == 2);
    assert(draft.tokens[7] == 556 && draft.source[7] == 2);
    assert(draft.mtp_tokens_used == 2);

    /* Novel context with no n-gram hit falls back cleanly to MTP only */
    const int32_t novel_ctx[] = {700, 701, 702, 703};
    assert(optane_ngram_engine_propose_hybrid(eng, novel_ctx, 4, mtp, 4, 1, &draft) == 0);
    assert(draft.ngram_hits == 0);
    assert(draft.count == 4);
    assert(draft.mtp_tokens_used == 4);

    optane_ngram_engine_destroy(eng);
    store->ops->close(store);
    printf("[PASS] test_backend_end_to_end (%s, hot256=%d)\n", label, (int)expect_hot256);
}

static void bench_live_dax_engine(const char *dax_path) {
    /* 32,768 pages = 128 MiB (> 3x 36 MiB Xeon L3) to test real Optane-backed hybrid lookups */
    const uint32_t NUM_PAGES = 32768;
    optane_pagestore_t *store = optane_pmem_dax_open(dax_path, NUM_PAGES, true);
    assert(store != NULL);
    optane_ngram_engine_t *eng = optane_ngram_engine_create(store, 65536, 4);
    assert(eng != NULL);

    /* Populate 5,000 10-token sequences -> ~30,000 distinct 4-gram pages (~117 MiB on Optane) */
    const uint32_t NKEYS = 5000;
    for (uint32_t k = 0; k < NKEYS; k++) {
        int32_t seq[10] = {
            (int32_t)(k + 1), (int32_t)(k * 3 + 7), (int32_t)(k * 5 + 11), (int32_t)(k * 7 + 13),
            1000 + (int32_t)(k % 500), 2000, 3000, 4000, 5000, 6000
        };
        assert(optane_ngram_engine_ingest(eng, seq, 10, 6) == 0);
    }
    assert(optane_ngram_engine_flush(eng) == 0);

    const size_t OPS = 50000;
    uint64_t *lats = malloc(OPS * sizeof(uint64_t));
    assert(lats != NULL);
    const int32_t mtp[] = {9001, 9002};
    uint64_t rng = 0x123456789abcdef1ULL;
    size_t hits = 0;

    uint64_t t_all0 = ns_now();
    for (size_t i = 0; i < OPS; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t k = (uint32_t)(rng % NKEYS);
        int32_t ctx[4] = {
            (int32_t)(k + 1), (int32_t)(k * 3 + 7), (int32_t)(k * 5 + 11), (int32_t)(k * 7 + 13)
        };
        optane_hybrid_draft_t draft;
        uint64_t t0 = ns_now();
        optane_ngram_engine_propose_hybrid(eng, ctx, 4, mtp, 2, 1, &draft);
        uint64_t t1 = ns_now();
        lats[i] = t1 - t0;
        if (draft.ngram_hits > 0 && draft.used_hot256) hits++;
    }
    uint64_t t_all1 = ns_now();
    assert(hits == OPS);

    qsort(lats, OPS, sizeof(uint64_t), cmp_u64);
    double total_s = (double)(t_all1 - t_all0) / 1e9;
    printf("[BENCH] Live Engine End-to-End (RAM Index -> Optane DAX 256B Hot-Slot -> Hybrid MTP Merge)\n");
    printf("        %u queried prefixes across ~117 MiB Optane pages | %zu lookups in %.3f s\n",
           NKEYS, OPS, total_s);
    printf("        p50 = %.2f us | p99 = %.2f us | p99.9 = %.2f us | %.0f proposals/sec\n",
           (double)lats[(size_t)(OPS * 0.50)] / 1000.0,
           (double)lats[(size_t)(OPS * 0.99)] / 1000.0,
           (double)lats[(size_t)(OPS * 0.999)] / 1000.0,
           (double)OPS / total_s);

    free(lats);
    optane_ngram_engine_destroy(eng);
    store->ops->close(store);
    unlink(dax_path);
}

int main(int argc, char **argv) {
    test_crc_and_page();
    test_ram_index();

    const char *dax_tmp = "/tmp/optane_kv_mtp_test_dax.bin";
    const char *nvme_tmp = "/tmp/optane_kv_mtp_test_nvme.bin";
    unlink(dax_tmp);
    unlink(nvme_tmp);

    test_backend_end_to_end("pmem_dax", optane_pmem_dax_open(dax_tmp, 256, true), true);
    test_backend_end_to_end("nvme_block", optane_nvme_block_open(nvme_tmp, 256, 4, false, true), false);

    unlink(dax_tmp);
    unlink(nvme_tmp);

    if (argc >= 2) {
        bench_live_dax_engine(argv[1]);
    }
    printf("ALL TESTS PASSED\n");
    return 0;
}
