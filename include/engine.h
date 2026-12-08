#ifndef OPTANE_KV_MTP_ENGINE_H
#define OPTANE_KV_MTP_ENGINE_H

#include "page4k.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------- CRC32C -------- */
uint32_t optane_crc32c(const void *data, size_t len);
uint32_t optane_page4k_checksum(const optane_page4k_t *page);
bool     optane_page4k_verify(const optane_page4k_t *page);
uint64_t optane_hash_tokens(const int32_t *tokens, size_t n);

/* -------- Compact In-RAM Hash Index (16 B/slot, 1-hop) -------- */
typedef struct optane_ram_index optane_ram_index_t;

optane_ram_index_t *optane_ram_index_create(size_t capacity_pow2);
void                optane_ram_index_destroy(optane_ram_index_t *idx);
bool                optane_ram_index_put(optane_ram_index_t *idx, uint64_t key, uint32_t page_id);
bool                optane_ram_index_get(const optane_ram_index_t *idx, uint64_t key, uint32_t *out_page_id);
size_t              optane_ram_index_count(const optane_ram_index_t *idx);

/* -------- Dual Pluggable PageStore Backends -------- */
optane_pagestore_t *optane_pmem_dax_open(const char *path, uint32_t max_pages, bool create_if_missing);
optane_pagestore_t *optane_nvme_block_open(const char *path, uint32_t max_pages, uint32_t qd_cap,
                                           bool use_odirect, bool create_if_missing);

/* -------- Hybrid N-Gram + Native MTP Speculative Draft Engine -------- */
#define OPTANE_MAX_DRAFT_TOKENS 32U

typedef struct optane_hybrid_draft {
    int32_t  tokens[OPTANE_MAX_DRAFT_TOKENS];
    uint8_t  source[OPTANE_MAX_DRAFT_TOKENS]; /* 1 = Optane n-gram, 2 = native MTP */
    uint32_t count;
    uint32_t ngram_hits;
    uint32_t mtp_tokens_used;
    bool     used_hot256;
} optane_hybrid_draft_t;

typedef struct optane_ngram_engine optane_ngram_engine_t;

optane_ngram_engine_t *optane_ngram_engine_create(optane_pagestore_t *store,
                                                  size_t index_capacity_pow2,
                                                  uint32_t ngram_order);
void optane_ngram_engine_destroy(optane_ngram_engine_t *eng);

/* Ingest a token sequence into 4 KiB continuation pages via the async batched append queue. */
int optane_ngram_engine_ingest(optane_ngram_engine_t *eng,
                               const int32_t *tokens,
                               size_t len,
                               uint32_t cont_len);

/* Flush pending async batched 4 KiB page writes to storage. */
int optane_ngram_engine_flush(optane_ngram_engine_t *eng);

/* 1-token horizon prefetcher: submit lookup for step t+1 at start of step t. */
int optane_ngram_engine_prefetch(optane_ngram_engine_t *eng,
                                 const int32_t *ctx_tokens,
                                 size_t ctx_len,
                                 uint64_t req_tag);

/* Merge Optane n-gram continuation with native MTP tokens into one verification draft. */
int optane_ngram_engine_propose_hybrid(optane_ngram_engine_t *eng,
                                       const int32_t *ctx_tokens,
                                       size_t ctx_len,
                                       const int32_t *mtp_draft,
                                       size_t mtp_len,
                                       uint32_t min_hits,
                                       optane_hybrid_draft_t *out);

#ifdef __cplusplus
}
#endif

#endif /* OPTANE_KV_MTP_ENGINE_H */
