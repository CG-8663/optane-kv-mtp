#ifndef OPTANE_KV_MTP_PAGE4K_H
#define OPTANE_KV_MTP_PAGE4K_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPTANE_PAGE_SIZE      4096U
#define OPTANE_HOT_SLOT_SIZE  256U
#define OPTANE_PAGE_MAGIC     0x4F504B56U /* "OPKV" */
#define OPTANE_PAGE_VERSION   1U
#define OPTANE_PAGE_NONE      0xFFFFFFFFU

typedef enum optane_page_type {
    OPTANE_PAGE_NGRAM = 1,
    OPTANE_PAGE_KV    = 2
} optane_page_type_t;

typedef enum optane_backend_kind {
    OPTANE_BACKEND_PMEM_DAX   = 1, /* ext4 -o dax / devdax mmap + clwb/sfence */
    OPTANE_BACKEND_PMEM_NUMA  = 2, /* daxctl system-ram CPU-less NUMA node    */
    OPTANE_BACKEND_NVME_URING = 3  /* Optane NVMe/U.2 O_DIRECT + io_uring     */
} optane_backend_kind_t;

/*
 * Cache-line-0 header (exact 64 bytes).
 */
typedef struct optane_page4k_hdr {
    uint32_t magic;        /* OPTANE_PAGE_MAGIC                          */
    uint16_t version;      /* OPTANE_PAGE_VERSION                        */
    uint8_t  page_type;    /* optane_page_type_t                         */
    uint8_t  flags;        /* bit 0: has_overflow, bit 1: hot_sorted     */
    uint32_t entry_count;  /* number of valid entries in payload         */
    uint32_t crc32c;       /* checksum over header (crc=0) + payload     */
    uint64_t ngram_hash;   /* 64-bit lookup key                          */
    uint32_t next_page_id; /* overflow chain or OPTANE_PAGE_NONE         */
    uint32_t epoch;        /* logical clock for LRU / eviction           */
    uint64_t reserved[4];  /* pad to exact 64 bytes                      */
} optane_page4k_hdr_t;

/*
 * Fixed 64-byte continuation record:
 *   - 3 hot records fit in cache lines 1..3 (bytes 64..255) for 256 B DAX fast-path.
 *   - 63 total records fit in one 4 KiB page (64 + 63*64 = 4096 bytes).
 */
#define OPTANE_CONT_MAX_TOKENS 12U
#define OPTANE_PAGE_MAX_CONTS  63U

typedef struct optane_cont_entry {
    uint32_t hit_count;
    uint32_t last_epoch;
    uint16_t token_len;    /* <= OPTANE_CONT_MAX_TOKENS */
    uint16_t confidence;   /* fixed-point 0..65535      */
    uint32_t reserved;
    int32_t  tokens[OPTANE_CONT_MAX_TOKENS];
} optane_cont_entry_t;

typedef struct optane_page4k {
    optane_page4k_hdr_t hdr;
    union {
        optane_cont_entry_t conts[OPTANE_PAGE_MAX_CONTS];
        uint8_t             kv_bytes[OPTANE_PAGE_SIZE - sizeof(optane_page4k_hdr_t)];
    } body;
} optane_page4k_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(optane_page4k_hdr_t) == 64, "header must be 64 bytes");
_Static_assert(sizeof(optane_cont_entry_t) == 64, "continuation entry must be 64 bytes");
_Static_assert(sizeof(optane_page4k_t) == OPTANE_PAGE_SIZE, "page must be 4096 bytes");
#elif defined(__cplusplus)
static_assert(sizeof(optane_page4k_hdr_t) == 64, "header must be 64 bytes");
static_assert(sizeof(optane_cont_entry_t) == 64, "continuation entry must be 64 bytes");
static_assert(sizeof(optane_page4k_t) == OPTANE_PAGE_SIZE, "page must be 4096 bytes");
#endif

/*
 * Pluggable PageStore backend interface shared by pmem_dax and nvme_uring.
 */
typedef struct optane_pagestore optane_pagestore_t;

typedef struct optane_pagestore_ops {
    optane_backend_kind_t kind;

    /* Synchronous 4 KiB page read (zero-copy memcpy/load on DAX; QD1 io_uring on NVMe). */
    int (*read_page)(optane_pagestore_t *store, uint32_t page_id, optane_page4k_t *out);

    /* Optional 256-byte hot-slot read (PMem DAX fast path; falls back to 4 KiB on NVMe). */
    int (*read_hot256)(optane_pagestore_t *store, uint32_t page_id, void *out256);

    /* 1-token horizon async prefetch: submit lookup for step t+1 at start of step t. */
    int (*prefetch_submit)(optane_pagestore_t *store, uint32_t page_id, uint64_t req_tag);
    int (*prefetch_poll)(optane_pagestore_t *store, uint64_t req_tag, optane_page4k_t *out);

    /* Async batched 4 KiB append queue (separate from hot read path). */
    int (*append_enqueue)(optane_pagestore_t *store, uint32_t page_id, const optane_page4k_t *page);
    int (*append_flush)(optane_pagestore_t *store);

    void (*close)(optane_pagestore_t *store);
} optane_pagestore_ops_t;

struct optane_pagestore {
    const optane_pagestore_ops_t *ops;
    void                         *ctx;
    uint32_t                      max_pages;
    uint32_t                      qd_cap; /* 1..4 on NVMe/U.2; 0 (queue-less) on PMem DAX */
};

#ifdef __cplusplus
}
#endif

#endif /* OPTANE_KV_MTP_PAGE4K_H */
