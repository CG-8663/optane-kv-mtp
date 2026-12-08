#define _GNU_SOURCE
#include "engine.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

/*
 * Backend A: Intel Optane PMem 200 DAX (mmap + clwb/sfence + async batched 4 KiB writer).
 * On x86_64 with CLWB, flushes directly to Optane ADR persistence domain.
 * Falls back cleanly to msync on non-x86 platforms for portable CI testing.
 */

#define APPEND_RING_CAP 256U

typedef struct append_item {
    uint32_t        page_id;
    optane_page4k_t page;
} append_item_t;

typedef struct pmem_dax_ctx {
    int             fd;
    uint8_t        *base;
    size_t          map_bytes;
    uint32_t        max_pages;
    uint32_t        prefetched_page_id;
    uint64_t        prefetched_tag;

    /* Dedicated async batched 4 KiB append queue */
    pthread_mutex_t mu;
    pthread_cond_t  cv_not_empty;
    pthread_cond_t  cv_empty;
    pthread_t       writer_thread;
    bool            stop;
    append_item_t   ring[APPEND_RING_CAP];
    uint32_t        head;
    uint32_t        tail;
    uint32_t        pending;
} pmem_dax_ctx_t;

static inline void persist_range(void *addr, size_t len) {
#if defined(__x86_64__) && defined(__CLWB__)
    uint8_t *p = (uint8_t *)addr;
    for (size_t off = 0; off < len; off += 64) {
        __asm__ __volatile__("clwb (%0)" :: "r"(p + off) : "memory");
    }
    _mm_sfence();
#elif defined(__x86_64__) && defined(__CLFLUSHOPT__)
    uint8_t *p = (uint8_t *)addr;
    for (size_t off = 0; off < len; off += 64) {
        _mm_clflushopt(p + off);
    }
    _mm_sfence();
#elif defined(__x86_64__)
    uint8_t *p = (uint8_t *)addr;
    for (size_t off = 0; off < len; off += 64) {
        _mm_clflush(p + off);
    }
    _mm_sfence();
#else
    (void)msync(addr, len, MS_SYNC);
#endif
}

static void *dax_writer_loop(void *arg) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (ctx->pending == 0 && !ctx->stop) {
            pthread_cond_wait(&ctx->cv_not_empty, &ctx->mu);
        }
        if (ctx->pending == 0 && ctx->stop) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        /* Pop one 4 KiB page under lock, copy & persist outside lock */
        append_item_t item = ctx->ring[ctx->head];
        ctx->head = (ctx->head + 1) % APPEND_RING_CAP;
        pthread_mutex_unlock(&ctx->mu);

        if (item.page_id < ctx->max_pages) {
            uint8_t *dst = ctx->base + (size_t)item.page_id * OPTANE_PAGE_SIZE;
            memcpy(dst, &item.page, OPTANE_PAGE_SIZE);
            persist_range(dst, OPTANE_PAGE_SIZE);
        }

        pthread_mutex_lock(&ctx->mu);
        ctx->pending--;
        if (ctx->pending == 0) {
            pthread_cond_broadcast(&ctx->cv_empty);
        }
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}

static int dax_read_page(optane_pagestore_t *store, uint32_t page_id, optane_page4k_t *out) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages || !out) return -EINVAL;
    memcpy(out, ctx->base + (size_t)page_id * OPTANE_PAGE_SIZE, OPTANE_PAGE_SIZE);
    return 0;
}

static int dax_read_hot256(optane_pagestore_t *store, uint32_t page_id, void *out256) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages || !out256) return -EINVAL;
    memcpy(out256, ctx->base + (size_t)page_id * OPTANE_PAGE_SIZE, OPTANE_HOT_SLOT_SIZE);
    return 0;
}

static int dax_prefetch_submit(optane_pagestore_t *store, uint32_t page_id, uint64_t req_tag) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages) return -EINVAL;
    const uint8_t *src = ctx->base + (size_t)page_id * OPTANE_PAGE_SIZE;
    /* Hardware prefetch hot 256 B (4 cache lines) into L1/L2 during GPU step t */
    __builtin_prefetch(src, 0, 3);
    __builtin_prefetch(src + 64, 0, 3);
    __builtin_prefetch(src + 128, 0, 3);
    __builtin_prefetch(src + 192, 0, 3);
    ctx->prefetched_page_id = page_id;
    ctx->prefetched_tag = req_tag;
    return 0;
}

static int dax_prefetch_poll(optane_pagestore_t *store, uint64_t req_tag, optane_page4k_t *out) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (ctx->prefetched_tag != req_tag) return -ENOENT;
    return dax_read_page(store, ctx->prefetched_page_id, out);
}

static int dax_append_enqueue(optane_pagestore_t *store, uint32_t page_id, const optane_page4k_t *page) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages || !page) return -EINVAL;
    pthread_mutex_lock(&ctx->mu);
    while (ctx->pending >= APPEND_RING_CAP) {
        pthread_cond_wait(&ctx->cv_empty, &ctx->mu);
    }
    ctx->ring[ctx->tail].page_id = page_id;
    ctx->ring[ctx->tail].page = *page;
    ctx->tail = (ctx->tail + 1) % APPEND_RING_CAP;
    ctx->pending++;
    pthread_cond_signal(&ctx->cv_not_empty);
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

static int dax_append_flush(optane_pagestore_t *store) {
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    pthread_mutex_lock(&ctx->mu);
    while (ctx->pending > 0) {
        pthread_cond_wait(&ctx->cv_empty, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

static void dax_close(optane_pagestore_t *store) {
    if (!store) return;
    pmem_dax_ctx_t *ctx = (pmem_dax_ctx_t *)store->ctx;
    if (ctx) {
        dax_append_flush(store);
        pthread_mutex_lock(&ctx->mu);
        ctx->stop = true;
        pthread_cond_broadcast(&ctx->cv_not_empty);
        pthread_mutex_unlock(&ctx->mu);
        pthread_join(ctx->writer_thread, NULL);
        pthread_mutex_destroy(&ctx->mu);
        pthread_cond_destroy(&ctx->cv_not_empty);
        pthread_cond_destroy(&ctx->cv_empty);
        if (ctx->base && ctx->base != MAP_FAILED) munmap(ctx->base, ctx->map_bytes);
        if (ctx->fd >= 0) close(ctx->fd);
        free(ctx);
    }
    free(store);
}

static const optane_pagestore_ops_t g_dax_ops = {
    .kind            = OPTANE_BACKEND_PMEM_DAX,
    .read_page       = dax_read_page,
    .read_hot256     = dax_read_hot256,
    .prefetch_submit = dax_prefetch_submit,
    .prefetch_poll   = dax_prefetch_poll,
    .append_enqueue  = dax_append_enqueue,
    .append_flush    = dax_append_flush,
    .close           = dax_close,
};

optane_pagestore_t *optane_pmem_dax_open(const char *path, uint32_t max_pages, bool create_if_missing) {
    if (!path || max_pages == 0) return NULL;
    int flags = O_RDWR | (create_if_missing ? O_CREAT : 0);
    int fd = open(path, flags, 0600);
    if (fd < 0) return NULL;

    size_t map_bytes = (size_t)max_pages * OPTANE_PAGE_SIZE;
    if (ftruncate(fd, (off_t)map_bytes) != 0) {
        close(fd);
        return NULL;
    }

    uint8_t *base = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return NULL;
    }

    pmem_dax_ctx_t *ctx = calloc(1, sizeof(*ctx));
    optane_pagestore_t *store = calloc(1, sizeof(*store));
    if (!ctx || !store) {
        munmap(base, map_bytes);
        close(fd);
        free(ctx);
        free(store);
        return NULL;
    }

    ctx->fd = fd;
    ctx->base = base;
    ctx->map_bytes = map_bytes;
    ctx->max_pages = max_pages;
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_not_empty, NULL);
    pthread_cond_init(&ctx->cv_empty, NULL);
    pthread_create(&ctx->writer_thread, NULL, dax_writer_loop, ctx);

    store->ops = &g_dax_ops;
    store->ctx = ctx;
    store->max_pages = max_pages;
    store->qd_cap = 0;
    return store;
}
