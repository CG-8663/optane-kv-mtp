#define _GNU_SOURCE
#include "engine.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef HAVE_LIBURING
#include <liburing.h>
#endif

/*
 * Backend B: Optane NVMe / U.2 block backend (O_DIRECT + optional io_uring QD 1-4).
 * Uses a dedicated background append thread so 4 KiB writes never contend with hot reads.
 */

#define NVME_RING_CAP 256U

typedef struct nvme_append_item {
    uint32_t        page_id;
    optane_page4k_t page;
} nvme_append_item_t;

typedef struct nvme_ctx {
    int               fd;
    uint32_t          max_pages;
    uint32_t          qd_cap;
    void             *aligned_read_buf;
    void             *aligned_write_buf;
#ifdef HAVE_LIBURING
    struct io_uring   read_ring;
    bool              uring_ready;
#endif
    uint32_t          prefetched_page_id;
    uint64_t          prefetched_tag;
    bool              prefetch_inflight;

    pthread_mutex_t   mu;
    pthread_cond_t    cv_not_empty;
    pthread_cond_t    cv_empty;
    pthread_t         writer_thread;
    bool              stop;
    nvme_append_item_t ring[NVME_RING_CAP];
    uint32_t          head;
    uint32_t          tail;
    uint32_t          pending;
} nvme_ctx_t;

static void *nvme_writer_loop(void *arg) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (ctx->pending == 0 && !ctx->stop) {
            pthread_cond_wait(&ctx->cv_not_empty, &ctx->mu);
        }
        if (ctx->pending == 0 && ctx->stop) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        nvme_append_item_t item = ctx->ring[ctx->head];
        ctx->head = (ctx->head + 1) % NVME_RING_CAP;
        pthread_mutex_unlock(&ctx->mu);

        if (item.page_id < ctx->max_pages) {
            memcpy(ctx->aligned_write_buf, &item.page, OPTANE_PAGE_SIZE);
            off_t off = (off_t)((size_t)item.page_id * OPTANE_PAGE_SIZE);
            ssize_t r = pwrite(ctx->fd, ctx->aligned_write_buf, OPTANE_PAGE_SIZE, off);
            (void)r;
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

static int nvme_read_page(optane_pagestore_t *store, uint32_t page_id, optane_page4k_t *out) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages || !out) return -EINVAL;
    off_t off = (off_t)((size_t)page_id * OPTANE_PAGE_SIZE);
#ifdef HAVE_LIBURING
    if (ctx->uring_ready) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ctx->read_ring);
        if (sqe) {
            io_uring_prep_read(sqe, ctx->fd, ctx->aligned_read_buf, OPTANE_PAGE_SIZE, (uint64_t)off);
            io_uring_submit(&ctx->read_ring);
            struct io_uring_cqe *cqe = NULL;
            if (io_uring_wait_cqe(&ctx->read_ring, &cqe) == 0) {
                int res = cqe->res;
                io_uring_cqe_seen(&ctx->read_ring, cqe);
                if (res == (int)OPTANE_PAGE_SIZE) {
                    memcpy(out, ctx->aligned_read_buf, OPTANE_PAGE_SIZE);
                    return 0;
                }
                return res < 0 ? res : -EIO;
            }
        }
    }
#endif
    ssize_t r = pread(ctx->fd, ctx->aligned_read_buf, OPTANE_PAGE_SIZE, off);
    if (r != (ssize_t)OPTANE_PAGE_SIZE) return (r < 0) ? -errno : -EIO;
    memcpy(out, ctx->aligned_read_buf, OPTANE_PAGE_SIZE);
    return 0;
}

/* NVMe minimum quantum is 4 KiB, so hot256 reads the full aligned page and slices bytes 0..255. */
static int nvme_read_hot256(optane_pagestore_t *store, uint32_t page_id, void *out256) {
    optane_page4k_t tmp;
    int rc = nvme_read_page(store, page_id, &tmp);
    if (rc != 0) return rc;
    memcpy(out256, &tmp, OPTANE_HOT_SLOT_SIZE);
    return 0;
}

static int nvme_prefetch_submit(optane_pagestore_t *store, uint32_t page_id, uint64_t req_tag) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages) return -EINVAL;
    ctx->prefetched_page_id = page_id;
    ctx->prefetched_tag = req_tag;
    ctx->prefetch_inflight = true;
#ifdef HAVE_LIBURING
    if (ctx->uring_ready) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&ctx->read_ring);
        if (sqe) {
            off_t off = (off_t)((size_t)page_id * OPTANE_PAGE_SIZE);
            io_uring_prep_read(sqe, ctx->fd, ctx->aligned_read_buf, OPTANE_PAGE_SIZE, (uint64_t)off);
            io_uring_sqe_set_data64(sqe, req_tag);
            io_uring_submit(&ctx->read_ring);
            return 0;
        }
    }
#endif
    return 0;
}

static int nvme_prefetch_poll(optane_pagestore_t *store, uint64_t req_tag, optane_page4k_t *out) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    if (!ctx->prefetch_inflight || ctx->prefetched_tag != req_tag) return -ENOENT;
    ctx->prefetch_inflight = false;
#ifdef HAVE_LIBURING
    if (ctx->uring_ready) {
        struct io_uring_cqe *cqe = NULL;
        if (io_uring_wait_cqe(&ctx->read_ring, &cqe) == 0) {
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->read_ring, cqe);
            if (res == (int)OPTANE_PAGE_SIZE) {
                memcpy(out, ctx->aligned_read_buf, OPTANE_PAGE_SIZE);
                return 0;
            }
            return res < 0 ? res : -EIO;
        }
    }
#endif
    return nvme_read_page(store, ctx->prefetched_page_id, out);
}

static int nvme_append_enqueue(optane_pagestore_t *store, uint32_t page_id, const optane_page4k_t *page) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    if (page_id >= ctx->max_pages || !page) return -EINVAL;
    pthread_mutex_lock(&ctx->mu);
    while (ctx->pending >= NVME_RING_CAP) {
        pthread_cond_wait(&ctx->cv_empty, &ctx->mu);
    }
    ctx->ring[ctx->tail].page_id = page_id;
    ctx->ring[ctx->tail].page = *page;
    ctx->tail = (ctx->tail + 1) % NVME_RING_CAP;
    ctx->pending++;
    pthread_cond_signal(&ctx->cv_not_empty);
    pthread_mutex_unlock(&ctx->mu);
    return 0;
}

static int nvme_append_flush(optane_pagestore_t *store) {
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    pthread_mutex_lock(&ctx->mu);
    while (ctx->pending > 0) {
        pthread_cond_wait(&ctx->cv_empty, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);
    return fsync(ctx->fd) == 0 ? 0 : -errno;
}

static void nvme_close(optane_pagestore_t *store) {
    if (!store) return;
    nvme_ctx_t *ctx = (nvme_ctx_t *)store->ctx;
    if (ctx) {
        nvme_append_flush(store);
        pthread_mutex_lock(&ctx->mu);
        ctx->stop = true;
        pthread_cond_broadcast(&ctx->cv_not_empty);
        pthread_mutex_unlock(&ctx->mu);
        pthread_join(ctx->writer_thread, NULL);
        pthread_mutex_destroy(&ctx->mu);
        pthread_cond_destroy(&ctx->cv_not_empty);
        pthread_cond_destroy(&ctx->cv_empty);
#ifdef HAVE_LIBURING
        if (ctx->uring_ready) io_uring_queue_exit(&ctx->read_ring);
#endif
        free(ctx->aligned_read_buf);
        free(ctx->aligned_write_buf);
        if (ctx->fd >= 0) close(ctx->fd);
        free(ctx);
    }
    free(store);
}

static const optane_pagestore_ops_t g_nvme_ops = {
    .kind            = OPTANE_BACKEND_NVME_URING,
    .read_page       = nvme_read_page,
    .read_hot256     = nvme_read_hot256,
    .prefetch_submit = nvme_prefetch_submit,
    .prefetch_poll   = nvme_prefetch_poll,
    .append_enqueue  = nvme_append_enqueue,
    .append_flush    = nvme_append_flush,
    .close           = nvme_close,
};

optane_pagestore_t *optane_nvme_block_open(const char *path, uint32_t max_pages, uint32_t qd_cap,
                                           bool use_odirect, bool create_if_missing) {
    if (!path || max_pages == 0) return NULL;
    if (qd_cap == 0 || qd_cap > 4) qd_cap = 4; /* Strictly cap to QD 1..4 Optane sweet spot */

    int flags = O_RDWR | (create_if_missing ? O_CREAT : 0);
#ifdef O_DIRECT
    if (use_odirect) flags |= O_DIRECT;
#else
    (void)use_odirect;
#endif
    int fd = open(path, flags, 0600);
    if (fd < 0) return NULL;

    size_t total_bytes = (size_t)max_pages * OPTANE_PAGE_SIZE;
    if (ftruncate(fd, (off_t)total_bytes) != 0) {
        close(fd);
        return NULL;
    }

    nvme_ctx_t *ctx = calloc(1, sizeof(*ctx));
    optane_pagestore_t *store = calloc(1, sizeof(*store));
    if (!ctx || !store) {
        close(fd);
        free(ctx);
        free(store);
        return NULL;
    }
    if (posix_memalign(&ctx->aligned_read_buf, OPTANE_PAGE_SIZE, OPTANE_PAGE_SIZE) != 0 ||
        posix_memalign(&ctx->aligned_write_buf, OPTANE_PAGE_SIZE, OPTANE_PAGE_SIZE) != 0) {
        free(ctx->aligned_read_buf);
        free(ctx->aligned_write_buf);
        close(fd);
        free(ctx);
        free(store);
        return NULL;
    }

    ctx->fd = fd;
    ctx->max_pages = max_pages;
    ctx->qd_cap = qd_cap;
#ifdef HAVE_LIBURING
    if (io_uring_queue_init(qd_cap * 2, &ctx->read_ring, 0) == 0) {
        ctx->uring_ready = true;
    }
#endif
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_not_empty, NULL);
    pthread_cond_init(&ctx->cv_empty, NULL);
    pthread_create(&ctx->writer_thread, NULL, nvme_writer_loop, ctx);

    store->ops = &g_nvme_ops;
    store->ctx = ctx;
    store->max_pages = max_pages;
    store->qd_cap = qd_cap;
    return store;
}
