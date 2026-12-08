#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Wear-safe NVMe / Optane U.2 KV-cache benchmark (O_DIRECT).
 * Total drive writes are strictly capped at ~2.10 GiB (2 GiB init + 104 MiB
 * bounded random write pass). All read sweeps perform 0 writes.
 *
 * Covers QD1, QD4 (Optane U.2/NVMe sweet spot), QD8, and QD16.
 */

static inline uint64_t ns_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

static void print_lat(const char *label, uint64_t *lats, size_t n, size_t block_bytes, double total_s) {
    qsort(lats, n, sizeof(uint64_t), cmp_u64);
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) sum += lats[i];
    double avg_us  = (double)sum / (double)n / 1000.0;
    double p50_us  = (double)lats[(size_t)(n * 0.50)] / 1000.0;
    double p99_us  = (double)lats[(size_t)(n * 0.99)] / 1000.0;
    double p999_us = (double)lats[(size_t)(n * 0.999)] / 1000.0;
    double iops    = (double)n / total_s;
    double mbps    = ((double)n * (double)block_bytes) / (1024.0 * 1024.0) / total_s;
    printf("%-34s | avg %7.2f us | p50 %7.2f us | p99 %7.2f us | p99.9 %7.2f us | %9.0f IOPS | %7.1f MiB/s\n",
           label, avg_us, p50_us, p99_us, p999_us, iops, mbps);
}

typedef struct {
    int fd;
    size_t total_bytes;
    size_t bs;
    size_t ops;
    int is_write;
    uint64_t seed;
    uint64_t *lats;
} rand_arg_t;

static void *rand_worker(void *arg) {
    rand_arg_t *a = (rand_arg_t *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, a->bs) != 0) { perror("memalign"); exit(1); }
    memset(buf, 0x3c, a->bs);
    size_t nblocks = a->total_bytes / a->bs;
    uint64_t rng = a->seed;
    for (size_t i = 0; i < a->ops; i++) {
        off_t off = (off_t)((xorshift64(&rng) % nblocks) * a->bs);
        uint64_t t0 = ns_now();
        ssize_t r = a->is_write ? pwrite(a->fd, buf, a->bs, off) : pread(a->fd, buf, a->bs, off);
        uint64_t t1 = ns_now();
        if (r != (ssize_t)a->bs) { perror(a->is_write ? "pwrite" : "pread"); exit(1); }
        a->lats[i] = t1 - t0;
    }
    free(buf);
    return NULL;
}

static void bench_rand_mt(const char *label, int fd, size_t total_bytes, size_t bs, size_t ops_per_t, int threads, int is_write) {
    pthread_t th[32];
    rand_arg_t args[32];
    size_t total_ops = ops_per_t * (size_t)threads;
    uint64_t *all_lats = malloc(total_ops * sizeof(uint64_t));
    uint64_t t0 = ns_now();
    for (int i = 0; i < threads; i++) {
        args[i].fd = fd;
        args[i].total_bytes = total_bytes;
        args[i].bs = bs;
        args[i].ops = ops_per_t;
        args[i].is_write = is_write;
        args[i].seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(i + 1) * 0xbf58476d1ce4e5b9ULL ^ bs;
        args[i].lats = all_lats + (size_t)i * ops_per_t;
        pthread_create(&th[i], NULL, rand_worker, &args[i]);
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    uint64_t t1 = ns_now();
    print_lat(label, all_lats, total_ops, bs, (double)(t1 - t0) / 1e9);
    free(all_lats);
}

typedef struct {
    int fd;
    size_t offset;
    size_t chunk_bytes;
    size_t bs;
} seq_arg_t;

static void *seq_read_worker(void *arg) {
    seq_arg_t *a = (seq_arg_t *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, a->bs) != 0) { perror("memalign"); exit(1); }
    for (size_t off = 0; off < a->chunk_bytes; off += a->bs) {
        ssize_t r = pread(a->fd, buf, a->bs, (off_t)(a->offset + off));
        if (r != (ssize_t)a->bs) { perror("seq pread"); exit(1); }
    }
    free(buf);
    return NULL;
}

static void bench_seq_read(const char *label, int fd, size_t total_bytes, int threads) {
    pthread_t th[16];
    seq_arg_t args[16];
    const size_t bs = 1024 * 1024;
    size_t chunk = (total_bytes / (size_t)threads) & ~(bs - 1);
    uint64_t t0 = ns_now();
    for (int i = 0; i < threads; i++) {
        args[i].fd = fd;
        args[i].offset = (size_t)i * chunk;
        args[i].chunk_bytes = chunk;
        args[i].bs = bs;
        pthread_create(&th[i], NULL, seq_read_worker, &args[i]);
    }
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    uint64_t t1 = ns_now();
    double sec = (double)(t1 - t0) / 1e9;
    double gbps = ((double)(chunk * (size_t)threads) / (1024.0 * 1024.0 * 1024.0)) / sec;
    printf("%-34s | %6.2f GiB/s (%d thread%s, %.2f GiB in %.3f s)\n",
           label, gbps, threads, threads == 1 ? "" : "s",
           (double)(chunk * (size_t)threads) / (1024.0 * 1024.0 * 1024.0), sec);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <nvme-file-path> [size-gib]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    size_t size_gib = (argc >= 3) ? (size_t)strtoull(argv[2], NULL, 10) : 2ULL;
    if (size_gib < 1) size_gib = 1;
    const size_t SIZE = size_gib * 1024ULL * 1024ULL * 1024ULL;
    const size_t INIT_BS = 4ULL * 1024 * 1024;

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (fd < 0) { perror("open O_DIRECT"); return 1; }

    void *wbuf = NULL;
    if (posix_memalign(&wbuf, 4096, INIT_BS) != 0) { perror("memalign"); return 1; }
    uint64_t *wp = (uint64_t *)wbuf;
    for (size_t i = 0; i < INIT_BS / 8; i++) wp[i] = 0x55aa123456789abcULL ^ i;

    uint64_t t0 = ns_now();
    for (size_t off = 0; off < SIZE; off += INIT_BS) {
        ssize_t r = pwrite(fd, wbuf, INIT_BS, (off_t)off);
        if (r != (ssize_t)INIT_BS) { perror("init pwrite"); return 1; }
    }
    fsync(fd);
    uint64_t t1 = ns_now();
    free(wbuf);
    double init_s = (double)(t1 - t0) / 1e9;
    printf("%-34s | %6.2f GiB/s (1T init %.2f GiB + fsync in %.3f s)\n",
           "NVMe Seq Write (Init)", (double)size_gib / init_s, (double)size_gib, init_s);

    printf("\n=== 1. STREAMING READ BANDWIDTH (O_DIRECT, 0 WRITES) ===\n");
    bench_seq_read("NVMe Seq Read (1T)", fd, SIZE, 1);
    bench_seq_read("NVMe Seq Read (4T)", fd, SIZE, 4);
    bench_seq_read("NVMe Seq Read (8T)", fd, SIZE, 8);

    printf("\n=== 2. KV-CACHE RANDOM READ (O_DIRECT, 0 WRITES) ===\n");
    bench_rand_mt("NVMe 4 KiB Rand Read (1T QD1)", fd, SIZE, 4096, 50000, 1, 0);
    bench_rand_mt("NVMe 4 KiB Rand Read (4T QD4)", fd, SIZE, 4096, 30000, 4, 0);
    bench_rand_mt("NVMe 4 KiB Rand Read (8T QD8)", fd, SIZE, 4096, 25000, 8, 0);
    bench_rand_mt("NVMe 4 KiB Rand Read (16T QD16)", fd, SIZE, 4096, 20000, 16, 0);
    bench_rand_mt("NVMe 64 KiB Rand Read (1T QD1)", fd, SIZE, 65536, 20000, 1, 0);
    bench_rand_mt("NVMe 64 KiB Rand Read (8T QD8)", fd, SIZE, 65536, 10000, 8, 0);

    printf("\n=== 3. BOUNDED RANDOM WRITE LATENCY (O_DIRECT, <= 104 MiB WRITTEN) ===\n");
    bench_rand_mt("NVMe 4 KiB Rand Write (1T QD1)", fd, SIZE, 4096, 10000, 1, 1);
    bench_rand_mt("NVMe 64 KiB Rand Write (1T QD1)", fd, SIZE, 65536, 1000, 1, 1);

    close(fd);
    return 0;
}
