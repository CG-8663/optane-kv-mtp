#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Portable Intel Optane PMem 200 DAX + O_DIRECT benchmark.
 * Run pinned to the NUMA node owning the PMem namespace:
 *   numactl --cpunodebind=0 --membind=0 ./optane_dax_bench /mnt/pmem0/.kvbench.bin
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

static volatile uint64_t g_sink = 0;

static void bench_ptr_chase(const char *label, void *base, size_t region_bytes, size_t steps) {
    size_t n = region_bytes / 64;
    uint32_t *perm = malloc(n * sizeof(uint32_t));
    if (!perm) { perror("malloc perm"); exit(1); }
    for (size_t i = 0; i < n; i++) perm[i] = (uint32_t)i;
    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(xorshift64(&rng) % i);
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    uint8_t *p = (uint8_t *)base;
    for (size_t i = 0; i < n; i++) {
        *(uint64_t *)(p + i * 64ULL) = (uint64_t)perm[i] * 64ULL;
    }
    for (size_t off = 0; off < region_bytes; off += 64) {
        _mm_clflushopt(p + off);
    }
    _mm_sfence();
    free(perm);

    uint64_t idx = 0;
    uint64_t t0 = ns_now();
    for (size_t i = 0; i < steps; i++) {
        idx = *(volatile uint64_t *)(p + idx);
    }
    uint64_t t1 = ns_now();
    g_sink ^= idx;
    printf("%-34s | %6.1f ns/access (%zu random 64B hops across %zu MiB)\n",
           label, (double)(t1 - t0) / (double)steps, steps, region_bytes / (1024 * 1024));
}

static void bench_mmap_rand_read(const char *label, uint8_t *base, size_t total_bytes, size_t bs, size_t ops) {
    uint64_t *lats = malloc(ops * sizeof(uint64_t));
    size_t nblocks = total_bytes / bs;
    uint64_t rng = 0xdeadbeefcafebabeULL ^ bs;
    uint64_t acc = 0;
    uint64_t t_start = ns_now();
    for (size_t i = 0; i < ops; i++) {
        size_t blk = (size_t)(xorshift64(&rng) % nblocks);
        const uint8_t *ptr = base + blk * bs;
        uint64_t t0 = ns_now();
        uint64_t s = 0;
        for (size_t off = 0; off < bs; off += 64) {
            s += *(const uint64_t *)(ptr + off);
        }
        uint64_t t1 = ns_now();
        acc += s;
        lats[i] = t1 - t0;
    }
    uint64_t t_end = ns_now();
    g_sink ^= acc;
    print_lat(label, lats, ops, bs, (double)(t_end - t_start) / 1e9);
    free(lats);
}

static void bench_mmap_rand_write(const char *label, uint8_t *base, size_t total_bytes, size_t bs, size_t ops, int do_clwb) {
    uint64_t *lats = malloc(ops * sizeof(uint64_t));
    size_t nblocks = total_bytes / bs;
    uint64_t rng = 0xfeedface12345678ULL ^ bs;
    uint64_t t_start = ns_now();
    for (size_t i = 0; i < ops; i++) {
        size_t blk = (size_t)(xorshift64(&rng) % nblocks);
        uint8_t *ptr = base + blk * bs;
        uint64_t val = i + 1;
        uint64_t t0 = ns_now();
        for (size_t off = 0; off < bs; off += 64) {
            uint64_t *cl = (uint64_t *)(ptr + off);
            cl[0] = val; cl[1] = val; cl[2] = val; cl[3] = val;
            cl[4] = val; cl[5] = val; cl[6] = val; cl[7] = val;
            if (do_clwb) {
                asm volatile("clwb (%0)" :: "r"(cl) : "memory");
            }
        }
        if (do_clwb) _mm_sfence();
        uint64_t t1 = ns_now();
        lats[i] = t1 - t0;
    }
    uint64_t t_end = ns_now();
    print_lat(label, lats, ops, bs, (double)(t_end - t_start) / 1e9);
    free(lats);
}

static void bench_odirect(const char *label, int fd, size_t total_bytes, size_t bs, size_t ops, int is_write) {
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, bs) != 0) { perror("memalign"); exit(1); }
    memset(buf, 0x5a, bs);
    uint64_t *lats = malloc(ops * sizeof(uint64_t));
    size_t nblocks = total_bytes / bs;
    uint64_t rng = 0xabcdef0123456789ULL ^ bs ^ (uint64_t)is_write;
    uint64_t t_start = ns_now();
    for (size_t i = 0; i < ops; i++) {
        off_t off = (off_t)((xorshift64(&rng) % nblocks) * bs);
        uint64_t t0 = ns_now();
        ssize_t r = is_write ? pwrite(fd, buf, bs, off) : pread(fd, buf, bs, off);
        uint64_t t1 = ns_now();
        if (r != (ssize_t)bs) { perror(is_write ? "pwrite" : "pread"); exit(1); }
        lats[i] = t1 - t0;
    }
    uint64_t t_end = ns_now();
    print_lat(label, lats, ops, bs, (double)(t_end - t_start) / 1e9);
    free(lats);
    free(buf);
}

typedef struct {
    uint8_t *base;
    size_t chunk_bytes;
    size_t offset;
    int is_write;
    uint64_t acc;
} stream_arg_t;

static void *stream_worker(void *arg) {
    stream_arg_t *a = (stream_arg_t *)arg;
    uint8_t *p = a->base + a->offset;
    size_t n = a->chunk_bytes;
    if (!a->is_write) {
        uint64_t s = 0;
        for (size_t off = 0; off < n; off += 64) {
            s += *(const uint64_t *)(p + off);
        }
        a->acc = s;
    } else {
        for (size_t off = 0; off < n; off += 64) {
            __m256i v = _mm256_set1_epi64x((long long)off);
            _mm256_stream_si256((__m256i *)(p + off), v);
            _mm256_stream_si256((__m256i *)(p + off + 32), v);
        }
        _mm_sfence();
    }
    return NULL;
}

static void bench_stream(const char *label, uint8_t *base, size_t total_bytes, int threads, int is_write) {
    pthread_t th[16];
    stream_arg_t args[16];
    size_t chunk = (total_bytes / (size_t)threads) & ~4095ULL;
    uint64_t t0 = ns_now();
    for (int i = 0; i < threads; i++) {
        args[i].base = base;
        args[i].chunk_bytes = chunk;
        args[i].offset = (size_t)i * chunk;
        args[i].is_write = is_write;
        args[i].acc = 0;
        pthread_create(&th[i], NULL, stream_worker, &args[i]);
    }
    for (int i = 0; i < threads; i++) {
        pthread_join(th[i], NULL);
        g_sink ^= args[i].acc;
    }
    uint64_t t1 = ns_now();
    double sec = (double)(t1 - t0) / 1e9;
    double gbps = ((double)(chunk * (size_t)threads) / (1024.0 * 1024.0 * 1024.0)) / sec;
    printf("%-34s | %6.2f GiB/s (%d thread%s, %.2f GiB in %.3f s)\n",
           label, gbps, threads, threads == 1 ? "" : "s",
           (double)(chunk * (size_t)threads) / (1024.0 * 1024.0 * 1024.0), sec);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <dax-file-path> [size-gib]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    size_t size_gib = (argc >= 3) ? (size_t)strtoull(argv[2], NULL, 10) : 2ULL;
    if (size_gib < 1) size_gib = 1;
    const size_t PMEM_SIZE = size_gib * 1024ULL * 1024ULL * 1024ULL;
    const size_t DRAM_SIZE = 512ULL * 1024 * 1024;

    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0) { perror("open pmem"); return 1; }
    if (posix_fallocate(fd, 0, (off_t)PMEM_SIZE) != 0) { perror("fallocate"); return 1; }

    uint8_t *pmem = mmap(NULL, PMEM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (pmem == MAP_FAILED) { perror("mmap pmem"); return 1; }

    bench_stream("PMem DAX Init (NT Write 4T)", pmem, PMEM_SIZE, 4, 1);

    uint8_t *dram = mmap(NULL, DRAM_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (dram == MAP_FAILED) { perror("mmap dram"); return 1; }
    madvise(dram, DRAM_SIZE, MADV_HUGEPAGE);
    bench_stream("DDR4 DRAM Init (NT Write 4T)", dram, DRAM_SIZE, 4, 1);

    printf("\n=== 1. RAW RANDOM MEDIA LATENCY (64B POINTER CHASE, 256 MiB REGION) ===\n");
    bench_ptr_chase("Local DRAM (256 MiB)", dram, 256ULL * 1024 * 1024, 1000000);
    bench_ptr_chase("Optane PMem 200 DAX (256 MiB)", pmem, 256ULL * 1024 * 1024, 1000000);

    printf("\n=== 2. STREAMING DAX BANDWIDTH ===\n");
    bench_stream("PMem DAX Seq Read (1T)", pmem, PMEM_SIZE, 1, 0);
    bench_stream("PMem DAX Seq Read (4T)", pmem, PMEM_SIZE, 4, 0);
    bench_stream("PMem DAX Seq Read (8T)", pmem, PMEM_SIZE, 8, 0);
    bench_stream("PMem DAX NT Write (1T)", pmem, PMEM_SIZE, 1, 1);
    bench_stream("PMem DAX NT Write (4T)", pmem, PMEM_SIZE, 4, 1);
    bench_stream("Local DRAM Seq Read (4T)", dram, DRAM_SIZE, 4, 0);

    printf("\n=== 3. KV-CACHE RANDOM BLOCK BENCHMARK (1T QD1, DAX MMAP) ===\n");
    bench_mmap_rand_read("DRAM 4 KiB Rand Read (mmap)", dram, DRAM_SIZE, 4096, 100000);
    bench_mmap_rand_read("Optane DAX 4 KiB Rand Read", pmem, PMEM_SIZE, 4096, 100000);
    bench_mmap_rand_write("Optane DAX 4 KiB Rand Write+CLWB", pmem, PMEM_SIZE, 4096, 50000, 1);
    bench_mmap_rand_read("DRAM 64 KiB Rand Read (mmap)", dram, DRAM_SIZE, 65536, 20000);
    bench_mmap_rand_read("Optane DAX 64 KiB Rand Read", pmem, PMEM_SIZE, 65536, 20000);
    bench_mmap_rand_write("Optane DAX 64 KiB Rand Write+CLWB", pmem, PMEM_SIZE, 65536, 10000, 1);

    munmap(pmem, PMEM_SIZE);
    munmap(dram, DRAM_SIZE);
    close(fd);

    printf("\n=== 4. SAME PMEM DEVICE VIA POSIX O_DIRECT (SYSCALL PATH) ===\n");
    int dfd = open(path, O_RDWR | O_DIRECT);
    if (dfd < 0) { perror("open O_DIRECT"); return 1; }
    bench_odirect("Optane O_DIRECT 4 KiB Rand Read", dfd, PMEM_SIZE, 4096, 50000, 0);
    bench_odirect("Optane O_DIRECT 4 KiB Rand Write", dfd, PMEM_SIZE, 4096, 50000, 1);
    bench_odirect("Optane O_DIRECT 64 KiB Rand Read", dfd, PMEM_SIZE, 65536, 20000, 0);
    bench_odirect("Optane O_DIRECT 64 KiB Rand Write", dfd, PMEM_SIZE, 65536, 10000, 1);
    close(dfd);

    return 0;
}
