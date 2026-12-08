# optane-kv-mtp

[![CI](https://github.com/CG-8663/optane-kv-mtp/actions/workflows/ci.yml/badge.svg)](https://github.com/CG-8663/optane-kv-mtp/actions/workflows/ci.yml)
[![Live 3D Demo](https://img.shields.io/badge/Live_WebGL2_3D_Portal-optane.chronara.io-00f0ff?style=flat)](https://optane.chronara.io)

> **Live Interactive WebGL2 3D Portal (Zero Dependencies):** [Pilot the Flying Car & Play Optane 3D Arena at `optane.chronara.io`](https://optane.chronara.io) — includes both the **Inside Flying Car Blade Runner Cockpit Megacity** (`index.html`) and **Optane Arena Doom/Quake-Class 3D Shooter** (`arena.html`), built to celebrate running **230B MiniMax-M2.7 with 0 GPUs** off a single **£256 (~$325) Intel Optane PMem 200 DIMM**.

**Dual-backend Intel Optane KV-cache & n-gram-seeded MTP speculative decoding engine** — designed to run on both **Optane NVMe / U.2** (`io_uring` + `O_DIRECT` at QD 1–4) and **DDR4-bus Optane PMem 200** (zero-copy `mmap` DAX / `system-ram` NUMA tiering) using one unified **4 KiB record page layout**.

Inspired by [MiniMax's open-source MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 4 KiB NVMe KV-block design and community design discussions with `@CanaRepublic` and `@BlackwellBoy` on combining massive Optane-backed corpus n-grams with native Multi-Token Prediction (MTP) layers in local inference stacks (`vLLM` / `llama.cpp`).

---

## Why This Exists

1. **Consumer Gen5 TLC NVMe drives are great for read-only model weights, not heavy 4 KiB KV churn.** Constant 4 KiB random KV writes and evictions cause high NAND write amplification and chew through consumer TBW.
2. **Optane dominates low-QD random latency (where speculative drafting and KV lookup live).** Even a single 256 GiB Intel Optane PMem 200 DIMM delivers **1.07 µs p50 / 1.54 µs p99** 4 KiB random reads at QD1 — **36× lower latency than a PCIe 5.0 x4 NVMe SSD** — and **1 thread on Optane beats 16 parallel threads on PCIe 5.0 NVMe by 2.4×**.
3. **One portable engine for two Optane worlds:**
   - **PCIe Optane NVMe / U.2** (P5800X, P4800X, 905P, P1600X) via `io_uring` + `O_DIRECT` (`QD 1–4`) for DDR5 / desktop GPU rigs.
   - **Intel Optane PMem 200 DIMMs** via zero-copy `ext4 -o dax` `mmap` or `daxctl --mode=system-ram` CPU-less NUMA `mbind` for dual-Xeon workstations/servers.
4. **Don't rewrite the whole LLM runtime.** Ship a focused, rock-solid C/C++ `PageStore` + hybrid n-gram/MTP draft proposer plugin that drops into **vLLM** and **llama.cpp**.

---

## Day-0 Verified Hardware Baseline (`2 GiB` Working Set)

Measured on real hardware (2026-12-08) using the exact benchmark tools in [`bench/`](bench/):

| Workload | **1× Optane PMem 200 (`ext4 dax=always`, NUMA 0)** | **Predator GM9 4 TB (`PCIe 5.0 x4`, `32 GT/s`, `O_DIRECT`)** | **Local DDR4-3200 (NUMA 0)** |
| --- | --- | --- | --- |
| **Raw 64 B Rand Read** *(256 MiB chase)* | **`388.8 ns`** | — | `108.7 ns` |
| **4 KiB Rand Read (1T QD1)** | **`1.07 µs` p50 · `1.54 µs` p99 · `893K` IOPS** (`3.41 GiB/s`) | `38.74 µs` p50 · `50.75 µs` p99 · `25.3K` IOPS (`99.0 MiB/s`) | `0.43 µs` p50 · `1.94M` IOPS |
| **4 KiB Rand Read (1T Optane vs 16T GM9)** | **`893K` IOPS (`3.41 GiB/s`)** *(1T)* | `377K` IOPS (`1.44 GiB/s`, `40.0 µs` p50) *(16T)* | — |
| **64 KiB Rand Read (1T QD1)** | **`12.20 µs` p50 · `81.6K` IOPS (`4.98 GiB/s`)** | `82.48 µs` p50 · `12.4K` IOPS (`773.9 MiB/s`) | `4.96 µs` p50 · `11.36 GiB/s` |
| **4 KiB Rand Write (1T QD1)** | **`2.23 µs` p50 · `428K` IOPS** (`clwb`+`sfence`) | `6.49 µs` p50 · `146K` IOPS *(bounded 40 MiB)* | — |
| **Streaming Seq Read (4T / 8T)** | `8.28 GiB/s` (4T, **1 DIMM**) | **`11.40 GiB/s` (4T) / `11.47 GiB/s` (8T)** | `23.12 GiB/s` (4T) |

> **Wear-safety note:** The GM9 Gen5 benchmark wrote only **`2,149 MiB` (`2.10 GiB`) total** (verified via `/sys/block/nvme*/stat`) and immediately deleted its temporary file.
>
> **Call for community baselines:** Have an **Optane P5800X, P4800X, 905P, or P1600X**? Run `bench/nvme_wear_safe_bench` and open a PR adding your table to [`results/`](results/)!

---

## Architecture Overview

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete 6-point design specification and [`include/page4k.h`](include/page4k.h) for the unified 4 KiB page struct and dual-backend `PageStore` interface.

```mermaid
flowchart LR
    STEP["GPU Decode Step t (5-30 ms)"] --> PREF["1-Token Horizon Prefetcher"]
    PREF --> IDX["In-RAM Hash Index (ngram_hash -> page_id)"]
    IDX --> DAX["Backend A: Optane PMem 200 (mmap DAX / NUMA mbind)"]
    IDX --> URING["Backend B: Optane NVMe/U.2 (io_uring O_DIRECT QD 1-4)"]
    DAX --> MERGE["Hybrid Draft Tree (N-Gram + Native MTP)"]
    URING --> MERGE
    MTP["Native MTP Layer"] --> MERGE --> VERIFY["Single GPU Verification Pass"]
    VERIFY -->|"async batched 4 KiB appends"| BGW["Dedicated Background Writer"]
    BGW --> DAX
    BGW --> URING
    WEIGHTS["Dedicated Gen5 NVMe (Model Weights Only)"] -.->|"isolated controller/bus"| STEP
```

---

## Quickstart: Build & Test the M1 Engine

```bash
# Build static library (liboptane_kv_mtp.a) + run dual-backend unit tests
make test

# On Linux with liburing-dev installed (enables io_uring QD 1-4 backend):
make clean && make USE_URING=1 test

# Run live end-to-end hybrid n-gram + MTP engine benchmark on Optane PMem DAX:
numactl --cpunodebind=0 --membind=0 ./tests/test_engine /mnt/pmem0/.m1test.bin
```

**Verified M1 Live End-to-End Result (Optane PMem 200 DAX, NUMA 0, `CLWB` enabled):**
- `5,000` queried 4-gram prefixes across `~117 MiB` of 4 KiB Optane pages via the 256 B DAX hot-slot + hybrid MTP merge (50,000 lookups, hot 256 B slots warm in L3): **`0.43 µs` p50 · `0.78 µs` p99 · `1.04 µs` p99.9** (`2.86M` hybrid proposals/sec). Cold 2 GiB working set (full 4 KiB DAX read): **`1.07 µs` p50 · `1.54 µs` p99** (`893K` IOPS).

## Quickstart: Run the Hardware Benchmarks

### Linux (Optane NVMe / U.2 or Gen4/Gen5 NVMe — Wear-Safe)

Writes only `~2.10 GiB` total (2 GiB init + 104 MiB write latency pass), runs all read sweeps with **0 writes**, and supports QD1 / QD4 / QD8 / QD16:

```bash
cd bench
make nvme
./nvme_wear_safe_bench /mnt/your-optane-or-nvme/.kvbench.bin
rm -f /mnt/your-optane-or-nvme/.kvbench.bin
```

### Linux (Intel Optane PMem 200 — `ext4 -o dax` / `fsdax`)

Pin to the NUMA node owning your Optane DIMM (`ndctl list -RN` / `numactl -H`):

```bash
cd bench
make dax
numactl --cpunodebind=0 --membind=0 ./optane_dax_bench /mnt/pmem0/.kvbench.bin
rm -f /mnt/pmem0/.kvbench.bin
```

---

## Roadmap

- [x] **M0 — Spec, `Page4K` Header & Portable Benchmark Suite:** Unified 4 KiB struct, dual-backend interface, verified PMem 200 DAX vs. PCIe 5.0 GM9 baselines.
- [x] **M1 — `PageStore` Core (`pmem_dax` + `nvme_uring`):** In-RAM 1-hop hash index, 4 KiB CRC32C record reader/writer, 256 B DAX hot-slot, async batched 4 KiB append queue, hybrid `n-gram + MTP` tree merger, unit tests & GitHub Actions CI (`gcc` + `clang` + `liburing`).
- [ ] **M2 — Corpus Indexer & 1-Token Horizon Replay:** Build Optane n-gram tables from real codebases/docs and measure hit rate & tail latency under concurrent appends.
- [ ] **M3 — Hybrid `N-Gram + Native MTP` Proposer (vLLM / llama.cpp):** Merge Optane n-gram spans with native MTP draft tokens into a single verification tree.
- [ ] **M4 — MFlashKV-Aligned 4 KiB KV-Block Offload:** Plug `PageStore` into KV-cache offload paths with SMART wear telemetry.

---

## License

MIT — see [`LICENSE`](LICENSE).
