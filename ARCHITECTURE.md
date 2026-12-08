# Architecture & Engineering Design Checklist

This document specifies the design of `optane-kv-mtp`, a focused storage and hybrid speculative-drafting engine built around Intel Optane's low-QD random latency and high write endurance.

## 1. Design Principles

1. **4 KiB-aligned record pages (`Page4K`)** — One page equals one lookup (`header + continuation list`), matching MFlashKV's 4 KiB block alignment with zero sub-page amplification on NVMe/U.2. On Optane PMem 200 DAX, the hottest metadata + top continuations sit inside the first **256 bytes** (4 cache lines) for sub-microsecond hot lookups.
2. **In-RAM index → Optane payload** — Compact open-addressed hash table in DRAM (`uint64_t ngram_hash -> uint32_t page_id`, ~12–16 B/entry). 100M n-grams occupy ~1.6 GiB RAM while hundreds of GiB of continuation payloads and KV blocks live on Optane. Every lookup is strictly **1 hop**.
3. **Dual native Optane backends behind one `PageStore` interface:**
   - **`pmem_dax` / `system-ram` NUMA** (DDR4-bus Optane PMem 200): zero-copy `MAP_SHARED` over `ext4 -o dax` or `devdax` (no kernel syscall or block queue), plus optional `daxctl reconfigure-device --mode=system-ram` + `mbind()` pinning so cold MoE experts and KV caches reside on a CPU-less Optane NUMA node while hot attention stays in DDR4/VRAM.
   - **`nvme_uring`** (PCIe Optane NVMe / U.2: P5800X, P4800X, 905P, P1600X): Linux `io_uring` with `O_DIRECT`, registered fixed buffers, optional `IORING_SETUP_SQPOLL`, strictly capped at **QD 1–4 per session chain** to stay in Optane's flat low-QD latency regime and avoid deep-QD contention.
4. **1-token horizon prefetcher** — Issue the `t+1` n-gram continuation lookup at the start of decode step `t`. With Optane P99 at `1.54 µs` (PMem DAX) or `~10 µs` (Optane U.2) versus `5,000–30,000 µs` per decode step, the lookup finishes hundreds of times faster than the GPU forward pass.
5. **Dedicated controller / bus isolation** — The n-gram / KV Optane device never shares a controller queue with model weight streaming. Consumer Gen5 NVMe (e.g., Predator GM9) streams read-only model weights at 11+ GiB/s without polluting Optane tail latency or burning TLC write endurance.
6. **Hybrid draft: corpus n-gram + native MTP layer** — Combine Optane-backed corpus n-gram continuations (exact spans: code, imports, configs, schemas, repeated repo symbols at ~0 GPU compute) with the model's native Multi-Token Prediction (MTP) layer (novel tokens) inside a single parallel tree-verification pass.
7. **Separate async batched 4 KiB append queue** — Never write new continuations on the hot decode thread. Coalesce updates in RAM and flush batched 4 KiB pages on a dedicated background writer (separate `io_uring` ring on NVMe, or rate-limited `clwb` + `sfence` / non-temporal stores on PMem) so writes do not spike read P99.

---

## 2. On-Media Page Layout (`include/page4k.h`)

- **Total size:** `4096 bytes`, `4096`-byte aligned (`_Static_assert` enforced).
- **Bytes `0..63` (Cache Line 0):** `optane_page4k_hdr_t`
  - `magic` (`0x4F504B56`, `"OPKV"`), `version`, `page_type` (n-gram record vs KV block), `entry_count`, `flags`, `ngram_hash`, `crc32c`, `next_page_id`, `epoch`.
- **Bytes `64..255` (Cache Lines 1–3, PMem 256 B Hot Slot):** Top-ranked hot continuation entries so PMem DAX readers can stop at 256 B when a high-confidence match sits at the head.
- **Bytes `256..4095`:** Remaining packed continuation entries (`token_ids[]`, `hit_count`, `last_epoch`) or 4 KiB KV-cache tensor slice.

---

## 3. Target Integration Path

Rather than building a new CUDA/Metal LLM runtime from scratch:

1. **Core library (`liboptane_kv_mtp`, C11/C++20):** Zero external runtime bloat; optional `liburing` for `nvme_uring` backend and `libnuma` for NUMA affinity.
2. **Python bindings (`pybind11`):** Zero-copy buffer protocol / PyTorch tensor views for **vLLM** `SpecDecodeWorker` custom hybrid proposer (`ngram + mtp` merged draft tree).
3. **C API (`include/page4k.h`):** Direct hook into **llama.cpp** speculative drafting and KV-offload callbacks.

---

## 4. Phased Milestones

| Milestone | Deliverable | Verification Gate |
| --- | --- | --- |
| **M0** | Repo scaffold, `page4k.h`, portable DAX + wear-safe NVMe/U.2 benchmarks | Compiles cleanly; verified baseline tables on PMem 200 + GM9 + community Optane U.2 |
| **M1** | `PageStore` (`pmem_dax` + `nvme_uring`), RAM SwissTable index, async 4 KiB append queue | `< 2 µs` p99 on PMem DAX, `< 15 µs` p99 on Optane U.2 under concurrent background appends |
| **M2** | Corpus tokenizer/indexer + 1-token horizon trace replayer | Real repo/log hit rates & `< 0.1%` decode-step latency overhead |
| **M3** | vLLM hybrid `n-gram + native MTP` tree proposer | End-to-end tok/s and accepted-tokens/step lift vs MTP-only and n-gram-only |
| **M4** | MFlashKV-aligned 4 KiB KV-block offload backend | Long-context KV throughput + SMART wear delta vs Gen5 TLC NVMe |
