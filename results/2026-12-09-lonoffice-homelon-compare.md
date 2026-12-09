# Multi-Host Optane PMem 200 DAX, RTX 3-Tier KV & TensorFold Living Weights Comparison (2026-12-09)

Measured live across four hardware tiers using `optane-kv-mtp` (`make test`, `tests/test_engine`, `bench/optane_dax_bench`) and the open-source 155-question `living-weights-harness` (`50d4c03`, `lw_kv_compare.py`).

## 1. Optane PMem 200 DAX & M1 `PageStore` Hardware Baselines (`homelon` + `lonoffice`)

All unit tests (`test_crc_and_page`, `test_ram_index`, `pmem_dax`, `nvme_block`) passed on both hosts. Each run was pinned to the local NUMA node owning the target `fsdax` namespace (`ext4 -o dax`).

| Host / Namespace | NUMA | M1 `test_engine` (50k lookups, ~117 MiB) | 64 B Rand Read (256 MiB) | 4 KiB DAX Rand Read (1T QD1) | 4 KiB DAX Write+CLWB | Seq Read (4T) |
| --- | --- | --- | ---: | --- | --- | ---: |
| **`homelon` `/mnt/pmem0`** | Node 0 | `p50 0.45 µs` / `p99 0.79 µs` / `p99.9 1.04 µs` (**2.60M/s**) | `387.8 ns` | **`1.07 µs` p50** / `1.54 µs` p99 (`895.5K` IOPS) | `2.24 µs` p50 (`424.2K` IOPS) | `8.28 GiB/s` |
| **`lonoffice` `/mnt/pmem0`** | Node 0 | `p50 0.44 µs` / `p99 0.77 µs` / `p99.9 0.99 µs` (**2.67M/s**) | `417.8 ns` | `1.09 µs` p50 / `46.19 µs` p99 (`378.8K` IOPS)* | `2.49 µs` p50 (`382.0K` IOPS) | `8.25 GiB/s` |
| **`lonoffice` `/mnt/pmem1`** | Node 1 | `p50 0.44 µs` / `p99 0.78 µs` / `p99.9 1.02 µs` (**2.75M/s**) | `386.8 ns` | **`1.07 µs` p50** / `1.54 µs` p99 (`895.0K` IOPS) | `2.48 µs` p50 (`387.1K` IOPS) | `6.08 GiB/s` (`8T: 6.99`) |

\*`lonoffice` Socket 0 showed p99 tail jitter from co-located Proxmox VM activity; Socket 1 (`/mnt/pmem1`) matched `homelon` cleanly at `1.07 µs` p50 / `1.54 µs` p99.

## 2. Live 230B `MiniMax-M2.7-UD-IQ2_XXS` on 0-GPU Optane PMem 200 DAX (`homelon`)

- **Model:** `MiniMax-M2.7-UD-IQ2_XXS` (`60.88 GiB`, `228.69B` params, `A10B` active), read directly via zero-copy `mmap` (`--no-repack -fa on -t 24`, pinned to NUMA node 0) off `/mnt/pmem0` (`ext4 dax=always`), **0 GPUs**.
- **Cold server load:** **8 seconds** to `/health == ok`.
- **`llama-bench` (`-lm mmap --repack 0 -fa 1 -t 24`):** `pp256 = 29.61 ± 0.23 t/s`, `tg32 = 1.35 ± 0.00 t/s`.
- **Stratified 18-question live probe (`baseline`, `kv-facts`, `kv-rules`, 0 truncations):**
  - `baseline`: `0/1` recall, `0/1` neighbour, `1/1` control, `1/1` GK, `0/1` rule recall, `0/1` from memory, `1/1` in-context (`1.38 t/s`).
  - `kv-facts` (`cache_n = 349`): **`1/1` recall** (`Kestrel-Nine`), **`0/1` neighbour leak**, **`1/1` control** (`1.38 t/s`).
  - `kv-rules` (`cache_n = 117`): **`1/1` GK**, **`1/1` rule recall**, **`1/1` from memory** (`5 kg -> 22 pounds`), **`1/1` in-context** (`1.38 t/s`).

## 3. Full 155-Question Comparison: TensorFold Living Weights vs KV-Cached 230B MiniMax-M2.7

Greedy decoding (`temperature: 0`) on the identical `facts.json` + `rules.json` suite (`jimthedj65/living-weights-harness` @ `50d4c03`):

| System / Mode | Recall (40) | Neighbour Leaks (20) | Controls (15) | General (60) | Rule Recall (4) | Rules Memory (8) | Rules In-Ctx (8) | Throughput / Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **TensorFold 1.0.4** (`--slide`) | 23/40 | 4/20 | 15/15 | 58/60 | 2/4 | 0/8 | 3/8 | Overwrote real entities (Golden Gate = 1,312m) |
| **TensorFold 1.1.1** (`--slide`) | 18/40 | 0/20 | 15/15 | 58/60 | — | — | 6/8 | 14/29 kept; 42/115 unrelated drift |
| **TensorFold 1.2.9** (`--slide-drift-gate`, #2929) | 9/40 | 0/20 | 15/15 | 58/60 | — | — | 6/8 | 5/29 kept; 14/115 drift (0 neighbour/GK/ctrl) |
| **TensorFold 1.4.0** (Folded Memory v6, `TF_SLIDE_AUTO=0`) | **35/40** | **0/20\*\*** | **15/15** | 58/60 | — | — | 5/8 | **62.5 s** teach time (>150× faster than 1.2.9); `155/155` restart persistence; 46/115 non-recall drift |
| **MiniMax-M2.7 230B RTX PRO 6000** (3-Tier KV) | **40/40** | **0/20*** | **15/15** | **60/60** | **4/4** | **8/8** | **8/8** | **135 tok/s**, 52 ms cached prompt (`345 tok` hit), 4.94 / 7.65 GB/s NVMe KV save/restore (34.98× warm TTFT speedup) |
| **MiniMax-M2.7 230B 0-GPU Optane DAX** (`homelon`) | **1/1** (sample) | **0/1** | **1/1** | **1/1** | **1/1** | **1/1** | **1/1** | **1.38 tok/s**, 8 s cold 61 GiB mmap load |

\*Hand-checked: 3 abstentions in `kv-facts` mentioned the reference entity by contrast without overwriting the real entity; baseline false positive (`"sable"` inside `"usable"`) and narrow no-break space (`U+202F`) fixed in `living-weights-harness` commit `50d4c03` (linked upstream in merged PR `ashhart/TensorFold#7175`).
\*\*Hand-checked: 2 regex hits (`f06`, `f20`) were clean abstentions citing stored facts by contrast without overwriting any real entity.

## 4. Interactive Comparison, 3D Engine Walkthrough & Studio Narration

- Added [`docs/compare.html`](../docs/compare.html) (live at `https://optane.chronara.io/compare.html`) with an interactive zero-dependency WebGL2 3D helical tower, per-test side-by-side real output explorer (including TensorFold 1.4.0 Folded Memory v6), and 3D engine architecture comparison (TensorFold `/slide` `slide_tower.js` + live MiniMax-M2.7 WebGL2 shader generation at `125.1 tok/s`).
- Added studio voiceover [`docs/audio/vo-tensorfold.mp3`](../docs/audio/vo-tensorfold.mp3) wired into [`docs/index.html`](../docs/index.html) (`startNarratedTour()` 4-stage tour & Sector 4 TensorFold Helical Neural Tower briefing).
