# Two models, one 250 GB Optane PMem DIMM, zero GPUs (2026-12-16)

Measured on `lonoffice` (2x Intel Xeon Gold 5318Y, 96 threads, 128 GB DDR4 NUMA + two 256 GB
Intel Optane PMem 200 regions, **no GPU**: `nvidia-smi` absent) with llama.cpp built from
`9ccc71b` (Release, `GGML_NATIVE=ON`). Both models live on the SAME 245 G fsdax mount
(`/mnt/pmem0`, one DIMM, ext4 `dax=always`) and are read via zero-copy `mmap`.

## Models on the stick

| Model | Params | File | Size | Source |
| --- | --- | --- | --- | --- |
| MiniMax-M2.7-UD-IQ2_XXS | 228.7B (A10B) | single GGUF (proper `gguf-split --merge`) | 65.4 GB | `unsloth/MiniMax-M2.7-GGUF`, sha256 verified |
| Meta-Llama-3.1-405B-Instruct.IQ3_XS | 405B (dense) | single GGUF (chunk parts concatenated) | 168.1 GB | `mradermacher/Meta-Llama-3.1-405B-Instruct-GGUF`, sha256 verified |

Combined on one DIMM: **217.4 GiB of 245 G** (df: 218 G used). Both pass `llama-cli --check-tensors`.

## Integrity

- sha256 of every downloaded part matched its HF `x-linked-etag` before assembly.
- `--check-tensors` passed for both models (405B: exit 0, 8m44s real; MiniMax merged: 8m38s).
- Cold load to `/health == ok` (llama-server, DAX mmap): **405B 1:57**, MiniMax **7.95 s**.

## Prefill / decode sweep (llama-bench, pp512, 3 reps)

| config | 405B pp512 | 405B tg8 | MiniMax pp512 | MiniMax tg128 |
| --- | ---: | ---: | ---: | ---: |
| baseline-dec9 (`-lm mmap --repack 0 -fa 1 -t 24`) | 3.47 ± 0.01 | 0.04 | **25.31 ± 7.35** | **1.21 ± 0.05** |
| t16 | 3.26 ± 0.02 | 0.05 | - | - |
| t32 | **3.66 ± 0.03** | 0.03 | - | - |
| t48 | 2.80 ± 0.00 | 0.03 | - | - |
| t96 | 2.58 ± 0.00 | 0.02 | 19.97 ± 1.69 | - |
| t96 fa0 | 1.67 ± 0.00 | 0.02 | - | - |
| t96 b1024 / b2048 | 2.59 / 2.58 | 0.02 | - | - |
| numa0 t24 (`numactl -N 0 -m 0`) | 3.25 ± 0.01 | 0.04 | - | - |

Findings: t32 is the best 405B prefill (+5.5% over the Dec 9 style t24 baseline); more threads
hurt (cross-socket), NUMA pinning to node 0 does not help (DAX reads bypass DRAM), flash attention
is worth +55% prefill, batch size does not move it (bandwidth-bound). Decode on the 405B is
Optane-bandwidth-bound: 156.5 GiB of dense weights exceed the 128 GB DRAM, so every token re-reads
the DIMM (~0.02-0.05 t/s). MiniMax (61 GB, 10B active) fits DRAM and decodes at 1.21 t/s, matching
the 2026-12-09 homelon baseline (1.35 t/s tg32).

## Live zero-GPU probe (lw_kv_compare, stratified panel, greedy)

| Phase | Result |
| --- | --- |
| baseline | 0/1 recall (correct abstention), 0/1 neighbour leak, 1/1 control |
| kv-facts (cache_n ~233) | 1/1 recall, 0/1 leak, 1/1 control, 1.39 t/s |
| kv-rules (cache_n ~91) | 1/1 rule recall, 1/1 from memory ("22 pounds"), 1/1 in-context |

The 0/1 rule cells in the cold and facts phases are correct abstentions: the fictional
Harrowgate Labs rules are not in those prompts, and the model says it does not know rather
than inventing. With the rules supplied (kv-rules phase) all cells pass, including the
hand-checked 5 kg shipping problem (22 pounds).

405B live answer (26-token prompt, 16-token reply, temperature 0): correct coherent answer;
prompt 81.9 s, decode 739.8 s (0.0216 t/s) - the honest zero-GPU 405B speed.

## Method notes

- Zero-GPU is literal: the host has no GPU device at all.
- Weights are mmap'd from the Optane fsdax mount; with `dax=always` reads go straight to the DIMM
  (no page cache), so the DIMM is the working memory, not just a load tier.
- Sweep script: [`bench/llama_pmem_prefill_bench.sh`](../bench/llama_pmem_prefill_bench.sh)
  (DECODE_N=8 for models larger than DRAM).

## Related

- TensorFold 1.4.0/1.4.4 M3 Ultra comparison (prefill parity, decode +2.5%): see the companion
  tensorfold-living-test results.
- Live comparison portal: https://optane.chronara.io/compare.html
