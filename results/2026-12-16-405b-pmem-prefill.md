# Two models, one 250 GB Optane PMem DIMM, zero GPUs (2026-12-16)

Measured on `lonoffice` (Intel Xeon Gold 5318Y, 96 threads, 2x 64 GB DDR4 NUMA + two 256 GB
Intel Optane PMem 200 regions, **no GPU**: `nvidia-smi` absent) with llama.cpp built from
`9ccc71b` (Release, `GGML_NATIVE=ON`). Both models live on the SAME 245 G fsdax mount
(`/mnt/pmem0`, one DIMM) and are read via zero-copy `mmap`.

## Models on the stick

| Model | Params | File | Size | Source |
| --- | --- | --- | --- | --- |
| MiniMax-M2.7-UD-IQ2_XXS | 228.7B | 3-part GGUF split | 65.4 GB | `unsloth/MiniMax-M2.7-GGUF` (sha256 verified) |
| Meta-Llama-3.1-405B-Instruct.IQ3_XS | 405B | 4-part GGUF split | 168.1 GB | `mradermacher/Meta-Llama-3.1-405B-Instruct-GGUF` (sha256 verified) |

Combined on one DIMM: **217.4 GiB of 245 G**. Both pass `llama-cli --check-tensors`.

## Integrity

- sha256 of every downloaded part matched its HF `x-linked-etag` before assembly.
- `--check-tensors`: [CLEAN/CLEAN] (405B / MiniMax).
- Cold load (llama-server to `/health`): [LLAMA_LOAD_S] s for the 405B, [MM_LOAD_S] s for MiniMax.

## Prefill / decode sweep (llama-bench, -p 512 -n 128 -r 3)

| config | 405B pp512 (t/s) | 405B tg128 (t/s) | MiniMax pp512 (t/s) | MiniMax tg128 (t/s) |
| --- | ---: | ---: | ---: | ---: |
| baseline-dec9 (`-lm mmap --repack 0 -fa 1 -t 24`) | [A] | [B] | [C] | [D] |
| t48 | ... | ... | ... | ... |
| t96 | ... | ... | ... | ... |
| t96-fa0 | ... | ... | ... | ... |
| t96-b1024 | ... | ... | ... | ... |
| t96-b2048 | ... | ... | ... | ... |

Best 405B config: [NAME] with pp512 [X] t/s (vs baseline [A]), tg128 [Y] t/s. Best MiniMax config:
[NAME] with pp512 [C2] t/s (Dec 9 baseline on homelon: 29.61 t/s @ pp256).

## Live probe (lw_kv_compare, 18 stratified questions, greedy)

| Phase | Result |
| --- | --- |
| baseline | [S] |
| kv-facts | [S] |
| kv-rules | [S] |

## Method notes

- Zero-GPU is literal: the host has no GPU device at all.
- Weights are mmap'd from the Optane fsdax mount; the 869 GB of DRAM acts as page cache after the
  first pass, so the DIMM is the load-time and persistence tier, not the hot loop.
- The sweep script is [`bench/llama_pmem_prefill_bench.sh`](../bench/llama_pmem_prefill_bench.sh).

## Related

- TensorFold 1.4.0/1.4.4 M3 Ultra prefill comparison: [LINK]
- Live comparison portal: https://optane.chronara.io/compare.html
