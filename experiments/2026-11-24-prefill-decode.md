# The GPU sat idle 49% of every token: fixing the engine cuts LLM cost 2.8x

*In plain terms: the same AI model on the same GPU got 2.8 times cheaper per generated
word just by changing the software that runs it. A faster GPU would not have helped.
This note shows how to tell the two cases apart before you spend money.*

## Summary
Qwen3-8B in HF transformers (eager mode, batch 1, one A100) generates a token every
31.2 ms; vLLM on the same card takes 11.2 ms. At \$1.114/h, that is **\$9.66 vs
\$3.47 per million tokens**: a 2.8x cost gap from software alone. **A faster or bigger
card would not close it:** the GPU sits idle 49% of every step while the CPU queues the
next of ~2,100 kernels, most of them small. **The engine closes it — CUDA Graphs and
kernel fusion:** they cut the time per token to ~16 ms and then ~11 ms (calculated;
the next experiment will measure them). Prompt processing (prefill) is the opposite:
the GPU is busy 95% of the time, so there the levers are the card's compute speed and
number format (FP8, H100 and newer).

Before renting the GPU, I modelled both phases from first principles: FLOPs per token,
bytes per step, and ~2,300 kernels per step counted from the HF source (measured: 2,189
GPU operations, 2,106 of them kernels). I pre-registered six predictions; four held
([details](#hypothesis-check)). For what each lever is worth in time and money, see
[Levers](#levers).

![One decode step: CPU vs GPU](img/2026-11-24-prefill-decode-step.png)

**Figure 1.** *One decode step, Qwen3-8B on an A100 (HF eager, batch 1). The CPU is busy
for the whole step; the GPU works for only about half of it (51%). A faster GPU would
just wait longer.*

![What each lever is worth per token](img/2026-11-24-prefill-decode-levers.png)

**Figure 2.** *What each lever is worth per token: 31.2 ms (HF eager) → ~16 ms (CUDA
Graphs) → ~11 ms (kernel fusion); vLLM was measured at 11.2 ms. The card's own limit,
the time to read 15.1 GB of weights, is 8.6 ms: the hardware becomes the limit only once
the engine is fixed.*

## Levers
What each option is worth for Qwen3-8B on one A100 at batch 1: the time per generated
token and the price at \$1.114/h (generation only, 100% utilization).

| Decode lever | Time per token | vs today | \$ per 1M tokens | Status |
|---|---|---|---|---|
| HF eager, today | 31.2 ms | 1.0x | 9.66 | measured |
| + CUDA Graphs (the whole step as one launch) | ~16 ms | ~2.0x faster | ~4.95 | calculated |
| + kernel fusion (`torch.compile`, fused RMSNorm and SiLU·mul) | ~11 ms | ~2.8x faster | ~3.40 | calculated |
| vLLM on the same card type | 11.2 ms | 2.8x faster | 3.47 | measured |
| Faster or bigger card | 31.2 ms | 1.0x | 9.66 | no change while the CPU limits the step (GPU idle 49%) |
| Faster CPU core (eager only, a stopgap) | lower | depends on the core | lower | helps: ~70% of launch time is spent in Python and the dispatcher (under tracing) |

Prompt processing (prefill) is limited by GPU compute, not by the CPU, so it has
different levers. Their effect on the time to the first token:

| Prefill lever (time to first token) | Effect | Status |
|---|---|---|
| Kernel fusion | up to ~24% of the span (small kernels) | calculated |
| FP8 (H100 and newer; A100 has no FP8 tensor cores) | speeds up only the matrix-multiply part (67%) | calculated |
| Engine (CUDA Graphs, vLLM), short prompts | lowers the ~34 ms shelf; a faster card does not | calculated |

## Record
<details>
<summary>Run date, script, commit, status, data paths</summary>

1. Date: 2026-11-24 (run), record written 2026-11-26..2026-12-05
2. Run group / script: `pytorch/run_session.sh` part `a` → `pytorch/prefill_decode.py`
   (Qwen3-8B, Qwen3-0.6B, `--busy`; `--nsys-decode` under `nsys profile`)
3. Commit: `74e520b` (dirty: no)
4. Status: final
5. Hypothesis (pre-registered, committed before the run):
   [2026-11-23-prefill-decode.hypothesis.md](2026-11-23-prefill-decode.hypothesis.md)
6. Run-Dir: `results/2026-11-24-prefill-decode/`,
   `results/2026-11-24-prefill-decode-06-rerun/`,
   `results/2026-11-24-prefill-decode-nsys/`

</details>

## Question
How do TTFT and inter-token latency of Qwen3-8B in HF transformers (eager, SDPA, bf16,
batch 1, 1x A100-SXM4-80GB) depend on prompt length, which of them agree with vLLM 0.32.0
on the same card type ([first-number](2026-10-25-first-number.md), our vLLM baseline run:
p50@TTFT = 86 ms at 1024 tokens, p50@ITL = 11.2 ms
at C = 1), and what limits a 14x smaller model (Qwen3-0.6B)?

## Hypothesis
See the [pre-registered hypothesis](2026-11-23-prefill-decode.hypothesis.md), committed
before the run. In one line: prefill is flat at the CPU launch floor
T_cpu = 25-44 ms up to P* = 300-520 tokens, then linear in P (13.9 GFLOP per token);
decode is launch-bound: p50@ITL = 25-45 ms at any context, GPU busy 10.7 ms per step at
P = 1024, and ITL_8B / ITL_0.6B ~ 1.3 = the ratio of kernel counts, not of weights (~13x).

## Setup
<details>
<summary>Host, software, models, workload, traces</summary>

1. Vast.ai, machine 142924, 1x A100-SXM4-80GB, 400 W power limit, driver 595.91.07,
   host CPU AMD EPYC 7513.
2. Image `ghcr.io/vkolupaev/gpu-infra-lab:v0.32.0-cu129-daffd21` (digest in
   `notes/images.md`); torch 2.13.0+cu129, transformers 5.19.0, CUDA runtime 12.9.
3. Qwen3-8B at the revision in `configs/qwen3-8b-bf16.yaml`; Qwen3-0.6B at revision
   "c1899de289a04d12100db370d81485cdf75e47ca".
4. HF `generate()`: eager, SDPA, bf16, B = 1, greedy, DynamicCache; P = 16...8192,
   64 new tokens, 3 reps per point; `--busy` (torch profiler) at P = 1024 and 4096.
5. Traces: torch profiler at P = 1024 (prefill: `-n1`, decode: `-n33`); nsys at P = 1024,
   32 decode steps, one NVTX range per step (`nsys profile -t cuda,nvtx`, device-side CUDA
   event trace on). Traces are not in git (`.gitignore`); `nsys stats` CSVs are.
6. Qwen3-0.6B: the first points ran next to `find`/`grep` on the host; the record uses the
   clean repeat `-06-rerun` (the two differ by <= 3% in TTFT and p50@ITL, except TTFT at
   8192, +6%).

</details>

## Results

![TTFT and ITL vs prompt length](img/2026-11-24-prefill-decode-sweep.png)

**Figure 3.** *TTFT stays flat up to ~300 tokens (8B), then grows by ~0.08 ms per token
(1024-2048), and faster at 8192 as attention grows. ITL does not depend on prompt
length, except for one step at 2048.*

<details>
<summary>Data tables: both models by prompt length; where one step goes</summary>

**Qwen3-8B** (`results/2026-11-24-prefill-decode/points.jsonl`, `scripts/table.py`):

| P | TTFT, ms | p50@ITL, ms | p90@ITL, ms | busy, ms/step | GEMM, ms/step | GPU ops/step |
|---|---|---|---|---|---|---|
| 16 | 33.7 | 30.9 | 31.6 | | | |
| 64 | 33.6 | 31.0 | 31.6 | | | |
| 256 | 33.9 | 31.3 | 31.5 | | | |
| 512 | 50.3 | 31.2 | 31.7 | | | |
| 1024 | 92.5 | 31.2 | 31.4 | 16.0 | 10.7 | 2189 |
| 2048 | 174.3 | 38.4 | 39.0 | | | |
| 4096 | 340.7 | 38.4 | 38.7 | 16.9 | 11.2 | 2189 |
| 8192 | 713.1 | 38.5 | 38.8 | | | |

**Qwen3-0.6B** (clean repeat, `results/2026-11-24-prefill-decode-06-rerun/points.jsonl`):

| P | TTFT, ms | p50@ITL, ms | busy, ms/step | GEMM, ms/step | GPU ops/step |
|---|---|---|---|---|---|
| 16 | 26.0 | 23.3 | | | |
| 1024 | 25.9 | 23.8 | 6.37 | 2.26 | 1661 |
| 2048 | 36.0 | 29.4 | | | |
| 4096 | 70.1 | 29.3 | 6.38 | 2.33 | 1661 |
| 8192 | 149.7 | 29.3 | | | |

Points 32, 128 (both models) and 64, 256, 512 (0.6B) are in the files; omitted here.
GPU ops/step = kernels plus memset / memcpy, as the torch profiler counts them (8B, nsys:
2,106 kernels + 83 memset / memcpy).

**Where one step goes, Qwen3-8B, P = 1024** (medians over steps; my breakdown of the
traces, kernels classified by name):

| | Prefill (torch profiler, one forward) | Decode (nsys, 32 steps) |
|---|---|---|
| Wall time | span 94.6 ms | 45.3 ms per step under nsys (31.2 without) |
| GPU busy | 89.7 ms (95%) | 15.8 ms (35%) |
| GEMM with weights | 63.7 ms (67%) | 10.1 ms, 253 kernels |
| Attention (FlashAttention) | 3.4 ms (4%) | 0.55 ms, 72 kernels |
| Small kernels (RMSNorm, rotary, adds, SiLU, copies) | 22.7 ms (24%) | 5.1 ms, 1781 kernels |
| GPU idle | 4.9 ms (5%) | 29.4 ms (65%) |
| CPU side | - | CUDA API 13.2 ms (2192 calls, 2106 of them kernel launches), rest ~32 ms Python + dispatcher |
| Host syncs | - | 2 per step, ~12 µs together |

</details>

## Sanity check
1. Decode memory floor: weights read per step 15.14 GB (16.38 GB minus `embed_tokens`,
   1.24 GB) / 1.76 TB/s = 8.61 ms (the hypothesis rounded it to 15.2 GB, 8.64 ms).
   p50@ITL = 31.2 ms is 3.6x above it; vLLM (11.2 ms) is 1.3x above.
2. Decode GEMM time 10.7 ms = 15.1 GB at ~1.4 TB/s (~80% of the measured 1.76 TB/s): the
   GEMMs themselves read weights about as fast as vLLM's do.
3. Prefill: 13.9 GFLOP x 1024 = 1.42e13 FLOP; over the GEMM time 63.7 ms that is
   223 TFLOP/s = 0.84 of the measured 265.9 TFLOP/s peak; over the whole span 0.57.

## Hypothesis check
Pre-registered falsifiers from the hypothesis file, checked against the measurements.

| # | Pre-registered prediction | Measured | Verdict |
|---|---|---|---|
| 1 | TTFT is flat on short prompts: TTFT(256) / TTFT(16) <= 1.2 | 1.01 | hit |
| 2 | TTFT(8192) = 0.59-0.81 s, above vLLM's 0.485 s | 0.713 s | hit |
| 3 | Decode is launch-bound: ITL 8B / 0.6B ~ kernel ratio (<= 1.45), not the weight ratio (~13) | 1.31 | hit |
| 4 | ITL above the memory floor of 8.64 ms | 31.2 ms | hit |
| 5 | GPU busy per decode step within 25% of 11.2 ms | 16.0 ms | miss: a ~2.7 µs floor per small kernel was not in the model |
| 6 | ITL flat with context: p50@ITL(8192) - p50@ITL(1024) <= 1.1 ms | +7.2 ms | miss: a step at 2048 tokens, cause not found |

TTFT(1024) within 25% of vLLM's 86 ms also held (92.5 ms, +8%), but the prediction was
partly built in: prefill efficiency was derived from that same 86 ms.

**So what.** The hits show that a first-principles model (kernels x launch cost, bytes /
bandwidth, FLOPs / compute) is good enough to tell, *before renting a GPU*, where the
time will go and which lever matters. It predicted the launch-bound decode, the
compute-bound prefill and the knee near 300 tokens, all within the ~8% spread between
hosts. The misses add two corrections to the model: a ~2.7 µs floor per small GPU
kernel (5.3 ms of the 16 ms busy time, and the case for kernel fusion), and a step in
HF eager at 2048 tokens that still needs one trace to explain.

## Observations
1. TTFT has a flat part: TTFT(256) / TTFT(16) = 1.01 (falsifier: more than 1.2). Shelf
   ~34 ms for 8B, ~26 ms for 0.6B.
2. Above the knee TTFT is linear: through 1024 and 2048, TTFT = a + b·P with
   a = 10.7 ms, b = 0.080 ms per token (8B). The knee (intersection with the shelf) is at
   ~292 tokens (estimate; grid points 256 and 512). 0.6B, through 2048 and 4096:
   b = 0.0167 ms per token, a ~ 1.9 ms, knee ~1447 tokens.
3. TTFT(1024) = 92.5 ms vs vLLM 86 ms (+8%); TTFT(8192) = 713 ms, inside the predicted
   0.59-0.81 s and above vLLM's 0.485 s for an 8192-token chunk.
4. Decode p50@ITL = 31.2 ms (8B) and 23.8 ms (0.6B) at P = 1024; ratio 1.31 (falsifier:
   more than 1.45). Ratio of GPU ops per step: 2189 / 1661 = 1.32. Ratio of weights read:
   ~13.
5. GPU busy per decode step: 16.0 ms (8B), predicted 10.7 ms: +49%, and +43% over vLLM's
   11.2 ms (the falsifier allows 25%). GEMM part 10.7 ms = prediction; the extra 5.3 ms is
   1,936 non-GEMM operations (mostly small kernels, plus 72 attention kernels and 83
   memset / memcpy) at ~2.7 µs each; the median small kernel in the nsys trace also takes
   2.7 µs.
6. busy grows with context by ~0.30 ms per 1k tokens (predicted 0.31). ITL does not stay
   flat: it steps up between 1024 and 2048 by +7.2 ms (8B) and +5.6 ms (0.6B) = 0.20 ms
   per layer in both models, and is flat again from 2048 to 8192.
7. nsys, decode: 2 host syncs per step take ~12 µs together; before most small kernels
   the GPU is idle for 5-18 µs (median ~11 µs). Gaps drop to ~1 µs only around the three
   back-to-back MLP GEMMs (~63 µs each): between them and for ~6 kernels after the last
   one, then return.
8. Under nsys the decode step grows from 31.2 to 45.3 ms; GPU busy does not change
   (15.8 vs 16.0 ms).

![Inside one layer: kernels and GPU idle on a time axis](img/2026-11-24-prefill-decode-layer.png)

**Figure 4.** *The 57 kernels of one decoder layer on a real time axis. After small
kernels, the GPU sits idle for ~11 µs. Only behind the three MLP matrix multiplies does
the CPU get ahead; then ~6 kernels run back to back before the gaps return.*

## Interpretation
1. **Decode is held by the CPU, not by the GPU or memory.** Kernel launches are
   asynchronous; the GPU idles only when the stream queue is empty. In eager mode the
   CPU needs ~14 µs to enqueue a kernel (Python, PyTorch dispatcher, driver; (31.2 ms -
   0.5 ms tail) / 2189), and the GPU runs most small kernels in 2-5 µs, so the queue is
   empty almost all the time (Obs. 7). The queue fills only behind the three long MLP
   GEMMs (~63 µs each), for a few kernels. Syncs are not the cause (Obs. 7). The 8B /
   0.6B ratio equals the ratio of kernel counts, not of bytes (Obs. 4): the fingerprint
   of a launch-bound step. The mechanism, drawn:
   [P01](../notes/patterns/P01-launch-bound-decode.md).
2. **~70% of the CPU time is Python and the dispatcher, not the driver** (decode
   breakdown, under nsys). This is why CUDA Graphs help so much: they skip the whole path.
3. **The GPU part has a floor per kernel.** ~1,800-1,900 small kernels cost ~2.7 µs each
   regardless of size (launch of the grid, first HBM reads, reductions, completion):
   5.3 ms of the 16.0 ms busy. CUDA Graphs do not remove it; kernel fusion does.
4. **Prefill is held by the GPU.** The GPU is busy 95% of the span. The GEMMs run at 0.84
   of peak; the rest of the efficiency goes to small memory-bound kernels (24%): they
   move activations [1024 x 4096] and wider through HBM many times and do little math.
   Attention is 4% at P = 1024; the causal mask is one op per forward (Figure 5).
5. **Prefill is a + b·P, not efficiency x P.** b is the GPU time per token through all
   weights; a (10.7 ms) is paid once per forward: per-kernel fixed costs and weight reads
   not hidden under compute. The knee sits right of the ridge (151) because the CPU
   launch shelf (~34 ms) is higher than the memory floor (~9 ms), and left of the naive
   estimate shelf / b = 425 tokens by a / b ≈ 134 tokens.
6. **The 0.6B model uses the card worse.** Per-GEMM fixed time (~8 µs, estimated from
   averages) is ~20% of an average decode GEMM kernel for 8B (60 MB) and ~70% for 0.6B (6
   MB): Little's law — keeping 1.76 TB/s busy at ~0.5-1 µs latency needs ~1-2 MB in
   flight, the size of a whole small matrix. Prefill efficiency from the TTFT slope b,
   weight FLOPs over the measured 265.9 TFLOP/s: 0.65 (8B) vs 0.20 (0.6B); 0.70 vs 0.36
   after counting attention on the fitted range of P.

![Where prefill time goes](img/2026-11-24-prefill-decode-prefill.png)

**Figure 5.** *Prefill of a 1024-token prompt: the GPU is busy 95% of the time and spends
two thirds of it in matrix multiplies running at 0.84 of the measured peak.*

Pattern card: [P01 · Launch-bound decode](../notes/patterns/P01-launch-bound-decode.md):
how to recognise it in another system and what fixes it.

## What did not work / surprises
1. **busy +49% over the prediction** (Obs. 5): the hypothesis modelled GPU time as bytes
   / bandwidth and missed the per-kernel floor of small kernels.
2. **ITL step at ctx 1024 → 2048** (Obs. 6): not explained. Not in busy, same kernel
   count, same in both models, 0.20 ms per layer. Candidates (assumed): the CUDA caching
   allocator going to `cudaMalloc` / `cudaFree` as DynamicCache grows via `torch.cat`, or
   a change of SDPA path. No trace exists above ctx 1024; production engines preallocate
   KV (paged KV), so the step is likely specific to HF eager. Check: one nsys trace at
   ctx 2048 on the next GPU run.
3. **nsys inflates the CPU side** (Obs. 8): ~6-7 µs per launch with CUPTI and device-side
   event tracing. GPU times from traces are kept as is; CPU times as a structure only.
4. First-number TTFT and this run agree to 8% on the same card type: treated as the noise
   band between hosts for this record (one host per run).

## Context: reference points
1. vLLM 0.32.0, same card type ([first-number](2026-10-25-first-number.md), our baseline):
   p50@TTFT = 86 ms at 1024 tokens, p50@ITL = 11.2 ms at C = 1. HF eager: 92.5 ms (+8%)
   and 31.2 ms (2.8x).
2. Decode memory floor 8.61 ms; vLLM is at 1.3x of it, HF eager at 3.6x.
3. Price per 1M tokens here = price per hour x decode step (generation only, 100%
   utilization). First-number's \$3.563 for vLLM at C = 1 also counts the prefill of
   1024-token prompts per 256 output tokens.

## Next
1. CUDA Graphs and `torch.compile` on the same model and card: measure the levers in
   Figure 2 instead of calculating them.
2. One nsys trace of decode at context 2048 (DynamicCache): does the 0.20 ms per layer
   step come from allocator calls (`cudaMalloc` / `cudaFree` and syncs on the CUDA API
   row) or from a different attention kernel (GPU busy grows)?

---

**More from this lab.** Other experiment records: [experiments](./). Patterns, short
checklists for diagnosing your own system:
[P01 · Launch-bound decode](../notes/patterns/P01-launch-bound-decode.md).
New records and patterns appear here as I measure them: to get them,
[★ star or watch the repository](https://github.com/vkolupaev/gpu-infra-lab) (the buttons
are at the top right of the repository page).
