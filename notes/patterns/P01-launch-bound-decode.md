# P01 · Launch-bound decode: the GPU waits for the CPU

A performance pattern: how to recognise it, why it happens, what fixes it and what does
not. Living card: new evidence is added as rows, not as new cards.

## Signature
- Time per generated token (ITL) is far above the memory floor (weights / HBM bandwidth)
  while the GPU is busy only a fraction of each step: GPU busy / ITL < ~0.5.
- ITL barely depends on context length and on model width: two models of very different
  size differ in ITL by the ratio of their **kernel counts**, not of their weights.
- In a trace (Nsight Systems): gaps of ~10 µs between most kernels on the GPU row, the
  CPU busy all step with launch calls, and few or no long synchronizations.
- Typical setting: eager PyTorch / HF transformers `generate()`, batch 1, no CUDA Graphs.

## Mechanism
![Stream queue: full, empty, host sync](img/P01-launch-bound-decode.png)

**Figure.** *A — the CPU is ahead and the GPU never waits. B — eager decode: each launch
takes longer than the kernel, so the GPU idles between kernels. C — a host sync empties
the queue; rarely the main cause.*

Kernel launches are asynchronous: the CPU puts a command into the stream queue and moves
on; the GPU idles only when the queue is empty. In eager mode the CPU spends ~10-15 µs per
kernel (Python, the PyTorch dispatcher, the driver call), while most decode kernels run
in ~3-5 µs. The producer is slower than the consumer, so the queue stays empty (Little's
law: L = λ · W ≈ 0) and the step time is the CPU's launch time: kernels per step × cost
per launch. The queue fills only behind long kernels (large GEMMs), for a few kernels.

## Levers (in order of effect)
| Lever | What it removes | Expected effect | Status |
|---|---|---|---|
| Inference engine with CUDA Graphs (vLLM, TensorRT-LLM, `torch.compile(mode="reduce-overhead")`) | per-kernel CPU launch cost: the whole step is one launch | step ≈ GPU busy | calculated |
| Kernel fusion (`torch.compile`, fused RMSNorm, SiLU·mul, attention kernels) | per-kernel GPU floor (~2-3 µs) of many small kernels | step → near the memory floor | calculated; vLLM measured there |
| Faster CPU core (eager only, as a stopgap) | part of the launch cost (~70% of it is Python + dispatcher) | proportional to single-thread speed | assumed |
| Batching | nothing per step, but B tokens share one step | throughput × ~B, step about the same | measured elsewhere |

**Does not help:** a GPU with more bandwidth, memory or FLOP/s — the GPU already waits
most of the step. Fewer host syncs — they are usually not the cause (check first).

## How to check
1. Measure ITL and GPU busy per step (torch profiler: sum of kernel time per step).
   Busy share well below 1 → suspect this pattern.
2. Compare two model sizes: ITL ratio ≈ kernel-count ratio → launch-bound;
   ≈ bytes ratio → memory-bound.
3. Nsight Systems with NVTX ranges per step: count CUDA API time vs step time, look at
   gaps between kernels and at synchronization calls.

## Evidence
| Record | Conditions | ITL | GPU busy | Memory floor | With the fix |
|---|---|---|---|---|---|
| [prefill-decode](../../experiments/2026-11-24-prefill-decode.md) | Qwen3-8B BF16, A100 SXM 80 GB, HF eager, batch 1, ctx 1024 | 31.2 ms | 16.0 ms (51%; 35% under nsys) | 8.64 ms | vLLM 11.2 ms on the same card type: 2.8x lower cost per token |
| same | Qwen3-0.6B, same setup | 23.8 ms | 6.37 ms | 0.68 ms | ITL ratio 8B / 0.6B = 1.31 ≈ kernel ratio 1.32; weights ratio ~13 |

## Open
- CUDA Graphs and `torch.compile` effect on the same model: calculated, not yet measured.
- An ITL step of +0.20 ms per layer at context 1024 → 2048 in HF eager, outside GPU busy;
  likely allocator calls as the KV cache grows; not yet traced.
