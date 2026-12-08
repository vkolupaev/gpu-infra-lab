# gpu-infra-lab

Reproducible measurements of LLM inference systems and their economics:
throughput, latency (p50/p95/p99), TTFT, and cost per 1M tokens on rented GPUs.

## Latest result
**[The GPU sat idle 49% of every token: fixing the engine cuts LLM cost 2.8x](experiments/2026-11-24-prefill-decode.md)**

Qwen3-8B on one A100, batch 1: HF transformers (eager) generates a token every 31.2 ms,
vLLM on the same card every 11.2 ms: **\$9.66 vs \$3.47 per 1M tokens**.
**A faster card would not close the gap:** the GPU sits idle 49% of every step while the
CPU launches ~2,100 small kernels. The engine closes it: CUDA Graphs and kernel fusion.

![What each lever is worth per token](experiments/img/2026-11-24-prefill-decode-levers.png)

## Experiments
Newest first; one line per record.

1. 2026-11-24 · [waves-rr05](experiments/2026-11-24-waves-rr05.md): a load-test trap:
   identical request lengths make the median TTFT 4x worse (485 vs 121 ms) on the same
   vLLM server. The obvious fix, a second GPU, would cost ~1.9x per token.
2. 2026-11-24 · [prefill-decode](experiments/2026-11-24-prefill-decode.md): the engine,
   not the card: a 2.8x cost gap per token at batch 1 (HF eager vs vLLM, Qwen3-8B, A100).
3. 2026-10-25 · [first-number](experiments/2026-10-25-first-number.md): vLLM baseline,
   Qwen3-8B on A100: TPOT, TTFT and \$ per 1M tokens at concurrency 1 / 8 / 32.

## Patterns
Short cards for diagnosing your own system: signature, mechanism, levers.

1. [P01 · Launch-bound decode](notes/patterns/P01-launch-bound-decode.md): the GPU waits
   for the CPU to launch small kernels. CUDA Graphs and kernel fusion fix it; a faster
   GPU does not. Applies to eager decode at small batch, when the GPU is busy for less
   than half of each step.

## How numbers are produced
- Question and hypothesis, with falsification criteria, are committed before the run in a
  separate commit.
- Code is committed before the run and every record stores its git commit; results arrive
  afterwards in a separate `exp(...)` commit.
- Every result is checked against a first-principles bound: memory bandwidth, FLOPs or capacity.
- Raw tool outputs are kept in `results/raw/<group_id>/`, so derived fields can be recomputed
  without renting a GPU again.
- One variable changes per experiment; each engine configuration is its own file in `configs/`.
- p99 from fewer than 200 requests is flagged as approximate (`p99_reliable: false`).
- Model revision is pinned by commit sha, the base image by digest.
- Derived fields of every committed run are recomputed from raw outputs by the test suite on
  every commit. After cloning, enable the hook: `git config core.hooksPath .githooks`.

## Layout
- `Dockerfile` - lab image: pinned official vLLM image + profiling tools
- `bench.py` - runs `vllm serve` + `vllm bench serve`, writes one record per run (schema v1)
- `configs/` - one YAML per engine configuration
- `scripts/` - provider checks, hardware sanity checks, bootstrap
- `pytorch/` - Block 1 lesson scripts (PyTorch, HF transformers): one script per experiment, points to `results/<date>-<slug>/points.jsonl`
- `results/runs.jsonl` - all runs, one JSON record per line; `results/raw/` - untouched tool outputs
- `experiments/` - experiment notes (question -> hypothesis -> result -> interpretation)
- `notes/` - comparisons and decisions
- `CLAUDE.md` - working rules for Claude Code in this repository

## Reproduce a run
On the GPU host, inside the lab image, export the image ref with its digest from
[`notes/images.md`](notes/images.md), then run:

    export LAB_IMAGE=ghcr.io/vkolupaev/gpu-infra-lab:<tag>@<digest>
    python3 bench.py run --config configs/qwen3-8b-bf16.yaml --provider <name> --price-per-hour <usd>

`bench.py run` checks the hardware first (`scripts/hwcheck.py` -> `hwcheck.json`; it stops
unless the verdict is OK, `--allow-suspicious` continues) and logs `nvidia-smi` once a second
to `gpu-monitor.csv` while the server runs. Raw outputs go to `results/raw/<group_id>/`.

Copy `results/` back to the laptop before destroying the instance, also when a run fails:
if the server fails before the first record, its `server.log` is the only copy of the error.
Raw directories with no records in `runs.jsonl` are committed only when an experiment note
or a file in `notes/` refers to them as evidence.

Plots are not drawn on the host. After copying `results/` back, on the laptop:

    python3 scripts/plot_gpu_monitor.py results/raw/<group_id>

## Compare points
One JSONL line is one sweep point. For `bench.py` runs that is `results/runs.jsonl`
(schema v1). Experiments without `bench.py` write `results/<experiment>/points.jsonl`:
each line holds the swept variable, the metrics with units in the key name
(`ttft_ms`, `mem_peak_mib`, `tokens_per_s`) and the context (`gpu_name`, git commit,
`timestamp_utc`). Nesting is fine; columns are addressed by dotted paths.

    python3 scripts/table.py results/runs.jsonl --group <group_id>
    python3 scripts/table.py results/<experiment>/points.jsonl --col batch --col 'ttft_ms=p50@TTFT, ms'

`--col path[=label]` adds one column (repeatable). `--cols` is a shorthand for several:
it splits on a comma not followed by a space, so `p50@TTFT, ms` stays one label.
`raw:<key>` reads a field of the raw `vllm bench serve` result of a bench record.

    python3 scripts/plot_sweep.py results/runs.jsonl --group <group_id> --logx --out <png>

One panel per `--y`, panels share the X axis; `+` puts metrics of the same unit on one
panel. `--x` can be any metric, e.g. `--x results.output_throughput_tps --y results.ttft_ms.p95`.

## Commit rules
Conventional Commits, English, imperative, subject <= 72 chars:
`<type>(<scope>): <summary>`; types: feat, fix, refactor, build, docs, test, chore, exp.
- Commit code BEFORE a run: every record stores the git commit that produced it.
- Commit results AFTER a run as a separate `exp(...)` commit with the key number in the body
  and `Run-Group: <group_id>` in the footer.
- Never amend or force-push a commit that a record points to.
- No employer data in this repository.

Status (2026-12-08): three experiment records published (see Experiments). Next: measuring
CUDA Graphs and kernel fusion on the same model and card.
