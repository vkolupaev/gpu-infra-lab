# KV-cache-aware routing with llm-d: approach and decisions

The working plan of an experiment: what is built, how it is measured and why. Decisions
and their reasons are at the end.

Versions: llm-d v1.1.0 (router `llm-d-router` v1.1.0), guide "Optimized Baseline" on the
`release-1.1` branch; fallback v1.0.0 (decision 6). The facts in section 9 were first read
at v1.0.0 and re-checked against the v1.1.0 tag on 2026-12-11.
https://github.com/llm-d/llm-d/tree/release-1.1/guides/optimized-baseline

<details>
<summary>Notation</summary>

| # | Symbol | Meaning | Unit |
|---|---|---|---|
| 1 | N | number of replicas of the model | — |
| 2 | D | tokens of all active conversation histories | tokens |
| 3 | C1 | KV cache capacity of one replica: KV budget / KV per token | tokens |
| 4 | L | D / C1, the load in replicas' worth of KV | x |
| 5 | Useful KV | the part of the fleet's KV that holds distinct histories, not copies | replicas' worth |
| 6 | N_cache | ceil(D / C1), replicas needed to hold every active history once | — |
| 7 | λ, T, L̄ | new conversations per second, time a conversation stays active (pauses included), mean history length; D = λ x T x L̄ (Little's law) | 1/s, s, tokens |
| 8 | KV per token | layers x KV heads x head size x 2 (K and V) x bytes per value | bytes |
| 9 | K | turns of one conversation, the first included | — |
| 10 | S | tokens of the message a conversation starts with (the document) | tokens |
| 11 | E | replicas a conversation touches under random routing: N x (1 - (1 - 1/N)^K); each touch is one full prefill of the history, so while L <= 1 about (E - 1) / (K - 1) of the repeat turns recompute it, against none with prefix-aware routing | — |
| 12 | M | conversations active at the same time; D is about M x (S + K x tokens added per turn) | — |
| 13 | S_end | tokens of one conversation at its last turn: the document, all questions and answers | tokens |
| 14 | k | the router's token estimate (bytes / 4) over the real token count; 1.34 on this load's text (measured) | x |

</details>

## Approach

### 1. Requirement

1. Do not recompute the prefill of a conversation's history for its repeated requests.
2. Context length: up to 128K tokens today, may grow to 1M.
3. Several replicas of one model; the model itself is a free choice. It is chosen to
   hold a 128K context (decision 5).
4. The result is shown as a live demo, plus runs under load recorded beforehand.

### 2. Options

Running several replicas of one model is data parallelism at the serving level: weights
and KV cache are duplicated per replica, and the KV cache is state local to a replica.
The options differ in how a repeated request meets its cached history.

| # | Option | How a repeated request finds its history | Cost |
|---|---|---|---|
| 1 | Sticky sessions by conversation ID | the balancer pins a conversation to one replica | the client must send an ID; a hot replica stays hot; history lost once evicted |
| 2 | **Prefix-aware routing (llm-d), built here** | the router picks the replica that probably holds the longest cached prefix, balancing load among such replicas | approximate view of the cache; one more component on the request path |
| 3 | Shared KV tier / KV offload | any replica loads the history's KV from CPU memory, disk or a remote store | transfer time and extra infrastructure; the next lever towards 1M |

llm-d ships guides for option 3 (`tiered-prefix-cache`, `p2p-kv-cache-sharing`) and a
session-ID data producer (`session-id-producer`) close to option 1; neither was checked
in detail.

### 3. Problem

1. A fleet serves one model from N vLLM replicas behind a plain load balancer that picks a
   replica at random.
2. A multi-turn request carries the whole conversation history. vLLM keeps the KV cache of
   that history only on the replica that served the previous turn.
3. With random routing, the next turn lands on another replica with probability
   (N - 1) / N, and that replica computes the prefill of the whole history again. Over
   many turns every replica holds a copy of every conversation: about N copies, so the
   useful cache of the fleet is about one replica's worth.
4. Prefix-aware routing keeps one copy per conversation, so the useful cache of the fleet
   is about N replicas' worth.
5. So with prefix-aware routing, the number of replicas needed to hold every history is
   N_cache = ceil(D / C1). Past it, more replicas add no cache hits; replicas may still be
   needed for compute, so a fleet needs max(N_cache, N_compute), where N_compute comes
   from the replica's measured capacity at the latency target. D itself follows from the
   traffic: D = λ x T x L̄ (Little's law), so N_cache grows with new conversations per
   second, how long users stay and how long histories get. With random routing, no N
   brings the hits back once D > C1: only more KV per replica does (FP8 KV cache, a larger
   GPU, KV offload).

![Two paths and where the KV cache of each conversation lives](../experiments/img/llmd-prefix-routing-paths.png)

**Figure 1.** *Two replicas, each with KV room for two conversations (illustrative units).
(1) Each replica holds its own copy of the weights: data parallelism. (2) llm-d sends
every turn of a conversation to the same replica. (3) Four conversations still fit. (4)
Random routing copies every conversation to every replica: the fleet holds one replica's
worth. (5) With four conversations, half the copies are evicted, and their next turns
recompute the whole history.*

![Hit rate against the total size of active histories](../experiments/img/llmd-prefix-routing-capacity-window.png)

**Figure 2.** *Model (upper bound), not a measurement: hit rate = min(1, useful KV / L),
two replicas. (1) Random routing starts losing histories at one replica's worth. (2)
Between the thresholds llm-d keeps every history. (3) llm-d starts losing them at the
fleet's worth. (4) The shaded area is the prefill llm-d saves: GPU work not repeated. (5)
Past both thresholds, llm-d still hits N = 2 times as often. The model assumes equally
active histories, eviction that keeps an equal share of each history, and an exact
router; the runs measure the real curves.*

![What adding replicas does on each path](../experiments/img/llmd-prefix-routing-scaling-n.png)

**Figure 3.** *Model (upper bound), not a measurement. (1) With llm-d each new replica
adds its KV to the fleet's useful KV. (2) With random routing it adds only another copy.
(3) At a fixed load of four replicas' worth, random routing stays at 25% for any N. (4)
llm-d reaches 100% at N_cache = 4; more replicas add no cache hits. The rising line is
useful memory, not cost: every replica is another GPU with its own copy of the weights.*

### 4. What is compared

1. Same replicas, same model, same vLLM flags, prefix caching on in both paths.
2. Path A, "llm-d": client -> router (EPP with an Envoy sidecar, Standalone Mode) -> the
   picked replica.
3. Path B, "bypass": client -> plain Kubernetes Service -> a random replica. The client
   opens a new connection for every request: a Service picks a pod per TCP connection,
   so a keep-alive client would stick to one pod.
4. Same workload, same warm-up, repeated runs; the paths differ in routing only. Flow
   control is off in the Optimized Baseline guide, so it is not a hidden difference.

### 5. Metrics

| # | Metric | How it is computed | Why it matters |
|---|---|---|---|
| 1 | `TTFT`, `E2EL` | per request at the client, tagged with the turn number; `p50`, `p95` | what the user waits for |
| 2 | Prefix cache hit rate | delta `vllm:prefix_cache_hits_total` / delta `vllm:prefix_cache_queries_total` over the run (tokens), per replica and fleet; it counts all prompt tokens, the new message included, so it reads below the models in Figures 2 and 3 (history tokens only) even with a perfect router | whether the history is found or recomputed |
| 3 | Recomputed prefill tokens | queried tokens - hit tokens | the GPU work llm-d is meant to remove |
| 4 | Routing overhead | path A minus path B on requests with nothing to reuse (first turns, short requests); `llm_d_epp_plugin_duration_seconds` | what llm-d costs where it cannot help |
| 5 | KV usage, queue, preemptions | `vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_preemptions_total` per replica | where the KV cache runs out and the load is uneven |

### 6. Design of the load

1. **Model and hardware** (decisions 5 and 13): Qwen3-4B-Instruct-2507 in BF16, native
   context 262K, on 2x L40S (decision 17; 2x L40 with the same 48 GB on 2026-12-12).
   1. KV per token = 36 layers x 8 KV heads x 128 x 2 (K and V) x 2 bytes = 144 KiB;
      one 128K conversation needs 18 GiB.
   2. KV budget per GPU = 0.9 (vLLM's default `gpu_memory_utilization`) x memory -
      7.45 GiB of weights - about 1.5 GiB overhead (an assumption, to be checked in the
      vLLM startup log): about 31.5 GiB on a 48 GB card (about 45 GiB), so 1.75 such
      conversations fit on one replica and 3.5 on two. Measured on 2x L40 (2026-12-12):
      31.34 GiB of KV memory and 1.51 GiB of overhead, so C1 = 221,696 tokens, 1.69
      conversations of 128K per replica; the same on 2x L40S (2026-12-13). C1 is about 3%
      below 31.34 GiB / 144 KiB because vLLM commits 3464 blocks of 64 tokens, 30.45 GiB.
   3. On an RTX 3090 (24 GiB) the budget is about 12.6 GiB: 0.7 of a conversation per
      replica in BF16, 1.4 with FP8 KV cache.
2. **Workloads.** Users decide how long a conversation starts, so three shapes of
   traffic are measured, each on both paths (decision 10):
   1. **Long start** (a pasted document or RAG context of tens of thousands of tokens),
      the capacity series - the center of the demo. The axis is the total size of the
      active histories in tokens relative to the KV capacity of one replica: 0.5x, 1x,
      1.5x, 2x, 2.5x. Memory runs out by tokens, not by the number of conversations: a
      conversation that starts with a 100K document fills memory at once. Expected:
      bypass loses hits above 1x (one replica's capacity), llm-d above 2x (the fleet's).
      The same series shows the point at which `p95@TTFT` crosses a set threshold.
   2. **Short start with long answers** (a chat from scratch, answers of about 1K
      tokens): the hit rate by turn number. The router indexes prompts, not the model's
      answers, so it recognizes only the previous prompt in the next one; a pod stays
      sticky only while answer + new message <= 25% of the previous prompt. Expected:
      llm-d misses on the first turns, until the history is about 4x the per-turn
      growth. Run on the simulator (the effect is in the router), one point on GPU if
      time allows.
   3. **An illustrative blend - an assumption, not measured traffic:** 70% short-start
      chats and 30% long-start conversations, one run per path, plus how the
      conclusion moves with the share of long starts. The overall effect is roughly the
      sum of share x effect per shape (approximate: the shapes share one KV memory).
3. **Turns:** one realistic pause between turns; every request tagged with its turn
   number.
4. **Checks beyond the minimum:**
   1. Routing overhead on first turns and short requests: where llm-d only adds latency.
   2. Hit rate and queue per replica: whether the load stays balanced.
   3. Same outputs on both paths at temperature 0: compare the texts of N requests. Only
      if they differ does a control run with a unique `cache_salt` per request (no cache
      hits) separate cache effects from batch-composition noise.
   4. For the Q&A only: a replica failure; scaling to N replicas (computed, Figure 3:
      with random routing more replicas do not raise the hit rate once D > C1); cache
      isolation between clients (`cache_salt`, and TTFT as a timing side channel).
5. **Out of scope: agent workloads.** Agents differ from people in a chat: a long
   prefix shared by all sessions (system prompt and tool definitions), large tool
   outputs appended to the history (which can break stickiness, as in section 6.2.2), no
   pauses between steps, branches with a common start. Whether users and agents should
   share one pool or get separate ones is a next step; llm-d v1.1 has guides for agentic
   traffic (`agentic-api`, `agent-substrate`, `turn-priority-fairness`), not read yet.

### 7. Stages

| # | Stage | Done when |
|---|---|---|
| 1 | Docs | every open question of the design has an answer with a link (section 9) |
| 2 | Local stack on kind, no GPU: `deploy/` checks, router, two `llm-d-inference-sim` pods, bypass Service | both paths answer; one conversation stays on one pod via llm-d, goes to random pods via bypass; simulated hit counters move |
| 3 | GPU VM: k3s with GPU access, two vLLM replicas, both paths, router calibrated (`peakPrefillThroughput`) | a pod sees the GPU; prefix cache counters move; one script brings the setup up from a clean VM in a measured time |
| 4 | Load and measurement script; Question and Hypothesis written before the runs | per-request TTFT / E2EL with turn numbers and vLLM counters before and after each run in `results/<date>-<slug>/` |
| 5 | Runs and analysis: the capacity series on both paths | one side-by-side table; raw data copied off the VM |
| 6 | Demo: live screen, options, minute-by-minute script, 5-7 slides | the script runs end to end |
| 7 | Q&A notes, including the 1M boundary | likely questions have answers |
| 8 | Full run and a recorded backup, on the machine kept for the demo | the recording exists |
| 9 | Demo day on the same machine: check, rehearse, run | the demo is held |
| 10 | Experiment record in this repo | versions, model sha, image digests, chart versions, raw data and how to reproduce are recorded |

### 8. Risks and fallbacks

| # | Risk | Mitigation or fallback |
|---|---|---|
| 1 | Kubernetes with GPU on a rented VM does not come up (main risk) | in order: 2x RTX 3090 VM with FP8 KV cache; one GPU shared by two replicas; llm-d on the simulator plus real numbers from two vLLM replicas without Kubernetes, clearly separated. A checkpoint fixed in advance decides the final switch |
| 2 | No other provider to fall back to | container-only offers cannot run Kubernetes; the VM providers checked earlier failed on payment or on-demand capacity (`notes/providers.md`) |
| 3 | The effect is small while the KV fits: below one replica's worth, random routing also keeps nearly every history (Figure 2); about 1/N of turns reach the previous replica, the rest recompute only the turns that replica missed | 128K histories and the capacity series past 1x |
| 4 | The rented host disappears | bring-up script; raw data off the VM after each run day; the machine kept from the rehearsal to the demo (decision 8) |
| 5 | The router's TTFT estimate is calibrated on short chunks (8192 tokens); at 128K attention costs more, so the router underestimates TTFT | stated as a limit |
| 6 | The live demo fails | rehearsal on the kept machine; a recorded backup |
| 7 | llm-d is young: 1.0 came out in October 2026, and two bugs in the sizing of the router's prefix index (#3476, #3848) made the router treat evicted histories as cached; v1.1.0 fixed them seven weeks later | measured as released on v1.1.0; the engine-side hit rate per replica shows where the router's view and the real cache disagree. For adoption: pin versions, re-test on every upgrade, watch engine-side hit rate in production; an independent check of the router's accounting is a separate task |
| 8 | The router does not see the model's answers: if a turn adds more than a quarter to the history (short chats with long answers, large tool outputs), the pod stops being sticky and the turn may land on a replica without the cache | measured in section 6.2.2; v1.1.0 can index answers (`indexCompletions`), but only for non-streamed `/v1/completions`, so not here |

### 9. Facts from the docs

<details>
<summary>What the design relies on, with sources</summary>

1. **How the router scores the prefix.** The Optimized Baseline router config runs two
   data producers, `approx-prefix-cache-producer` and `inflight-load-producer`, then
   `prefix-cache-affinity-filter` -> `token-load-scorer`.
   https://github.com/llm-d/llm-d/blob/v1.1.0/guides/optimized-baseline/router/optimized-baseline.values.yaml
   1. The estimate is approximate: the router remembers which prefixes it sent where
      (blocks of at least 64 tokens, up to 131072 tokens matched; block size and index
      size are inferred from pod metrics by default); it does not see evictions in vLLM.
      Token IDs come from a tokenizer-free estimate by default; the vLLM `/render` backend
      is an option.
      https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/README.md
   2. A pod is "sticky" when it probably holds at least 0.80 of the prompt; only sticky
      pods stay candidates. If the best sticky pod's estimated TTFT is worse than the best
      non-sticky pod's by more than 18 s, all pods become candidates again. The estimate
      is the pod's uncached tokens in flight / `peakPrefillThroughput`; with the default
      `ttftEstimate: backlog` it leaves out the request's own prefill (`full` adds it and
      the queue wait). The default throughput, 15928 tokens/s, was measured for Qwen3-32B
      on 2x H100 with TP=2; the guide's table of measured values has none for the GPUs
      used here, so it is recalibrated. The load scorer then favors the pod with the
      fewest uncached tokens in flight.
      https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/scheduling/filter/prefixcacheaffinity/README.md
      https://github.com/llm-d/llm-d-router/blob/v1.1.0/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/README.md
      https://github.com/llm-d/llm-d/blob/v1.1.0/guides/recipes/router/calibration/configuration-matrix.md
   3. Precise scoring from vLLM KV-cache events is a separate guide
      (`precise-prefix-cache-routing`), not the default.
2. **Flow control** is not in the Optimized Baseline config (the values file in item 1):
   off.
3. **Gateway.** Standalone Mode by default: the router and an Envoy sidecar in one pod; no
   Gateway API implementation needed. Router and Envoy request 4 CPU and 8 GiB each by
   default; lowered on kind.
   https://github.com/llm-d/llm-d/blob/v1.1.0/guides/recipes/router/base.values.yaml
4. **Kubernetes Service:** kube-proxy in iptables or nftables mode picks a backend pod at
   random when a connection opens, so per TCP connection, not per request.
   https://kubernetes.io/docs/reference/networking/virtual-ips/
5. **vLLM prefix caching** caches full blocks only; a block hash covers its parent, its
   tokens and extra keys such as `cache_salt`. The counters are in tokens.
   https://docs.vllm.ai/en/latest/design/prefix_caching/
   https://docs.vllm.ai/en/stable/usage/metrics/
6. **Load generators.** llm-d-benchmark (harnesses inference-perf, guidellm,
   vllm-benchmark) and AIPerf exist; an own generator is used (decision 9).
   https://github.com/llm-d/llm-d-benchmark
7. **Simulator.** `llm-d-inference-sim` with the `per-token` latency calculator models
   prefill as overhead + (n - n_cached) x time per token and exports the vLLM prefix cache
   counters, so the capacity series can be rehearsed on kind.
   https://github.com/llm-d/llm-d-inference-sim/blob/main/docs/latency-simulation.md
   https://github.com/llm-d/llm-d-inference-sim/blob/main/docs/metrics.md
8. **GPU in Kubernetes on a rented VM** (decision 11): llm-d ships no working single-node
   GPU recipe (its minikube page lists prerequisites only; installation is "TBD"), so the
   VM runs k3s. With the NVIDIA Container Toolkit installed, k3s adds the NVIDIA runtime
   to its containerd configuration by itself and ships an `nvidia` RuntimeClass; the
   NVIDIA device plugin and the vLLM pods set `runtimeClassName: nvidia`. Check: the node
   reports `nvidia.com/gpu: 2`.
   https://github.com/llm-d/llm-d/blob/v1.1.0/docs/infrastructure/providers/minikube/README.md
   https://docs.k3s.io/advanced#nvidia-container-runtime
9. **FP8 KV cache.** Works on CUDA without native FP8 hardware: on an RTX 3090 (Ampere)
   FlashAttention 2 has no FP8 KV, so vLLM picks the next compatible backend, FlashInfer
   or Triton attention (vLLM v0.32 docs; to be re-checked for v0.34, item 10). Without
   calibration all KV scales are 1.0; vLLM's own stress tests found long-context FP8
   accuracy regressions at 128K on Hopper (largely fixed since in FlashAttention 3); Ada
   and Ampere were not covered.
   https://docs.vllm.ai/en/v0.32.0/design/attention_backends/
   https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/
   https://vllm.ai/blog/2026-04-22-fp8-kvcache
10. **Model server image.** The v1.1.0 guide runs the upstream image
    `docker.io/vllm/vllm-openai:v0.34.0` on NVIDIA GPUs (v1.0.0 ran v0.31.0); it is pinned
    here by digest. The guide's model server patch serves Qwen3-32B at TP=2 with 2 GPUs
    per pod and reads `HF_TOKEN` from a required Secret; this setup changes the model,
    sets TP=1 and one GPU per pod, sets the context length and drops the token
    (decision 12). The image's CUDA version and the host driver it needs are checked
    before renting (the guides' AWS EFA build of the same vLLM version is tagged `cu130`).
    https://github.com/llm-d/llm-d/blob/v1.1.0/guides/recipes/modelserver/components/images/gpu-vllm/release/kustomization.yaml
    https://github.com/llm-d/llm-d/blob/v1.1.0/guides/optimized-baseline/modelserver/gpu/vllm/base/patch-vllm.yaml
    https://github.com/llm-d/llm-d/blob/v1.1.0/guides/recipes/modelserver/components/images/gpu-vllm/aws-efa/release/kustomization.yaml

</details>

## Decisions

| # | Date | Decision | Why | Otherwise |
|---|---|---|---|---|
| 1 | 12-09 | Replicas of one model, not two different models | the KV of a prefix can be reused only by the same model | two models would test routing by model name, with no cache effect to show |
| 2 | 12-09 | llm-d 1.x and its own guides only (exact version in decision 6) | the release is stated in the report; older guides predate its configuration API | time goes into porting old configs instead of measuring |
| 3 | 12-09 | Debug the whole stack on kind with the simulator before renting a GPU | GPU hours go to measurements, not to YAML errors | the VM runs idle while manifests are fixed |
| 4 | 12-09 | Bypass = a plain Kubernetes Service over the same pods | the only difference between the paths is routing | a separate set of replicas would add a second variable |
| 5 | 12-10 | Qwen3-4B-Instruct-2507 in BF16 on 2x L40S; fallback 2x RTX 3090 with FP8 KV cache | the model holds 262K tokens natively; 1.75 conversations of 128K fit per L40S replica, 3.5 per fleet of two (section 6.1); no VM offers with two 80 GB GPUs on the marketplace (2026-12-10) | on 2x RTX 3090 in BF16 one 128K conversation does not fit on a replica (0.7), and the window where llm-d keeps hits while bypass loses them could not be shown without FP8 KV cache or shorter conversations |
| 6 | 12-10 | llm-d v1.1.0 (released 2026-12-07) as released; fallback v1.0.0 with the router's prefix index sized explicitly (`autoTune: false`, `lruCapacityPerServer` = the pod's KV capacity in 64-token blocks) if v1.1.0 does not come up on the local stack | in v1.0.0 the router's prefix index was sized too large in two ways (#3476, #3848), so the router could treat evicted histories as cached - exactly the regime of the capacity series; both are fixed in v1.1.0, and relying on the maintainers' fixes is sounder than patching around them | the capacity series on v1.0.0 would partly measure a known bug; the fresh-release risk is caught on the local stack before a GPU is rented |
| 7 | 12-10 | BF16 for weights and KV cache on the main setup; FP8 KV cache only on the RTX 3090 fallback (both paths alike) and as the next lever (twice the KV capacity) | FP8 KV on both paths would not bias the routing comparison, but its output quality at 128K is unverified: KV scales default to 1.0 without calibration, and vLLM's own tests found long-context FP8 regressions (section 9.9); output quality is out of scope here. On the fallback, FP8 is what makes a 128K conversation fit (1.4 per replica instead of 0.7) | quality at 128K would become a topic of the demo instead of routing |
| 8 | 12-10 | Rent per session until the full rehearsal, then keep the machine to the end of the demo (about 58 h) | the demo runs on the machine that passed the rehearsal and the recorded backup run | a fresh host on the demo day is a new, untested risk |
| 9 | 12-10 | Own load generator in Python | it must tag every request with its turn number, open a new connection per request on the bypass path, pause between turns, run 1-4 concurrent 128K conversations, drive the live view, write results in this repo's format, and stay readable module by module | a ready-made tool (AIPerf, llm-d-benchmark harnesses) would need checking or extra code for half of these, and would itself need explaining |
| 10 | 12-10 | Three workload shapes: long start (capacity series on a token axis), short start with long answers (by turn), an illustrative 70/30 blend; agents out of scope | the start length is the user's choice, not ours; memory runs out by tokens; the router does not see answers, so short starts behave differently | a single long-start workload would show only where llm-d is strongest - a result fitted to the setup |
| 11 | 12-11 | k3s on the GPU VM; kind stays for the local stack without a GPU; the same manifests on both, only the cluster bring-up step differs | k3s runs Kubernetes on a single node and uses the host's NVIDIA runtime directly (section 9.8); GPUs in kind go through Docker device pass-through, one more layer to fail on the main risk of the setup | kind with `nvkind` everywhere: one tool, more ways for the GPU step to fail; minikube with GPUs (llm-d's own page is a stub) goes through Docker pass-through as well |
| 12 | 12-11 | No Hugging Face token: the guide's `HF_TOKEN` variable is dropped from the model server patch | the model is public; no secret is needed on a rented host | a Secret created on every bring-up for no benefit |
| 13 | 12-12 | 2x L40 instead of 2x L40S | the same 48 GB, so the same KV capacity per replica and the same capacity series; the only VM offer with two 48 GB GPUs on the marketplace that day, besides a modified 48 GB RTX 4090 | half the BF16 compute (181 vs 362 TFLOPS dense): a cold prefill of 128K takes about 50-70 s instead of 25-35 s (computed); the routing comparison is unaffected, both paths share the GPUs |
| 14 | 12-12 | NVIDIA device plugin from its Helm chart with `runtimeClassName: nvidia`, scheduled by a hand-set node label `nvidia.com/gpu.present=true`; no Node Feature Discovery, no GPU Operator | one node with known GPUs and a preinstalled driver; the chart only schedules on nodes with an NFD or GPU label | without the label the plugin runs nowhere while Helm reports success; the GPU Operator would also manage the driver and toolkit the VM already has |
| 15 | 12-12 | Router calibrated on the setup: `peakPrefillThroughput` = 10658 tokens/s (one L40, Qwen3-4B, TP=1, chunk 8192, the guide's Job); vLLM `--max-num-batched-tokens=8192` set explicitly to match | the TTFT estimate behind the stickiness break depends on the GPU, model, TP and chunk; 10658 is about 61% of the L40's BF16 peak, inside the 8.7-12.2K computed beforehand | the default 15928 (Qwen3-32B, 2x H100, TP=2) would underestimate the pods' TTFT by about 1.5x and keep a pod sticky longer than its queue justifies |
| 16 | 12-12 | One pod label `app: llmd-model` for the simulators and the vLLM replicas; weights in a host directory shared by both replicas | the same bypass Service and router pool on kind and on the GPU VM; the weights download once per VM | two sets of bypass manifests; two downloads of the same weights on every bring-up |
| 17 | 12-13 | 2x L40S for the runs (a Vast VM on the same host as on 12-12); the router recalibrated | the same 46068 MiB per GPU as the L40, so the same C1 = 221,696 tokens (vLLM log) and the same capacity series; an L40S offer was listed that day, an L40 one was not | the other offer that day, 2x RTX 6000 Ada with 49140 MiB per GPU, would have changed C1 and the token axis of the series; a modified 48 GB RTX 4090 was rejected again (decision 13) |
| 18 | 12-13 | `peakPrefillThroughput` = 18247 tokens/s (one L40S, Qwen3-4B, TP=1, chunk 8192, the guide's Job) | 1.71x the L40's 10658 for twice the BF16 dense peak: about 52% of the L40S peak against 61% on the L40. The memory bandwidth is the same (864 GB/s), so the memory-bound parts of prefill (norms, activations, KV writes) do not speed up; the value was inside the 12.8-21.3K estimated beforehand | keeping 10658 would overestimate the L40S pods' TTFT by about 1.7x and break stickiness earlier than their queues justify |
| 19 | 12-13 | Own load script `scripts/llmd_load.py`: one run is one point; one line per request in `results/raw/<group>/`, one summary line per point in `results/<date>-llmd-prefix-routing/points.jsonl` (as `pytorch/` does), not `results/runs.jsonl`; vLLM `--enable-prompt-tokens-details` on both paths | `bench.py` and schema v1 wrap `vllm bench serve`, which this experiment does not use; cached tokens per request give hits by turn number (first turns against repeat turns), which per-pod counters cannot | per-pod counters only: the hit rate of a whole run, with first turns (misses by design) mixed in |
| 20 | 12-13 | vLLM Deployment with the `Recreate` update strategy; the bring-up script switches off Ubuntu's automatic upgrades on the VM and stops if `dpkg --audit` finds half-configured packages | each pod holds a whole GPU and the node has none spare, so a rolling update waits forever for a GPU for its extra pod (seen on 12-13); an automatic upgrade on the fresh VM installed a new kernel whose NVIDIA module failed to build, which would have taken the GPUs away on the next reboot | rolling updates without downtime need a spare GPU per replica being replaced; with `Recreate` an update costs a few minutes with no replica serving - an operating cost to state, not hide |
| 21 | 12-13 | Two series: turns per conversation (S = 10K, K = 2, 6, 20, M = 10) and capacity (S = 40K, 90K and 60K; L about 0.5-2.5; K = 6), each on both paths | the Service's hit share below L = 1 depends on K (first-touch model, Notation row 11); the threshold in L needs a long start and shows the real cost of a miss; three S separate the cost of a miss from the granularity of placement | one series would mix the effect of K with the effect of memory |
| 22 | 12-13 | Random think time between turns, exponential with a mean of 30 s (assumed), plus one control point with a fixed pause | identical pauses keep the conversations in a round-robin order, the worst case for LRU (no hits past the cache); a random order gives about C1 / D, the model of Figure 2; the control point shows the trap directly | a fixed pause would have measured the load generator, not the routing |
| 23 | 12-13 | The benefit is reported per repeat turn: seconds the user waits for the first token (p50 and p95) and GPU-seconds of prefill not recomputed; money only as a formula with the reader's GPU price | the numerator in the reader's units; GPU prices differ by fleet | a dollar figure at our rental price would not carry over to another fleet |
| 24 | 12-13 | The capacity series runs unattended overnight in tmux on the kept VM, with the hypothesis committed before | the VM was kept overnight anyway (only one host offered L40S); the series takes 2-4 h | the series would have taken the next morning, with the analysis waiting for it |
| 25 | 12-14 | The serving pod of each request: on the router path from the router pod's Envoy access log (`upstream` and `start_time` per request, saved as raw data in `results/raw/2026-12-13-llmd-router-access-log/`; 928 of 928 router requests of the series matched to the load script's lines by start time and duration); on the bypass path none, per-pod counters every 2 s only | the router passes the chosen pod to the proxy in a request header (`x-gateway-destination-endpoint`, [Gateway API Inference Extension, implementer's guide](https://gateway-api-inference-extension.sigs.k8s.io/guides/implementers/#response-from-the-extension)), not back to the client: on the setup a response through the router carried no pod address (checked 2026-12-14); the proxy's own access log records it. The bypass path is random by design, so its placement needs no per-request record | tracing (`pick_endpoints` spans, [llm-d tracing guide](https://llm-d.ai/docs/operations/observability/tracing)): a collector and a router redeploy on the setup a week before the demo, for the same answer |
| 26 | 12-15 | Sizing in whole conversations with headroom: ceil(M / N) x S_end x max(k, 1) <= C1, planned to about 80% of the fleet's KV | a conversation is not split between replicas, and the router's own index fills k times faster than vLLM's cache (Notation rows 13-14). On the 19 router points of the capacity series: 0 misses in 170 repeat turns up to 83% of the fleet's KV, 7 in 130 at 84-95%, 80 in 290 from 98% on (measured) | sizing by the fleet's total tokens (L <= N) looks cheaper by about a fifth and misses near the limit: the router forgets a conversation that vLLM still holds and may send its turn to another replica (4.4 s instead of 0.19 s at 40K words) |
| 27 | 12-15 | The router stays in the guide's default mode: token estimate (bytes / 4) and approximate index. Exact tokenization (`token-producer`, backend `vllm`), the precise mode (KV events from vLLM) and a larger `maxPrefixTokensToMatch` are named as next levers, not tested | headroom removes the effect of k on this setup. The estimate was 1.34x the real count on this load's simple English words; another language or tokenizer needs its own value. For contexts past 128K the index covers only the first 131,072 estimated tokens by default, so the router no longer sees that vLLM has evicted a history (read in the v1.1.0 sources, not measured) | a larger index would have been tuned to synthetic text; the precise mode adds a tokenizer pool and, in the v1.1.0 guide, runs a single router replica |
| 28 | 12-15 | Live view of the demo: an own local page (`scripts/llmd_demo.py`, `scripts/llmd_demo.html`), one conversation per path, the two paths in turn, never at the same time; each run is logged and can be replayed, marked RECORDED | TTFT comes from the client of the measured series; taking turns keeps one path's prefill out of the other's TTFT; the Service picks replicas at random and nothing is scripted; a replay covers a failed VM | Grafana is one more service that can fail during the demo; `tmux` panes do not read for a business audience |
| 29 | 12-15 | The same live view on 8 simulated replicas next to the 2 real ones, with SIMULATOR on the page | with two replicas the Service usually misses once per conversation; the cost grows with the fleet: expected extra misses E - 1 = 1.0 at N = 2 and 3.4 at N = 8 for K = 6 (Notation row 11). First runs on kind: 1 miss (1.00 s of waiting against 0.29 s) and 3 misses (2.42 s against 0.29 s) | 8 GPUs for a minute of demo, or the fleet effect shown only as a formula |
| 30 | 12-15 | The tokenizer service on kind reads its files from the node and needs no network | it downloaded them at every start; when the Hub was out of reach the pod, and the simulators behind it, stayed in CrashLoopBackOff (260 restarts) | the local demo would depend on the network of the day |
| 31 | 12-15 | The simulator is set to the L40S measurement at 40K words: C1 = 221,696 tokens, 104 us of prefill per token; the live view adds the TTFT SLO lines of the series (2 s and 6 s), the tokens and GPU time spent on reading a history again, the memory every replica gives to the conversation, the whole conversations the fleet can keep (calculated), a choice of document length and one terminal line per turn. `scripts/llmd-demo-panes.sh` shows evidence the page does not feed: GPU load and power, the model servers' logs, the router's access log, the prefix cache counters. No choice of GPU type on the page | the 8-replica view then shows the same seconds as the GPU run at that length. The simulator's prefill is linear in length, the real one is not (60K: 8.1 s, 90K: 16.3 s), so only 40K is comparable. Seconds for A100, H100 and H200 are calculations and belong on a slide marked so, not on a screen that looks live | a GPU selector would show computed numbers as if they were runs |
| 32 | 12-15 | The live view offers the number of turns (3, 6, 10) and, on the simulator only, the number of replicas (the page scales `deployment/sim`); a miss on a repeat turn says why: the history is on another replica, or it was evicted. The evidence panes show one line per request with the page's replica numbers (`scripts/llmd_evidence.py`): the router's access log for path A, the replicas' prefix cache counters for both paths | a Kubernetes Service keeps no log of its choices, so the counters of the replicas are the only independent record of path B. The pause between turns is fixed (1 s): with one conversation and one request at a time there is no order of conversations for it to bias, unlike the series (decision 22) | one conversation never fills a replica (C1 holds five of 40K tokens), so the number of replicas shows misses by placement, not eviction; eviction needs several conversations at once, which the page does not run |
| 33 | 12-16 | The live view also runs several conversations at once (4, 8 or 10; two replicas are the main scene): one path to the end, then the other. First every conversation loads its document, then the questions follow with random pauses, 5 s on average, the same on both paths. The page shows every turn as a cell (TTFT, replica, the reason of a miss), what each replica's KV cache keeps by conversation, and the repeat turns over the SLO | one conversation shows only misses by placement; eviction needs more history than one replica holds. 8 conversations of 40K on 2 replicas is the point of the series where the router kept the 2 s SLO and the Service did not. A model of the scene (`N` = 2, `K` = 6, not a measurement) gives 18 misses in 40 repeat turns on the Service, 46% of the prompt tokens of repeat turns were measured on 2026-12-13, and none on the router. At 10 the router starts to miss as well (decision 26): the limit is shown, not hidden | both paths at once on the same replicas would take each other's KV. Pauses are shorter than the 30 s of the series so that a run fits into about 3 minutes; misses do not depend on it, queues do, so the Service's waiting is longer than measured and only the series gives the latency numbers. 12 conversations with such short pauses overload two replicas on either path and say nothing about routing |
| 34 | 12-16 | The simulator serves one request at a time (`--max-num-seqs=1`, was 64) | it has no shared compute: several documents at once were each read at full speed, so the wait behind another conversation's miss was missing, and running requests larger than the cache got HTTP 500 (read in the v1.1.0 sources). vLLM reads long prompts one after another: a hit behind a full miss waited 4.1 s (measured, traces of 2026-12-14) | the Service would have looked better than it is, and 8 conversations could have failed with errors |
| 35 | 12-16 | With several requests in flight the live view names the serving replica by the size of the steps of the prefix cache counters (a replica adds the request's prompt tokens when it takes it), matched with the prompt tokens the client gets at the end of the answer; documents differ by 7 words per conversation so that the sizes differ | the same source on both paths and on both setups, with no change to the replicas; the simulator also names itself in a response header, and the page's terminal prints how often the two agree | the router's access log covers only path A, and Envoy may write it with a delay; the kernel's connection table would need root on the node |
| 36 | 12-16 | The live view shows the three numbers of the task in one place for each path: TTFT, latency (E2EL) and the cache hit rate (prompt tokens from the cache / all prompt tokens, repeat turns only), HIT or MISS on every turn, the conversations the fleet keeps (calculated, without evictions: the router at 80% of the KV cache, decision 26; the Service at 100%, with a copy on each of the E replicas a conversation touches in K turns, Notation row 11), and one sentence at the end of a run; either path can win it, and a run can end in a draw. One conversation: means; several at once: p95. The answer length is a choice (40 or 400 tokens) with one conversation; several at once always get 40. Turn 1 is counted apart in the SLO numbers; the SLO lines cross only the TTFT bar. The time of the request generator and of tokenizing moved from the page to the terminal | the page showed TTFT only, while latency is part of the task. The router shortens the wait for the first token, not the writing of the answer: the seconds saved per miss stay the same, their share of the latency falls as the answer grows, and a viewer should see both. Without the headroom the page promised 40 conversations on 8 replicas, 10 on 2, where the series already shows misses; with it, 32 and 8. The Service gets no headroom, as it has no index that forgets early: the comparison leans to its side. Assuming a copy on every replica gave it 5 on 8 replicas, true only for long conversations; for 6 turns it is 9. The closing sentence counts turns over 6 s, not 2 s: the 2 s reference is for prompts of about 0.8K tokens, the 6 s one was set for long context; both stay on the page. Tokenizing is the same on both paths, and the simulator's value is the laptop's, not the GPU host's. The simulator serves one request at a time (decision 34), so a long answer would hold the replica for the other conversations, which it does not on a GPU; its 10 ms per output token are assumed | latency only in words, or a ratio on 40-token answers that flatters the router |
| 37 | 12-16 | The evidence panes tell one story on the GPU host: the page names a replica and a miss, that replica's counters show the prompt with 0% from the cache, and its GPU works for those seconds. The GPU pane is the plain output of `nvidia-smi` with time, card name, load and power; its title maps every GPU to the page's replica number (GPU UUIDs compared inside the pods and on the host). A fourth pane takes questions from the audience about a real document, this report, through the router (`scripts/llmd_ask.py`); it replaces the model servers' logs | the counters and the router's log look the same on a simulator, so they prove the routing, not the hardware; the page sends synthetic words and shows only seconds. A typed question with a sensible answer is the plainest proof that a model runs, and the second question is answered from the cache. The GPU pane and the answers are not tested on a GPU yet | server logs: housekeeping lines that nobody reads during a demo; a Grafana dashboard (decision 28) |
| 38 | 12-16 | On a GPU the answer length (150 by default, 40 or 400) is a choice with several conversations too; the simulator keeps 40 for them. Documents of 128K words are offered as well, the length named in the requirement. The page says that the pauses of the scene are shorter than a reader's | the latency of a full answer is part of the task, and 150 tokens is the length of the series, fixed before its runs, so the screen and the measured numbers describe the same answer. At 150 tokens the main scene is estimated at 3 minutes, at 400 at 4 | with 40 tokens decode is almost invisible and latency looks like TTFT; with 400 about 8 s of writing hide the 4.2 s a hit saves. The simulator serves one request at a time, so there a long answer would hold the replica |
| 39 | 12-17 | One conversation also runs one path to the end, then the other (was: turn by turn) | the paths have different conversations; a replica keeps 1.69 histories of 128K, so the Service's turns evicted a part of the router's history: in a model of two replicas (20,000 runs, 4 turns) the router read about 36K tokens again in 88% of the runs, in none with one path after the other. At 40K and 90K both histories fit | the 128K scene would show a router miss caused by the scene |
| 40 | 12-17 | A run of the live view ends with a decision by a rule fixed before the GPU run (`decide()`), not with a winner by TTFT. (1) Does a path hold the threshold: at least 95% of the repeat turns get the first token within 6 s; (2) is the full answer at most 10% longer (p95, the mean for one conversation). Only llm-d holds: take it; both: the plain Service is enough; neither: more cards first; only the Service: do not turn llm-d on; only llm-d, with a longer full answer: for chat, not for agents. No decision on the simulator. 6 s is the MLPerf reference; 95% and 10% are own choices | the run of 2026-12-16 (10 conversations of 90K, 2 simulated replicas) had a green line for llm-d although 87 of its 90 repeat turns took over 6 s (the Service: 83). The cache hit rate explains a result and does not enter the rule | a sentence for managers that the numbers below it contradict |
