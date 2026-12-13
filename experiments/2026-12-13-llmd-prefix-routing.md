# KV-cache-aware routing with llm-d against a plain Service

## 1. Record

<details>
<summary>Run, code, status</summary>

1. Status: **draft**. Question and Hypothesis were written and committed before the runs and are
   not edited after that commit; the title, a summary and the results are added after the runs.
2. Approach, design and decisions: [llmd-prefix-routing](../notes/llmd-prefix-routing.md)
   (the plan of this experiment, with its decision log).
3. Load script: [`scripts/llmd_load.py`](../scripts/llmd_load.py), one run per point; setup:
   [`deploy/`](../deploy/README.md).
4. Commit with the configs and the script: `<sha>` (filled in at the first run).
5. Run-Dir: `results/<date>-llmd-prefix-routing/` (one line per point); raw lines per request:
   `results/raw/<group>/`.

</details>

## 2. Question

A fleet serves one model from several replicas behind a plain Kubernetes Service, which picks a
replica at random. A turn of a conversation that lands on a replica without the conversation's
history recomputes the prefill of the whole history, and every replica ends up keeping a copy of
every conversation. On two replicas (2x NVIDIA L40S) with conversations that open with a long
document (40K-90K tokens, within a 128K context):

1. How much of the repeat turns' prefill does llm-d's prefix-aware routing save, compared with
   the Service?
2. At what total size of the active histories, in units of one replica's KV cache, does each
   path start to lose its cache hits?
3. What does the routing give back per repeat turn: the time to first token the user waits, and
   the GPU time of prefill that is not recomputed - and how does it change with the history length
   and the load?

## 3. Hypothesis

> [!NOTE]
> **In plain terms:** when every conversation fits in memory, the plain Service still recomputes
> about one turn in five, because a turn lands on a replica that has not seen the conversation;
> the router almost never does. Users notice it in the slowest turns (seconds), not in the
> typical one. Once the histories outgrow one replica's memory, the Service loses about as many
> turns as the extra memory it lacks, while the router keeps going up to twice that load. A load
> test with identical pauses would hide all of this: it is the worst case for the cache, and one
> control point shows it.

Written and committed before the runs, from first principles; each prediction names the field of
`points.jsonl` that checks it. Notation, as in the [approach](../notes/llmd-prefix-routing.md):

1. N = 2 replicas.
2. C1 = KV capacity of one replica: 221,696 tokens.
3. D = tokens of all active histories; L = D / C1, the load in replicas' worth of KV.
4. M = conversations at the same time.
5. S = tokens of the opening document.
6. K = turns per conversation, the first included.
7. E = replicas a conversation touches.

Calculations: the first-touch model (approach, Notation, row 11), checked by a simulation
(200,000 conversations per K): each turn goes to a random replica; a replica holds the history it
was last sent; the new tokens of a turn and the turns a replica missed count as misses; no
eviction (L <= 1).

### 3.1. Load

1. Every conversation opens with its own document of S tokens, then adds a question per turn; the
   model's answer goes back into the history. A new TCP connection per request.
2. **Think time is random:** exponential with a mean of 30 s (assumed: reading a ~110-word answer
   and typing a question takes tens of seconds; no source). With identical pauses and lengths the
   conversations keep a fixed round-robin order, the worst case for an LRU cache: with whole
   histories evicted, a cycle one longer than the cache never hits (vLLM frees the tail blocks of
   a history first, so only the starts of histories survive). The same closed-loop trap made
   identical requests arrive in
   waves in [waves-rr05](2026-11-24-waves-rr05.md) (our earlier load-test record). To first order
   the mean does not change the hits: no other traffic runs, so a history is evicted only by other
   conversations' tokens, not by time. It does set the queueing delay and how many requests hold
   KV at once.
3. Path A (llm-d router) and path B (plain Service) alternate in order from point to point.

### 3.2. Series 1 - turns per conversation (short start, everything fits)

Conditions: S = 10K tokens, about 100 tokens added per turn, M = 10, L about 0.5, a fixed 1 s
pause (order does not matter while everything fits), K = 2 (four runs), 6 and 20 (one run each).

With random routing a conversation touches E = N x (1 - (1 - 1/N)^K) replicas; each first touch
recomputes the whole history. The router recomputes it once (turn 1), the Service E times, so on
repeat turns the Service serves about 1 - (E - 1) / (K - 1) of the prompt from the cache.

Predictions for series 1 (field `hit_share_repeat_turns`):

| # | K | Service: model | Service: 95% range of the measured share (simulation, 10 conversations per run) | Router |
|---|---|---|---|---|
| 1 | 2 | 0.50 | 0.35-0.64 (four runs) | >= 0.97 |
| 2 | 6 | 0.81 | 0.78-0.83 | >= 0.97 |
| 3 | 20 | 0.95 | 0.92-0.94 | >= 0.97 |

The simulation also counts each turn's new tokens as misses and lets a conversation return to a
replica that missed some of its turns, so at K = 20 it sits below the model. Field:
`hit_share_repeat_turns`. The router misses only the new turn and the last partial block of
64 tokens (about 3% of a 3K prompt in the smoke test, less at 10K).

### 3.3. Series 2 - capacity (long start)

Conditions: K = 6, about 300 tokens added per turn (a 150-word question and a 150-token answer,
the defaults of `--question-words` and `--answer-tokens`), think time as above, S = 40K, 90K and
60K tokens (in this order), M chosen so that L is about 0.5, 1, 1.5, 2 and 2.5. S is set in words
(`--start-words`, about one token per word); the measured L of each point is `load_x_end`:

| # | S | M per point | L per point (end of the conversations) | Conversations per replica |
|---|---|---|---|---|
| 1 | 40K | 3, 5, 8, 11, 13 | 0.57, 0.94, 1.51, 2.07, 2.45 | 5 |
| 2 | 90K | 1, 2, 4, 5, 6 | 0.41, 0.83, 1.66, 2.07, 2.48 | 2 |
| 3 | 60K | 2, 4, 5, 7, 9 | 0.56, 1.12, 1.39, 1.95, 2.51 | 3 |

![Hit rate against the total size of active histories](img/llmd-prefix-routing-capacity-window.png)

**Figure 1** (from the [approach](../notes/llmd-prefix-routing.md), Figure 2 there). *Model (upper
bound), not a measurement: hit rate = min(1, useful KV / L), two replicas; useful KV is the part of
the fleet's KV that holds distinct histories, in replicas' worth: 1 for random routing (every
replica keeps a copy of every history), N = 2 for llm-d. (1) Random routing starts losing
histories at one replica's worth (L = 1). (2) Between the thresholds llm-d keeps every history.
(3) llm-d starts losing them at the fleet's worth (L = 2). (4) The shaded area is the prefill
llm-d saves. (5) Past both thresholds, llm-d still hits N = 2 times as often. The model assumes
equally active histories, eviction that keeps an equal share of each history, and an exact
router. The predictions below multiply the Service's curve by its first-touch share (0.81 at
K = 6, series 1) and add what the model leaves out: the order of turns, placement on replicas and
the time a miss costs. Measured counterpart: `hit_share_repeat_turns` against `load_x_end`.*

Predictions for series 2 (field `hit_share_repeat_turns` unless stated):

1. **L <= 1 (40K: M = 3, 5; 90K: M = 1, 2; 60K: M = 2), Service:** first touches only, nothing
   evicted: 0.75-0.83 at M = 5, 0.75-0.86 at M = 3, 0.75-0.90 at M = 2, 0.75-1.00 at M = 1
   (simulation as in series 1, with S and 300 tokens per turn). The upper bound widens at small M
   because a conversation that never leaves its first replica (probability 1/32 at K = 6) scores
   about 1.0.
2. **L <= 1, router:** >= 0.95.
3. **1 < L <= 2 (40K: M = 8; 90K: M = 4; 60K: M = 4, 5), Service:** about the Figure 2 model times
   the first-touch share, 0.81 / L (0.54, 0.49, 0.72, 0.58), within about +-0.15 at these M; lower
   rather than higher if the KV held by running requests is large. Random think time makes the
   order of turns close to random, so LRU keeps about C1 / D of the histories, as the model does. A
   share far below the model (near 0 by L = 2) would mean that turns still arrive in a near-fixed
   cycle (Load item 2).
4. **Router, points where an even placement fits (at most 5, 2 and 3 conversations per replica at
   40K, 90K and 60K: 40K: M = 8; 90K: M = 4; 60K: M = 4, 5):** >= 0.9. If the router puts more
   conversations on one replica than fit (it balances by tokens in flight, not by memory), that
   replica loses hits early. `pods.<pod>.requests` shows the placement (about K requests per
   conversation); `pods.<pod>.hit_share` (all turns, from counters) and `pods.<pod>.preemptions`
   show the loss.
5. **L about 2 and above (40K: M = 11, 13; 90K: M = 5, 6; 60K: M = 7, 9):** the Service keeps
   about 0.81 / L (0.3-0.45, +-0.15). The router keeps about min(1, 2 / L) (0.8-1.0) where its
   placement is even, and less on a replica that holds more than its share. The router stays
   above the Service by at least 0.2 at every such point.
6. **p50@TTFT of repeat turns** (`ttft_ms.repeat_turns.p50`): below 1000 ms wherever the path's
   `hit_share_repeat_turns` >= 0.9. A hit prefills only the ~320 new tokens: 50-80 ms at 40K,
   70-110 ms at 60K and 100-150 ms at 90K, plus queueing behind other prefills. At or above the
   full miss time wherever the share is <= 0.4: 4.2-6.7 s at 40K, 8.2-12.8 s at 60K and 16.5-25.4 s
   at 90K. Calculated: F = 2 x P x n + 2 x layers x query heads x d_head x n^2 for a history of n
   tokens (P = 4.02e9, 36 layers, 32 query heads, d_head = 128), at 35-52% of the BF16 dense peak of
   362 TFLOPS. 52% is measured (the router calibration, 18247 tokens/s at 8192 tokens); 35% is
   assumed (attention costs more at long context).
7. **Recomputed prefill** (`recomputed_prompt_tokens`, all turns): at L <= 1 the Service
   recomputes 1.6-2.0x the router's tokens at M >= 2, because each conversation recomputes its
   history about once more (E - 1 = 0.97). Past L = 1 the ratio grows with L. A ratio near 1 at
   L <= 1 would mean that the Service did not spread turns across replicas, for example over a
   reused connection.
8. **Control: fixed think time** (40K, M = 13, L about 2.45, a fixed 30 s pause, `pause_dist` =
   `fixed`, both paths): the conversations keep a near-fixed round-robin order, so on each replica
   LRU evicts the history needed next. vLLM frees a request's blocks tail first, so a history loses
   its end before its start: a replica with 7 of the 13 conversations (6 x 41K > C1) loses whole
   histories, one with 6 keeps about the first 14K tokens of each. The router falls far below its
   random-pause value at the same point: <= 0.45 (an event simulation gave 0.18 against 0.81 with 7
   and 6 conversations per replica; 8 and 5 give about 0.38; `pods.<pod>.requests` shows the
   placement); the Service falls to <= 0.25 (simulation 0.14, 95% range 0.08-0.20). A share
   close to the random-pause point would mean that the order of
   turns does not drive the loss and that LRU is not the eviction at work. The same closed-loop
   trap as in [waves-rr05](2026-11-24-waves-rr05.md): the design of the load test decides the
   result.

9. **What the routing gives back per repeat turn** (question 3, calculated from measured
   fields, both paths at the same point):
   1. User: the difference of `ttft_ms.repeat_turns.p50` and of `ttft_ms.repeat_turns.p95`
      between the paths (item 6 gives the hit and full-miss times). While L <= 1 only about 1 in 5
      of the Service's repeat turns misses (E - 1 = 0.97 misses over K - 1 = 5 repeat turns), so
      p50 is a hit on both paths and differs by queueing only; the gain shows at p95, a full miss
      on the Service (4.2-6.7 s at 40K, 16.5-25.4 s at 90K) against below 1000 ms on the router.
      From L about 1.5 a third to half of the Service's repeat turns miss, past L about 2 most of
      them, and p50 shows the gain too. p95 is approximate below 20 repeat turns
      (`ttft_ms.repeat_turns.n`: 40K M = 3; 90K M = 1, 2).
   2. GPU: prefill time not recomputed = (Service `recomputed_prompt_tokens` - router
      `recomputed_prompt_tokens`) / repeat turns (`ttft_ms.repeat_turns.n`, the same on both paths
      when `errors` = 0) x the time per token of a full prefill of that history, F(n) / n at
      35-52% of 362 TFLOPS (item 6), with n = the mean `prompt_tokens` of repeat turns in
      `results/raw/<group>/requests.jsonl` (about S + 1.1K). Turn 1 is a full miss on both paths
      and cancels in the difference. Expected at the model shares (Service 0.80-0.81, router
      0.99-1.00, so 0.18-0.20 of the history recomputed in addition): 0.8-1.3 GPU-seconds per
      repeat turn at 40K and 3.1-5.1 s at 90K while L <= 1 (first touches only); with the ranges
      of items 1-2 a single point can fall anywhere in 0.4-1.6 s at 40K (M = 3, 5) and 0-6.1 s at
      90K (M = 1, 2). At 40K and L about 1.5 (items 3-4: Service 0.39-0.69, router 0.90-0.99):
      0.9-3.9 s. It grows faster than S (attention cost grows as the square of the history) and
      with L up to L about 2; past that both paths lose hits and the difference, about 1.19 / L,
      falls.
   3. In money: GPU-seconds x price of a GPU-hour / 3600. The price is the reader's, so the record
      gives the formula, not a dollar figure.

## 4. Setup

<details>
<summary>Hardware, versions, flags</summary>

| Item | Value |
|---|---|
| GPU | 2x NVIDIA L40S 48 GB (46068 MiB), PCIe Gen4 x16, 350 W, driver 580.95.05; Vast.ai VM |
| Kubernetes | k3s v1.37.3+k3s1, NVIDIA Container Toolkit 1.20.2, device plugin chart 0.20.2 |
| Model | Qwen/Qwen3-4B-Instruct-2507, revision `"cdbee75f17c01a7cc42f958dc650907174af0554"`, BF16 |
| vLLM | `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`, one replica per GPU |
| vLLM flags | `--max-model-len=139264 --max-num-batched-tokens=8192 --enable-prefix-caching --enable-prompt-tokens-details --gpu-memory-utilization=0.9` |
| KV capacity per replica (C1) | 221,696 tokens, blocks of 64 tokens (vLLM startup log) |
| Router | llm-d v1.1.0, chart `llm-d-router-standalone` v1.1.0, Optimized Baseline values, `peakPrefillThroughput` 18247 tokens/s (calibrated) |
| Path B | Kubernetes Service over the same pods, a new TCP connection per request |

</details>
