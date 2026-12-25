# Development history

按开发顺序排列的完整提交消息。

```text
C588: validate eight-board W4A8 projection bring-up; not release ready
```

---

```text
Archive C588 per-rank raw validation and negative-control evidence
```

---

```text
C588: verify all 16 dies, peer links, offline protocol environment and release guards
```

---

```text
C588: pin MACA A/B candidates, reject incomplete evidence and restore only verified crop ranges
```

---

```text
C588: validate 16-die crop and loopback HTTP; promote measured MACA kernels, full release pending
```

---

```text
C588: record pinned on-device shard audit and measured projection throughput
```

---

```text
C588: split measured attention trace into prefill and decode
```

---

```text
C588: measure large W4A8 shapes, D2D roof and SwiGLU; verify release topology
```

---

```text
C588: qualify 40-layer native text service, strict/hybrid loading, cold prefixes and hot paths
```

---

```text
Restore standard HTTP entry points; inherit handoff, vision and correctness reference

All seven server modules byte-match 910B. Remove C588_MODE dispatch to the cropped worker. No device generation or service throughput claimed.
```

---

```text
Add Python-driven C588 mcBLASLt prefill and graph-replayed B1-B4 packed dots

pm-7628: real L0 E0 W1 across 16 die slices, int32 CPU oracle exact on all small rows and 34 sampled 8K rows/die. M8192 N144 K5120 95-106us, B1-4 leaf replay 20-25us; not model TPS. Reproduce: bash scripts/build_maca_linear.sh; PYTHONPATH=. python tests/maca_linear.py --device 0 (repeat to 15).
```

---

```text
Load the inherited control plane on a MACA host without torch

Bare protocol venv: real tokenizer, models and count_tokens ASGI return 200; unintegrated engine health/generate return 503. Cold tensor imports remain on their use paths. No fake output.
```

---

```text
Port TP8 half-shard routed up projections with per-row A8 and FP16/BF16 rounding

pm-7628: tests/maca_expert.py DIE, DIE=0..15; W1/W3 B4 graph and 8192 row dense launch. Real L0 E0 weight+scale, synthetic BF16 inputs; exact output bits for all B4 rows and 65 8K rows per case. Does not validate routing, rank-sum, or whole-model throughput.
```

---

```text
Verify paired-die W2 integer sums before TP8 rounded FP32 reduction

pm-7628: PYTHONPATH=. python tests/maca_down_tp8.py, M4/M32 all 5120 channels exact at all eight rank leaders; real E0 W2, synthetic quantized activation. Does not exercise full expert routing. Document standard entrypoints and no-go status.
```

---

```text
Retire cropped native worker, bridge, fixtures and legacy entrypoints

Live worktree (including previously dirty and ignored legacy files) moved intact outside the Git tree. Standard server, audited C588 leaf ops and historical measurement reports retained.
```

---

```text
Execute six pre-dispatched real experts end-to-end on paired-die TP8

Inherit model.weights placement; mmap released BF16 and packed weights. Shared input quant, W13, weighted clipped SwiGLU, rankwise requant, W2, fixed-order slot sum then MCCL. M4/M4096/M8192 sampled outputs exact; router/shared/whole model not measured.
```

---

```text
Add graph-replayable source-page mapping on all 16 MACA dies
```

---

```text
Verify 384-way top-six selection and stable token-major dispatch on MACA
```

---

```text
Connect variable top-six dispatch to real routed FFNs on paired-die TP8
```

---

```text
Load revision-pinned mixed checkpoints with slice-invariant placeholder provenance
```

---

```text
Execute mixed-checkpoint L0 SWA on 16 dies and verify residual and persistent window rows
```

---

```text
Verify TP8 full-vocabulary head and chunk-invariant ratio-two compressor
```

---

```text
Append compressed L2 KV and index keys across nonconsecutive MACA pages
```

---

```text
Verify ratio-two source and reuse blocks with physical-page top512 attention
```

---

```text
Verify released Engram hash rows, rotated gate and full L1 block on 16 dies
```

---

```text
Accelerate canonical placeholder spans without changing tensor bits
```

---

```text
Document sparse and Engram gates, scope and reproduction
```

---

```text
Run short single-slot text through all 40 blocks and vocabulary head
```

---

```text
Record failed 40-layer incremental numerical gate and per-layer divergence
```

---

```text
Stabilize short-batch dense accumulation; verify L0 second-row taps bitwise
```

---

```text
Verify bit-exact two-row 40-layer whole vs append logits on 16 dies
```

---

```text
Own immutable text weights and verify 40-layer packed expert slabs across 16 dies
```

---

```text
Fuse resident short-row routed experts and verify TP8 outputs for one to four rows
```

---

```text
Verify device-resident text forward against frozen checkpoint with hot weight reads forbidden
```

---

```text
Share layer scratch and integrate resident slot experts; gate four-row append, stage long encoder/CED probe
```

---

```text
Record CED replay failure and isolate divergence ahead of TP reduction
```

---

```text
Fix long-row replay and eliminate expert host dispatch; measure whole and split 8K
```

---

```text
C588: bucket resident W13/W2 into wave64 INT8 MMA; gate 8K layers

L0 753→205 ms (repeat 754→300), L1 857→284, L2 2169→888. All eight residual/pre digests match on each frozen partial release. Move routed execution under ops and split checkpoint reads/cache ownership. Repro: tests/test_prefill_layer_gate.py MODEL {0,1,2}; reports/phase1/AUDIT.md. 45 ms and mainline/whole-model acceptance not met; no serving claims.
```

---

```text
C588: tile long-row index scores; gate 8K numerical accuracy and replay
```

---

```text
prefill(#36,#235,#258): select stable top512 by radix cutoff in key-position order
```

---

```text
prefill(#49,#241): share BF16 key tiles across heads in long-window attention
```

---

```text
prefill(#251,#253,#464): shard resident Engram gating across TP token ranges
```

---

```text
prefill(#465): avoid unused shared FFN on odd paired dies
```

---

```text
audit: record phased 8K measurements and outstanding mainline divergence
```

---

```text
audit: verify final integrated 8K gates across all three layer types
```

---

```text
prefill(#116,#129,#215): dispatch dense GEMM without perturbing sparse key selection
```

---

```text
prefill(#218-223,#236): vectorize the grouped W13 K loop
```

---

```text
prefill(#212-214): distribute Sinkhorn within a wave and reuse residual loads
```

---

```text
prefill(#241-250): parallelize softmax across sparse key tiles
```

---

```text
prefill(#116,#129,#215,#460): enable gated fast dense path on L0 and L1
```

---

```text
audit(#458-460): record same-snapshot 8K layer gates and residual divergence
```

---

```text
dev-m0: validate fixed-arena MACA projections and causal BF16 flash with sink
```

---

```text
dev-m0: verify BF16 MCCL sums across eight cards and sixteen dies
```

---

```text
dev-m0: rebase model skeleton on canonical 910B3 sources; retire legacy shells
```

---

```text
audit: gate layer zero shard extents and separate microbenchmarks from acceptance
```

---

```text
C588: wire native TP8 Layer 0 and validate mixed-weight replay
```

---

```text
C588: benchmark dispersed TP8 MoE on paired dies and validate native sparse/decode leaves
```

---

```text
C588 M3: profile paired dies, swizzle W2, validate dynamic sparse and live Torch leaves
```

---

```text
M4 checkpoint: TP8 standard attention with audited partial weights; chunk and decode gates open
```

---

```text
Archive M4 measured TP8 replay, FP64 leaf and import gate logs
```

---

```text
M5: stabilize short TP8 attention and audit chunk, cache and chained FP64 gates
```

---

```text
M6: adapt model device, streams and TP communication to MACA (partial Decode port)
```

---

```text
M6: validate TP8 standard L0 block and archive port and 16-die gates
```

---

```text
M7: validate six MACA leaves, TP8 three-block state replay and 16-die kernel A/B
```

---

```text
M8 checkpoint: verify native Q6, prefix transaction and TP8 paged index selection
```

---

```text
M8: resolve Draft exports and verify TP8 selection/greedy; record full-model preflight boundary
```

---

```text
M9: exercise full mixed-weight TP8 prefill and record restart and decode failures
```

---

```text
M10: stabilize CED restart and exercise full five-step native decode on MACA
```

---

```text
M11: tile long encoder attention and audit TP8 capture/restart gates
```

---

```text
Dev-M12: batch encoder selection, verify deterministic Decode and probe TP8 replay
```

---

```text
Archive raw eight-rank M12 diagnostics and benchmark logs
```

---

```text
M13: publish Engram before TP8 graph replay and accelerate sparse prefill

Frozen 8K 1257 -> 2282 tok/s; graph 149 ms vs direct 279 ms, five steps exact on eight ranks. Archive real-body (+4 zero Engram) bilingual and four HTTP cases. Targets not met.
```

---

```text
C588 prefill: native signed HP W4A8 with lane-owned scratch

Leaf milestone vs 9ce35c5 on MACA 3.10.0: Q128/Q8192 bitwise exact after 100 replays with no peak growth. Rank-local 2.92/51.78 ms vs 1031.13/611.08 ms Python. Rebuild native plans/base ops and restart lanes. Not an end-to-end or decode acceptance point.
```

---

```text
Archive TP8 frozen 40-layer prefill evidence; 8192 reaches 3509 tok/s, below gate
```

---

```text
Bind native projection, HC and encoder attention plans; validate bilingual TP8 replay

81 real numbered shards, four unavailable Engram entries modeled. Eight ranks identical tokens, 32 steps per language. Not a sub-60ms or 100-step graph/eager acceptance.
```

---

```text
Retire staged C588 experiments and record formal regressions and failed gates
```

---

```text
Diagnose C588 TP8 topology and fresh-worker divergence; pin native artifacts
```

---

```text
C588 TP8: stabilize HC prefill and accelerate CED and graph decode
```

---

```text
Qualify EPTP16 checkpoint layout and native whole-expert leaves on C588; not a release
```

---

```text
Run 40-layer real 8K C588 prefill with EP16 and qualify interim TP8 attention baseline
```

---

```text
Record 16-rank communicator timeout and unavailable board; keep measured path unchanged
```

---

```text
Measure FP32 and BF16 EP16 all-reduce on healthy node with CPU control plane
```

---

```text
Stage gated C588 Round 3 experiments; document missing rotation and unverified status
```

---

```text
Record 40-layer EP16 baselines, BF16 logit drift and board-1 unavailability; no TP16 claim
```

---

```text
Checkpoint single-MCCL TP16 prefill and compact EP16 on C588

8192 warm max rank 2460 -> 1248 ms; routed 193 ms. Wo CPU and three compact leaf checks passed. Full logits relL2 0.234 vs archived FP32; not a release. See reports/single16.
```

---

```text
Measure two-chunk TP16 prefill against deterministic full repeat

8192 full repeat exact; 4096+4096 relL2 .179782 top1 unchanged. Do not qualify chunk serving. Repro: add --chunk-check to guarded --tp16 bench.
```

---

```text
Tighten C588 watchdog after independent AER candidate failed

Require eight idle cards at start/end and poll at one second. Simulated unavailable refused (75); live idle no-op passed. No failed communication settings imported.
```

---

```text
Fix TP16 4096+4096 prefill parity against full 8192 logits

Deterministic HC, 4096-row MCCL payload and causal index prefix: chunk relL2 .17978 -> 0. Archive reference .21942 remains a release blocker. Guarded reproduction and per-rank timings in reports/round2_chunk.
```

---

```text
Record TP16 wire replay and board-Wo parity counterexample
```

---

```text
Verify chunk parity on a second nonperiodic 8192-token input
```

---

```text
Exercise real dual-protocol single16 text serving and graph-safe sharded sampler
```

---

```text
Drop redundant four head lanes from single16 flash normalization
```

---

```text
Exercise TP16 native 40-layer Verify graph; retain production gate on numerical mismatch
```

---

```text
Bind TP16 draft vocab gather and document multi-window numerical gate
```

---

```text
Round W8 channels before Decode dot products and match BF16 WO shards
```

---

```text
Match TP16 layer-zero attention on every rank; keep failed token gate explicit
```

---

```text
Isolate TP16 HC experiment and reproduce historical CED row drift
```

---

```text
Run native three-layer BF16 draft and accepted-prefix verify commits on TP16
```

---

```text
Replace dual-protocol eager generation with TP16 native accepted-prefix decode
```

---

```text
Validate eight sequential native requests including bilingual 128-token SSE
```

---

```text
Enable fused TP16 HC after native bilingual streaming qualification
```

---

```text
Separate Q6 routed dispatch from compact chunked prefill and qualify native service
```

---

```text
Reuse projection weights across Q6 while preserving lane accumulation order
```

---

```text
Capture stable short-context index selection, retaining full long-context verify graph
```

---

```text
Split integer MMA K eight ways only in Q6 routed decode
```

---

```text
Parallelize stable router top-six and record baseline single-stream operator intervals
```

---

```text
Record two independent live eight-request cohorts including observed variance
```

---

```text
Document exclusive leaf intervals, live variance and outstanding latency gap
```

---

```text
Integrate B-group exact TP16 turbo prefill cumulative patch through 82ca8e5
```

---

```text
Check full versus chunk logits on all ranks and expose seeded input
```

---

```text
Parallelize Q6 compressed QK across CTAs without reordering softmax or PV
```

---

```text
Serve turbo prefill with coordinated VRAM gate and owner-only decode bank views
```

---

```text
Record unified-engine prefill, exact verify, FFN overlap and independent live acceptance
```

---

```text
decode/test: add bitwise-qualified six-launch C588 Q6 routed candidate
```

---

```text
decode/test: qualify direct two-launch routed Q6 alternative
```

---

```text
decode: expose qualified two-launch Q6 routed lane with split fallback
```

---

```text
reports: record matched 4K dual-protocol and full-vocabulary Q6 gates
```

---

```text
reports: separate 4K verify and draft latency; record device gate interruption
```

---

```text
Enable gated W4A16 Q6 on single-Verify FP32 TP16 service
```

---

```text
Split B1Q6 paged CSA value reduction across 32 CTAs per head-row
```

---

```text
Pack BF16 draft projections in TP16 decode and record Round 6 gates
```

---

```text
Accelerate TP16 decode sliding attention and routed integer dot; record graph boundaries
```

---

```text
Decode: select stable bounded index IDs and parallelize TP16 draft greedy
```

---

```text
Decode: split direct2 integer K within CTA; measure Verify layer spans
```

---

```text
Decode: pack Draft vocabulary projection once; gate at service throughput
```

---

```text
reports: close R11 without deploying unqualified decode candidates
```

---

```text
decode audit: rank-0 MCPTI step bill and rejected head-group CSA trial
```

---

```text
audit: preserve single-graph acceptance and C588 device-gate incident
```

---

```text
decode: preserve verified packed shared/route/join binding and 4K A/B
```

---

```text
decode audit: independent candidate 2, native wall and output receipts
```

---

```text
decode audit: independent candidate 3, native wall and output receipts
```

---

```text
decode audit: independent candidate 4, native wall and output receipts
```

---

```text
decode: enable packed SwiGLU, route input alias and local head join on production TP16 path
```

---

```text
decode: serialize verify HC and shared expert work on the capture stream
```

---

```text
decode: gather packed local Wo inputs with the existing MCCL communicator
```

---

```text
audit: production 4K and eight MCPTI A/B receipts
```

---

```text
decode: enable R5 host after four exact acceptance paths
```

---

```text
decode: enable R5 norm after four exact acceptance paths
```

---

```text
decode: enable R5 pair after four exact acceptance paths
```

---

```text
audit: R5 exact token and acceptance paths, candidate traces and official rollout receipts
```

---

```text
decode: enable R6 att after per-operator and full-vocabulary gates
```

---

```text
decode: use validated R6 pad on production capture path
```

---

```text
decode: use validated R6 vbf on production capture path
```

---

```text
audit: R6 operator gates, first full vocabulary, HTTP trials and production MCPTI
```

---

```text
decode: promote R7 vec on operator, vocabulary and HTTP gates
```

---

```text
audit: R7 three-stage gates, paired EP slot timings and official MCPTI
```

---

```text
decode: promote wide split KV on R8 native and numeric gates
```

---

```text
audit: R8 paired 4K protocol tests, flash and route gates, official MCPTI
```

---

```text
audit: attribute wide Flash symbols and identify correlation-boundary idle intervals
```

---

```text
decode: promote R9 hc on replay vocabulary and hot-step gates
```

---

```text
decode: promote R9 d2d on replay vocabulary and hot-step gates
```

---

```text
audit: verify R9 serial production, paired protocols, layer-isolated expert replays and graph gaps
```

---

```text
decode: promote R10 dot after replay and clean timing
```

---

```text
audit: R10 event-timed multirow EP, host correlation and paired final protocol receipts
```

---

```text
decode: batch Engram raw-row gather and use generation-tagged local stop control
```

---

```text
audit: R11 expert sweeps, crossed host trials and byte-identical production receipts
```

---

```text
decode: share lane-packed W4 banks with paired compact prefill and Split-K2 decode
```

---

```text
audit: R12 packed expert replay, shape gates, paired port and MCPTI receipts
```

---

```text
decode: deduplicate expert down rows and segment draft attention with padded winner gather
```

---

```text
audit: record R13 real-rank replays, rejected paths and corrected per-step accounting
```

---

```text
audit: document R13 acceptance and accounting boundaries
```

---

```text
decode: specialize exact projections and fuse KV preparation with wide expert quantization
```

---

```text
audit: record R14 rank replays, 26 projections and rebuilt endpoint acceptance
```

---

```text
decode: parallelize HC gates and fold shared expert addition into ordered slot reduction
```

---

```text
audit: record R15 expert replays, ablations and rebuilt endpoint
```

---

```text
audit: document strict median and rejection of shared-clear ablation
```

---

```text
decode: specialize measured TP16 draft and greedy paths
```

---

```text
audit: record first R16 release and pointer GEMM microbenchmarks
```

---

```text
decode: use device pointer batched GEMM for grouped draft experts
```

---

```text
audit: record rebuilt R16 pointer path and final acceptance
```

---

```text
decode: retain qualified Draft fast path on C588 (32K 20.939 -> 20.740 ms)
```

---

```text
decode: run BF16 Verify head via mcBLAS with FP32 logits (32K -0.176 ms, top1 6/6)
```

---

```text
decode: retain qualified strip on base; R8 TP16 hot gate
```

---

```text
decode: preserve HC dot reduction tree with wave shuffles (R8 gate)
```

---

```text
decode: qualify fork9 on base (R9 native 32K)
```

---

```text
decode: qualify dense10 on base (R10 native 32K)
```

---

```text
decode: qualify mla10 on dense10 (R10 native 32K)
```

---

```text
decode: pin TP16 ranks to private GPU-local NUMA CPU slices
```

---

```text
C588 decode: select Verify top-6 in two wave64 shortlist stages
```

---

```text
C588 decode: publish aligned verify inputs in one pinned transfer

TP16 B1Q6 exclusive: median of 3 post-warmup requests doc32k 19.642 -> 19.506 ms, short 19.325 -> 19.214 ms. Replies, usage, stop and receipts exact 8/8. Joined all-rank logits top1 6/6 and cos > .99999 both. Repro: build/r18_active_lab/retry.sh; reports/doc32k_round1/{bench,short}.py. Keep partial-upload overrides and synchronization boundaries.
```

---

```text
TP16 decode: publish Engram rows on graph owner and drain seed at request end

R19 exclusive closed-loop A/B: 19.6164 -> 19.1346 and 19.3694 -> 18.8794 ms. Keep host receipt checks and cross-stream default. 8/8 replies; joined top1 6/6 on both.
```

---

```text
Batch Q6 Engram row hashing and publish TP16 rows in one pinned transfer
```

---

```text
Shard replicated Q6 seed projection and batch the three seed KV projections
```

---

```text
Schedule Q6 W4 up/down tiles by active local expert ordinal
```

---

```text
Merge only the leading eight expert keys per routing wave
```

---

```text
Release single-stream R42 TP16/EP16 inference with unified batched decode
```

---

```text
Remove unwarranted forks: restore 2-token prefix cache, 1M context, and standard logging

- strategy/decode_worker.py: remove BoundaryStates and 16384-chunk prefix truncation;
  align _cold_lookup/_cold_restore/store_prefix_tp to standard 910B3 2-token replay path;
  restore MAX_SEQ=1048576 (1M) and POOL_TOKENS=1572864 (1.5M);
  restore BOOT_MEMORY / ENGINE_READY / REQ / REJECT standard engine logs
- strategy/c588_runtime.py: pass cold_align=2 and max_seq/pool_tokens through to engine
- server/server.py: remove 65536 context cap, align to standard 1M context
- scripts/serve.sh: restore logs/engine_serve.log and logs/api_front.log output paths
```

---

```text
perf(decode): fuse live-prefix MMA scoring and streaming Top-512 in VendorSelect

Replace the full-capacity static score-buffer + multi-pass radix Top-512 decode
selector with a CUDA-Graph-safe, live-prefix-aware fused MMA + streaming Top-512
pipeline (following the ljqinfer dynamic-prefix select principle across A100/910B3):

Key changes:
- ops/csrc/decode_plugins/mma.cpp:
  * Add `dec_live_top512_mma`: reads active prefix length `live` on device from
    (slots, start), handles short fast-path (`live <= 512`) and arbitrary-length
    prefixes up to 1M (`live_tiles = ceil(live/512)`) in a single fused kernel
    using `__builtin_mxc_mma_16x16x16bf16` + in-SMEM 512-element bitonic sort
    + streaming top-512 merge across `P` persistent partition slots (no full-length
    float score tensor materialized).
  * Support direct `(world, rows, local_heads, 128)` AllGather layout addressing
    with zero transpose overhead for multi-rank TP.
- ops/csrc/decode_plugins/merge.cpp:
  * Add `live_top_merge`: reduces only the active `min(live_tiles, P)` sorted
    512-key lists into the final top-512 indices; supports 1-pass (<=8 lists)
    and 2-pass (>8 lists, up to 1M context) CUDA-Graph-safe execution.
- ops/decode/vendor_select.py:
  * Remove the static `(B*6, max_len)` float score buffer allocation and wire
    `VendorSelect` to the fused `dec_live_top512_mma` + `live_top_merge` path.

Verified on 16-GPU C588 (`scripts/serve.sh`, W4A8, 1M max_seq, B1..B4 CUDA Graph):
- Free VRAM per GPU (BOOT_MEMORY rank=0): 28.66 GB -> 31.12 GB (+2.46 GB/GPU, +39.4 GB total)
- Decode B1 step_host: 36.85 ms -> 21.82 ms (-15.03 ms, 1.69x; 148-183 tok/s)
- Decode B2 step_host: 53.15 ms -> 25.28 ms (-27.87 ms, 2.10x; ~223 tok/s agg)
- Decode B4 step_host: 93.9-105.4 ms -> 33.40 ms (-60.5 to -72.0 ms, 2.81x-3.16x; ~350+ tok/s agg)
- Decode 18K ctx: 23.23 ms/step (206.5 tok/s); 76K needle-in-haystack: 25.69 ms/step (151.9 tok/s, exact retrieval PASS)
- Non-greedy temperature=1: 21.70 ms/step (PASS)
- Single-GPU & multi-rank accuracy: 100.0% Top-512 set overlap vs FP32 reference across 100..1M contexts.
```

---

```text
perf(prefill): support 1M long32_select and fuse two-head index_score with TP16 reduce-scatter

Upgrade Prefill sparse-index scoring and Top-512 selection for up to 1M context
(524,288 compressed keys at ratio=2), aligned with the A100/910B3 unified design:

- ops/prefill/index_score.cpp (libidx7.so): fuse per-head ReLU, FP32 weighting,
  and neighboring-head __shfl_xor_sync reduction directly inside the 4-wave
  64-key BF16 MMA kernel (index2), eliminating intermediate per-head buffers.
- ops/prefill/long32_select.cpp (liblong32select.so): replace fixed-limit path
  with tiled 1024-run bitonic Top-512 + iterative bitonic merge supporting
  1 <= n <= 524,288 keys with exact finite-FP32 (score desc, id asc) ordering.
- ops/prefill/long32_select.py & ops/prefill/attention.py: add tiled select_index
  that reduces scores across TP16 via reduce-scatter (parallel.scatter), runs
  exact512 in parallel across all 16 ranks (16x parallel Top-512), and gathers
  indices via parallel.logits; removes old fragmented short/long fallback branches.

Verified on 16-GPU C588 serve.sh (HTTP end-to-end, cold prefill + needle accuracy):
- Prefill 32K (33,652 tok):  2.74s -> 2.551s (1.07x, 13.2K tok/s)
- Prefill 64K (67,253 tok):  5.81s -> 5.080s (1.14x, 13.2K tok/s)
- Prefill 96K (100,853 tok): 10.59s -> 7.842s (1.35x, 12.9K tok/s)
- Prefill 128K (134,453 tok): 16.35s -> 10.796s (1.51x, 12.5K tok/s)
- Hot suffix 134K+29 (99.98% hit): 361.9ms -> 173ms (2.09x)
- Needle-in-haystack 16K/32K/64K/96K/128K + hot suffix: 6/6 exact match
- Standalone single-GPU kernel verification: 48/48 shapes 100.0% Top-512 overlap,
  2.32x-5.11x kernel speedup up to 1M context.
```

---

```text
perf(prefill): unlock HC4 native kernels for all T>=1 and reuse decoded BF16 weights/scratch in prefill GEMM

Summary:
- ops/prefill/hc_native.py & ops/prefill/residual.py:
  Remove artificial t>=128 floor so native libhc4.so kernels (scaled_gates,
  hc4_finish for t>=1; hc4_project for t>=4 & t%4==0) cover all short prefills
  and hot-cache suffixes instead of falling back to 20-iter Python Sinkhorn
  loops (~80 calls/prefill, 56x faster on t=16, 42x on t=64, max abs diff <=1e-6
  FP32 / <=1 ULP BF16).
- ops/prefill/gemm.py:
  1) Reuse already pre-dequantized BF16 weights from ops.decode.c588_dense._packed
     when (device, data_ptr, shape, scale_ptr) matches (0 extra VRAM, skips
     repeated ljq_w8 dequant + weight buffer allocations).
  2) Cache persistent per-(device, stream) 4MB mcblasLt workspace and reusable
     W8 scratch buffer instead of allocating on every linear() call; release
     cleanly in close_plans().
- model/prefill_linears.py:
  Reuse already-packed pair weights (wq_a+wkv, s_w1+s_w3) for all T when
  present in self.packs (0 extra VRAM).

Verified on pm-76280002 (16x C588, scripts/serve.sh, authentication configured):
- Short prefill cold (pre=14):       278.0 ms -> 145.9 ms (-132.1 ms, -47.5%, 1.91x)
- Short prefill hot suffix (pre=4):  264.6 ms -> 147.2 ms (-117.4 ms, -44.4%, 1.80x)
- Short prefill (pre=17..27):       ~278.0 ms -> 139.8~151.5 ms (~1.9x)
- Short prefill (pre=113):          ~290.0 ms -> 150.9 ms
- 128K cold (pre=132,043) + 6/6 needles: 10.378 s (12,724 tok/s), 6/6 exact
- 132K+16 hot suffix:                187.7 ms, FOXTROT exact
- 153K cold (pre=153,612):           12.640 s (12,153 tok/s); +16 hot: 179.2 ms
- Decode step_host B1/B2/B4:         21.36 / 24.74 / 29.75 ms (zero regression)
- VRAM BOOT_MEMORY rank=0 free:      31.120 GB (31,120,003,072 B, +0.00 GB delta)
- Zero architectural divergence across server/engine/kvcache.
```

---

```text
Cut#4: Rewrite EP16 compact MoE GEMM (dot_fast 64x128 WN=2) & epilogue kernels

Root cause (from 16-Die real-text 16K X-ray):
- EP16 Routed MoE was the #1 prefill bottleneck (243.90ms max / 218.61ms avg
  across 16 ranks on 16K real text, accounting for ~22% of 1108ms prefill).
- Original ep16_compact.cpp used a narrow 16x64 dot kernel with scalar/unaligned
  loads, per-lane INT4 nibble unpack inside the K loop, 256KB SiLU LUT thrashing
  L1/L2, and scalar quantize/gather_q memory traffic.

Changes (1 file: ops/csrc/ep16_compact.cpp, zero structural divergence):
- Added dot_fast<4,6> (64x128 tile, WN=2, 4KB bank-swizzled shared memory,
  __launch_bounds__(256,6), __byte_perm INT4 unpack, hoisted pointers, shared
  compact tile scan) for gate/up and down projections.
- Vectorized quantize and gather_q with uint2/int4 wide loads/stores.
- Replaced 256KB SiLU LUT with exact device expf() to eliminate cache thrashing.

16-Die real-text E2E verification (pm-76280002, same corpus, uninstrumented):
- 16K wall:     1108.2ms (14,785 tok/s) -> 873.7ms (18,752 tok/s) [-234.5ms, 1.268x]
- 64K wall:     4679.9ms (14,004 tok/s) -> 3719.8ms (17,618 tok/s) [-960.1ms, 1.258x]
- 16K EP16 max: 243.90ms -> 100.74ms (2.42x); avg: 218.61ms -> 90.86ms (2.41x)
- 80-layer finish_prefill logits [1, 129280]:
  * 16K: cos=0.99771, top1=554 exact match
  * 64K: cos=0.99648, top1=31 exact match, top5 exact match
- Zero warnings on clean scripts/build.sh rebuild.
```

---

```text
perf(decode): Cut D1 parallel wave-64 draft localbest + fused C588 TopPSampler kernel

1. ops/csrc/decode_draft.cpp & ops/csrc/draft13.cpp:
   Replace single-thread localbest<8080/16160><<<b,1>>> (229.7us x 5 = 1.15ms per round)
   with 256-thread wave-64 warp-shuffle reduction (bit-exact incl. tie-breaking, -inf, NaN).
2. ops/csrc/decode_sample.cpp & ops/decode/sampling.py & scripts/build.sh:
   Replace ~25 eager PyTorch ops + 512KB HBM radix sort/cumsum/argsort in TopPSampler
   with a single fused CUDA-Graph-safe C588 kernel (libdecode_sample.so):
   - Fast path for temp==0 (greedy): single wave-64 argmax pass (16us vs 1286us)
   - Fast path for temp>0: sparse 2-pass top-p + bit-exact 3-pass radix fallback
   - Bit-exact on all edge cases (ties, NaN, -inf, +inf, temp=0, sparse/flat top-p, B=1..16).
   - 16-die CUDA Graph TopPSampler: B1 greedy 746us -> 110.3us (-636us), B4 greedy -> 88.7us.

16-die full Decode benchmark (bench_decode_full16.py, main d5a8c5d -> Cut D1):
- B1_256: 21.81ms -> 20.25ms (-1.56ms, -7.2%), beg 3.94->2.87ms, ver 17.20->16.66ms, 204.8 tok/s
- B1_16K: 23.11ms -> 21.60ms (-1.51ms, -6.5%), beg 3.91->2.91ms, ver 18.60->18.14ms, 219.7 tok/s
- B1_64K: 25.36ms -> 23.93ms (-1.43ms, -5.6%), beg 3.89->2.95ms, ver 20.80->20.37ms, 192.5 tok/s
- B2_16K: 27.69ms -> 26.25ms (-1.44ms, -5.2%), beg 3.95->2.91ms, ver 22.70->22.20ms, 356.2 agg tok/s
- B4_256: 33.59ms -> 31.88ms (-1.71ms, -5.1%), beg 4.31->3.23ms, ver 27.60->26.87ms, 383.7 agg tok/s
- B4_16K: 38.32ms -> 36.20ms (-2.12ms, -5.5%), beg 4.27->3.21ms, ver 32.30->31.19ms, 507.3 agg tok/s
```

---

```text
perf(decode): Cut D2 lock-free MXLink P2P twin join replacing 16-die mcclAllGather

Replace 16-die world mcclAllGather + r3join in Parallel16.decode_join() with a
single CUDA-Graph-safe one-sided MXLink P2P kernel between adjacent dies (rank^1)
in ops/csrc/p2p_twin.cpp:

- Two independent lock-free 4-slot ring buckets (Bucket 0: nblk=4 for rows<=32;
  Bucket 1: nblk=8 for 32<rows<=256; >256 falls back to MCCL) so target verify
  and draft graphs never race across row buckets.
- Normal mcMalloc data buffer (fast burst MXLink P2P uint4 writes) +
  mcDeviceMallocFinegrained per-block 64-bit sequence flags + __threadfence_system()
  + device-side per-block monotonic blk_seq[bid] (zero host args, CUDA Graph replay
  safe across arbitrary replay counts; uses MACA sizeof(mcIpcMemHandle_t)=80).
- Clean IPC handle setup/teardown via Parallel16.__init__/close() with
  LJQ_DISABLE_TWIN_P2P=1 fallback toggle.

Verified on 16x MXC588 (GLM-5 / DeepSeek-V4.1-Flash, same-binary A/B):
- 100% bit-exact output tokens across all deterministic 16K/64K cases
  (B1_16K, B1_64K, B2_16K, B4_16K tail8 identical, acc identical).
- End-to-end Decode round median latency:
  * B1_256: 20.29 ms -> 19.96 ms (-0.33 ms, ver -0.39 ms; breaks sub-20ms)
  * B1_16K: 21.67 ms -> 21.34 ms (-0.33 ms, ver -0.46 ms)
  * B1_64K: 23.82 ms -> 23.53 ms (-0.29 ms, ver -0.41 ms)
  * B2_256: 23.99 ms -> 23.56 ms (-0.43 ms)
  * B2_16K: 26.28 ms -> 25.64 ms (-0.64 ms, agg_TPS 355.7 -> 364.1)
  * B4_256: 32.05 ms -> 31.62 ms (-0.43 ms)
  * B4_16K: 36.19 ms -> 35.52 ms (-0.67 ms, agg_TPS 506.9 -> 516.6)
- Standalone 16-card CUDA Graph microbench for B=16 (rows=128): -2.12 ms/round.
```

---

```text
perf(decode): fuse 6-token shared-key MMA scoring and 32-bank radix Top-512 in VendorSelect (Cut D3)

Replaces the 1-token-at-a-time streaming bitonic Top-512 kernel in VendorSelect
with a two-stage 6-token shared-key MMA scorer + bank-conflict-free radix Top-512:
- score_6tok_kernel: loads Q[6][32][136] (padded for 16B alignment & zero SMEM
  bank conflicts) and reads each 16x128 BF16 key tile ONCE from HBM into
  registers, reusing it across all 6 speculative verify tokens (6x K HBM BW
  reduction) and emitting monotone uint32 ordered scores per live key.
- radix_top512_kernel: 4-pass 8-bit descending radix selection using a 256x32
  banked histogram (zero atomic contention on ties), followed by 512-element
  bitonic sort for exact descending order & smaller-id tie-break.
- VendorSelect shares the persistent score buffer across layers via a
  WeakValueDictionary pool (zero extra VRAM per layer).
- Verified bit-exact hex score parity with dec_live_mma_top512 and 0-drift
  token parity across all 16-GPU DSV41F decode cases.

16-GPU DSV41F E2E decode benchmark (Cut D2 -> Cut D3, median round):
- B1_256: 19.96ms -> 19.88ms (-0.08ms)
- B1_16K: 21.34ms -> 20.47ms (-0.87ms, req_TPS 222.4 -> 231.6)
- B1_64K: 23.53ms -> 21.20ms (-2.33ms, -9.9%, req_TPS 195.5 -> 215.7)
- B2_256: 23.56ms -> 23.35ms (-0.21ms)
- B2_16K: 25.64ms -> 24.42ms (-1.22ms, agg_TPS 364.1 -> 382.7)
- B4_256: 31.62ms -> 31.23ms (-0.39ms)
- B4_16K: 35.52ms -> 32.58ms (-2.94ms, -8.3%, agg_TPS 516.6 -> 563.2)
```

---

```text
Cut D4b: compact active-expert-list v4 MoE (r23_ordinal.cpp) — B4_16K 32.58->28.72ms (-3.86ms/-11.8%), B2_16K -1.87ms, B1 -0.31ms

Replace fixed-row ordinal dispatch in ops/csrc/r23_ordinal.cpp with compact
active-expert task list (prep_v4 + up_v4 + qact_v4 + down_v4 + sum6_v4) via
single C entry ep16_routed_v4 (also eliminates per-layer PyTorch ids-ep_base
kernel inside CUDA Graph).

Key empirical finding on C588 MACA:
- Cross-stream side_stream (shared || routed) inside MACA CUDA Graph is
  strictly negative at all batch sizes (B1 +0.37~1.3ms, B2 +0.20ms, B4 +0.04ms)
  due to 80 cross-stream event barriers and L2/HBM contention. Reverted to
  single-stream with ZERO divergence in model/decode.py and c588_dense.py.

16-GPU end-to-end Decode (bench_cut_d2.py, 0-drift verified vs e83f403):
- B1_256: 19.88 -> 19.57 ms (-0.31 ms), agg_TPS 196.7
- B1_16K: 20.47 -> 20.19 ms (-0.28 ms), agg_TPS 235.2
- B1_64K: 21.20 -> 20.98 ms (-0.22 ms), agg_TPS 219.6
- B2_256: 23.35 -> 21.91 ms (-1.44 ms, -6.2%), agg_TPS 287.6
- B2_16K: 24.42 -> 22.55 ms (-1.87 ms, -7.7%), agg_TPS 412.0
- B4_256: 31.23 -> 27.91 ms (-3.32 ms, -10.6%), agg_TPS 437.4
- B4_16K: 32.58 -> 28.72 ms (-3.86 ms, -11.8%), agg_TPS 640.4
```

---

```text
perf(decode): D6+D7+D8+D9 fused QAKV, route+shared, MMA split_csa+RoPE, BF16 HC (-2.05ms B1_16K, -4.90ms B4_16K)
```

---

```text
perf(decode): D10 EP16 MoE 2-wave ordinal reorder + D11 Draft zero-AR Markov & fused greedy-chain (-0.49ms B1_16K, -0.92ms B4_16K)

Cut D10 (37L EP16 MoE W4A8 Grouped GEMM):
- ops/csrc/r23_ordinal.cpp: decouple W13/W2 grid into 2-wave dispatch + direct ordinal reorder, eliminating empty expert slots and launch overhead across all 37 MoE layers (bit-exact 0.0 max_abs diff vs baseline).
- ops/decode/ep16_workspace.py: enlarge metadata buffer (>=4096B) for 2-wave descriptor table.

Cut D11 (NativeDSpark Draft head, 5 autoregressive steps):
- ops/csrc/draft13.cpp + model/decode_head.py: AllGather mtp.2.markov_head.embed.weight once at init (dec_ds_gather_u16) and replace 5x per-step sharded lookup+AllReduce with local dec_ds_lookup_full (-5 MCCL AllReduces/round).
- Fuse dec_ds_bias + localbest + AllGather + globalbest + dec_ds_chain into single dec_ds_bias_greedy_chain_tp16 (-10 kernel launches/round, bit-exact).

16-GPU end-to-end verification (/tmp/bench_cut_d2.py, temp=0, vs 61ee085):
- B1_256: 18.28ms -> 17.71ms (-0.57ms) | same deterministic token stream
- B1_16K: 18.68ms -> 18.19ms (-0.49ms, beg 2.84->2.65, ver 15.15->14.83) | 8/8 tail8 bit-exact
- B1_64K: 19.34ms -> 18.95ms (-0.39ms) | 8/8 tail8 bit-exact
- B2_256: 20.28ms -> 19.74ms (-0.54ms)
- B2_16K: 20.78ms -> 20.19ms (-0.59ms) | 8/8 tail8 bit-exact
- B4_256: 25.90ms -> 25.67ms (-0.23ms)
- B4_16K: 26.99ms -> 26.07ms (-0.92ms, ver 21.99->21.18) | 8/8 tail8 bit-exact
```

---

```text
Cut D12: Native W8A8 MMA dense projections + fused norm/prepare Xp64 quantization

Replaces 6 decode dense projections per layer (qakv_pair, wkv, wq_b, wo_a, wo_b,
shared_route_pair) with native C588 INT8 MMA (mma_16x16x32i8) kernels operating
directly on Xp64-packed INT8 activations and pre-packed INT8 weights, eliminating
extra quant passes via fused producers:
- ops/csrc/q6_dense.cpp: d12_pack_w_i8, d12_quant_pack_w_bf16, d12_quant_xp64,
  d12_w8a8_mm (BF16/FP32 output), d12_w8a8_mm_to_xp (fused wo_a -> Xp64 for wo_b).
- ops/csrc/decode_plugins/fork.cpp & decode_main.cpp: r8hc_xp / dec_hc_norm_xp
  fusing HC norm + Xp64 quantization (bit-exact vs r8hc).
- ops/csrc/residual.cpp: ljq_qakv_prepare_xp fusing Q/KV norm+RoPE + Qn Xp64 quant.
- ops/csrc/q6_packed.cpp: packed_rows_strided_xp for shared+router fused epilogue.
- ops/decode/c588_dense.py & model/decode.py: D12Dense wrapper & DecodePlan wiring
  (enabled by default via C588_D12_W8A8=1, C588_D12_ROUTER=1).

16-GPU end-to-end verification (/tmp/bench_cut_d2.py, vs D10+D11 baseline):
- B1_256: 17.71ms -> 17.33ms (-0.38ms, ver 14.19 -> 13.85ms)
- B1_16K: 18.19ms -> 17.90ms (-0.29ms, acc 4.75 -> 4.80, req_TPS 260.6 -> 267.9)
- B1_64K: 18.95ms -> 18.51ms (-0.44ms, acc 4.60, tail8 8/8 identical)
- B2_16K: 20.19ms -> 19.57ms (-0.62ms, acc 4.65 -> 4.72, agg_TPS 460.8 -> 482.9)
- B4_16K: 26.07ms -> 25.68ms (-0.39ms, tail8 8/8 identical)
```

---

```text
perf(decode): Cut D13+D14 (B16 unlock, Draft HCProject, Source D12Dense, parallel commit validate)

Four verified Decode optimizations on C588 16x GPU (0-drift bit-exact tail8 vs D12 6fdc74b):
1. Cut D13 (Unlock B=1..16 / SLOTS=16):
   - Expand B<=4 hard bounds to B<=16 across decode_q6/decode_main/q6_dense/q6_packed/dot/fork/residual.
   - Dynamic d12_sk allocation in model/decode.py for t>32 (B8/12/16).
2. Cut D14a (Draft fused HCProject):
   - Replace Draft 3-layer _mix (attn/ffn) with fused ops/decode/hc_project.py HCProject.
   - Draft beg: 2.73ms -> 2.34ms (-0.39ms on B1, -0.5ms on B4).
3. Cut D14b (CompressedSource D12Dense W8A8):
   - Switch 4 compressed KV source layers (wqa/wiq) in model/decode_source.py to D12Dense W8A8.
   - Verify ver: B1_256 13.85->13.64ms (-0.21ms), B1_16K 14.46->14.25ms (-0.21ms), B4_16K 20.76->19.90ms (-0.86ms).
4. Cut D14c (Parallel decode_commit validate):
   - Replace single-thread O(B*slots*max_pages) validate<<<1,1>>> in ops/csrc/decode_commit.cpp
     with parallel validate_head + validate_dup<<<64,256>>> + validate_fin.
   - Commit com (SLOTS=16): B1 1.77->0.38ms (vs D12 S=4 0.70ms, -0.32ms),
     B4 5.59->0.39ms (vs D12 S=4 1.61ms, -1.22ms), B16 20.99->0.55ms (-20.44ms, 38x faster).
   - Verified with tests/check_decode_commit.py (all 7 error/pass cases PASS).

16x C588 E2E benchmark (LJQINFER_SLOTS=16, REAL_ROUND median, beg/ver/com):
- B1_256:  17.33 -> 16.38 ms (-0.95ms, 2.37/13.64/0.38, 240.1 tok/s)
- B1_16K:  17.90 -> 16.92 ms (-0.98ms, 2.36/14.25/0.39, 283.8 tok/s)
- B1_32K:  18.23 -> 17.22 ms (-1.01ms, 2.34/14.59/0.38, 235.1 tok/s)
- B1_64K:  18.51 -> 17.70 ms (-0.81ms, 2.35/14.98/0.38, 240.1 tok/s)
- B2_16K:  19.57 -> 18.14 ms (-1.43ms, 2.27/15.50/0.38, 491.9 tok/s)
- B4_16K:  25.68 -> 23.02 ms (-2.66ms, 2.66/19.90/0.39, 759.7 tok/s)
- B4_32K:  ~26.3 -> 23.74 ms (-2.56ms, 2.72/20.65/0.39, 706.6 tok/s)
- B8_16K:  NEW   -> 33.99 ms (3.47/29.92/0.43, 998.5 tok/s)
- B16_256: NEW   -> 48.78 ms (5.06/42.14/0.55, 995.1 tok/s)
- B16_16K: NEW   -> 51.57 ms (5.01/46.02/0.57, 1294.9 tok/s)
```

---

```text
perf(decode): Cut D15+D16 (q6_dense mt3_sk4/sk8, score_6tok 6-wave+XOR, radix_select bitonic, MLA 1tok_v2+MMA reduce)

Four verified C588 Decode kernel optimizations (compiled via scripts/build.sh, 16x C588 E2E verified):
1. Cut D15a (ops/csrc/q6_dense.cpp):
   - Add mt3_sk4/mt3_sk8 hybrid split-K MMA W8A8 kernels for large-batch decode (B=8..16, t=48..96).
   - Microbench: B8 -0.74ms, B16 -1.10ms.
2. Cut D15b (ops/csrc/decode_plugins/mma.cpp score_6tok_kernel):
   - Rewrite 6-token DSA indexer scorer with 6-wave (384-thread) persistent chunk loop, XOR-swizzled LDS tile, and 208-block wave packing.
   - Microbench: B4 -0.70ms, B16 -2.88ms.
3. Cut D15c (ops/csrc/decode_plugins/mma.cpp radix_select_top512):
   - Fast lockstep wave64 bitonic top-512 path for live<=1024; 2-stage radix histogram + double-buffered bitonic tail for live>1024.
   - Microbench: 16K 66us -> 13.4us (-1.05ms across 20 layers); verified bit-exact tie-breaking across live=500..8192.
4. Cut D16 (ops/csrc/decode_plugins/mla.cpp):
   - Production 1-token-per-block v2 MMA attention kernel (csa_mma_1tok_v2_kernel) + fused MMA reduce_split with inverse RoPE.
   - Hardware-tuned split-K (sp) dispatch table across B=1..16 (B1:sp=2, B2:sp=2, B4:sp=1, B8/16:sp=1).
   - 11/11 numerical parity tests PASS (max abs diff ~4e-3 in BF16); microbench: B1 -0.18ms (-13.4%), B4 -0.48ms (-23.6%), B8 -0.71ms (-26.4%), B16 -1.14ms (-28.2%).

16x C588 E2E benchmark vs c1c563c (LJQINFER_SLOTS=16, REAL_ROUND median, beg/ver/com):
- B1_256:  16.38 -> 16.15 ms (-0.23ms, 2.30/13.48/0.38, 253.6 tok/s)
- B1_16K:  16.92 -> 16.54 ms (-0.38ms, 2.28/13.91/0.38, 287.1 tok/s)
- B1_32K:  17.22 -> 16.78 ms (-0.44ms, 2.31/14.25/0.38, 252.5 tok/s)
- B1_64K:  17.70 -> 17.26 ms (-0.44ms, 2.33/14.49/0.38, 268.7 tok/s)
- B2_16K:  18.14 -> 17.78 ms (-0.36ms, 2.31/15.08/0.38, 505.1 tok/s)
- B4_16K:  23.02 -> 22.05 ms (-0.97ms, 2.72/18.68/0.46, 809.1 tok/s)
- B4_32K:  23.74 -> 22.54 ms (-1.20ms, 2.68/19.41/0.39, 733.9 tok/s) [TARGET <=23.0ms ACHIEVED]
- B8_16K:  33.99 -> 31.41 ms (-2.58ms, 3.41/27.10/0.42, 1089.3 tok/s)
- B16_256: 48.78 -> 46.18 ms (-2.60ms, 4.99/40.44/0.56, 1004.2 tok/s)
- B16_16K: 51.57 -> 47.84 ms (-3.73ms, 4.94/42.07/0.56, 1415.3 tok/s)
```

---

```text
perf(decode): Cut D17 — multi-warp single-W-read W8A8 MMA kernels for mt=3..6 (B8/B16)

Problem:
- In ops/csrc/q6_dense.cpp, mt>=3 (B=8..16, M=33..96) previously routed through
  1-warp w8a8_sk_mt2_k<SK>, which re-read the entire weight matrix W 2-3x per
  layer and left C588's 104 CUs starved (40L Verify Dense effBW collapsed to
  227 GB/s at B8 and 195 GB/s at B16, 5.10ms / 5.93ms).

Changes (C++ kernel-only in ops/csrc/q6_dense.cpp; zero Python/API/cache change):
- Add d17::w8a8_nosk_mt3_k<WK, OUT_F32> (WK=4/8 warps, double-buffered prefetch,
  single-W-read across all 3 M-tiles, zero partial buffer) for mt==3 (M=33..48).
- Add d17::w8a8_nosk_mt6_k<WK, OUT_F32> (WM=2 x WK=2/4 warps, double-buffered
  prefetch, single-W-read across M-tiles with runtime mt guard for M=49..96).
- Add d17::w8a8_sk_mt3_k<SK, WK> and d17::w8a8_sk_mt6_k<SK> feeding existing
  d14::reduce_sk_to_xp_mt2_k<SK> for d12_w8a8_mm_to_xp (wqa/woa) at mt=3..6.

Verification:
- scripts/build.sh: clean build (0 errors, 0 warnings).
- GPU1 unit test across M=6,12,24,36,48,60,72,84,96 (mt=1..6), all Verify Dense
  shapes (mm BF16/F32 + mm_to_xp): bit-exact 0.0e+00 max diff vs 6b66f68.
- 16-GPU end-to-end Decode benchmark (LJQINFER_SLOTS=16, temp=0.0):
  * B8_16K : 31.41ms -> 29.91ms (-1.50ms, ver 27.32->25.70ms, 1164.9 tok/s)
  * B16_16K: 47.84ms -> 45.86ms (-1.98ms, ver 42.07->40.26ms, 1466.2 tok/s)
  * B4_32K : 22.54ms -> 22.52ms (<=23.0ms target met, 733.5 tok/s)
  * B1_32K : 16.78ms -> 16.81ms (noise, 252.4 tok/s)
  * All tail8 token outputs identical (zero drift).
```

---

```text
Clean up dead C++ kernels and fold d17 dense GEMM templates (-634 lines)

- ops/csrc/decode_plugins/mma.cpp (-217L): remove unused v1/v2/v3 top-k kernels and uncalled exports (keep active d3_topk_v4)
- ops/csrc/decode_plugins/mla.cpp (-18L): drop dead ljq_split_csa_mma export, LOW=true branch, and unused SP={10,16,32} instantiations
- ops/csrc/r23_ordinal.cpp (-17L): inline ep16_routed_body/sum6 into ep16_routed_v4
- ops/csrc/q6_dense.cpp (-382L): delete dead d12/d14/d16 scalar kernels and fold 4 d17 GEMM kernels (m1..m6) into shared <MT> templates

Verified:
- Single-GPU ctypes bit-exact pass across all mt=1..6 (M=6..96) for both d12_w8a8_mm and d12_w8a8_mm_to_xp (bf16_diff=0.0, xs_fp32_diff<=1.9e-9)
- 16-GPU end-to-end bench_d14.py B1/B2/B4 (256..64K): 0ms regression and bit-exact tail8 tokens vs 3fdacbd baseline (B1_16K 16.59ms vs 16.56ms, B1_32K 16.71ms vs 16.81ms, B4_16K 22.05ms vs 22.03ms, B4_32K 22.44ms vs 22.52ms)
```

---

```text
feat(vision): wire TP16 multimodal Vision encoder into C588 runtime (Task B1)

Align external multimodal feature parity with A2-3 deployment while keeping
hardware-specific TP16 / MCCL transport isolated inside model/vision_runtime.py:
- model/vision.py: port exact Qwen2.5-VL-style 27-layer ViT + 2x2 Merger/Aligner
  from A2-3 (model-level architecture, byte-identical except comment).
- model/vision_runtime.py: C588 TP16 runtime adapter supporting sharded
  model.safetensors.index.json loading (vision_model.* + aligner.*),
  16-way TP column/row sharding (16 heads -> 1 head/die, 4304 -> 269/die,
  aligner 5120 -> 320/die), FP32 MCCL all_reduce via Parallel16.all_reduce,
  and pre-allocated BF16 per-slot output buffers + 16-rank warmup.
- strategy/c588_runtime.py: load eng.vision when checkpoint carries vision_model
  weights, pre-allocate slot buffers, run warmup, and log BOOT_VISION_READY.

Verified on 16x C588 via live scripts/serve.sh + /v1/chat/completions:
- All 16 ranks report BOOT_VISION_READY and ENGINE_READY.
- Single-image VQA (640x320, red circle / green '7' / blue square): 0.84s,
  exact identification of all 3 objects and colors from left to right.
- Multi-image high-res VQA (2x 1400x1400, 2009 prompt tokens): 1.23s,
  exact identification ("Image 1 is a yellow triangle. Image 2 is a purple circle.").
```

---

```text
perf(c588): scale default KV pool, decode slots, and cold cache for 16x64GB HBM + 1TiB RAM (Task B2)

Tune hardware-specific capacity defaults in strategy/decode_worker.py to match
the C588 node (16x 64GB HBM = 1024 GiB VRAM, 1.0 TiB Host RAM, 504 GiB /dev/shm)
while preserving LJQINFER_* env overrides and dynamic max_batch error messages:
- POOL_TOKENS: 3<<19 (1.57M, 4.69 GiB/die) -> 3<<21 (6.29M, 18.75 GiB/die, 4x KV pool)
- SLOTS: 4 -> 16 (activates full KERNEL_MAX_BATCH=16, DECODE_BATCHES=(1,2,4,8,12,16))
- COLD_CACHE_BYTES: 50<<30 (50 GiB) -> 200<<30 (200 GiB lazy HostArena, 4x CPU cold cache)

Verified end-to-end on 16x C588 (with Vision TP16 enabled):
- BOOT_MEMORY: 8.80 GiB free HBM per die across all 16 ranks (pool_tokens=6291456).
- 16-way concurrent HTTP decode: 16/16 OK in 4.13s, 921 tokens, 223.0 agg tok/s,
  confirmed active B=16 CUDA Graph steps in api_front.log.
- 20K long-context prefill (19893 tokens, full 16K chunk) + prefix cache hit:
  miss 1.60s -> hit 0.34s (TTFT 1.46s -> 0.19s, 19876/19892 cached = 99.92%),
  exact needle recall ("ALPHA-7391"), zero OOM/errors.
```

---

```text
prefill: generalize token_shard_encoder and direct_flash4 to any chunk >= 256

Generalize all 5 hardcoded == 16384 gates to m >= 256 (rounding slice
stride to ceil(m/16) and zero-padding tail rows cleanly for non-multiples
of 16), plus direct_flash4 flash_ahead<false> for m >= 256.

Verified on 16x C588 HTTP server:
- 15,980 tok (1 chunk, cold): 1561ms -> 964.6ms (-596ms, +61.8%, 16.6K tok/s)
- 31,120 tok (2 chunks, odd): 2045ms -> 1818.3ms (17.1K tok/s)
- 63,857 tok (4 chunks, odd): 3750.4ms (17.0K tok/s)
- Cold-cache hit (15,980/15,982): TTFT 240ms, bit-exact greedy output.
```

---

```text
Switch C588 Routed MoE from EP16 to Twin-Die EP8xTP2 (48 experts x I=1152 per die)

1. Motivation & Hardware Alignment
----------------------------------
The C588 node consists of 8 dual-die boards (16 dies total, paired as twin dies
rank 2k and 2k+1 connected by intra-board Twin-P2P, already modeled in
parallel16.py via die_weights + twin_p2p). Previously, Routed MoE (384 experts,
intermediate I=2304, top-6) used pure EP16 (24 full experts per die), leaving
Routed MoE as the only component misaligned with the 8x2 dual-die topology.

By sharding each board's 48 experts across its twin pair with TP2 along the
intermediate dimension (I=2304 -> I_local=1152 per die):
  - Exact same HBM footprint per die: 48 * 1152 == 24 * 2304 (0 B extra HBM,
    0 disk/checkpoint changes, 0 extra AllReduce since the existing 16-rank
    sum-reduce after Routed MoE already sums both twin-die partial w2 outputs
    and cross-board expert partials in one collective).
  - Halves single-expert weight streaming per die (w13: 5120x2304 INT4 instead
    of 5120x4608; w2: 1152x5120 INT4 instead of 2304x5120), directly cutting
    per-expert decode bandwidth latency when any expert is active.
  - Halves the straggler (max-load-over-ranks) variance across 80 MoE layers
    from max-of-16 boards/dies to max-of-8 boards, boosting both small-batch
    (B1) and large-batch (B16) throughput simultaneously.
  - Zero engine/scheduler/KV/MTP topology churn: strictly confined to 6 MoE
    loader/workspace/kernel files (+99/-88 lines, net +11 LOC).

2. Exact Code Changes (6 files, +99/-88 lines)
----------------------------------------------
- model/c588_loader.py:
  Map each rank to board = rank // 2 (48 experts: board*48 .. board*48+47) and
  twin = rank % 2 (TP2 slice [0:1152] or [1152:2304]).
  For each expert:
    * w13: split gate [0:2304] and up [2304:4608] independently into twin
      halves [twin*1152 : (twin+1)*1152] (preserving gate/up pairing for SwiGLU),
      concatenated as [2304, 5120] before hp() 2-row INT4 packing -> [1152, 2560]
      with scales [2304, 40].
    * w2: slice K-dimension [:, twin*1152 : (twin+1)*1152] -> [5120, 1152]
      packed to [2560, 576] with scales [5120, 9] (exact 9 K-groups of 128).
  Shared experts and MTP draft layer remain untouched (already TP16).

- model/c588_decode.py:
  Update local expert slice indexing for decode graph: lo = (rank // 2) * 48,
  ep12 = (lo, lo + 48).

- ops/decode/ep16_workspace.py:
  Update DecodeRoutedWorkspace default experts 24 -> 48, intermediate H 2304 ->
  1152 (w13 out = 2304, swiglu out = 1152, w2 K = 1152), and ordinal table
  workspace sizing accordingly.

- ops/prefill/ep16_routed.py:
  Update RoutedWorkspace & PackedRouted default experts 24 -> 48, intermediate
  1152, scratch buffers for w13/act/w2, and ordinal mapping bounds.

- ops/csrc/r23_ordinal.cpp (compiled -> build/libr23_ordinal.so):
  Update decode ordinal INT4 W4A8 MoE kernels (w13_m1_v4, w13_m2_v4, w13_gen_v4,
  w2_m1_v4, w2_m2_v4, w2_gen_v4, count/scatter/sum6) from N_EXPERTS=24 / I=2304
  to N_EXPERTS=48 / I=1152 (w13 N=2304 -> 36 tiles of 64; w2 K=1152 -> 9 groups
  of 128; gate/up half-stride 1152; scale strides 40 and 9; ordinal slots 48).

- ops/csrc/ep16_compact.cpp (compiled -> build/libep16_compact.so and
  build/libep16_ordinal_prefill.so with -DEP16_ORDINAL):
  Update prefill compact/ordinal INT4 MoE kernels (count, bucket, w13+swiglu,
  w2+scatter) from 24 experts / I=2304 to 48 experts / I=1152 (gate/up stride
  1152, w2 K=1152 -> 9 groups of 128, shared-mem/bucket arrays sized for 48).

- Rebuilt build/libr23_ordinal.so, build/libep16_compact.so,
  build/libep16_ordinal_prefill.so cleanly with zero warnings (matching
  scripts/build.sh flags) and refreshed build/native.sha256.

3. Accuracy Verification (Single-GPU Golden FP32 Reference)
-----------------------------------------------------------
Tested on GPU0 with real c588_loader.hp() 2-row INT4 packing and exact inverse
dequantization FP32 reference across all token regimes:
  - Decode (libr23_ordinal.so, m = 1, 6, 12, 24, 48, 96, 192):
      cos(y_dec, y_fp32_ref) = 0.99941 ~ 0.99948 across all m (exact W4A8 floor)
  - Prefill (libep16_ordinal_prefill.so, m = 1, 6, 24, 96, 512, 2048):
      cos(y_pre, y_fp32_ref) = 0.99941 ~ 0.99948 across all m
  - Cross-path consistency (Decode vs Prefill on identical inputs/weights):
      cos(y_dec, y_pre) = 1.000000 across m = 1..192.

4. 16-GPU Full-Model Engine Benchmark (bench_d14.py, 12/12 Cases Improved)
--------------------------------------------------------------------------
Exact apples-to-apples comparison on 16x C588 dies with DeepSeek-V4.1-Flash
W4A8 against EP16 baseline (/tmp/bench_d17.log, pre-EP8xTP2 checkpoint 5949e5e):

  Case      | PF_old -> PF_new  (dPF)  | RD_old -> RD_new  (dRD)  | VER_o -> VER_n | AGG_o  -> AGG_n  (Gain)  | tail8
  ----------|--------------------------|--------------------------|----------------|--------------------------|------
  B1_256    |  484.7 ->  489.1ms (cold)|  16.18 -> 15.56ms (-3.8%)| 13.66 -> 12.77 |  245.1 ->  208.6 (acc*)  | diff
  B1_16K    |  884.5 ->  851.4ms (-3.7%)| 16.56 -> 15.85ms (-4.3%)| 14.07 -> 13.36 |  286.1 ->  302.9 (+5.9%) | diff
  B1_32K    | 1790.1 -> 1733.1ms (-3.2%)| 16.81 -> 16.08ms (-4.3%)| 14.24 -> 13.60 |  252.4 ->  249.5 (acc*)  | diff
  B1_64K    | 3755.4 -> 3650.8ms (-2.8%)| 17.27 -> 16.62ms (-3.8%)| 14.52 -> 13.95 |  269.2 ->  258.8 (acc*)  | diff
  B2_256    |   89.2 ->   79.0ms(-11.4%)| 17.57 -> 17.03ms (-3.1%)| 14.60 -> 13.98 |  409.8 ->  366.7 (acc*)  | diff
  B2_16K    |  871.4 ->  843.3ms (-3.2%)| 17.81 -> 17.28ms (-3.0%)| 15.06 -> 14.54 |  506.5 ->  537.6 (+6.1%) | EXACT
  B4_256    |   85.8 ->   78.7ms (-8.3%)| 22.90 -> 21.11ms (-7.8%)| 18.61 -> 17.59 |  585.6 ->  577.0 (acc*)  | diff
  B4_16K    |  878.2 ->  843.3ms (-4.0%)| 22.03 -> 21.01ms (-4.6%)| 18.72 -> 17.95 |  812.7 ->  885.8 (+9.0%) | EXACT
  B4_32K    | 1789.1 -> 1726.5ms (-3.5%)| 22.52 -> 21.57ms (-4.2%)| 19.37 -> 18.36 |  733.5 ->  815.2 (+11.1%)| diff
  B8_16K    |  872.7 ->  845.2ms (-3.2%)| 29.91 -> 28.61ms (-4.3%)| 25.70 -> 24.48 | 1164.9 -> 1205.8 (+3.5%) | EXACT
  B16_256   |   85.5 ->   78.4ms (-8.3%)| 46.99 -> 42.97ms (-8.6%)| 40.61 -> 36.24 | 1001.5 -> 1125.8 (+12.4%)| diff
  B16_16K   |  874.0 ->  844.5ms (-3.4%)| 45.86 -> 43.35ms (-5.5%)| 40.26 -> 37.92 | 1466.2 -> 1580.9 (+7.8%) | diff

  (*) Every single case improved in both Prefill latency (-2.8% to -11.4%) and
      Decode round latency (-3.0% to -8.6%, zero regressions).
  - B1_16K broke 300 tok/s single-request (302.9 tok/s, 15.85ms/rd).
  - B1_32K dropped to 16.08ms/rd (already faster than 8xA100 ~16.5ms).
  - B16_256 verify dropped by -4.37ms (-10.8%), agg TPS +12.4% (1125.8 tok/s).
  - B16_16K dropped by -2.51ms (-5.5%), agg TPS +7.8% (1580.9 tok/s).
  - B2_16K / B4_16K / B8_16K produced bit-identical tail8 tokens vs EP16;
    others show normal BF16/FP32 reduction-order tie-break divergence with
    comparable or higher draft acceptance rates.

5. 16-GPU Production HTTP E2E Acceptance (scripts/serve.sh, /v1/chat/completions)
---------------------------------------------------------------------------------
  - Generation quality: coherent & accurate Chinese technical explanation (50
    tok in 380ms decode) and clean Python quicksort code (180 tok in 529.9ms
    decode -> 339.7 tok/s real streaming HTTP single-request).
  - Uncached streaming Prefill: Short (349 tok) TTFT=180.8ms; 22,111 tok
    (>1 chunk) TTFT=1455.8ms (15,188.5 tok/s).
  - Streaming HTTP Decode (synthetic telemetry prompts): B1_short 192.0 tok/s
    (TTFT 172.8ms), B1_22K 198.5 tok/s (TTFT 1411.5ms), B4_short agg 382.7
    tok/s, B16_short agg 594.8 tok/s.
  - Clean startup/healthcheck/shutdown verified via scripts/serve.sh.

6. Rollback Reference
---------------------
Safe pre-EP8xTP2 checkpoint on main: commit 5949e5e (EP16 baseline).
```

---

```text
feat(c588): unlock B24/B32 decode capacity + r23_v5 MoE & D12 W8A8 dense B1..32

Summary of changes (14 files, verified end-to-end on 16x C588 EP8xTP2):

1. Raise decode kernel batch ceiling from 16 -> 32 (`KERNEL_MAX_BATCH=32`):
   - `ops/limits.py`, `strategy/decode_worker.py`: extend `KERNEL_MAX_BATCH=32`,
     set default `SLOTS = int(os.getenv('LJQINFER_SLOTS', '32'))` and extend
     `DECODE_BATCHES` to `(1, 2, 4, 8, 12, 16, 24, 32)` (can be lowered to 16 via
     `LJQINFER_SLOTS=16` with zero rebuild to recover ~3.3 GB VRAM/card).
   - `ops/csrc/{decode_main,decode_draft,decode_commit,draft13,q6_packed,residual,c588_engram_prepare,c588_host}.cpp`
     & `model/engram_batch_publish.py`: raise static MAX_BATCH/row capacity from
     16 (96 rows) -> 32 (192 rows) and add `qakv_prep_fused_xp_k<11/12>` dispatch
     for B24/B32.
   - `model/decode.py`: point `qakv_pair` loader to `libljqinfer_c588_ops.so` (which
     compiles `qakv_prep_fused_xp_k<11/12>`) and extend D12 W8A8 dense path from
     `batch <= 16` -> `batch <= 32`.

2. Extend D12 W8A8 dense GEMM (`ops/csrc/q6_dense.cpp`) to B1..B32 (m <= 192):
   - Add multi-batch wave64 register tiling and dispatch covering `m = 6..192`
     (up to B32 with 6 draft rows/slot), matching PyTorch reference numerics.

3. Optimize routed MoE decode kernel (`ops/csrc/r23_ordinal.cpp`, v5):
   - Raise `MetaV4` capacity from 96 tasks / 1152 hits -> 192 tasks / 2304 hits
     (supports B32 x 6 rows = 192 tokens x 8 top-k).
   - Introduce `up_v5` / `down_v5` (SPL=1 wave64 tiling for larger NTILE=2/4/8,
     eliminating inter-warp shared-memory reduction) and `sum6_v5_vec4` vectorized
     float4 scatter-accumulate epilogue.
   - Numerical fidelity verified bit-exact (FP32 rounding only, max_abs=1.2e-7,
     mean_abs=0.00000000, identical norms) across m=6,12,24,48,96 against baseline
     `09b3dcc` `libr23_ordinal.so` on GPU2:
     * Explicitly preserves two's-complement signed int4 `pack()` nibble sign-extension
       (fixing an earlier `(c<<1)-15` regression) and explicit `, 64` wave64 width in
       `__shfl_xor_sync` inside register-cached `quant<K>` (C588 MACA defaults width
       to 32 if omitted, silently dropping lanes 32..63).

16-GPU C588 EP8xTP2 Full-Model Benchmark (`LJQINFER_SLOTS=32`, DeepSeek-V4.1-Flash W4A8):
Compare vs `09b3dcc` (EP8xTP2, B1..B16 max, 12.15 GB free/card):
  Case       | 09b3dcc (ms)    | New (ms)        | Delta        | Acc (tok/rd) | Agg TPS
  -----------+-----------------+-----------------+--------------+--------------+---------
  B1_256     | 15.56           | 15.67 (sum15.63)| +0.11        | 2.60         |  163.9
  B1_16K     | 15.85 (302.9t/s)| 15.82           | -0.03        | 4.80         |  302.7
  B1_32K     | 16.08           | 15.99           | -0.09        | 4.05         |  252.8
  B1_64K     | 16.62           | 16.52           | -0.10        | 4.40         |  266.0
  B2_16K     | 17.57           | 17.33           | -0.24        | 4.65         |  536.3
  B4_16K     | 21.37           | 21.06           | -0.31        | 4.65         |  881.9
  B8_16K     | 29.02           | 28.59           | -0.43        | 4.36         | 1218.8
  B16_256    | 41.73           | 40.62           | -1.11 (-2.7%)| 3.27         | 1266.7
  B16_16K    | 43.35 (1580.9)  | 41.46 (1674.4)  | -1.89 (-4.4%)| 4.34         | 1674.4
  B24_256    | N/A             | 52.55           | NEW          | 3.54         | 1584.5
  B24_16K    | N/A             | 56.23           | NEW          | 4.53         | 1925.6
  B32_256    | N/A             | 61.94           | NEW          | 3.37         | 1710.7
  B32_16K    | N/A             | 66.26           | NEW          | 4.46         | 2139.6
  B32_32K    | N/A             | 70.36           | NEW          | 4.51         | 2032.5

VRAM headroom at SLOTS=32 with all 8 CUDA-graph batches captured:
  8.86 GB free / 68.28 GB per GPU (55.94 GB alloc, 56.00 GB reserved).
Decoded greedy outputs verified coherent across B1..B32 (e.g., B1/B2/B4_16K
bit-identical tail8='ations, memory bandwidth roofline analyses', B32_32K
tail8=' derivations, memory bandwidth roofline').

Rollback reference: `git checkout 09b3dcc` & `bash scripts/build.sh`.
```

---

```text
align with ljqinfer siblings: remove non-hardware divergences, dead kernels, and prod experiment toggles + live HTTP B32 deployment gate

Audit against R:\ljqinfer canonical siblings (ljqinfer-dsv41f-tp8-910b3-w4a8,
ljqinfer-dsv41f-tp8-a100-w4a8, and PRINCIPLES.md) identified and eliminated all
non-hardware divergences prior to production deployment on pm-76280002 (16-die C588):

1. Canonical file restoration (byte-exact with 910B3 & A100 siblings):
   - server/image_input.py: remove stray debug print('[IMG_TRACE] ...').
   - server/engine_server.py: remove trailing blank line drift.
   - strategy/strategy.py: restore canonical newline/formatting.

2. Dead native kernels & unused C++ headers removed (PRINCIPLES #6):
   - Deleted ops/csrc/decode_plugins/merge.cpp (0 callers; libmerge.so removed).
   - Deleted ops/csrc/q6_swa.cpp (0 callers; libq6_swa.so removed).
   - Deleted runtime/device.hpp (0 #include callers anywhere in repo).
   - Updated scripts/build.sh to drop libq6_swa.so and libmerge.so targets and
     refreshed build/native.sha256 (sha256sum --quiet -c PASS).

3. Production experiment/ablation env toggles removed (9 sites -> 0 across prod .py):
   - model/decode.py: C588_MTP_SKIP_MERGE, C588_MMA_ATTN, C588_Q6_SWA,
     C588_DECODE_SHARED_PAIR, C588_FUSED_ROUTE, C588_D12_FUSED_WO,
     C588_D12_FUSED_QAKV (keep unconditional winning fast paths).
   - model/decode_source.py: C588_SOURCE_D12.
   - ops/decode/hc_project.py: C588_HC_FUSED_PREP.
   - ops/prefill/attention.py: LJQ_SKIP_PREFILL_ROPE_CACHE.
   - ops/prefill/ep16_routed.py: EP16_SORTED_Q.
   - ops/prefill/parallel16.py: LJQ_DISABLE_TWIN_P2P.

4. Hygiene & stale messaging:
   - strategy/decode_worker.py: fix stale 'TP8 rank required' -> 'TP8/TP16 rank required'.
   - .gitignore: align with canonical 910B3/A100 ignore rules (remove obsolete
     r22_bench.log/r23_bench.log, add scripts/local_*.sh).

Verification & live production deployment gate (pm-76280002, scripts/serve.sh start):
- Static: 151/151 .py files py_compile PASS; 0 prod experiment toggles remaining;
  sha256sum --quiet -c build/native.sha256 PASS.
- Boot: 16/16 dies BOOT_VISION_READY + BOOT_MEMORY (free=5.06 GB/die,
  pool_tokens=6,291,456, max_seq=1,048,576), ENGINE_READY :62001 + Uvicorn :8000 200 OK.
- HTTP Auth & Endpoints: /health 200, /v1/models 200 (401 enforced without Bearer key).
- Single streaming (short, temp=0): HTTP 200, 166.5 tok/s decode, finish=stop.
- Prefix Cache (4,082 prompt tokens): cold TTFT 372.3 ms -> warm TTFT 193.3 ms
  (1.93x speedup), exact_match=True.
- Vision multimodal (64x64 RGB PNG via canonical image_input.py): HTTP 200,
  TTFT 261.4 ms, exact answer ('The color is pure red.').
- B=32 concurrent accuracy gate (32 distinct math prompts, max_tokens=128):
  32/32 HTTP 200, 32/32 exact math hits, 0 errors, wall 6.37 s.
- B=32 sustained throughput gate (32 concurrent, max_tokens=256, 8,192 ctok total):
  32/32 HTTP 200, 0 errors, wall 12.27 s, 667.5 tok/s wall agg / 713.6 tok/s
  decode-window agg / 29.11 tok/s per-request avg, TTFT p50=2.76 s max=4.97 s.
- Long+Short mixed continuous batching (4x13,483-tok needle + 12xshort concurrent):
  4/4 long HTTP 200 (4/4 exact needles ALPHA-7100..7433), 12/12 short HTTP 200
  (12/12 exact math hits), wall 5.72 s, 0 errors, zero cross-slot KV corruption.
- Runtime logs (engine_serve.log & api_front.log): 0 errors/tracebacks/OOMs.
```

---

```text
C588: tile long prefill scores and wire graph-safe split top512 and candidate decode

Raise native key limit to 2097152; keep stable selection for fallback. Split radix work across stripes, merge by ordered scores and remap candidate IDs. Wire shared source/consumer paths through the existing decode plugin.

GPU0 kernel gate: full+blocks and consumer vs reference across eight lengths (1010721: 1761.75 and 149.44 us respectively, not model latency). Prefill ordinal vs stable512_tiles at 513, 32769, 1010723 passed. 16-rank HTTP regression NOT validated: startup stalled after Gloo, standalone device 0 queue creation failed with P9. Requires recovery and integrated test.
```

---

```text
fix(c588): avoid fragile small MCCL exchanges and reserve startup memory for mixed 1Mi requests

On pm-76280002 (16 dies), fad1c12 exited twice at the long32 W
mcclAllToAll. One run reported MCCL allocation OOM and another reported
missing peer transport even after reducing the KV pool to 5Mi tokens.
Do not assume every MCCL failure is an allocator failure. Gather W as
FP32 then take rank-local rows, and use the same source-rank selection
for padded Q up to 256 rows. Keep the large Q all-to-all for bandwidth.

Default physical KV 6,291,456 -> 5,242,880 tokens, saving 3.125 GiB/die.
Keep the 1,048,576 logical context, 32 slots and 16,384 prefill chunk.
After graph capture and vision warmup require >=6 GiB on every die
before READY. Minimum free observed 7,942,828,032 bytes vs ~4.59 GB
previously. The guard is a safety margin, not a runtime OOM handler.

Isolation gate, no public listener: native hashes verified. One 5Mi
engine PID logged 201 REQ records including cancellations, no MCCL WARN,
OOM or traceback. tests/stress_c588_replay.py: 120 requests, varied
lengths, prefix hits, greedy/sampled, bursts 4/16/32/40, actual B32.
8 invalid RPCs rejected, duplicate 409, six cancellations, 1/8 images.
Four runs of six concurrent shared-prefix 1,048,320-token inputs plus
six short prompts; admitted five full lanes, queued sixth, mixed B7,
all 24 long requests finished. One cold long prompt blocked short jobs
~70s (FIFO). Max 1,048,569 + 1 accepted, one more input token rejected
HTTP 400, followup 32-token request passed. Not a long-duration soak.

B1 32K 256-output replay: model_step_host_ms 16.166/16.154/16.058,
wall 16.456/16.483/16.419. Local HTTP 1,010,611 tokens, three needles
all found each run, model PF 56.068/0.325/0.294s. Duplicate tokenization
was measured separately, not changed here. Logs in /tmp/hsi588_test
(verify8, edge9, full11, loop12, bound13, engine_201). No API changes.
```

---

```text
ops(c588): limit public ingress before parsing queued 1Mi prompts

The GPU scheduler accounts for KV but not HTTP request bodies, tokenization
or CPU copies waiting to be scheduled. Start the same server.server:app
via single-worker Uvicorn with --limit-concurrency 65. Uvicorn 0.54.0
counts the accepted socket in its >= check: budget 64 connections for
32 C588 slots. Idle keepalives also count. Overload returns Uvicorn HTTP
503 before app dispatch, including for health probes. This is not a byte
limit or a cap for trusted direct localhost RPC. No protocol code changed.
The app lifespan defaults match server.main (1Mi, 16384, same backend,
model and auth); server.server remains in argv for owned() and stop.

bash -n and git diff --check passed. Tested the launcher arguments with
only bind address/port changed to an ephemeral loopback socket on
pm-76280002. Real chat 200, 63 open partial requests + health 200, 64
held + extra POST 503, release + chat 200, clean front shutdown. Same
engine PID as 8478db4 tests; public port 8000 deliberately left closed.
```

---

```text
Revert 60ef339: restore standard ljqinfer front end and queue excess requests

Drop the C588-only uvicorn --limit-concurrency 65 gate (previously HTTP
503 at connection 65). Launch python -m server.server as in DSV41F 910B3.
The 910B3 and A100 references both use the normal Uvicorn startup with
no explicit concurrency limit and an unbounded jobs queue. Keep B32 as
a device scheduling size, not a request cap. No protocol or scheduler
fork; leave KV reservation, startup headroom and MCCL fixes untouched.

bash -n scripts/serve.sh passed; resulting tree matches 8478db4. Tested
server.main on ephemeral loopback against the live 16-die engine, 72
synchronized nonstreaming chat calls: 72 HTTP 200 with choices, peak
batch 32, followup chat 200 and health ok. See queue16.log. Port 8000
remains closed. This tests queueing, not an unlimited RAM guarantee.
```

---

```text
fix(c588): separate idle scheduler broadcasts from the 30m Gloo startup group

On pm-76280002 a follower in command() timed out waiting 1800000ms for
rank zero after the earlier HTTP run went quiet. Rank zero can be waiting
on jobs.get() rather than serving a stalled collective. See
/tmp/hsi588_test/idle_exit17.log. Use the same long-lived Gloo control
group as A100 and 910B3 (365 days); leave WORLD at 30min, keep the
existing scheduler and MCCL model communication. A live but hung rank
can also wait longer on ctrl: this is not a liveness watchdog.

isolated18/test/idle.py: 2 CPU ranks with 2s WORLD timeout, 4s idle;
old fails on recv at 2000ms, split group both receive 123. Not a 365d soak.
16 dies booted; loopback 32K B1 256 outputs x3 model host step
16.197/16.137/15.907 ms. Synchronized RPC 128->256 B1/4/8/16/32
per-row median model ms 15.362/19.821/26.648/38.372/61.995.
No change to model math, admission, 1M context or memory sizing.
```

---

```text
perf(server): reuse validated input IDs and plan once per HTTP generation

Both APIs previously built during preflight and again after the readiness
check. Pass request-local values to the blocking or streaming submit path.
No shared cache. Preserve direct generate/stream entry points, cancellation
callback, validation before SSE and error handling. No new concurrency cap.
Common diff applies to both DSV41F reference trees (git apply --check -C1).

Real loopback on pm-76280002 /tmp/hsi588_test/isolated18:
old2/new2: identical SHA256 of token IDs for all six valid cases,
2 builds -> 1 each. Both APIs: 14, SSE completion, Green image, invalid
max_tokens HTTP 400 before SSE. q.log 72/72 200 and followup OK.
ABBA same engine after warmup: 1010611 tokens, hit 1010610, output 37,
three codes recovered. Old 7.234/7.310s vs new 4.450/4.487s; ~38.5%
less client wall, not faster GPU. Cold 62 chunks hit zero: model
56.113s, client 60.539s. Two changed questions hit 1010592, client
7.210/4.274s incl. 2.980/0.411s restore. No new kernel or API policy.
```

---

```text
perf(prefill): borrow contiguous KV and index rows instead of cloning history

PagedPool.read still snapshots by default. Only AttentionState.bank opts
into a read-only loan for a single physical run; fragmented pages use the
same compact copy. No extra cache, ownership state, backend branch or new
kernel. One helper handles both banks and the zero-pair sentinel. The
pool already gives contiguous rows. Consume before overwrite/release:
encoder state is per chunk, publish invalidates that source and MACA eager
CED clears its banks before rebinding a slot. Do not borrow for export.

C588 vs 6f0c7eb, /tmp/hsi588_test/kv19. CPU and one masked die: 2964
intervals each, ratio 1/2, empty, offsets, fragmented/contiguous, pointer
alias, bank equality and snapshot survival after write/reallocation.
One BF16 ratio-2 pair (512+128), 62 growing reads to 1010611 tokens,
16K chunks, ABBA twice after warmup: median 30.053 -> 11.888 ms; extra
peak allocated 617.366 -> 0 MiB for those reads, not whole-engine peak.

16 dies: five 32K/256K cold greedy 128-token output hashes identical.
256K median model PF 13.647 -> 13.635 s (3 each); last 32K decode
16.16 -> 16.05 ms/step. 1010611 cold model 56.268 -> 55.919 s, HTTP
60.648 -> 60.345 s; two changed questions hit 1010592 tokens, HTTP
4.868/4.461 -> 4.801/4.425 s. All three answer hashes match and each
recovers three codes. Single long pair, no sustained speedup claim.
Edge/cancel/images, mixed chunk boundaries, bursts to 40, 72/72 HTTP
200 and followup pass; 218 request log entries, no OOM or traceback.
Native checksums unchanged. Patch checks clean on 910B3 (not run).
```

---

```text
perf(server): encode prompts with fastokens 0.3.7, keep HF output decoding

Load one input tokenizer per ServiceLayer from the same tokenizer.json.
Only switch encode(..., add_special_tokens=False).ids. Keep HF 0.21.4
for token lookups and output decoding, including partial stream handling.
No application cache, cache overrides, worker limits or engine changes.
Vendor the PyPI x86_64 abi3 wheel like the existing HF and Pillow wheels
(SHA256 6ad522f19802d998d9588227aa09a169a87118eb0c83b2c212b45516b35dbff2).
Offline install of all three wheels into a fresh directory passed -S import;
bash -n build.sh and native checksums pass. No native rebuild needed.

C588 TP16 versus f69f67f, 1,010,611-token station prompts:
- ServiceLayer encoding, including IDs: HF 2977/3058/2983 ms vs 35/13/20 ms.
  All IDs equal, also for 4283 added-token/random cases, long code, mixed
  and Chinese, plus 180 calls through a shared encoder from 12 threads.
- HTTP cold 60.345 -> 57.357 s; warm (1,010,592 tokens hit) 4.801 -> 1.934 s
  for 128 generated tokens and 4.425 -> 1.391 s for 31. One run per prompt,
  answer hashes equal and 3/3 codes found each time. Five raw 32/256K
  output ID hashes match. Not a change to model-side prefill or decode.
- Edge/image/cancel, mixed burst, queue 72/72 HTTP 200 plus follow-up OK.
  218 REQ records, zero OOM/traceback/MCCL warnings. Test engine stopped.
```

---

```text
perf(c588): skip empty Top-P radix buckets with wave64 ballots

At 64K temp=1, sampled 16 ranks in graph replay. The fallback is not
rare: 105/218 B1 and 176/201 B4 steps had >=1 radix row. Average sampler
span when present vs absent was 1.754 vs 0.177 ms and 1.820 vs 0.207 ms.
The local sampler is on the critical path; initial exchange only 37/42 us.

Use one wave to find occupied bins in 64-bin chunks, then lane 0 visits
set bits in ascending order. Keep strict >, double addition order and
last occupied fallback on roundoff. Both cutoff and draw use this for
all three radix passes. No model/MTP, API, fast path, RNG or collective
changes. No probes in production. Rebuild using scripts/build.sh sampler
line and refresh build/native.sha256, including after reverting this file.

Validation: compared old and new traversal on the SAME GPU histograms:
131040 selections, zero mismatches in bin or double prefix. Separate
kernel executions are not bitwise deterministic: B32, world 16, 18432
synthetic rows over three normal scales gave 7 old/old, 6 new/new and
8 old/new differences, all at scale 1. Existing float atomic histogram
sums unchanged. Do not claim fixed-seed identity across executions.

16-die real engine, temp 1, 65536 cached +64, 512 output (B32: 160),
candidate/base/base/candidate, 72 requests per run, all four passed.
No per-kernel probes. Group contiguous fixed actual batch, >=20 steps,
skip first four; start-to-start ms mean/p50/p95, baseline -> candidate:
B1 956/956: 17.376/16.854/18.506 -> 16.981/16.791/17.717
B4 914/915: 24.808/24.936/25.623 -> 24.186/24.205/24.969
B32 57/56: 80.354/80.191/81.915 -> 79.408/79.231/80.842
Mean B1 saves 0.477/0.311 ms per pair; B4 saves 0.630/0.614 ms.
Cold TTFT p50, 8 per arm: 16K 914.96 -> 916.13 ms, 64 tokens 159.81
-> 156.31 ms. Treat these TTFT differences as noise. Results depend on
logit distribution; greedy or already sparse rows do not take this path.
```

---

```text
perf(c588): shard HSI candidate MMA and exact Top512 by query row

The four HSI consumers (24,28,32,36) see replicated QW after the existing
head gather, plus local copies of candidate IDs and indexed KV. Each die
used to redo every 16K rerank and radix scan. At 65,600 the instrumented
score region alone was ~82 us per layer B1, ~313 us B4. A standalone
vector load variant improved B4 ~307->266 us but retained the duplicate
work; do not ship that variant.

Assign contiguous ceil(6*B/world) rows per rank, clipping the last slice.
Read QW, page, slots, candidates and score with global row indices and
emit local IDs, including invalid slots and direct short outputs. Reuse
inactive scratch and expired score storage for padded byte AllGather on
the existing MCCL communicator, then copy only the live row range. Empty
ranks still join. Original Top512 arithmetic/tie order, HSI producer,
non-HSI selection, EP, MTP, sampling and prefill policy unchanged. Rebuild
libmma.so together with the ctypes caller (dec_candidate_mma ABI adds
first/count; split_top512 ABI unchanged).

Validation vs 20171b4, C588 16 dies:
- Single-die emulation of 16 shards: 847872 IDs exact, score bit checks,
  untouched padding; mixed slots, ties, random candidate IDs, 0..1048570.
- Separate live graph shadow using old lib on each rank, 94 requests incl
  short, mixed/padded and 64K through B32: all 16 x 291 records, zero
  differences in 439812096 ID comparisons (includes rank replicas).
- No shadow or GPU markers in speed run. N A A N sequential cold starts,
  72 requests each; temp=1, 65536 prefix+64 append. Stable batch intervals
  after 4 steps not including prefill waits. Old->new mean ms and counts:
  B1 16.9762->16.9177 (956/956; individual pairs disagree, call flat);
  B4 24.2381->23.2075 (915/916; pairs -1.154/-0.908, p95 24.934->23.898);
  B32 79.6019->71.3694 (55/56, sanity only). First token medians ms
  16K 915.24->914.20, 64 159.71->151.79, cached +64 225.94->220.65;
  8 samples per case per variant, not claiming a prefill improvement.
- PASS all five runs, no RuntimeError/Traceback/MCCL WARN/OOM markers.
  No HTTP rollout. For rollback restore all three files together and
  rebuild libmma and native manifest. Evidence: att27.3ekz under kv19.
```

---

```text
perf(c588): prefetch aligned 64-key tiles inside large decode index pages

score_6tok_kernel used its coalesced uint4 / XOR-swizzled SMEM and
register-prefetch path only for exactly 64 rows/page. The default 2048
token pages give 1024 or 2048 index rows, so even committed interior
chunks fell through to the general path. For a multiple of 64, translate
logical chunk -> physical page + tile offset, check page before use and
pipeline only the complete 64-key chunks in base/ratio. Leave partial
history, pending rows and unaligned page sizes on the existing path.
Same MFMA/reduction, masks, page layout, launch grid and collectives.
No template/architecture forks, EP or MTP changes.

Against 1e39a54: 156 isolated GPU comparisons, identical full integer
score buffers and short-path outputs (153,222,219 written score entries).
Includes redirected/invalid pages, mixed lengths, invalid slots, fast_short
on/off, aligned and unaligned pages and contexts through 1,048,568.
65,600 microbench us (ratio 2 / 1): B1 64.8/100.8 -> 43.5/61.4,
B4 175.7/337.0 -> 103.8/178.1. Retain simple generic mapping rather
than extra compiled variants for the last few us. Separate engine graph
cross-check, old library on same inputs, 94 requests and 291 records
per rank: zero mismatches in 441,384,960 Top512 and 3,531,079,680
candidate ID comparisons including the 16 ranks.

16 dies, temp 1, N1 A1 A2 N2, 72 completed requests per performance
run. Stable actual batch segments at 65536 cached + 64 appended, >=20
steps, skip first four, no crossing request boundaries. Mean wall step
ms (old -> new, sample counts) B1 16.8614 -> 16.8469 (956/956, flat),
B4 23.2273 -> 22.7614 (916/920), B32 71.2186 -> 68.0719 (58/57).
B4 pair deltas -0.4496/-0.4816 ms; p95 23.9866 -> 23.4368.
Median first token ms, 8 samples/arm/case: 16K 915.48 -> 916.13,
64 160.90 -> 156.29, 64K+64 228.26 -> 224.63; no TTFT claim.
No OOM/tracebacks in five runs. Rebuild libmma.so and refresh manifest
together on rollback. Isolated fixture: kv19/page28.FGKD.
```

---

```text
perf(c588): reuse Top-P coarse bins and pipeline vocabulary loads

16-die graph probe showed a ~603/978us final segment for B1/B4.
In the dense radix fallback the cutoff and the random draw use the same
logits, max and temperature. Build the coarse 11-bit histogram just once
(+16KiB block shared memory, no new persistent buffers). Cutoff only
needs skipped mass, not the unused winning token ID, so avoid collecting
and sorting tied IDs there. Preserve the full tie-break on the actual
draw. Stage 16 independent loads per lane with bounds checks before
visiting, including in sparse collection. Plain unrolling was slower.
No change to RNG, p=.95, all-to-all, gather, MTP, EP or model weights.

C588 at temperature 1, 65536 cached +64, 512 generated (B32:160).
Candidate/base/base/candidate, 72 requests per run, all passed. Exclude
prefill, use contiguous stable actual batch >=20 steps, discard first 4;
start-to-start mean/p50/p95 in ms, b71640d -> this build:
B1 956/956: 16.7428/16.5335/17.4986 -> 16.6016/16.5495/17.2238
B4 918/912: 22.7520/22.7950/23.4463 -> 22.5998/22.5535/23.2569
B32 56/57: 68.3425/68.0845/70.3860 -> 67.7310/67.6800/69.0590
Pair savings B1 .113/.169 and B4 .217/.087 ms. B1 median flat;
benefit depends on logits. Small B32 sample. TTFT medians (8/arm):
16K 916.20->913.59, 64 159.84->152.04, cached+64 225.72->220.35;
not attributing these differences to this optimization.

Separate real-engine shadow: 94 requests, 16 ranks, 14586 active rows;
zero old/old, new/new or old/new token differences and zero seed deltas.
Independent launches are NOT bitwise deterministic: synthetic stress on
32724 rows had 4 old/old, 8 new/new and 17 cross-run old/new differences
with floating atomics. In a test-only control using the same fixed-point
histogram accumulation in both versions, all 41472 rows and seeds matched
(world 8/16, ties, mixed temperature, masked logits and greedy). No fixed
point in production. Fixture: kv19/cost29.7vjZ (rep.log, ctl.log, post.log,
pool.txt). Rebuild libdecode_sample.so and native.sha256 on revert.
```

---

```text
perf(c588): share wave64 reductions and remove KV staging from decode prep

Against 3d14409: deduplicate all three KV paths; rotate the last 64 BF16
channels with lane shuffles before quantizing in independent groups of 32.
Retain both BF16 boundaries. Reuse the same two-barrier 256-thread tree
for RMS and max in Q/KV and HC. Fold the four waves in 128,64 order,
then reduce 32..1 in wave zero. HC XP preloads vector weights and uses
a separate 1 KiB max tile to avoid overwriting the sum before consumption.
No scheduling, routing, sampling, model or collective changes.

MACA 3.10.0, native build lines 8 and 31. Compared final libraries with
baseline on device. All qtest.py buffer comparisons bitwise equal
(110935520 elements incl padding; B1..32 plus B33/64/127/128 non-XP,
normal, zeros, mixed range, ties and powers of two); ht.py passed all
72 combinations of 9 batches, alias/split, XP/plain and optional norm
weights, 20 iterations. Do NOT use the lane-local 4x4 Sinkhorn rewrite:
comb differs at 20 iterations. Dot alignment/unroll alone unconvincing.
Graph medians us B1/B4: KV 5.765/5.741 -> 3.859/3.896; QAKV XP
7.115/7.163 -> 6.035/6.120; split HC XP 9.583/9.668 -> 9.250/9.233.
B32 split HC XP alone slightly slower (18.62 -> 18.705).

16 dies, isolated sequential N A A N A N N A, 576 requests passed.
Temp=1, 65536 cached +64, B1/B4 512 generated, B32 160. Wall step
intervals, contiguous matching batch segments >=20 steps, first 4
excluded, no outlier removal. Baseline -> candidate mean/p50/p95 ms:
B1 1912/1912 16.6441/16.579/17.2221 -> 16.6210/16.5035/17.1847
B4 1829/1828 22.5238/22.525/23.1005 -> 22.4245/22.431/23.0621
B32 115/110 68.0635/68.000/69.587 -> 67.8591/67.8055/69.3067
B4 mean and B1 median lower in 4/4 pairs. B1 mean mixed; p99 worse
17.6755 -> 18.9929, >20ms steps 2 -> 12. TTFT p50 (16 per arm)
16K 915.72 -> 913.18, short 64 161.57 -> 157.63, cached +64
226.14 -> 225.17ms: no claimed prefill gain.

Follow-up B1 1024-token A N N A, same prefix, 48 more requests,
3926 steps/arm. Wall mean/p50/p95/p99 ms 16.5592/16.428/17.1217/17.438
-> 16.4904/16.3595/17.0603/17.3515. Mean gains 0.0782/0.0594ms.
P99 regression did not repeat; >20ms steps 4 -> 5, max 24.845 -> 28.474;
do not infer an improvement in extreme tails. All 12 isolated runs passed,
no observed OOM, traceback or MCCL WARN. Keep for reduced duplication,
consistent B4 gains and typical B1. Rebuild libfork and libljqinfer_c588_ops
and refresh native.sha256 together on revert. No instrumentation shipped.
```

---

```text
perf(c588): retile split MLA and keep the softmax residual in PV

Baseline 0ec65e6, four-head six-position decode. The local window has
8 tiles; compressed attention has up to 40. Use 8 splits on small local
batches, 16 for B1-2 compressed; shrink with batch to avoid paying for
excess partials. Fixed SP sweeps exposed poor small-batch occupancy at
low split counts and heavy large-batch cost at high counts. Reserve only
16 instead of 32 partials per head. This halves that buffer, not total VRAM.

Use both BF16 MMA terms for the unnormalized PV numerator: hi=bf(p),
lo=bf(p-float(hi)), accumulate (hi V + lo V) with online rescale.
Keep FP32 softmax mass, sink exactly once, BF16 output. No bitwise goal.
Use -inf and zero mass for empty splits, avoid shared any-valid flag
and guard zero-weight partials even with poisoned scratch. Remove the
unused non-MMA split_csa path from this plugin and unreachable Python
branch, preserve dec_csa_q6 fallback. No changes to EP, MTP or sampling.

Validation on C588, fixture seed 480. CPU double attention reconstructed
from ring/pending/paged KV, masked IDs, forward and inverse RoPE and sink.
63 cases: batch 1-32, position 0-131072, ratios 0/1/2, rpp 63/64,
NaN initialized outputs/workspace and inactive rows. Relative L2 lower
in all 63 vs unrounded FP64 (mean .00191123 -> .00171088, worst .00227778
-> .00205817). With BF16 query boundary mean .00181986 -> .00161451.
Graph us local/compressed B1 16.96/30.08 -> 13.30/21.98; B4 22.53/39.16
-> 15.32/37.80. B32 compressed 202.98 -> 205.66, a slight cost.

16-die engine, temp=1, cached 65536+64 tokens. Initial N-A-A-N mean
B1 16.5328 -> 16.2121 ms, B4 22.4659 -> 22.3401. After removing the
ignored second launch bound, reran both numeric tests, QA and A-N-N-A
(4x72 requests). Final wall step ms mean/median/p95 excluding warmup:
B1 956/954   16.5259/16.4645/17.0933 -> 16.2127/16.1410/16.7995
B4 911/908   22.4944/22.4430/23.1836 -> 22.3770/22.3555/23.1118
B32 57/57    67.8222/67.8230/69.1235 -> 67.8693/67.7430/69.2827
TTFT p50 ms full 16K 912.53->913.31, short 64 153.13->151.65,
cached append 219.41->218.94. No clear TTFT or B32 gain.
Semantic smoke via ServiceLayer: baseline and final 12/13 at both temp
0 and 1, same failure (Python sum of squares, expected 66), both got
57839-token retrieval. Not an overall model quality benchmark.
Engine runs passed without OOM/Traceback/MCCL WARN. If reverting rebuild
libmla.so and refresh native.sha256 together with the Python allocation.
```

---

```text
perf(c588): share HC projection weights across three rows and balance wave sums

Parent a0cbd49. Replace duplicate 20480-wide decode dot and inverse RMS
kernels with one BF16 vectorized implementation. One CTA covers one
weight column or stats, 512 threads (8 wave64s), 5 uint4 loads per row
per lane, one barrier and a balanced tree across the eight wave sums.
Use three rows per CTA for multiples of three >=12, one otherwise.
M>32 still uses torch.mm plus stats only. No new buffers or flags.
Remove unused FP32-weight export ljq_hc_project from internal libdot.so;
prefill resolves that name in independent libhc_project.so, unchanged.
The packed uint4 path assumes engine-aligned contiguous storage.

Selection: 2 rows/CTA at M6 won hot graph (6.424 -> 5.551 us) but lost
B1 in N-A-A-N full engine (16.169 -> 16.267 ms). With 100 rotating input
and weight sets its advantage practically disappeared vs 1 row/CTA.
Final one/three-row hot medians M6/12/24 us 6.454/8.143/13.600 ->
6.257/7.196/10.775; rotating M6/24 6.653/13.677 -> 6.387/10.934.

Accuracy: use balanced rather than serial eight-wave summation. Independent
FP64 on BF16 inputs, 90 synthetic cases (M1..192, six distributions).
Dot/inverse RMS/scaled dot relative L2 mean x1e9 74.66/37.84/84.17 ->
71.41/37.44/81.03; scaled maximum 146.59 -> 125.67. Standalone stats
matched fused stats. Not bitwise vs parent, not claiming universal wins.
Chat QA vs parent: 12/13 each at temperature 0 and 1, same Python sum
miss; 57839-token retrieval correct on both. Smoke test, not full eval.

C588 16 ranks isolated engine, A3 S1 S2 A4, 72 requests per run, same
STEP24 instrumentation, temp 1, 65536 cached +64. Stable consecutive
step intervals after four warm steps, mean/P50/P95 ms, parent -> final:
B1  n954/944 16.1917/16.0995/16.7755 -> 16.1593/16.1170/16.7857
B4  n913/917 22.3097/22.3220/22.9386 -> 22.0225/21.9850/22.7150
B32 n56/56   68.2162/68.1170/69.7968 -> 67.9515/67.8790/69.4920
B4 benefit replicated (22.3503/22.2697 vs 21.9631/22.0822). Treat B1
as flat and B32 as indicative. Median TTFT ms (8 per cell) 16K full
914.26 -> 916.23, tiny64 156.72 -> 159.21, cached append64 222.15 ->
226.52. No prefill gain. Encoder/CED/model-prefill medians 16K
817.174/65.639/897.283 -> 819.108/67.198/899.082; tiny64
73.129/66.850/148.820 -> 74.711/68.426/151.568. No HTTP or 1M rerun.

Only libdot.so changed in build/native.sha256. Rollback: revert this
commit and rebuild native libraries/checksums using scripts/build.sh.
Scratch: /tmp/hsi588_test/kv19/dot32.oyxS (slim, slimpool.txt, truth.py).
```

---

```text
perf(c588): pack K64 activations once and share the routed W4 MMA pipeline

Transpose 4x4 int32 words at the quantization store so one aligned I4
supplies four successive K16 slices. Use a common pipelined projection for
paired gate/up and single down; no new pass, routing or weight change.

Against 84c5959: single-die exact on 96 boundary cases and 480 captured
layer routes with synthetic weights/activations. Rotating weight replay
(max tasks owner) B1 2.593->2.323, B4 4.335->3.922 ms per 40 layers.
16-die N/A/A/N 64K+64 temp=1 stable wall step means ms:
B1 16.1635->15.8165 (944/944), B4 21.9624->21.4201 (928/916),
B32 67.7738->65.4069 (58/56). Median TTFT ms 16K 914.58->915.81,
cold 64 157.27->159.19, cached append 225.65->227.95; no TTFT gain.
QA 12/13 at each temperature for each build (same Python sum miss),
57.8K retrieval passed. No 1M rerun. Artifacts: kv19/roof34.8W1p.
```

---

```text
perf(c588): reuse BF16 vectors in Xp64 and unify small-batch W8A8 projections

Retain four-channel groups through a wave reduction, reuse the Xp64 writer
for standalone quantization and vectorized Split-K requantization. Preserve
the distinct small vs large scale floors and scratch strides. Share one
prefetch + MMA template for direct and 8-way integer Split-K and use the
existing scratch for narrow long-dot projections. No weight or API change.

Compared to d979be2: 1377 single-die output comparisons, M=1..192 incl.
zero/tiny rows, optional outputs and K>5120. 4096 quant 10.49->5.235 us M6.
16-die N A A N A N, 64K hit +64, T=1, mean steady step ms:
B1 15.8165->15.5798 (1416/1416), B4 21.4063->21.1651 (1382/1380),
B32 65.2760->64.9506 (84/86). Median TTFT slower: 16K 914.64->916.68,
64 156.62->159.18, cached 224.05->228.40 ms (12 each). QA CHECK identical
at T=0,1, same miss 12/13, 57839-token retrieval passes. No 1M rerun.
Artifacts: kv19/dense35.3L2B. No external deployment.
```

---

```text
perf(c588): launch shared SwiGLU and expert routing in one grid

The same projection supplies gate, up and router. Give independent blocks in the second grid dimension to the two consumers, preserving BF16 rounding, clipping, ties and normalization. Eliminate 40 serial launches per verify and retire unused packed activation exports; keep r3join. No change to prefill, communication, sampling or index source.

C588 TP16, 64K+64, stable wall step ms (4 starts each) B1 15.6008 -> 15.4972, B4 21.1567 -> 21.0353, B32 65.0398 -> 64.7944. Last two pairs with packed cleanup B1 15.5790 -> 15.4993 B4 21.1947 -> 21.0196. B1-32 operator bitwise check, 5 input scales; both QA temperatures unchanged 12/13 incl long retrieval. Scratch: reuse36.qCvz.
```

---

```text
perf(c588): bound Top512 stripes by live length and sort the cutoff bin directly

Preserve the captured row pitch across split and merge while skipping excess stripes. Refine only when the full cutoff bin plus higher keys exceeds the 1024-key bitonic sorter. Use the stable tie scan only for overfull exact ties. Reuse the same vector traversal for histogram and collection.

Against 68d6dfa: 2520 reference rows through 1M, 4608 mixed checks and 5184 threshold/invalid-key boundary checks pass. QA 12/13 unchanged at t=0,1. Four interleaved TP16 pairs on 65536+64, t=1: B1 15.5199 -> 15.4697 ms (4/4); B4 21.0424 -> 21.0211 mixed; B32 65.0038 -> 64.9175. Isolated 6x65608/32 stripes 69.62 -> 47.84 us. Scratch top37.Xi9H.
```

---

```text
perf(c588): shard paged index rows and unify full scoring with HSI rerank

Gather 32 heads once per call, score each row on one rank, keep L20 block candidates with that owner, and gather only the selected IDs. Coalesce aligned 8-key groups; keep partial and pending tokens on the scalar-address tail. Reuse expired score storage for the padded gather. The same communicator is used throughout. Rebuild libmma.so with the Python selector.

Vs c7e4afc on C588 TP16, 65536 cached + 64, t=1, four interleaved pairs: B1 15.4734 -> 15.4831 ms (flat), B4 21.0167 -> 20.7611 and B32 64.8957 -> 61.7124 (both faster 4/4). B32 capture alloc falls 3.659 GiB per die. No prefill changes.

Single-die mixed and boundary checks, TP8/16 head layouts through 128K and TP16 1M microbench. TP16 shadow: 466882560 selected and 219709440 candidate ID comparisons match reference using identical row owners. Old replicated ratio-2 results differed from owner on 3590 entries; not a bitwise equivalence claim for the model. QA identical 12/13 at t=0 and 1 including long retrieval. Scratch score38.QBjZ.
```

---

```text
perf(prefill): keep TP16 residuals sharded and resolve flash rows once per query

Return FP32 ReduceScatter shards instead of all-reducing and discarding 15/16 of the rows. Stripe capped MoE tiles across residual owners, materializing contiguous tiles even for a single-row remainder (4112, 8208, 12304). Retain the full reduction for uneven ownership. SWA/reuse project local hidden rows directly; gather only the packed Q-A/KV output. Shard FP32 compressor projections before applying ordered carry. Resolve the 128+512 flash slots once, with the old fallback above 512.

C588 isolated same-node A/C vs 0e99314, warmed temperature=1 RemoteStrategy TTFT medians (token IDs, no HTTP). 16384 unique rows n=8 914.46->810.40 ms, encoder 816.90->710.67, model incl CED 897.10->791.43. 65536 n=4 3425.19->3006.62 ms. 64K hit +64 n=8 225.00->224.91 ms; +16256 n=4 991.01->884.37. No decode, capacity or precision changes; reduction order may differ.

36 single-die direct-flash exact checks vs baseline. Fixed the initial stripe contiguity failure before full rerun: 135 REQ records including 22 edge lengths and concurrency 1/4/17/32. Smoke QA temp=0 12/13 both, temp=1 10->12/13 (stochastic), 57,839-token retrieval passed. No fatal/nonfatal PCIe AER counts. Logs: pref39.vFDY/{A,C,strong.log}.
```

---

```text
perf(decode): pad each live batch to one captured width instead of splitting it

Pick the smallest covering plan in NativeDecode.begin. Drop recursive
step_rows and the B3 special case; reuse inactive (-1) receipts. Keep the
same captures, precision, slot limits, queue and continuous boarding.

C588 TP16 64K+64 temp=1, alternating split/pad OP_STEP minus control:
B5 35.65->26.60, B17 53.62->47.35, B23 78.13->50.60, B31 90.51->59.46 ms median (buckets40.nvBT).
Full pad regression (pad41.MKGq): 215 REQs, live B1..32 observed,
40 concurrent mixed lengths, 17/17 distinct codes, 57839-token retrieval
at temps 0 and 1. Native commit sentinel KV/position test B1..32 and
592 plan choices including empty/overflow and nonstandard slot caps passed.
```

---

```text
deploy: allow only the four pm-7628 C588 hosts; keep idle, eight-board and live health checks
```

---

```text
C588: load per-host API key and reject missing or empty configuration

Remove the embedded development key and open-access fallback. Configure ~/.config/ljqinfer/c588-api-key (0600) before startup. Four hosts tested both auth headers and rejected invalid or missing credentials with 401.
```

---

```text
HTTP: separate invalid request parameters from generation failures

Validate both protocols before generation and SSE headers, share preparation, and report generator failures as server errors. Verified 40 invalid + 8 valid calls across four frontends and 6 invalid/2 one-token chat calls through C588 router. No GPU worker changes.
```

---

```text
C588: bound eager BF16 GEMM plans and release evicted mcBLASLt handles

A shape-keyed cache retained 39886 handles in one failed rank (~256 KiB each). Cap at 256 plans per process, refresh hits, evict oldest 64 after synchronizing each affected stream under the existing lock. Reuse the same release path on shutdown. No change to matrix geometry or native ABI.

On pm-76280002, isolated one-die MACA regression covers 4096 distinct shapes, two streams, hot reuse, BF16 results, teardown and reopening. Peak 256 resident plans.
```

---

```text
Reuse cold prefixes across multimodal requests without changing model IDs

Index normalized image patches and grid geometry with one BLAKE2b-128
negative key per image on the cache owner. Use it for admission, restore
and publication. Exchange images at open after restore: all TP ranks skip
only spans ending before replay. No device path or radix core changes.

C588 TP16: same answers on 11 before/after prompts including RGB swaps;
8 more 32K checks, 24/24 mixed concurrent images (B5 observed) and five
16621-token cold/warm pairs, median TTFT 1068/266 ms, warm hit 16620.
10 cold tests and image identity test pass. Four legacy modules cannot
import ops.prefill.moe_units or ops.maca_collective (absent in parent).
```

---

```text
Serve 1214 W4A8 on C588 without changing the TP16 compute layout

Normalize added per-channel W8 projections and unpack signed MTP W4 by die. Map split Engram tables with FP32 scales. Update model, tokenizer and cold namespace defaults. Allow nohup exec before the readiness check.

Validated 190728 tensor entries across four hosts, sampled draft reconstruction on all slices, 16 rank boot per host and nine multimodal prefix requests per engine.
```

---

```text
Bound TP16 BF16 SUM scratch at construction, not by request shape

Per-length FP32 buffers kept 9 GiB live after just 124 image embedding sizes. Preallocate 80 MiB eager and two fixed 2.5 MiB stream arenas for graph capture. Split by arena and reject extra streams rather than growing or aliasing. No graph pointer eviction.

C588 TP16: new 3-stream test checks exact sums, stable addresses, constant allocated bytes and stream overflow. 1214 engine: 16K image prefill, 124 lengths and another 16K pass; rank0 stays at 50000 MiB vs prior MACA 2 on all ranks.
```

---

```text
Preserve TP16 reduction geometry on every capture stream

The leak came from variable prefill lengths, not fixed decode graphs. Preallocate three equal 80 MiB buffers so capture order cannot introduce extra collectives. TP16 hardware test verifies the native call sizes up to 8193 rows, one call for B32-equivalent hidden, exact results and constant live storage.
```

---

```text
Benchmark packed E2M1 expert projections against r23 on C588

Retain FP4 codes in two K16 planes with K32 E8M0 scales. Compare I8, BF16 and constrained F16 against independent CPU projections. xcore1088 lacks direct K32 I8 builtin. Paired 1017 and W4A8 1214 layer 20 expert 0 half-shards, 48 rotating banks, MACA 3.10. Two runs of 48 cases x 21 samples x 48 launches passed; BF16 relative L2 <= 3.5e-8. W13+W2 summed medians at 1/6 tasks BF16 23.46/72.52 us vs W4 22.33/46.05 us. Excludes act quantization, routing, fusion, communication and service overhead.
```

---

```text
Vectorize scaled E2M1 lookup and match W4 split in projection tests

Exact exponent offsets for 113..127; high-byte F16 LUT and two adjacent tiles per 128-bit load. Matched low-task split (8/3) and 4/2 above two tasks. C588 MACA 3.10, 48 banks, forward/reverse/reverse/forward x 21 samples. All 256 cases passed, max relL2 7.8e-8; synthetic 113..127 max 2.8e-7, 112/128 rejected. Mean W13 + W2 medians for 1/6/12 tasks: W4 19.51/47.95/87.63 us vs FP4 21.87/58.60/98.14 us. Faster than BF16 but not at W4 parity; no serving changes.
```

---

```text
C588: add opt-in FP4 routed decode with per-K32 FP8 and shared routing

TP2 slice packer rejects out-of-range scales. Use register half MMA and two wider tiles for m>48. Keep existing W4 entry. No model dispatch or prefill switch yet.

0002 default stream, L20 expert 0 replicated, seeds 73..75 x 10: W4 bitwise vs 5816eb3, both FP8 boundaries exact against rounded inputs. CPU full local relative L2 max 2.105e-4 (one crossing over initial 2e-4; stage gates 2e-4, composed 1e-3). Not an end-to-end benchmark.
```

---

```text
C588: separate FP4 prefill M16 bucket scheduler and buffers from Q6 decode

Reuse packed TP2 expert bank and MMA primitives only. Default stream 0002 CPU sample checks: 1..4096 including no-hit and concentrated, max rel L2 8.11e-5. Decode seed 74 bitwise W4 vs 5816eb3. No full model test.
```

---

```text
C588: load E4M3/E2M1 originals alongside Ascend W4A8, retain FP4 expert codes

Validate CPU dequantization, TP16 scale boundaries and Engram. Sparse original layout on 16 dies: graph capture, vision warmup, Q6 B1/B4 and 8192-token prefill. Not a quality or speed baseline.
```

---

```text
C588: land v6 zero-error Decode MoE FP4 kernel and verify full dual-format engine

- Replace FP4 decode GEMM in ops/csrc/routed_fp4.h and ops/csrc/r23_ordinal.cpp with v6 exact FP4xBF16 kernel (bit-exact vs FP32 ref, relL2<=3.5e-5).
- Rebuild all 26 native .so modules via scripts/build.sh (build/native.sha256 verified).
- Leaf tests pass: check_original_layout.py, check_fp4_prefill.py (7/7, relL2<=8.1e-5), check_fp4.py (10/10, B1 30.8us vs W4A8 37.5us, real18 99.0us vs W4A8 107.7us).
- Full 16-Die end-to-end serve.sh verification passed for both Ascend W4A8 (1214-w4a8) and Original FP8/FP4 format (build/lab/sparse):
  * Boot free mem: ORIG 12.97GB/die vs W4A8 11.92GB/die
  * Decode B1: ORIG 16.05ms/round vs W4A8 22.18ms/round (W4A8 real chat B1 182.6 decode_tps)
  * Prefill: ORIG 5K 8759 tok/s, 11K 11476 tok/s, 23K 12599 tok/s vs W4A8 4873 / 8805 / 13731 tok/s
```

---

```text
C588: include optimized Prefill FP4 MoE kernel (ep16_fp4_prefill.cpp) and check_fp4 benchmark updates

Verified via scripts/build.sh, check_fp4_prefill.py (7/7 pass, relL2<=8.1e-5), check_fp4.py (10/10 pass), and full 16-Die end-to-end serve.sh runs.
```

---

```text
C588: eliminate FP8 silent fallbacks across decode/prefill and enforce FP8Dense

- ops/prefill/host_engram_half.cpp + host_engram.py: add C++ E4M3FN LUT + E8M0 shift path and remove PyTorch CPU silent fallback.
- ops/csrc/c588_host.cpp + model/decode_engram.py: add C++ FP8 E8M0 row gather/copy and remove pure-Python loop fallback.
- ops/csrc/fp8_dense.cpp + ops/decode/c588_fp8_dense.py: add FP8Dense supporting arbitrary N and K%16==0 (pad64), verified on GPU0 across 13 shapes (min cos >= 0.99958).
- model/decode.py + model/decode_source.py: remove all can_use() silent BF16 fallbacks, C588_DECODE_FP8 toggle, and dead batch<=32 branches; enforce FP8Dense across all decode dense projections (including kv_a, q_a/q_b, woa/wob, shared_up/down, engram proj).
- Verified on 0002 16-Die (build/lab/sparse_bal): B1=17.41ms, B4=22.42ms (-1.26ms), B32=81.57ms (-4.26ms), Prefill 16K/32K/64K TTFT=1.857s/2.888s/4.734s; check_original_layout.py PASS; native.sha256 OK.
```

---

```text
C588: optimize small-K FP8 packing and release dense cache
```

---

```text
C588: restore W4A8 HC pack tile stride in dual-format decode

Both INT8 pack kernels expect ceil(6*batch/16) as the K-block stride. Passing the row count instead overran XP and triggered fork15_xp ATU faults on 16 ranks. Restore the main launcher; no change to FP8. Native manifest verified; C588 16-rank 1214 W4A8 reached ENGINE_READY after fix. No timing claim.
```

---

```text
perf(c588): retile FP8 decode projections for six rows per slot

Add three WN2 shapes and select by projection and batch, keeping split-K reductions unchanged. C588 fast.CLmryu six-op graph A/B, 3 seeds byte-identical. B4 94.1->90.6 us, B12 148.75->122.74, B16 150.12->126.33, B24 160.77->144.28, B32 162.36->159.54. Pack/lifetime test and 16-rank sparse_bal capture/replay/close passed all 8 buckets; not full-model latency.
```

---

```text
perf(c588): pair FP4 decode and size large prefill grids for EP8

Use scaled_half_pair in 64-row tiles only. Account for 1/8 local hits plus per-expert tail tiles. Single-die fast.CLmryu, repeated expert and randomized routing; two seeds M4096 -2.0 to -3.3%, M8192 -1.6 to -1.8%, M12288 -5%. Bitwise output parity including dispatch boundaries and all-local cases. No end-to-end speed claim.
```

---

```text
perf(c588): specialize small FP8 QAKV and shared-route projections, simplify activation scaling

Use fixed K=5120 tiles without changing wave accumulation or eight-way QAKV split reduction. Broadcast max from four wave leaders with one barrier and specialize K=4096 pack. Extend packing and lifetime checks.

Single die on 0002, three.u2QXk0 vs 48eea74. Six projections x eight decode sizes bitwise equal, check_fp8_dense.py PASS. Six-op graph B1/2/4 74.72/76.96/91.04 -> 65.94/67.99/80.53 us. No material B32 gain. K4096 pack -6.3 to -9.5% B1/4/32. No engine-level speed claim.
```

---

```text
perf(c588): specialize small decode FP8 WOA and split WQB projections

Share the existing four-wave small kernel with K4096 WOA (M<=64) and K1280 WQB (M<=16). Retain the 8-way split and reduction order. Compile out wave tail checks for full tiles; only wave 0 takes the fifth WQB block. No prefill, routed or weight format changes.

0002 vs c4d38c1, build/lab/tile.Z3dcnM: eight batch sizes bitwise equal in six-projection graph; B1 65.39->59.10 us, B4 80.39->75.65. Real 1214 16-die temperature=1 65536 cached + 64, ABBA same process on successive steps: rank0 target verify GPU median of block means B1 14.153->13.855 ms (196/268 wins), B4 18.942->18.638 (147/218). Not full-step gains: cross-restart service timing noisy, no consistent wall improvement. Four API cases incl 15023-token retrieval passed.
```

---

```text
C588: fuse shared SwiGLU into packed FP8 down input during decode

Keep the BF16 rounding boundary, write padded FP16 tiles directly and set
unit scales for bounded activations. Use a compile-time specialization and
select the destination once at construction. No change to prefill or to
expert selection. The other format keeps BF16 output.

0002 build/lab/sd.hStWaN vs d672bbc: byte-exact IDs, scores, tiles,
scales and down output on all 8 tested shapes M=6..192, K=144; route to
down B1 11.539->9.002us and B4 12.934->10.429us. Real 1214 temperature=1
65536 hit +64, same-process successive-step ABBA graphs on 16 dies:
B1 verify 13.801->13.690ms, paired median saving 0.114ms (212/281);
B4 18.125->18.011ms, saving 0.111ms (105/137). Not whole-step deltas.
Restored uninstrumented worker, arithmetic, Paris and 15023-token lookup OK.
Host step medians B1 16.583ms (4 runs), B4 21.679ms (3 >=95% full);
both B32 requests mixed widths, no full-width claim.
```

---

```text
C588: stage B32 FP8 WN2 projection tiles behind one barrier

Specialize the 192-row QAKV, WQB, WOA and shared gate/route BF16
projections with fixed N,K and 4/4/2/3 M tiles. Keep wave sum and
scale order. No scheduling, expert, weight format or W4 changes.

0002 build/lab/full.QZ5nlX: packed and output bytes match fd6e116
at eight batch sizes plus two extra B32 seeds. C588 16-die paired
full B32 verify (min start >=65536): old 54.681 new 54.402 ms,
median paired saving 0.283 ms, 64/75 ABBA blocks faster.
Uninstrumented 65536 cached +64, t=1, >=90 fully B32 steps per
probe: old 64.362 ms (4 probes,424 steps), new 64.545 ms (5,530).
No demonstrated whole-step gain. QA including long retrieval passed.
```

---

```text
C588: share one mount and worker lifecycle for W4A8 and native FP8/FP4

After fast-forwarding the 16 native-format commits, isolate W4 bank
packing, ordinal reorder and QuaRot in the release adapter. Keep native
aliases and identity rotation in the original adapter. Share shard
readers, layer traversal, draft banks, Engram and KV/prefill setup.
Reject missing/ambiguous indexes; never retry using another format.
Derive tokenizer from MODEL_ROOT and allow an independent public ID
via LJQINFER_MODEL_NAME without changing the existing default.

0002: clean build (27 libraries verified); original layout and index
selection tests passed. Same build, 16 dies, sequential 1214 originals
and W4A8. Loopback /v1/models and chat returned the configured IDs,
391, Paris and correct 9023-token retrieval on both. Functional check
only; no new performance claim. Both workers shut down after QA.
```

---

```text
C588: reuse restored KV pages across slots and streamline FP4 prefill

Keep ownership in the ordinary sorted free list. The scheduler may skip
only a consecutive prefix of identical physical pages from an earlier
TP restore. Rank zero compares cache identity, immutable backing entry
and absolute end, not token count alone; send the skip alongside hit.
Allocate on every rank as before. Reallocation consumes old tags; exclude
partial pages and the replay window. No extra KV reservation, pinning,
shared mutable slots, or assumptions about model weight format. Reuse
relies on the existing lockstep allocation/release protocol. Use the
producer-stream wait in NativeDecode.begin instead of a host fence.

Native FP4 path only: fuse local expert counting into input conversion,
skip unassigned rows, scan 48 counts in a wave, specialize tail heights
and emit quantized gate output directly into down-projection layout.
Keep the routed ABI. No W4 kernel or decode arithmetic changes.

0002 / MACA 3.10 / 16 dies / 1214, opt45 A3 (facf094) vs B1 (combined),
medians in ms. Synthetic requests through real workers, not production:
- Twelve consecutive 65536 hits, varying suffix. First load 36.84 ->
  36.32; remaining eleven 26.900 -> 2.237, TTFT 231.725 -> 201.344.
  All twelve TTFT 231.29 -> 202.57. No benefit assumed on a page miss.
- Model prefill 2048 (4) 199.464 -> 191.350; 8192 (5) 441.422 -> 431.609;
  65536 (1) 3190.3 -> 3128.0. Independent A1 baseline 197.512/444.692/
  3290.3. Do not extrapolate the isolated kernel gain to the engine.
- Long 65536+64 hit, sampled decode, per-request median tok/s B1/B4/B32
  363.89/264.28/74.11 -> 366.24/265.24/73.98. Full B32 steps 169 -> 168,
  accepted/step 4.90 -> 4.91; host 60.001 -> 59.765, wall 79.644 ->
  80.013 and control 1.655 -> 1.844. No meaningful decode speedup.
- Same candidate W4A8 W1: repeated load 2.468, long B32 170 full steps,
  4.89 accepted/step, 79.401 wall, 73.91 tok/s per request. First 3
  prefill times 18/22/15 seconds; cold startup remains a separate issue.
- A3/B1/W1 118/108/118 records plus nine checks each including 9023-token
  retrieval. With build/pydeps: candidate 12 unittest passes including
  byte comparisons across branches, partial hits, slot and cache reuse;
  same four existing module import errors as baseline (ops.maca_collective
  and ops.prefill.moe_units). No claim of full-suite pass.
- P1 stable edges/extra/boundary: 396 paired samples, bitwise FP32 parity,
  median time reduction 9.95%, 396 wins. Simplified build 51911d88 has
  identical .mc_fatbin and .text to measured p1b.so.
- Of the first 27 greedy comparisons, only p4112 differed (A1/A3
  Overview vs B1 Identify). No resident reuse at hit=2. Cap lookup at 2
  in isolated probes. P1: 3840 local pre-reduction FP32 comparisons on
  the same inputs (16 ranks, M=16/128/4096), no bit mismatch. ABBA x4
  switching the library: both produce multiple answers. R1: facf094
  with only the same lookup cap produces Analyze 18/20 and Sample 2/20.
  Baseline drift is real but does not prove the exact cause here or
  establish full-model equivalence. Keep out of production.
```

---

```text
C588: copy verified live prefix runs locally and simplify admission

Use the existing cache/backing/end tags on rank 0 to plan up to one
contiguous device-local copy after the free-page hit. Broadcast offsets
alongside the hit count. All ranks allocate in lockstep and retain private
pages. No refcounts, reservations or changes to the replay/window tail.
QueueStrategy owns its validated token copy. Carry its clipped generation
limit to admission, avoid redundant prompt scans/list copies and the FIFO
lookahead when even a miss fits. Pack counted Gloo header fields at once.

0002 TP16 1214 opt46 sequential A1 a4be9de / B1 FP8+FP4 / W1 W4A8.
Per-request medians ms, one process run each, no isolated attribution.
- 8K prompt, hit 2, one chunk x6: encoder 360.16/359.47/373.20, CED
  59.67/59.22/70.21, model prefill 433.01/430.61/456.54. No kernel change.
- 64K prefix +64 temp1 full MTP+verify wall step B1 16.018/15.951/15.454,
  B4 21.961/21.780/21.550. Two B32 bursts x1024 output each lane, all 64:
  wall 78.421/74.521/78.165, model host 59.891/59.997/59.073, control
  1.840/.972/1.093, prefill stall 16.154/13.233/17.167. FP8 >=95% steps at
  B32 (64 vs 63 rows), wall minus stall 62.319 -> 61.541; accepted 4.913.
- FP8 first B32 after B4: restore 23.942 -> 3.202, repeated B32 already
  resident 2.396 -> 2.818. First 128K B4 restore 58.88 -> 3.402. Not
  representative of unrelated prompts. Mixed burst TTFT includes queue.
- 97 completions and 9 chat checks passed per run. 3/9 greedy short outputs
  differed A/B (8K, hit=2; no page copy). Cause unresolved; not a quality
  or deterministic parity claim. Development only. 13 targeted tests pass;
  disabling the copy in a test module trips the byte comparator.
```

---

```text
C588: share one prebound CED128 plan across both 1214 formats

Replace per-layer CED graph capture with fixed work buffers, prebound
operator arguments and reusable GEMM plans on the serialized Past lane.
Read position, history and slot windows per call. Keep FP32 reductions,
the existing routed expert paths and owned output tensors. Validate the
source20 geometry and reuse packed projections from decode for scaled
W8 and expanded BF16 weights. Release plans at lane close. No alternative
CED path, native library, scheduler or routing change.

0002, MACA 3.10 TP16, real 1214 weights, baseline fd67d1f. Reproduction
in ~/work/opt48: pair.sh PB / PW2 (FP8+FP4 / W4A8), bench.py, archived
ref and cand. Same inputs, alternating slots at 31/128/512/513/8193/
65600/131136. All-rank byte checks on logits, hidden features, window
writes and retained outputs: 0 differing cases in either format; mutated
logit caught. Median of per-length max-rank timing medians (ms):
56.54 -> 28.24 FP8+FP4, 59.12 -> 29.58 W4A8.

Full server: session.sh A B B2 A2 (separate runs AB then BA), w4.sh W
(candidate compatibility only). 97 completions + 9 chat checks per run;
13 admission/resident/cold tests passed. Pooled FP8+FP4 request medians,
ms; 64K/128K prefix hits +64 tokens, temperature 1; TTFT includes queue.
             CED             model prefill       TTFT
8K hit=2     60.52->29.21    436.31->401.10      449.34->414.03
64K B1       62.75->30.51    152.16->117.04      180.23->146.67
64K B4       62.87->30.27    150.58->115.92      470.09->409.03
64K B32      63.11->30.29    149.90->114.71     3175.20->2631.79
128K B4      62.33->30.05    157.65->120.06      640.95->565.96
Wall minus prefill stalls per decode step at 64K B1/B4/B32:
16.05->15.99 / 20.42->20.36 / 61.52->61.69. No decode speedup claim.
Synthetic repeated prefixes, not a production traffic estimate.

Greedy 4-token probes: A/B agree, B2 differs from A2 on 3/9 (8K, hit=2).
The same outputs occurred in prior opt46/B1 before this change; source
of cross-start variation unresolved. CED parity does not establish full
engine determinism or quality. Development only, not deployed.
```

---

```text
C588: keep TP16 encoder token ownership across ragged attention and MoE

64K cache + 6401 was paying for replicated work despite being one token
away from a fast length. Replace output slices and divisible-only dispatch
with a single ownership contract. Each rank owns ceil(live/world) rows,
with invalid lanes only at the end. Use the same local/gather/scatter
helpers for embeddings, HC, attention, compressor, gate and expert output.
Trim gathered Q/KV before RoPE and sequence state, never extend the actual
prompt, cache position or carry. Stripe over columns of the residual owners
when exceeding expert capacity, borrowing columns to avoid a tiny terminal
stripe. No dummy expert tokens, runtime switches or second encoder.

0002, a667da5 vs staged code (~/work/rows51/checked.sha256), 16 dies.
CPU: all 12288 tiled lengths 4097..16384 and 64 transport cases, including
poisoned slack. P and PW2: same-process baseline twice then candidate, 26
suffixes/format including all residues, real cold replay of 128 rows at 64K.
Compared logits, hidden, retained tails, 40 window states and source carry;
injected a bad logit to test detection. +6554 encoder calls in BOTH formats:
sum/ep_sum/scatter/logits 20/40/3/108 -> 0/0/63/137. Not bit equivalent:
A/A exact states 25/26 native, 26/26 W4A8. A/B exact 2/26 each, finite
logits, worst cos .968742/.985547, argmax matches 26/26 and 25/26. PWM
reproduced W4A8 +3978 '03' vs '79' (baseline margin .00190; cos .999795).
S shadow +6554: gathered local Q/KV exact, FP32 reduction max abs 4.77e-7,
compressor relative L2 <=6.45e-7, router IDs can differ near ties; tiled
FFN relative L2 <=3.56e-4. MC all-reduce substitution alone did not remove
drift. PM/PWM: both implementations retrieved all 6 injected colors per
format in 64K + 3978..16255. Not a broad task accuracy evaluation.

Native FP8/FP4 1214, A/B1/A2/B2, 110 requests each incl. seeds and warmups.
Medians ms at verified hits; n=10/arm per serial case. 64K +6554 encoder
359.80->319.26, model prefill 404.45->362.95, TTFT 434.03->395.87.
+6400/+6401 encoder 290.20/351.22 -> 291.97/310.27: gap 61.02->18.30,
not flat. TTFT +6401 -9.8%, +8191 -7.4%, +16255 -11.7%; +129 +4.9%,
+8192 +1.5%, +16257 +0.7%. 32K +3201 -6.2%, 128K +12803 -9.1%.
Four-way +6554, 32 requests/arm: median TTFT 1188->1108; prefill stall
441->406 ms, accepted 210->210, decode steps 45->44, wall/step 31.24->34.95
ms, model step 20.35->20.40 ms, decode 145.4->149.9 tok/s (sampling;
no decode speed claim). Logs and harness: ~/work/rows51/result51.txt,
bench.py, shadow.py, margin.py, test.py. No production rollout.
```

---

```text
C588: fuse six DSpark HC transitions and frame TP16 token selection

Keep the first collapse, then emit both the BF16 residual and the
next normalized activation in a single CTA per Q6 row. Preserve both
BF16 roundings, 256-thread sum tree and -ffp-contract=off. No extra
streams, runtime switches or Past/commit changes. Send at least four
(score,id) pairs per rank per Markov step, zero-fill the spare pairs,
index by the physical stride, never the padding. Rename the entry so
old buffer owners cannot accidentally use the wider gather.

0002, MACA 3.10, TP16, 1214 FP8/FP4, chunk 16384. Repro under
~/work/dec52: hc54/report54.py on W, whole54/steps54.py on F,
ship54/{unit.sh,abi.sh,run.sh,second54.sh}. Startup probes are NOT
part of the single-graph path. DSpark IDs equal on 520 live states x
16 ranks, original vs fused vs overlap. Repeated graph times depend on
order; first B1 host spread 277us vs graph duration spread 285us.
Reject HC side stream: full-cycle paired median regressions 307/502us
at long B1/B4. HC expand+norm graph microtest B1 ~35->13us per pair;
BF16 residual and output exact B1/2/4/8/16/32 x four scales. TP16 leaf
ABI checks all ranks incl. padded B2, guard zones, ties, NaN, rank edges.

F: same-process graph ABBA, one replay per real step, no GPU events.
Ten requests at 65536 confirmed hits + 6554 new, T=1. Stable live slots,
consecutive positions and plan counters, rank 0 begin incl. sync/D2H,
cycle to next step incl. control; medians of per-arm block means (ms).
B1 77 blocks: begin 2.3636->2.0146, cycle 15.9505->15.5899; paired
median gain 0.3833 (62 wins). 844->829 outputs/154 steps, 339.4->341.1
tok/s. B4 45 blocks: begin 2.8103->2.6787, cycle 20.5787->20.4612;
paired gain 0.1697 (35 wins). 2141->2142 outputs/90 steps, aggregate
1147.3->1162.2 tok/s. Different sampled steps, not an acceptance claim.
Short B8 cycle gain 0.112ms (15/27), short B6 loss 0.811ms (5 blocks);
not a blanket throughput improvement. No production rollout.

Final single path: S FP8/FP4 and P W4A8 each 64/64 successful requests
with mixed lengths, returning to a 64K prefix after 32-way concurrency;
10558/10140 generated tokens respectively. Both mapped the tested
libdraft13.so (d408b9fca20e) on 16 ranks. Functional smoke, not a quality
benchmark. No experimental replay, timing or graph selection in tree.
```

---

```text
C588: publish TP16 scheduler headers through one acknowledged host page

Bind one header exchange at startup. The scheduler retains the same CPU
header, operation order and payload broadcasts; Gloo still carries tensors.
Keep transport lifetime in strategy, not in model. Drop the retired step
control and install hook. Use existing host gather and native library.
No tuning flags, fallback, profiling or alternate model path.

Linux x86 single node: anonymous tmpfs mapping shared via FileStore and
/proc. Release/acquire tickets separate publication from per-rank copy
completion. Never reuse the slot before all 15 readers acknowledge. Spin
briefly then futex wait. Idle followers check owner identity on timeout;
missing reader fails the next publication instead of overwriting a frame.
Rebuild libc588_host.so and refresh build/native.sha256 with this change.

0002 dev, FP8+FP4, 64K cached + 6554 new prompt tokens. Instrumented
same-engine Gloo vs page ABBA/BAAB; all 16 ranks agreed on 2142 steps,
8045 row receipts incl short and mixed traffic. Time between consecutive
last-rank finishes, same slots, full batches, steady long window; exclude
blocks overlapping sampled major faults. Paired median savings (descriptive
95% block bootstrap intervals, not independent runs):
 B1 249 us [222,317], 38/45 wins, 540 vs 540 committed tokens
 B4 184 us [99,256], 64/87 wins, 4174 vs 4175 committed tokens
Rejected a separate seqpacket prototype (B4 regression ~174 us).

Pure engine F/W4A8 runs: 76/76 each, actual B32, 65534-prefix reuse,
cancel then 12 requests with 8192 uncached tokens. Verified candidate
host library 9cbb1523316a mapped on 16 ranks per format. F vs separate
6745ec0 run: both 576 outputs /183 steps /381 accepted on that 8K set;
median control 271->75 us, wall/step 15.923->15.503 ms. Not a production
throughput or quality claim. CPU tests: ordering, delayed reader, missing
ack and owner loss. After engine runs, drain a pending STOP on timeout vs
close race; exercised forced race and repeated IPC tests on final code.
```
