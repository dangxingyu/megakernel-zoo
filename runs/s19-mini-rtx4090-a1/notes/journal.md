# Journal: Inkling-2-Mini on one RTX 4090, track A

## 0. Start (02:08 UTC)
- engine/ = s15-mini-b200-a2 s0025 (B200 single-kernel engine). Regime here is different: a step must read ~5.5 GB
  (48 applications x ~90 MB + 0.92 GB unembedding); at the 4090's ~1 TB/s that is ~5.5 ms, while on the B200 the
  same bytes took ~1 ms of a 2.7 ms step. Here the engine is bandwidth-bound, not hand-off-bound.
- Port issues found by reading: (1) sm_100a build flags; (2) cvt e2m1x2 / e4m3x2 are Blackwell-only -> exact tables in
  shared memory (256 x u32 each); (3) cp.async.bulk L2 prefetch (sm_90+) -> off; (4) shared memory 134 KB vs the
  99 KB limit of sm_89 -> xs 3 -> 2 streams (blocks own contiguous qkv strip ranges, so each uses <= 2 of q/k/v),
  router rows alias the expert-input rows, w2 staging 24 -> 8 pairs (only 8 were ever used), attention items 64 keys
  (no 128-key items), merge staging 64 -> 50 records (context <= 3200); (5) 128 blocks instead of 152: qkv had 5 strips
  for some blocks but only 4 warp groups (now 4 warps per strip, 6 groups), o_proj preloaded only the first of a
  block's strips (now loads per strip, 16 blocks do two strips in sequence).

## 1. s0001 / s0002: the port (02:50 - 03:12)
- s0001: error in the evaluator's trace stage: `nsys` not on PATH (the machine's setup did not install it). Used the
  nsys inside the SGLang image directory (PATH). No engine change. s0002 = same source.
- s0002 expected: valid, ~9.2 ms B=1 (in-process bench). Measured: valid, http 9256 us B=1, 18730 us B=8, MBU 0.596,
  all gates pass (numeric median 0.022 / 0.024, limit 0.053; alone == in batch bitwise), milestones build, correct,
  single_launch, device_loop, gpu_never_waits.
- Conclusion: port correct. 9.26 ms against a byte floor of 5.5 - 5.8 ms: 3.5 ms per step is spent with memory idle.

## 2. General engines (baseline agent, <= 1 h)
- Neither runs this checkpoint on sm_89: vLLM refuses ("quantization method inkling2 ... Minimum capability: 90";
  patched past that, its Hopper TMA kernels fail), SGLang: "NVFP4 expert computation requires an SM100, SM103 or
  SM107 GPU". The HF BF16 model dequantizes the experts and does not fit 24 GB. run.json: reference lines are the
  bandwidth bound (5493 us) and "general engines: none". No local reference -> tests/smoke.py (coherent text,
  alone == batch bitwise, generate == step) and the evaluator's gates.

## 3. What this card does (tests/*.cu, all measured)
- Streaming: 960 GB/s with >= 16 blocks; one SM can request ~81 GB/s with one 4 B load per 32 B sector (8 SMs 650,
  16 SMs 953 GB/s), ~41 GB/s with 16 B loads.
- `prefetch.global.L1/L2` do nothing. `cp.async.cg` does not fill L2. A real load whose value is unused (even if the
  use is provably dead) is removed by ptxas -> prefetch loads are xor-ed into a value compared with a runtime word.
- L2 retention (tests/l2ret.cu, tests/l2engine.py on the engine's own weights): re-reading X MB directly after
  reading it: 16 MB 13 -> 3 us; 24 - 32 MB 27 -> 24 us; >= 40 MB no gain. 16 MB of other reads in between: cold.
  So the usable window is ~16 MB, first in first out. (I had assumed 64 MB; the first prefetch designs, 22 MB of
  the next qkv before the experts and o_proj an application ahead, gained nothing for this reason.)
- QKV_TWICE (run the qkv phase twice): second run costs the same 40 us -> no L2 benefit at 40 MB, consistent.

## 4. Profile of the port, B=1 (tests/prof.py)
- per application: qkv 41.6 us, w13 31.6, o_proj 27.4 (includes waiting for attention), w2a 17.3, attn_in 6.4,
  mlp_in 6.0, routing 5.8; gated applications add gateFG(attn) 21, gate norm 9.7, gateFG(mlp) 23, gate mlp_in 4.6.
  Plain ~152 us, gated ~187 us; final (unembed) 975 us.
- B=8 (15.5 ms in process): w13 6.5 ms, w2a 3.2, qkv 2.0, attention 1.5, router 1.4, o_proj 1.05, final 1.03.

## 5. Prefetch blocks (03:15 - 03:50), submitted as s0003
- Idea: the last NPFB blocks never compute; block 0 publishes progress P(a, e); prefetch warps touch one word per
  sector of what the workers read next while they are in a latency chain.
- In-process B=1 (N=256): none 9105; NPFB 8 everything-ahead 8682; after cutting to the 16 MB window (o_proj +
  router + MLP gate weights during the attention chain; attention-gate weights + the first K1 of 9 qkv unit layers
  before qkv): K1=0 8439, K1=1 8299, K1=2 8200, K1=3 8230, K1=5 8312 (NPFB 16); NPFB 8 8430, 12 8266, 24 8126.
  B=8: none 15502, NPFB 12 15046, 16 15115, 24 15196. Chosen: NPFB 16, K1 2.
- s0003 expected: http B=1 ~8250, B=8 ~18300, MBU 0.67. Measured: valid, http 8500 B=1 (-8.2%), 18435 B=8 (-1.6%),
  in process 8205 (generate), MBU 0.664. The in-process number matched; over HTTP the gain is 300 us smaller than
  in process (s0002: http - in-process = 45 us, now 295). HTTP runs to position 1088, the in-process timing to 320:
  suspect the K/V reads of long contexts push prefetched o_proj lines out of the 16 MB window. To check next.

## 6. L2 cache policy (04:10 - 05:40), submitted as s0004
- tests/l2pol.cu, l2pol2.cu, l2pol3.cu (phases inside one kernel at agreed timer values):
  - lines read with `ld.global.L2::cache_hint` + `createpolicy.fractional.L2::evict_last` stay through any amount of
    ordinary (nc.L1::no_allocate) traffic: 64 MB filled, 128 MB other, re-read in 13 us (5 GB/s). 96 MB: only part.
  - steady state over 12 rounds of fill / 128 MB other / re-read: stable.
  - first in first out among such lines (A 24, B 24, C 40 MB: A partly lost, B kept); an ordinary hit on a line
    takes its protection away (A re-read with nc, then C: A gone, B kept). So consumed lines free the window.
  - plain `ld.global` (no nc, L1 allocating) also keeps 64 MB when nothing follows, but 128 MB of traffic removes it.
- New prefetch: one stream in consumption order with the policy. First version (o_proj(n) right after qkv(n), both
  during application n - 1): qkv 41 -> 8.5 us per application but the step stayed at 8.16 ms: the time moved into
  the experts (w13 31.6 -> 37.6, w2a 17.3 -> 20.6): prefetch and experts share the bus, and during the next mix /
  gate chain the window was full and the bus idle.
- Fetching the next-next qkv early (QE unit layers before qkv starts): slower (8.5 - 9.0 ms), qkv 15.7 us: lines
  lost. Usable window in the engine is ~56 - 60 MB, not 70.
- The prefetch rate in the engine was 570 - 650 GB/s, not 950. Not the 64-bit divisions (removed), not the
  progress check, not the tag polls (POLL_NS up to 2000: no change). With all workers asleep for 150 us: 910 GB/s.
  tests/pfmix.cu: 16 prefetch blocks alone 930 GB/s; 112 other blocks polling one L2 word: 660; reading L2
  data: 420; with 32 prefetch blocks: 936 / 570. So the workers' L2 traffic slows the fill; more prefetch blocks
  compensate.
- Reordered: qkv(n) after P(n - 1, 1), o_proj / router / MLP-gate weights of n only after the experts of n - 1 are
  done (fills the mix chain, leaves the bus to the experts): 7593 us (16 blocks), 7340 (32), 7507 (40).
  B=8: 14393 (16), 14673 (24), 15042 (32). -> 32 blocks at B=1, 16 at B>=2 (Smem::npfb).
- s0004 expected: http B=1 ~7600, B=8 ~17800, MBU 0.74. Measured: valid, http 7568 B=1 (-11%), 18143 B=8 (-1.6%),
  in process 7325, MBU 0.746. B=1 as predicted; B=8 gains less than in process (14.4 vs 15.1 ms there): the HTTP
  B=8 figure is 3.7 ms above the in-process one, i.e. dominated by something else (long context: attention at
  positions up to 1088, and the serving path). To profile at long context.
- Next: the gated applications (143 us vs 114 plain): gate D + F/G chains take 20 us each with the bus idle.

## 7. After s0004: where the rest is (05:40 - 07:10)
- Profile (B=1, ctx 300, 32 prefetch blocks): plain application 114 - 118 us (attn_in 13, qkv 12 from L2, attention
  + o_proj 20 - 25, mlp_in 12, routing 8, w13 28, w2a 16, w2b 2), gated 143 (+17 before qkv, +14 before the router).
  Bytes per plain application 94 MB = 98 us at 960 GB/s.
- Depth-mix weights computed by warp 0 only (same arithmetic per element, bitwise the same tokens): no gain (7355 vs
  7360). Sub-marks: every small stage of a mix costs ~1 us (reduce-scatter 2 us, each barrier ~1 us); not the softmax.
- tests/ldrate.cu: small L2-resident loads cost by bytes, not by instruction: one SM ~75 KB/us, 96 SMs together
  ~48 KB/us each (L2 delivers ~5 GB/s in total). So qkv from L2 (40 MB) cannot take less than ~8.5 us.
- Experts are bus-bound, not compute-bound: without prefetch w13 takes 27 - 30 us with 64, 80, 96 or 126 worker
  blocks (24 MB: 890 GB/s), w2a 16 us (12 MB: the hand-off from w13 costs ~4 us).
- Dead end: prefetch blocks run the routing themselves and fetch the routed experts' W2 during w13 (to remove the
  w13 -> w2a gap): 8329 us (from 7355). w13 + W2 together moved 36 MB in 42 us (860 GB/s, no better than w13
  alone), w2a still 10 us (its inputs come from w13), and the mix / qkv before got slower. Removed.

## 8. s0005: o_proj strips concurrently
- Expected: http B=1 7568 -> ~7535, B=8 18143 -> ~17950 (from my bench: 7355 -> 7322, 14350 -> 14174).
- Measured: valid; B=1 7546 (-0.3%), B=8 18255 (+0.6%; in process generate 16868 -> 17033, step 16902 -> 16882).
- Conclusion: B=1 as predicted (small). B=8 prediction wrong: my bench decodes from random-token prompts, the text
  degenerates and the 8 sequences share experts (14.2 ms vs the evaluator's 16.9), so it under-weights the experts and
  over-weights the chains. Bench now needs natural prompts for B=8. Kept (B=1 is the headline; B=8 within noise).

## 9. s0006: K/V cache prefetch
- B=8 timeline (ctx 600, natural prompts, 360 us per plain application): attn_in 36, qkv 19, attention 51, o_proj 14,
  mlp_in + router 42, routing 5, w13 122, w2a 62. Attention reads 20 MB of K/V per application from DRAM.
- Expected: http B=1 7546 -> ~7460, B=8 18255 -> ~17600. Measured: valid; B=1 7502 (-0.6%), B=8 17526 (-4.0%).
  In process at short context (mean 192) slightly worse: B=1 step 7364 -> 7406, B=8 16882 -> 17129; the 1024-token
  workloads better (B=1 w1 7635 -> 7608, B=8 19004 -> 18286). The K/V fetch delays the next qkv's weights a little;
  at B>=2 o_proj's weights now come after the K/V (later than before).
- Batching the per-token loads of the B>=2 expert-input stage (4 tokens in flight): no difference (19908 vs 19860),
  left off.

## 10. Dead ends after s0006 (08:20 - 09:10)
- Gate D blocks: message mix and x mix in one reduction (depth_mix2, bitwise the same tokens): the mix ends 3 us
  earlier (sub-marks 13 vs 16 us) but the D GEMV ends only 1 us earlier and qkv starts 1 us earlier; step 7418 vs
  7376 (noise +-30). Not kept.
- Speculative expert prefetch at B=1: a gated application re-chooses on average 5 of the 8 experts its layer chose one
  pass earlier (measured, contexts 100 / 300 / 700: 5.2, 4.9, 4.75). Fetching those experts' w13 during the gate
  chains: w13 28 -> 19 us, but the next qkv's weights then do not fit the ~56 MB window and must come later; chain
  +8 us. Step: 8 experts / 6 qkv layers first 7507, 8/5 7427, 8/7 7627, 4/9 7525, 3/9 7452, 2/9 7406 vs 7428
  without. Not kept. The L2 window, not the bus, limits what can be done during the gated chains.

## 11. s0007: second build for B >= 2 with a pause between hand-off polls

- Change: `build.sh` builds the kernel twice; `api.py` launches `libmk_bn.so` (`-DPOLL_NS=300`) when B > 1.
  B=1 code is the same binary as s0006.
- Expected: http B=8 17526 -> ~17250 (-1.6%), B=1 7502 +-20.
- Measured: http B=8 17216 (-1.8%), step 17129 -> 16829, generate 17270 -> 16970, w1_like 18286 -> 17994.
  B=1 http 7557 (+0.7%), step 7406 -> 7447, generate 7352 -> 7399. All gates ok.
- Conclusion: B=8 prediction confirmed: waiting blocks' polls take L2 throughput from the blocks that work.
  B=1 moved +0.5..0.7% in every B=1 figure although its kernel binary is unchanged. Not explained: either
  run-to-run spread of the evaluator (s0004..s0006 B=1 figures have not been repeated, so the spread is
  unknown) or an effect of the second loaded library (second context of module data, 2nd mk_setup). To check:
  local A/B of B=1 with and without libmk_bn.so loaded.
- Next: B=1 A/B with/without second library; then B >= 2-only compile-time settings (POLL_NS value, NPFBN).
- s0007 follow-up: local B=1 A/B with and without libmk_bn.so loaded: 7548-7554 vs 7548-7560 us (N=1024). The second library costs nothing; the +0.7% B=1 in s0007 is evaluator spread (~+-0.5%).

## 12. Correction to s0007, and s0008

- Found while profiling: the kernel submitted as s0007 was not the s0006 kernel. `GMERGE` (both gate mixes in one
  reduction, section 10, "not kept") was still defined 1 in mk.cu, and my `git commit -A` after s0006 had taken it
  too (the commit named s0006 is not the s0006 source; submissions/s0006/src.tgz is). So s0007 changed two things:
  the poll pause for B >= 2 and the merged gate mix for every B. Its hypothesis ("B=1 code is untouched") was wrong.
- Local A/B (N=1024, twice): GMERGE=0 7488 - 7498, GMERGE=1 7544 - 7561 us at B=1 (+0.7%, the s0007 B=1 change);
  B=8 with the pause: 19035 vs 19045 (nothing). The earlier "7418 vs 7376, noise" reading of this experiment was
  too generous: with N=1024 and two repeats the spread is +-5 us and the loss is real.
- s0008: GMERGE default 0. Expected http B=1 7557 -> ~7500, B=8 ~17216 +-60.
- Lesson: before a submission, diff engine/ against the last submitted source (src.tgz), not against my memory of it.
- s0008 measured: valid; http B=1 7507 (expected ~7500), B=8 17208 (expected ~17216). In process B=1 step 7407 /
  generate 7352 (s0006: 7406 / 7352: the evaluator repeats to +-1 us in process, +-5 over HTTP), B=8 16810 / 16950.
  So: poll pause = -1.8% at B=8 and nothing at B=1; merged gate mix = +0.7% at B=1, nothing at B=8.
  Evaluator spread is far smaller than I assumed in section 11; differences of 0.3% are measurable there.

## 13. Hand-off latency (tests/handoff.cu, handoff2.cu, prof_blocks.py) and s0009

- App durations at B=1, ctx 300 (new table in prof.py): plain 114 - 125 us (glob layers 5 / 11 / 17: ~150; MXFP8
  layers 20 - 23: 146 - 158), gated 140 - 150, unembedding 1058; sum of apps 6606 of 7665.
- Bus accounting per application: plain: 60 MB prefetched (63 us) + experts 43 us of a 117 us chain (90% busy);
  gated: 65 MB + 46 us of 145 us (77%). The applications are chain-bound, not bus-bound: the L2 window (56 MB)
  already holds everything known in advance. What is left is the length of the latency chains.
- Microbenchmark of the tagged hand-off (store by one block, poll by the next, 768 threads):
  - one word per thread: 0.3 us per hop without a barrier, 0.45 - 0.55 with one;
  - 8 words written and waited for per thread: 2.1 - 3.2 us per hop, the same with 32 threads as with 768: a
    thread's waits are serial, each stale word costs one more round trip (~0.27 us);
  - 8 loads per thread of which only one has to wait: 1.2 us (32 or 768 threads): loads cost ~85 ns each per
    warp serially (8 sectors a warp-load; ~100 sectors / us per warp = the 75 KB / us per SM seen for weights);
  - 16-byte loads cost as much as two 8-byte loads; cg / cv / volatile loads cost the same as relaxed ones;
    stores are cheap (8 stores, wait on the last: 0.38 us);
  - blocks that poll for something else slow the hop: 0.67 -> 1.12 (94 bystanders) -> 1.53 us (126);
  - `__nanosleep(100)` and `(300)` both make a hop 2.05 us: the pause is ~1.4 us whatever the argument;
  - re-polling all 8 words in one wave each round was slower in this benchmark (4.3 vs 3.2 us) (stores of the
    writer arrive spread over ~0.7 us and every round costs 8 loads).
- Per-block event sequences at an application boundary: blocks 0 - 47 take 4 - 5 us in w2b (two output strips in
  sequence), blocks 48 - 95 1 - 2 us; the input mix of the next application has all its sources only 8 - 11 us
  after the first block entered it.
- s0009: w2b's two strips on different threads at once (W2B_CONC). Local: B=1 7497 -> 7414 (-1.1%), B=8 19036 ->
  18972. Expected http B=1 7507 -> ~7425, B=8 17208 -> ~17150.
- s0009 measured: valid; http B=1 7425 (expected ~7425), B=8 17135 (expected ~17150); in process B=1 step 7314, generate 7269, B=8 16736 / 16885. The chain model holds: one hand-off round per application = 1.7 us = 1.1%.

## 14. Polling traffic: batched waits (dead end) and quiet waits (s0010)

- Hypothesis A (from the microbenchmark): a thread that waits for N tagged words pays one round trip per stale
  word, so re-requesting all stale words in one wave per round (`wait_all`) should shorten every multi-word
  hand-off. In the engine it is the opposite (B=1, N=1024, us per step; base 7395): w2b sum 7390, gate vectors /
  router logits 7400, o_proj + attention merge 7376, attention q/k/v 7499, mixes' sources 7761, w2a inputs 8096,
  all 8278. More words in flight per waiting thread = more L2 traffic from the blocks that wait, and that slows
  the blocks that work. Dropped (the restructured code alone, in serial mode, also cost B=8 300 us: 19271 vs
  18972; arrays of pointers / tags end up in local memory).
- Gate F/G tasks spread over all warps of a block (a warp's loads are serial): +44 us at B=1. Not understood,
  dropped.
- Hypothesis B (the reverse): make waiting blocks poll less. `quiet_wait`: thread 0 polls one word of the awaited
  stage, the other 767 threads wait at a block barrier, then each polls its own words as before. B=1 per site
  (cumulative): gate norm + gate MLP input 7291, + gate F/G and o_proj and w2a 7269 - 7271, + attention 7261 - 7265,
  + attention-input mix 7234; MLP-input mix instead of / on top of the attention mix: 7265 / 7255 (not used).
  (These numbers are with the wait_all code present; on the clean s0009 source: 7409 -> 7295.)
  B=8 (with the 300 ns pause build): 18967 -> 18905. Without the pause at B=8 and quiet waits: 19522 (worse).
- A bug on the way: after re-loading a word behind the quiet wait I compared against the tag of the *first* load
  for the threads whose second word is a duplicate: endless wait (bench hung; cost 25 minutes including a waiting
  command of mine that matched its own command line in pgrep).
- s0010: s0009 + quiet waits at six sites (QUIET=63). Expected http B=1 7425 -> ~7315, B=8 17135 -> ~17080.
- s0010 measured: valid; http B=1 7302 (expected ~7315), B=8 17076 (expected ~17080); in process B=1 step 7171, generate 7126 (MBU ~0.766), B=8 16684 / 16836.
- After s0010 (B=1, N=1024): unembedding with 3 / 4 / 6 units in flight per warp: 7307 / 7332 / 7312 vs 7305 (no
  gain: the unembedding is bus-bound at ~870 GB/s whatever the depth). Quiet wait on the router logits: 7308.
- B=8: quiet waits also at the row polls and the expert-input rows (bit 64): 18895 -> 18698 (-1.0%); with them the
  300 ns pause makes no difference any more (18696 without).
- Unexplained: the abandoned wait_all source (serial mode) with quiet waits is 60 us faster at B=1 than the clean
  source (7226 vs 7287). Bisecting by site group (each alone on the clean source): gate vectors 7292, mixes 7260,
  w2a / w2b 7330, attention / o_proj / router 7329. Not additive, +-30 us between builds that do the same
  waits in the same order: code generation (order in which ptxas issues the loads), not a mechanism I can use.
  Left alone.

## 15. L2 traffic of the all-block loads; s0011 (attention-input mix published at B=1, quiet row polls)

- Profile after s0010 (B=1, ctx 300): plain applications 115 - 124 us, gated 131 - 143, unembedding 1060.
  Sub-marks inside the gate norm: norm weights 1 us, the 12 tagged loads per thread 4 us, the norm 2 us. 96 blocks
  x 768 threads x 12 words = 7 MB of 8-byte loads: far slower than the per-warp rate predicts. The same for the
  mixes (10 - 14 tagged loads per thread in every block: thread 0 has its sources 3 us after the start, the whole
  block 8 - 10 us). The cost is the L2 traffic of all blocks loading the same vectors at the same moment.
- The batch >= 2 path already avoids that: one block computes mix + norm and publishes the bf16 row, the others
  poll the row. Switched on at B=1 per site (PUB bits; base 7298): attention-input mix 7180; MLP-input mix 7503
  (the router blocks then poll what block 0 publishes: a hand-off more on the router path); gate norm 7303.
  With PUB=1: quiet wait on the published row (QUIET bit 64) 7216 -> 7170.
- s0011 = PUB=1 + QUIET=127. Expected http B=1 7302 -> ~7180, B=8 17076 -> ~16900.
- s0011 measured: valid; http B=1 7192 (expected ~7180), B=8 16841 (expected ~16900); in process B=1 step 7055 / generate 7019, B=8 16456 / 16602.
- After s0011 (B=1, base 7190): MLP-input mix by blocks 0..8 with block 8 publishing for the other 87 (PUB=9):
  7202; gate norm loading only the streams a block uses (GN_NEED): 7207; both: 7298. No gain: reducing the
  all-block loads further does not help, so the L2-traffic explanation of the s0011 gain is at best partial.
  Bus accounting of a plain application now: O(n) 0 - 16 us, K/V + Q(n+1) 16 - 66 us (42 MB in 50 us = 840 GB/s),
  experts 70 - 113 (36 MB in 43 us = 837 GB/s): the bus is busy ~93% of the 117 us but at 840 instead of 950 GB/s.
  The chains are no longer the limit of the plain applications; the transfer rates are.
- Prefetch tuning at B=1 after s0011 (base 7190): prefetch blocks 24 / 40 / 48: 7221 / 7358 / 7619 (32 stays);
  loads in flight per prefetch thread (PF_U) 1 / 2 / 3 / 4 / 6 / 8 / 12: 7261 / 7147 / 7131 / 7133 / 7130 / 7190 /
  7203 -> PF_U = 4. Prefetch blocks polling the progress word without the pause: +57 us (their polls cost more
  than the ~1.4 us they would save per wait).
- Dead end: worker blocks touching the sectors of their W2 strips before they wait for the expert inputs (to use
  the ~4 us in which the bus idles between w13 and w2a): 2 / 3 / 6 loads per thread: 7159 / 7291 / 7519 vs 7135,
  with the touched values consumed only after the GEMV. A second request for a line whose fill is pending seems
  to cost more than it saves. Removed.

## 16. Hand-offs queue behind outstanding DRAM requests (tests/handoff3.cu)

- Row polls issued 8 unrolled loads per thread with clamped addresses; at B=1 seven of them re-read one word.
  Only the needed ones now (DUPFIX bit 1): 7138 -> 7070. The same fix at the w2a inputs: no change; o_proj +35,
  attention merge +167 (conditional loads there cost more than the surplus loads): not used.
- Profile with the prefetch stream switched off (-DPF_OFF): the mixing block publishes its row 6 us after the
  application starts instead of 9 us. So the prefetch stream slows the chain.
- Microbenchmark: hand-off between two blocks (hot buffers, one word per thread) while other blocks stream a
  4 GB array from DRAM. Cold vs hot hand-off buffers: no difference (0.34 vs 0.33 us).
    outstanding sector requests (blocks x threads x loads in flight)   stream GB/s   hand-off us
    0                                                                   -             0.33
    24.6 K (32 x 768 x 1), 24.6 K (16 x 768 x 2), 32.8 K (32 x 256 x 4)  954 - 955     0.33 - 0.34
    32.8 K (32 x 128 x 8) / (16 x 256 x 8)                               854 / 879     0.33
    49 K (32 x 768 x 2) / 65 K (32 x 256 x 8)                            958           0.93 / 0.89
    98 K (32 x 768 x 4) / 196 K (32 x 768 x 8)                           953           1.71 / 1.76
    96 blocks x 768 x 8                                                  -             6.5
  The bus is saturated by ~25 - 33 K outstanding sector requests; every request beyond that only queues in L2,
  and L2 hits (hand-offs, weights already prefetched) queue behind them. The engine's prefetch stream had 196 K
  outstanding (now 98 K with PF_U = 4), and the expert GEMVs have 12 units in flight per warp.
- In the engine the lower-outstanding prefetch settings do not win (B=1, base 7038 with 32 blocks x 768 x 4):
  32 x 256 x 4: 7092; 16 blocks x 768 x 2: 7316; 16 x 768 x 4: 7243; 1 in flight, progress check every 4th
  iteration: 7062; 2 / every 2nd: 7087; 32 x 384 x 2: 7163. While the workers read their own weights from L2 the
  prefetch needs its share of the L2 queue; alone it would need far fewer requests. PF_U = 4 stays.
- s0012 = PF_U 4 + row polls without duplicate loads. Expected http B=1 7192 -> ~7075, B=8 16841 +-40.
- s0012 measured: valid; http B=1 7051 (expected ~7075), B=8 16866 (expected 16841 +-40); in process B=1 step 6953 / generate 6911, B=8 16469 / 16615.
- tests/samerow.cu: 96 blocks reading the same tagged row at once vs each its own copy (quiet L2): 12 words per
  thread 2.49 vs 2.20 us per round (round overhead 1.02), 1 word 1.21 vs 1.04. Same-sector contention is only
  0.2 - 0.3 us; replicating published rows is not worth it.
- Expert GEMV depth (B=1, base 7061): W13_UNR 8 / 6: 7060 / 7079; FP4_UNR 4: 7061. No effect.
- Gentle prefetch where the workers do not compete for L2: the o_proj / router fetch at the application start
  with fewer threads per prefetch block (PF_O_THR): 768 7061, 384 7022, 320 6992, 256 6969 - 6975, 192 6953,
  160 6968 (with K/V 256), 128 7020; K/V fetch with 256 threads on top: 6945 - 6951 (128: 6954).
- s0013 = PF_O_THR 192 + PF_KV_THR 256 (B=1 only). Expected http B=1 7051 -> ~6940, B=8 16866 +-40.
- s0013 measured: valid; http B=1 6951 (expected ~6940), B=8 16877 (expected 16866 +-40); in process B=1 step 6837 / generate 6792 (MBU 0.803), B=8 16471 / 16616.
- qkv fetch with 256 threads from unit layer J on (B=1, base 6945): during gated applications J = 0 / 3: 6947 /
  6945 (384 threads: 6941); during ungated ones J = 4 / 6: 7014 / 6989. No gain: the qkv fetch needs its queue
  share in the ungated applications, and the gated chains are not slowed by it.

### Dead end: prefetching the small per-application data (PF_SM)
- Idea: norm weights, mix queries, old pbt rows, relp/qscale/ksc/vsc, conv taps + histories, router bias are cold
  DRAM reads on the latency chain; fetch them from the prefetch blocks ahead of use (bit 1 mix set during n-1,
  bit 2 attention..routing set at start of n, bit 4 w2b set).
- Expected: -1..3 us per app (the mixing block publishes 3 us earlier with PF_OFF) => -50..150 us/step.
- Measured (B=1, N=1024, local): base 6942; PF_SM=1 7112; =2 7373; =3 7536; =7 7591. Every bit is a loss.
- Conclusion: consistent with the earlier W2-touch result: a second request for a line that is still pending (or
  just evicted-last-marked by a prefetch block) is worse than one cold read, and the extra pf_run passes delay the
  o_proj fetch. Small data stays fetched by its consumer. PF_SM left in the source at 0 (no code generated).

## 17. s0014: batch >= 2 with 24 prefetch blocks (valid, B=8 16702)
- Local B=8 sweeps first (N=384, base 18680, repeatable to +-2): PF_THR 384 18950, 192 19728; PF_U 2 18869, 8 18627;
  NPFBN 8 19745, 20 18530, 24 18467, 28 18560, 32 18824; NPFBN 24 + PF_U 8 18471. So the gentle prefetch that
  helped B=1 hurts at B=8 (there the fetch must finish, the chains are longer), and a few more fetch blocks help.
- Expected: B=8 http 16877 -> ~16700, B=1 unchanged 6951 +-10.
- Measured: B=8 http 16702 (generate 16391, step 16240), B=1 http 6951 (generate 6789). Both as predicted.
- Conclusion: B=8 has many more distinct expert bytes than B=1 and benefits from fetch capacity, not from quiet.
- Next: B=1 unembedding (1045 us for 0.92 GB = 880 GB/s vs 960 streaming) and step boundary.

### After s0014: where B=8 stands, and two more B=1 dead ends
- B=8 profile (ctx 300; prof.py needs MK_LIB=profile build with -DPOLL_NS=300): plain application 310 - 330 us:
  attn_in -> qkv 18, qkv 12, attention 20 - 25, o_proj 14, mlp_in .. routing 30, w13 137 - 145, w2a 65 - 70, w2b 4.
  Union of routed experts at app 3: 41 -> 184 MB in 210 us = 880 GB/s; whole application ~280 MB / 320 us =
  875 GB/s = 91% of the streaming rate. B=8 is bus-bound; what is left is ramps, like at B=1 (815 GB/s = 85%).
  mlp_in -> routing (30 us; B=1: 12): mix 8, publish, 6 us until the rows are visible to the 8 router blocks
  (hand-off behind the prefetch stream), router GEMV 5, x16 6, routing 3 - 6. Not attacked: pausing the stream
  there would only move its bytes.
- B=1 prefetch parameters re-swept on the s0013 base (6953): NPFB1 28 7001, 36 6945; PF_KV_THR 128 6954, 512 6933;
  PF_THR 512 6949; 40 blocks with fewer threads each 7083. Flat: nothing to submit.
- Dead end (PF_OE): o_proj units [0, K) of every strip fetched during the experts of n - 1 by a few threads per
  prefetch block, to fill the expert ramps and have o_proj in L2 when the attention ends (o_proj takes 21 us for
  15 MB, qkv 13 us for 40 MB from L2). Expected -5..10 us per application. Measured (base 6936): K=12 with 16 / 32
  threads 7194 / 7156; K=24 32 / 64 threads 7246 / 7261; K=48 7537 / 7574. Even 3.5 MB fetched early costs 220 us
  per step: the protected window is full with qkv(n) while the experts of n - 1 stream (as in section 6:
  first-in-first-out among protected lines, so the early o_proj lines push qkv(n) lines out). Left at PF_OE 0.
- Dead end (PF_OL, B=1): o_proj.. of n fetched when qkv(n) starts instead of at the application start (to keep the
  mix chain's bus quiet): before K/V with 768 / 384 / 192 threads 7557 / 7641 / 7795, after K/V 7553 (base 6948).
  The o_proj fetch must run during the mix chain; anything later lands on the attention -> o_proj chain.
- Dead end (PF_RP): relative-bias table (32 KB) of n fetched at qkv start (the attention items spend 3 - 4 us in
  their load wave, 1 - 2 in later rounds): bit 1 alone 7034, + scales / conv histories 7106, + attention conv 7167
  (base 6943). Even one extra pf pass (1 - 2 us) ahead of the K/V + next-qkv fetch costs its full length per
  application: the application's critical path is the prefetch stream itself (bus), not the attention chain.
- Long context (ctx 1000): attention has 8 x 16 = 128 items for 96 blocks, so 32 blocks run two rounds
  (+7 us on attention; application 121 vs 112 us at ctx 300, 3 us of it the extra K/V bytes). Two records per item
  need 93 KB of shared memory for the item alone (74 KB available): not possible on this card.
- Prefetch timeline of a plain application (B=1, ctx 600, us from its start): o_proj fetch 0 - 31 (192 threads:
  ~480 GB/s), K/V 32 - 38, next qkv 39 - 67 (full rate), idle 67 - 115; compute chain: mix 10, qkv 13, attention 12,
  o_proj 10, mlp_in 12, routing 8 -> experts at 65. The fetch path and the compute chain both end at ~65 us.
- Dead end: o_proj fetch at two rates (first K/48 with A threads, rest with B; control = split at equal rates
  6964): 192/384 6995, 384/192 6967, 128/320 6984, 192/768 6997, 256/128 6985. Fetching o_proj unit-major
  (every strip's first units first) instead of strip-major: 7099 (a strip whose lines are pending when its
  worker arrives is the bad case again).
- Unroll depth of the chain GEMVs (B=1, base 6940): QKV_UNR 1 / 3 / 4: 6947 / 6937 / 6971; O_UNR 1 / 3 / 4:
  6959 / 6931 / 6967. Flat.
- B=8 prefetch block count on full-length runs (N=1024): 12 19716, 16 19171, 20 19002, 24 18997, 28 19169. 24 stays.
- B=8 at long context (ctx 1000): attention 68 us per application (22 at ctx 300): 8 x 8 x 16 = 1024 items of 64
  keys for 104 blocks = 10 rounds of ~6.8 us. Application 350 us vs 320.
- Dead end: paired attention items (attn_pair; kept in /tmp only, not in the source). Two non-merging items per
  round on 12 warps each; K and V of two items do not fit in shared memory together (70 KB of the 74 KB union
  plus 2 x 9 KB of small arrays), so K is loaded and scored, then V is loaded into the same buffer. Bitwise equal
  to the single-item path (tests/cmp_libs.py: tokens and logits to position 1120, B=1 and B=8). Speed: B=8
  N=1024 19643 vs 19005, N=384 19022 vs 18465; B=1 N=1024 7131 vs 6949, and B=1 N=256, where the path never runs,
  6944 vs 6814: the added code alone costs ~130 us through code generation (spill stores 300 -> 452 bytes).
  With __noinline__: B=1 6992, B=8 N=384 18786; profile at ctx 1000: attention 54 us (plain) / 67 (gated) vs 68.
  A pair round takes 11 - 14 us against 2 x 6.8: the round is two load round trips (K, then V) instead of one, and
  under the B=8 stream a load round trip is ~3 us. Pairing would need K and V of both items in one wave, i.e.
  ~78 KB for the item data (after trimming every small array) against 75.6 KB available. Not possible here.
- Code generation probes (B=1, base 6934 - 6944): every phase as its own __noinline__ function: prefetch 7334,
  final 7267, attention 7103, o_proj 7202, qkv 7287, w13 8082, w2a 8377, w2b 7201, gate D 7415, gate F/G 7243,
  router 7291. Batch size as a compile-time constant in the batch-1 library (FIXB=1): 6996. Neither kept.

## 18. s0015: batch >= 2 build with FP4_UNR 10 (valid, B=8 16578)
- B=8-only sweeps through the second build's flags (N=384, base 18447): W13_UNR 6 / 8 / 18: 18496 / 18542 / 18684;
  FP4_UNR 4 / 8 / 10 / 12: 18545 / 18379 / 18365 / 18410; FP8_UNR 2 / 6 / 8: 18637 / 18740 / 18691; QUIET 255 18462;
  X16_NB 8 18557. N=1024: base 19003 / 19001, FP4_UNR 8 18906, 10 18898.
- Expected: B=8 http 16702 -> ~16610, B=1 6951 +-10.
- Measured: B=8 http 16578 (generate 16285, step 16131), B=1 http 6952 (generate 6798). As predicted, a little better.
- Next: the same kind of sweep for the bf16 GEMVs, the unembedding and the prefetch depth of the B >= 2 build.
- After s0015, B >= 2 build (N=384, base 18370): BF_UNR 3 / 4 18379 / 18356; UN_UNR 3 / 4 18365 / 18407; PF_U 8
  18364; D_UNR 2 18379; O_UNR 3 18375; POLL_NS 600 18368. All within noise: nothing more in the build flags.

## 19. Where the engine stands (after s0015)
- B=1: http 6952 us (generate in process 6798, MBU 0.80; bandwidth bound 5493, measured streaming rate 960 GB/s
  -> 5770). B=8: http 16578 (generate 16285).
- B=1 budget per plain application (~112 us, 80 - 96 MB): the compute chain to the expert start (mix 10, qkv 13,
  attention 12, o_proj 10, mlp_in 12, routing 8 = 65 us) and the fetch path (o_proj 31 at half rate, K/V 6, next
  qkv 28) end together; experts 48 us for 36 MB (ramps ~10 us). Gated applications add two ~20 us gate chains with
  the bus idle (the protected L2 window is full with the next qkv + o_proj). Unembedding 1045 us at ~935 GB/s.
- What the card does not allow (measured, sections 6, 16 and the dead ends above): hand-offs and L2 reads queue
  behind outstanding DRAM requests, so a faster stream lengthens the chain and a shorter chain needs a quieter bus;
  the protected window holds one qkv + one o_proj and nothing earlier; a second request for a pending line costs
  more than a cold read; 99 KB of shared memory keeps attention at one 64-key record per item.
- B=8: 91% of the streaming rate over a whole application (875 GB/s); experts 65% of the step; long contexts add
  attention rounds (10 rounds of 6.8 us at position 1000).
- Remaining candidates, not done: an arithmetic e4m3 decode for the MXFP8 layers at B=8 (they stream at ~755 GB/s
  against 880 for NVFP4: <= 1.5% of the B=8 step), attention with both K and V of two items in shared memory
  (needs ~3 KB more than the card has).

## 20. After s0015: five more probes, none kept (source back at the s0015 state)
- Gate D blocks: message mix (sources a pass old) before the stream mix, under its wait (GM_FIRST; B=1 base 6937):
  attention gate 6973, MLP gate 7158, both 7151. Expected -1..2 us per gate chain. The trace had shown the message
  mix taking 1 - 2 us after the stream mix; moved first it delays the issue of the stream mix's loads by more.
- Attention: relative bias computed by the score lanes (one barrier-separated stage fewer per item, ATT_BIAS_IN):
  B=8 N=1024 19019 vs 18895, B=1 6976 vs 6940.
- Attention, B >= 2: the next item's K / V rows into the SM's L1 during the current item (ATT_L1PF bits K, V):
  19128 / 19121 / 19125 vs 18893: the same loss whatever is prefetched (28 KB of L1 beside 99 KB of shared memory).
- "Batch is 1" false at compile time in the B >= 2 library (MINB2): 18885 vs 18893 clean: nothing.
- The same source without the flag (B == 1 tests written through a macro, semantically identical): B=1 7119 vs 6940.
  Profiles of the two builds: the difference sits in the attention-input mix of the plain applications
  (start -> qkv 13 us instead of 10): the one block that mixes and publishes runs 24 warps through four
  barrier-separated stages, each ~1 us of issue time, and a different register allocation there moves the
  whole step by 2%. Not pursued as a lottery; the s0015 code generation is the good case of the ones seen.
- Quiet-bus reference (prefetch compiled out, B=1, ctx 600; step 8485): plain application 138 us: start -> qkv 10
  (the same as with the stream: the mix is issue time of one block, not bus interference), qkv 41 (from DRAM),
  attention -> mlp_in ~30, mlp_in -> w13 15, w13 27, w2a 14 (with the stream: 31 and 17), unembedding 988.
  So the stream costs the experts ~7 us per application although the prefetch blocks are idle by then, and the
  hand-off chain 4 - 5 us; the mix and the gate chains are intrinsic.
- Dead end (EX_POL): expert weight loads with an L2 cache-hint policy (`ld.global.nc.L1::no_allocate.L2::cache_hint`),
  to make read-once lines the first to go and leave the protected next-qkv lines alone: evict_first 7878 (policy
  created per load) / 7841 (policy read from shared memory), evict_normal through the same form 10390, base 6943.
  A load carrying a policy operand streams far slower than the plain nc load; nothing to gain there.
  (`.L2::evict_first` as a direct qualifier needs 256-bit loads, not available for sm_89.)
- Dead end (PF_O_PLAIN): o_proj fetch without the evict_last policy: nc load 8198 (128 / 384 threads: 8123 / 8293),
  cg load 7582 (384 threads 7707); the same source with the switch off 7127 (two compares per prefetch load),
  clean 6943. The o_proj lines need the policy to survive the K/V + next-qkv fetch that follows them.
- PF_CHK (period of the prefetch loop's stop check; default every iteration, base 6942): 2 7011, 8 6970, 16 6973.
- State at the end of the run: engine/ is the s0015 source (git HEAD); every probe of sections 17 - 20 was measured
  on it and reverted. Twelve mechanisms tried after s0015, none within noise of a gain; the two submissions of
  this stretch (s0014, s0015) moved B=8 only (16877 -> 16578), B=1 stays at 6951 - 6952.
- Diagnostic (PF_NOQ: the next-qkv fetch left out, everything else as s0015; profile, ctx 600): w13 26 us and
  w2a 14 (as with no prefetch at all) against 33 and 18 with the fetch. So it is the next qkv - 27 MB of
  protected lines in L2 through the whole expert phase, plus the fetch's tail (it ends ~2 us after w13 starts) -
  that costs the experts 7 - 10 us per application, not the idle prefetch blocks' polls.
- Dead end (PF_Q_PLAIN): next-qkv fetch without the policy, hoping 27 MB + 36 MB of expert traffic stay within the
  72 MB L2: nc load 8911, cg load 7894, plain load 7861 (control 6937): the lines are gone when qkv wants them.
  The protection is needed, and its price in the expert phase stays. This is the last B=1 trade-off found:
  qkv from L2 saves ~30 us per application and costs ~8 in the experts.

## 21. s0016: B >= 2 expert-input rows with 16-byte loads (valid, B=8 16415)
- Trace (B=8, app 3, sub-marks 75 - 77 in mlp_x16): the 96 non-router blocks pass the quiet wait when the rows are
  published and then need 13 us for the 8 rows (1.6 us per token), with X16_NB = 8 (all loads in flight) still
  13 us: not latency but count: 768 threads x 24 eight-byte tagged loads per block, the SM's load issue rate.
  The step gates the expert start (routers are done 5 us earlier).
- X16V: the rows read as in poll_rows (ld_tag2: two words per load, 6 loads per thread), shifts polled by B threads
  and broadcast. Local B=8: N=1024 18891 -> 18716, N=384 18365 -> 18227. In the B >= 2 build only.
- Expected: B=8 http 16578 -> ~16430; B=1 6952 +-10. Measured: 16415 and 6955. As predicted.
- Next (same mechanism): o_proj's read of the attention output (16 single loads per thread at B=8), tagged f32
  vectors of the gate norm / gated MLP input (12 single loads per thread; also at B=1).

## 22. s0017: B=1 gate-norm / gated MLP-input vectors with 16-byte loads (valid, B=1 6896: new best)
- Same mechanism as s0016, looked for at B=1: the 96 blocks read the gated streams as tagged f32 elements, 12
  (gate norm) and 4 (gated MLP input) single loads per thread. TV2: two adjacent elements per ld_tag2.
  Local B=1 6951 / 6949 -> 6900 / 6889; bitwise equal to the old path (cmp_libs). B=8 N=1024: 18764 vs 18723 (no
  gain: there one block per token norms and publishes), so the B >= 2 build keeps TV2=0. o_proj's input with
  paired loads at B=8 (OXV): 18769 vs 18723, not enabled.
- Expected: B=1 http 6955 -> ~6900, B=8 16415 +-30. Measured: 6896 (generate 6751, MBU 0.808) and 16414.
- Lesson: count the loads a block issues in a latency step; ~1.5 loads per us per thread-block is the SM's rate,
  whatever the bus does. Next: the depth-mix source loads (10 - 12 single loads per thread in every mixing block).
- After s0017 (B=1 base 6882 - 6888): depth-mix source loads halved by pairing threads (LSV: the even thread of a
  pair loads the pair's first words, the odd one the second words, one word exchanged by shuffle; same values):
  7055, with OXV 7027: the two shuffles per source cost more issue time than the load they save. o_proj input with
  paired loads at B=1 (OXV): 6871 / 6863 / 6886 vs 6888 / 6882 / 6886: within noise, not submitted.
- The other single tagged loads left (grep ld_tag): depth-mix sources and bf16 vectors (words tid and tid + 768: not
  adjacent; pairing them needs the element layout of every mix changed: thread -> four consecutive elements, which
  also changes the partial sums' grouping), routing logits (4 per thread, stride 32), w2b (8 experts, stride H).
  That layout change is the open candidate for B=1: the ungated MLP-input mix runs in all 96 blocks with 14
  single loads per thread (mlp_in 12 us per application).
- End state: engine/ = s0017 source (git HEAD). B=1 http 6896 (generate 6751, MBU 0.808), B=8 http 16414.
- Last probes (engine/ unchanged = s0017): depth-mix source loads without the duplicate second load of the threads
  that hold one word (LS_DUP; B=1 base 6876): sources 7119, + MLP-mix attention stream 7152, that stream alone 6901:
  the conditional load moves the load arrays to local memory, as the comment in load_srcs says. DUPFIX bits on the
  B >= 2 build (N=384, base 18222): 3 18232, 5 18230, 9 18425, 0 18240: flat.
- Final: s0017, B=1 http 6896 us (1.26x the 5493 us bandwidth bound), B=8 http 16414 us.
- Dead end (RPV): the attention item's relative-bias rows with 16-byte loads (144 loads scattering 8 entries each
  instead of 1024 two-byte loads): B=1 7091 vs 6872, B=8 N=1024 18961 vs 18719. Fourth change inside the attention
  item that loses (pairing, bias in the score stage, L1 prefetch, this): its load wave is not bound by load count,
  and the item's code generation is fragile. engine/ stays at s0017.
- Re-test of the published MLP-input row at B=1 on the s0017 base (6891): PUB=3 7038, PUB=3 with the 16-byte row
  read (X16V) 6970, PUB=9 6979. The cheaper read recovers 70 us of the publish path's loss, not all of it: the
  extra hand-off still costs more than 96 blocks mixing for themselves. Stays off.
- B >= 2 prefetch block count after s0016 (N=1024, base 24 blocks 18724): 20 18689, 28 18887, 32 19240. 0.2% at
  best: not submitted. Run ends here with 0.6 h on the board and no candidate that fits it; best = s0017.

## 23. s0018: batch >= 2 with 22 prefetch blocks (valid, B=8 16359, B=1 6894: final)
- Re-sweep after s0016 (N=1024): 20 18686, 22 18672, 24 18729, 28 18887; N=384: 20 18249, 22 18205, 24 18231.
- Expected: B=8 http 16414 -> ~16370, B=1 6896 +-10. Measured: 16359 and 6894 (generate 6761, MBU 0.809).
- Off-path: the first submit attempt failed on an argument mk does not have (--parent); 15 minutes lost waiting
  for a result that was never started. Check the submit output right after launching it.
- Final state of the run: engine/ = s0018 source (git HEAD). B=1 http 6894 us = 1.26x the 5493 us bandwidth
  bound; B=8 http 16359 us. Open candidate for B=1: mix element layout with four consecutive elements per thread
  (pairs the depth-mix source loads; changes the partial sums' grouping).
- After s0018, B >= 2 build (N=384, base 18216): PF_U 8 18209, FP4_UNR 12 18256. Flat. Board at 11.81 h: end.
