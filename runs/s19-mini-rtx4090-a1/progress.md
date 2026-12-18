# s19-mini-rtx4090-a1: Inkling-2-Mini on one RTX 4090

Score: `http_step_us_b1` (lower is better). Budget 12.0 agent-hours. Track A. 18 submissions, 17 valid.

Reference lines of this run:

- bandwidth bound (100% MBU: 5.537 GB per step at 1008 GB/s): 5493 (measured streaming rate on this card: 960 GB/s -> 5770 us)
- general engines: none runs this checkpoint on sm_89: 0 (vLLM image a485440c: 'quantization method inkling2 is not supported ... Minimum capability: 90' (patched past the gate: Hopper TMA kernels fail); SGLang image 421aed3a: 'NVFP4 expert computation requires an SM100, SM103 or SM107 GPU')

The source of submission `sNNNN` is `src/sNNNN.tgz`; the run's own notes are in `notes/`.

## Submissions

### #1 s0001: Port of the B200 engine to sm_89: table decode, 99 KB shared memory, 128 blocks

- status: **error**, no score, at 0.73 agent-hours, category structure
- hypothesis: track A (checkpoint formats, unquantized expert inputs). First run on the 4090: NVFP4/E4M3 decoded by exact 256-entry tables in shared memory (no cvt.e2m1x2 on sm_89), shared memory 134 -> 99 KB (2 qkv streams per block, 64-key attention items, router rows alias expert rows), qkv/o_proj strip assignment for 128 blocks. Expect all gates to pass (arithmetic as on B200) and, from an in-process run, ~9.3 ms/step at B=1 and ~17-20 ms at B=8 over HTTP; bandwidth floor here is ~5.75 ms at 960 GB/s.
- evaluator: the evaluator exited with 1; see eval.log

### #2 s0002: Port of the B200 engine to sm_89 (resubmission; s0001 hit a missing nsys)

- status: **valid**, None = 9256, at 1.07 agent-hours, category structure
- hypothesis: track A (checkpoint formats, unquantized expert inputs). Same engine as s0001, whose evaluation died in the trace stage because nsys was not installed on this machine (now on PATH). Table decode of NVFP4/E4M3, 99 KB shared memory, 128 blocks. Expect all gates to pass and ~9.3 ms/step at B=1, ~17 ms at B=8 over HTTP (in-process generate: 9.25 / 16.7 ms); bandwidth floor ~5.75 ms at the measured 960 GB/s.
- evaluator: valid: 9256 us/step at B=1 and 18730 at B=8 over HTTP (online (submit/poll)); in process 9160 us/step at B=1 (generate, MBU 0.596)

### #3 s0003: 16 prefetch blocks touch o_proj and the next qkv head during latency chains

- status: **valid**, None = 8500, at 1.78 agent-hours, category scheduling
- hypothesis: 16 of 128 blocks stop computing and instead load (4 B per 32 B sector) the weights the workers read next while they sit in latency chains: o_proj+router+gate weights during the attention chain, the first 2/9 of the next qkv before it starts. L2 keeps only ~16 MB, so only just-in-time bytes are touched. In process B=1 9105 -> 8200 us; expect http B=1 9256 -> ~8250 (-11%), B=8 18730 -> ~18300 (-2%), MBU 0.60 -> 0.67.
- evaluator: valid: 8500 us/step at B=1 and 18435 at B=8 over HTTP (online (submit/poll)); in process 8205 us/step at B=1 (generate, MBU 0.664)

### #4 s0004: Prefetch stream with the L2 evict_last policy: next qkv + o_proj always in L2

- status: **valid**, None = 7568, at 2.50 agent-hours, category scheduling
- hypothesis: Prefetch loads now carry the L2::evict_last cache policy: such lines survive the workers' streaming (measured: 64 MB kept through 128 MB of other reads, vs ~16 MB without). The prefetch blocks (32 at B=1, 16 at B>=2) fetch the whole next qkv during the attention/MLP chains and o_proj/router/gates at application start, so the workers read ~56 of 94 MB per application from L2. In process B=1 8205 -> 7360 us; expect http B=1 8500 -> ~7600 (-10%), B=8 18435 -> ~17800 (-3%), MBU 0.66 -> 0.74.
- evaluator: valid: 7568 us/step at B=1 and 18143 at B=8 over HTTP (online (submit/poll)); in process 7325 us/step at B=1 (generate, MBU 0.746)

### #5 s0005: o_proj: a block runs its two strips at once (12 warps each), not in sequence

- status: **valid**, None = 7546, at 3.02 agent-hours, category scheduling
- hypothesis: 144 o_proj strips on 96 (B=1) or 112 (B=8) worker blocks: a third to a half of the blocks ran two strips one after the other, and the MLP-input mix waits for the slowest block. Now both strips run concurrently with 12 warps x 4 units each (same split for every block and batch size). In process B=1 7355 -> 7322, B=8 14350 -> 14174; expect http B=1 7568 -> ~7535 (-0.4%), B=8 18143 -> ~17950 (-1%).
- evaluator: valid: 7546 us/step at B=1 and 18255 at B=8 over HTTP (online (submit/poll)); in process 7318 us/step at B=1 (generate, MBU 0.746)

### #6 s0006: Prefetch blocks fetch the K/V cache of the application while its qkv runs

- status: **valid**, None = 7502, at 3.28 agent-hours, category scheduling
- hypothesis: Attention items read their K/V chunks from DRAM (B=8 at context 600: 20 MB per application, 1 GB per step). The prefetch blocks now fetch the K/V positions (newest first, evict_last policy) when qkv starts, before the next qkv's weights; at B>=2 o_proj's weights follow the K/V instead of preceding them. In process with natural prompts over 1024 tokens: B=1 7550 -> 7455 us, B=8 20709 -> 19908. Expect http B=1 7546 -> ~7460 (-1.2%), B=8 18255 -> ~17600 (-3.5%).
- evaluator: valid: 7502 us/step at B=1 and 17526 at B=8 over HTTP (online (submit/poll)); in process 7352 us/step at B=1 (generate, MBU 0.742)

### #7 s0007: Batch >= 2: second build of the kernel with a 300 ns pause between hand-off polls

- status: **valid**, None = 7557, at 3.94 agent-hours, category scheduling
- hypothesis: At B=8 a few blocks compute and publish the mixes while ~100 blocks x 768 threads poll for them without pause; these L2 requests slow the publishers' own loads (mix 13-19 us vs 7 at B=1). The same source is built twice; api.py launches the second library (POLL_NS=300) when B > 1, so B=1 code is untouched. In process (natural prompts, 384 tokens): B=8 19362 -> 19059 us, B=1 unchanged. Expect http B=8 17526 -> ~17250 (-1.6%), B=1 7502 +-20.
- evaluator: valid: 7557 us/step at B=1 and 17216 at B=8 over HTTP (online (submit/poll)); in process 7399 us/step at B=1 (generate, MBU 0.738)

### #8 s0008: Switch off the merged gate mix that s0007 carried undeclared (GMERGE=0)

- status: **valid**, None = 7507, at 4.37 agent-hours, category scheduling
- hypothesis: s0007's kernel also had both gate mixes merged into one reduction (left on from an experiment), at every batch size; its hypothesis did not say so. Locally that costs B=1 0.7% (7545 vs 7492 us, N=1024) and nothing at B=8 (19045 vs 19035). Switching it off should give http B=1 7557 -> ~7500 (s0006 level) with B=8 staying at ~17216 +-60.
- evaluator: valid: 7507 us/step at B=1 and 17208 at B=8 over HTTP (online (submit/poll)); in process 7352 us/step at B=1 (generate, MBU 0.742)

### #9 s0009: Expert sum (w2b): a block handles its two output strips at once, not in sequence

- status: **valid**, None = 7425, at 4.67 agent-hours, category scheduling
- hypothesis: At the end of every application 48 of the 96 worker blocks sum the expert rows of two output strips one after the other (16 threads each at B=1); the second strip's polls start only after the first strip is done, and the next application's input mix waits for it. Running both strips on different threads at once (same per-row arithmetic) removes one hand-off round from all 48 applications. In process: B=1 7497 -> 7414 us (-1.1%), B=8 19036 -> 18972 (-0.3%). Expect http B=1 7507 -> ~7425, B=8 17208 -> ~17150.
- evaluator: valid: 7425 us/step at B=1 and 17135 at B=8 over HTTP (online (submit/poll)); in process 7269 us/step at B=1 (generate, MBU 0.751)

### #10 s0010: Quiet waits: one thread per block polls for the awaited stage, the rest wait at a barrier

- status: **valid**, None = 7302, at 5.68 agent-hours, category scheduling
- hypothesis: Blocks that wait for another stage poll their tagged words with all 768 threads; that L2 traffic slows the blocks that are working (microbenchmark: a hand-off takes 0.67 us alone, 1.5 us with 126 polling bystander blocks; polling more words per thread made the step 5-9% slower). At six waits (gate norm / gate MLP input, gate F/G, o_proj, w2a, attention, attention-input mix) thread 0 now polls one word of the awaited stage and the other threads wait at a block barrier, then poll their own words as before. Same arithmetic. In process: B=1 7409 -> 7295 us (-1.5%), B=8 18967 -> 18905 (-0.3%). Expect http B=1 7425 -> ~7315, B=8 17135 -> ~17080.
- evaluator: valid: 7302 us/step at B=1 and 17076 at B=8 over HTTP (online (submit/poll)); in process 7126 us/step at B=1 (generate, MBU 0.766)

### #11 s0011: B=1: one block mixes the attention input and publishes it; quiet wait on published rows

- status: **valid**, None = 7192, at 6.17 agent-hours, category scheduling
- hypothesis: At B=1 every one of the 96 worker blocks loads the mix sources itself (10 tagged loads per thread, ~4.4 MB through L2 at each application start; L2 serves ~5 MB/us in total and the loads take 4-6 us). The batch>=2 path already has one block compute the mix + norm and publish the row (same arithmetic, B=1 and B=8 stay bitwise equal); B=1 now uses it for the attention-input mix of the ungated applications, and every block waits quietly (one polling thread) for published rows, which also applies to B>=2 rows and expert-input rows. In process B=1: 7298 -> 7216 (publish) -> 7170 (quiet row wait); B=8 18895 -> 18698. The same for the MLP-input mix was slower (7503) and is not used. Expect http B=1 7302 -> ~7180 (-1.7%), B=8 17076 -> ~16900 (-1.0%).
- evaluator: valid: 7192 us/step at B=1 and 16841 at B=8 over HTTP (online (submit/poll)); in process 7019 us/step at B=1 (generate, MBU 0.779)

### #12 s0012: Fewer requests queued in L2: prefetch 4 loads in flight (was 8), row polls without duplicates

- status: **valid**, None = 7051, at 6.96 agent-hours, category scheduling
- hypothesis: Microbenchmark: a hand-off between two blocks takes 0.33 us alone but 1.7 us while 32 blocks stream from DRAM with 98-196 K sector requests outstanding; ~30 K outstanding already saturate the bus, the rest only queue in L2 and delay every L2 hit. Two reductions of queued requests: (1) prefetch threads keep 4 loads in flight instead of 8 (in process B=1 7190 -> 7135; fewer than 3 loses DRAM rate in the engine); (2) a row poll issued 8 unrolled loads per thread of which 7 re-read one word at B=1; now only the needed ones (7138 -> 7070). B=8 unchanged in process (18663 vs 18688). Other inactive compile-time switches from dead-end experiments are in the source (journal section 15-16). Expect http B=1 7192 -> ~7075 (-1.6%), B=8 16841 +-40.
- evaluator: valid: 7051 us/step at B=1 and 16866 at B=8 over HTTP (online (submit/poll)); in process 6911 us/step at B=1 (generate, MBU 0.790)

### #13 s0013: B=1: o_proj / router and K/V prefetch with a quarter of the threads (fewer queued L2 requests)

- status: **valid**, None = 6951, at 7.27 agent-hours, category scheduling
- hypothesis: The o_proj + router weights of an application (14.6 MB) are prefetched at its start, while the attention-input mix chain runs, by 32 blocks x 768 threads x 4 loads (98 K sector requests outstanding). ~30 K saturate the bus (microbenchmark: 32 x 256 x 4 streams 955 GB/s and leaves a hand-off at 0.33 us instead of 1.7 us), and the weights are needed only ~45 us later. With 192 of the 768 threads loading for this fetch (and 256 for the K/V fetch) the mix chain's hand-offs queue behind fewer requests. The qkv fetch keeps all threads (it competes with the workers' own L2 reads). In process B=1: 7061 -> 6953 (o_proj fetch) -> 6945 (+K/V). B>=2 code path unchanged. Expect http B=1 7051 -> ~6940 (-1.6%), B=8 16866 +-40.
- evaluator: valid: 6951 us/step at B=1 and 16877 at B=8 over HTTP (online (submit/poll)); in process 6792 us/step at B=1 (generate, MBU 0.803)

### #14 s0014: Batch >= 2: 24 prefetch blocks instead of 16 (104 workers)

- status: **valid**, None = 6951, at 7.73 agent-hours, category scheduling
- hypothesis: At B=8 the step is still mostly waiting on memory: local sweep of prefetch block count gives 16: 18680, 20: 18530, 24: 18467, 28: 18560, 32: 18824 us. Gentler prefetch (fewer threads / loads in flight), which helped B=1, hurts here. Expect B=8 http 16877 -> ~16700 (-1%); B=1 unchanged (6951 +-10): its build only gains two compiled-out switches (PF_SM=0, qkv gentle threshold never reached).
- evaluator: valid: 6951 us/step at B=1 and 16702 at B=8 over HTTP (online (submit/poll)); in process 6789 us/step at B=1 (generate, MBU 0.804)

### #15 s0015: Batch >= 2: 10 NVFP4 units in flight per warp in the expert GEMVs (was 6)

- status: **valid**, None = 6952, at 9.44 agent-hours, category kernel
- hypothesis: Experts are 65% of a batch-8 step and stream at ~880 GB/s; deeper load unrolling in the B>=2 build (FP4_UNR 10) measured locally 19002 -> 18898 us (N=1024, base repeats to +-2), no gain at B=1 so its build keeps 6. Expect B=8 http 16702 -> ~16610 (-0.5%); B=1 6951 +-10 (its kernel only gains compiled-out switches from dead-end experiments). Sums unchanged (alone == batch bitwise in my smoke test).
- evaluator: valid: 6952 us/step at B=1 and 16578 at B=8 over HTTP (online (submit/poll)); in process 6798 us/step at B=1 (generate, MBU 0.803)

### #16 s0016: Batch >= 2: expert-input rows read with 16-byte loads (6 per thread, was 24)

- status: **valid**, None = 6955, at 10.60 agent-hours, category kernel
- hypothesis: At B=8 every block converts the 8 published MLP-input rows to f16; traced: 13 us per application, bound by the SM's load issue rate (768 threads x 24 eight-byte tagged loads), and it gates the expert start. Reading two words per load on the same data (4x fewer loads, same per-element arithmetic) measured locally 18891 -> 18716 us (N=1024). Expect B=8 http 16578 -> ~16430 (-0.9%); B=1 6952 +-10 (its library is built without the switch: same code as s0015).
- evaluator: valid: 6955 us/step at B=1 and 16415 at B=8 over HTTP (online (submit/poll)); in process 6794 us/step at B=1 (generate, MBU 0.803)

### #17 s0017: B=1: gate-norm and gated MLP-input vectors read two elements per 16-byte load

- status: **valid**, None = 6896, at 10.89 agent-hours, category kernel
- hypothesis: In the 24 gated applications every block reads the gated streams as tagged f32 elements, 12 (gate norm) and 4 (gated MLP input) eight-byte loads per thread; the SM's load issue rate bounds that step (as found for B=8 in s0016). Two adjacent elements per 16-byte load halve the count; arithmetic untouched (bitwise equal to the old path to position 1120). Local B=1 6950 -> 6890 (twice). Expect B=1 http 6955 -> ~6900 (-0.8%); B=8 16415 +-30 (its build keeps the old loads: no gain measured there).
- evaluator: valid: 6896 us/step at B=1 and 16414 at B=8 over HTTP (online (submit/poll)); in process 6751 us/step at B=1 (generate, MBU 0.808)

### #18 s0018: Batch >= 2: 22 prefetch blocks (was 24) after the shorter expert-input step

- status: **valid**, None = 6894, at 11.77 agent-hours, category scheduling
- hypothesis: s0016 shortened the B>=2 chain before the experts, so slightly more workers pay: local re-sweep at B=8 (N=1024) 20: 18686, 22: 18672, 24: 18729, 28: 18887; N=384 22: 18205 vs 18231. Small: expect B=8 http 16414 -> ~16370 (-0.3%); B=1 6896 +-10 (its library is built as in s0017).
- evaluator: valid: 6894 us/step at B=1 and 16359 at B=8 over HTTP (online (submit/poll)); in process 6761 us/step at B=1 (generate, MBU 0.809)
