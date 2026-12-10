# Measuring a 50 Hz Jetson GPU control loop

A 50 Hz controller has 20 ms to turn a scheduled input into an output. A GPU policy with a 13 ms p99 can still miss that deadline. On our Orin Nano, the original swing4-50 FP32 actor missed two deadlines in 15,301 frames. One frame woke on time and spent 22.78 ms inside inference. Another woke 6.71 ms late and then spent 14.22 ms in inference. These failures call for different measurements. [Before and after replay data](../runtime/policy/swing4-jetson-replay.json)

## Build a repeatable comparison

1. Record the actual policy inputs, including observation history, feedback, control commands and sampler inputs or RNG state. Pin the model, reference outputs, fixture, runtime, precision settings and policy rate. Preserve the startup handoff and carry state across the entire timed run. On this model the FP32 CUDA result can be checked against 803 frames × 31 actions from the released ONNX reference.
2. Record the board, JetPack, CUDA and ORT versions, power mode, clock settings, CPU placement, warmup and competing workloads. Jetson 253 ran JetPack 6.2.3 (L4T 36.5.2), kernel 5.15.199-tegra and CUDA Toolkit 12.6.68. The replays used 25 W, ORT CUDA 1.23.2, TF32 disabled, 100 warmup frames and CPUs 4/5 at 1.344 GHz. A power mode specifies allowable clocks. Actual clocks under load are a separate measurement.
3. Profile node placement once. The ORT profile for this model assigned Gemm, MatMul and FusedMatMul to the CUDA provider. Some shape operations ran on the CPU. Run the paced acceptance measurements with node profiling off. For CUDA Graph, bind stable input and output addresses, finish capture during warmup and verify the output on every recorded frame. Our continuous output digest covers observations, raw actions, action history and targets. Another model or robot needs its own reference. [Actor implementation](../runtime/native/src/sprite_supermimic_replay.cpp) · [Replay and parity checks](../runtime/tools/native_replay.py)
4. Pace the run against absolute deadlines at the real control rate. For every frame record scheduled wake, actual wake, inference start, inference return and target completion on one monotonic clock. Keep samples in memory and write them after the loop. Count individual deadline misses and inspect their rows. At 50 Hz the short 803-frame run covers 16 seconds. The continuous 15,301-frame run covers 306 seconds.

From the prepared lab checkout, `cd runtime` and run `bash prepare.sh` with the GPU library paths specified in the runtime guide. The replay uses recorded files and runs without a controller or motor connection. Use the resulting per-frame CSV to find frames that reached or exceeded the 20 ms admission limit. The actor writes this file even when a completed run fails the timing check. [Jetson setup and reproduction](../runtime/README.md#build-and-replay-recorded-feedback)

```bash
awk -F, 'NR == 1 || $5 >= 20' build/jetson-orin-nano/continuous-gpu.timing.csv
```

## Attribute a slow frame

First compare the same recorded input across repetitions. In one unprofiled run frame 1800 (zero-based) finished in 23.043 ms. It woke just 0.057 ms late and spent 22.979 ms in inference. The same input position in the other fixture cycles took 13.31–13.52 ms. The observations at that fixture position repeat, while the policy state continues across cycles. Wall time around the inference call alone does not identify how long the GPU was busy.

For a diagnostic run, capture CUDA API calls and **graph-level** GPU activities with Nsight Systems 2024.5.4 (`--trace=cuda --cuda-graph-trace=graph --sample=none --cpuctxsw=none`). Export the report with `nsys export --type sqlite`. In the timed actor process, align graph launches with the replay frame numbers after warmup. Match each launch to its device graph activity by correlation ID and to its following stream synchronization on the same host thread. Check for dropped records and compare the API interval against the application's inference duration before interpreting a tail.

From `runtime/` on the lab board, trace one file-only actor with the public 803-frame fixture. Use the same CPU clock policy for each trace comparison. Run the unprofiled admission separately.

```bash
work="$PWD/build/jetson-orin-nano"
trace_dir=$(mktemp -d)
export LD_LIBRARY_PATH="$work/build:${LD_LIBRARY_PATH:-}"
taskset -c 4,5 nsys profile --sample=none --cpuctxsw=none --trace=cuda \
  --cuda-graph-trace=graph --output="$trace_dir/replay" \
  "$work/build/sprite_supermimic_replay" models/swing4-50/policy.onnx \
  replay/xbox803-input.bin "$trace_dir/recorded.bin" --macmimic-100k --gpc-cuda \
  --threads 2 --no-ort-spinning --isolated-inference --warmup 100 --benchmark
nsys export --type sqlite --output="$trace_dir/replay.sqlite" "$trace_dir/replay.nsys-rep"
python3 tools/trace_replay_latency.py "$trace_dir/replay.sqlite" "$trace_dir/recorded.bin.timing.csv"
```

The analyzer checks the companion timing JSON, verifies the warmup and timed launch counts, and matches device graph activities with a synchronization on the launch thread. An unmatched frame still counts toward the application's deadline misses.

| Interval | What it measures |
| --- | --- |
| Actual wake − scheduled wake | Delay before the frame started |
| GPU graph end − GPU graph start | Elapsed device time for this graph activity |
| Host synchronization return − GPU graph end | Time after the GPU finished until the CPU-side call returned |
| Target completion − scheduled wake | Full offline frame latency used for deadline admission |

In a traced 15,301-frame replay we could match 15,193 device activities. The slowest application frame (5443) took 26.358 ms. The GPU graph took 12.958 ms, and host synchronization returned 12.924 ms after the device finished. Across all matched frames the maximum device interval was 13.156 ms. The profiler launcher shared the actor affinity (CPUs 4 and 5), and profiling changed the timing distribution. Use the trace to locate the stall and the unprofiled replay to measure operating performance. The earlier unprofiled frame 1800 has no device trace.

A matched profiler run tried CPU spin-waiting for CUDA. The slowest frame then spent only 0.008 ms from GPU completion to host return but woke 10.884 ms late. The traced run still missed 43 deadlines. We kept the original wait policy and measured a clock profile that gives the whole frame more time.

## Measure a fixed clock profile

At 25 W on the lab board, the GPU was allowed to range from 306 to 918 MHz and the EMC from 204 MHz to 3.199 GHz. With NVIDIA's `jetson_clocks` applied, GPU min/max read 918 MHz, EMC read 3.199 GHz with frequency override enabled, and all six CPUs read 1.344 GHz with idle states disabled. This experiment changes several controls together. It cannot isolate the contribution of the memory clock, GPU clock or CPU wake-up behavior. [NVIDIA Orin power and performance guide](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)

All three fixed-clock replays used the released FP32 actor and the same 15,301-frame input. The two formal repetitions each started a fresh actor and checked the separate 803-frame reference. All three continuous output digests matched the dynamic-clock baseline byte for byte.

| 25 W fixed clocks, 50 Hz | Inference p99 | Maximum inference | Maximum scheduled wake to completion | Missed 20 ms |
| --- | ---: | ---: | ---: | ---: |
| Initial comparison | 10.735 ms | 13.559 ms | 13.622 ms | 0 |
| Formal repetition 1 | 10.727 ms | 11.473 ms | 17.545 ms | 0 |
| Formal repetition 2 | 10.718 ms | 13.086 ms | 13.163 ms | 0 |

Across 45,903 frames the smallest measured margin was **2.455 ms**. Frame 1299 of repetition 1 woke 6.790 ms late and spent 10.747 ms in inference. Frame 1800, which missed its deadline in the dynamic-clock rebuild, finished in 10.728 and 10.725 ms in the two repetitions. After restoring the clock limits and idle states, we repeated the 15,301-frame replay with `bash prepare.sh --benchmark-only`. Inference p99 returned to 13.547 ms. Frame 6197 woke 6.876 ms late and needed 13.350 ms of inference, completing in 20.232 ms. The output digest still matched. Admission failed as expected and the run produced its own report without creating a robot commissioning receipt. [Machine-readable results and slowest frames](../runtime/policy/swing4-jetson-replay.json)

For independent offline qualifications on the prepared Jetson 253, select its 25 W mode, set the ORT paths from the runtime guide, and run the following command.

```bash
cd runtime
bash prepare-25w.sh --repeat 2
```

The helper takes the commissioning lock, saves the original configuration in a private root-owned directory, applies the NVIDIA clock settings and runs each `prepare.sh` as the caller. Each run starts fresh processes and retains its own report, including failed admission, under `build/jetson-orin-nano-benchmark/clock-run-*/run-*/`. The benchmark uses a separate build directory from robot commissioning. The output directory contains the before, active and restored clock settings. If restoration fails, the helper prints the saved configuration path for recovery. An uncatchable kill or loss of power can interrupt cleanup.

On another robot, use the board's own supported power profile and replace the lab hostname, lock and CPU placement with the target system's equivalents. Match power, clocks and scheduler settings when measuring the live controller. The offline helper restores clocks before it returns. The standard Jetson 253 Xbox launcher acquires the same fixed profile for each new disabled or powered session and verifies matching disabled qualification evidence.

## Close the loop on the hardware transport

A file replay ends at the generated target. On the robot also timestamp the oldest feedback sample, actor receipt, target acceptance, driver submission and hardware transmit receipt. Report the bound from the oldest feedback to the last transmission in each motor group. Keep host and adapter clocks separate unless synchronization has been validated. On our disabled 31-drive trial, inference p99 was 13.49 ms and the worst feedback-to-physical-transmit upper bound was 17.10 ms. Motor execution and gait quality need their own evidence. [CAN timing audit](../runtime/tools/action_tx_audit.py)
