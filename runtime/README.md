# OpenSprite joystick on the Jetson Orin Nano

The swing4-50 Stage 3 policy runs at 50 Hz and blends from the measured joint pose over its first 50 control ticks (1.0 s). In held-out MuJoCo trials, 31 of 32 starts passed the original 20-second standing gate. Seed 9005 finished with only 32 of the required 50 consecutive quiet ticks. All 32 remained upright. Jetson 253 replay results and onsite walking observations are recorded below. [Simulation results](policy/swing4-validation.json) · [Simulation video](https://github.com/TonyInvent/mac-gpc/releases/download/opensprite-swing4-50-jetson-orin-nano/opensprite-swing4-50-joystick.mp4)

## Install the matched runtime and weights

Use the checkout containing this README for the CUDA Graph runtime. It loads the model and replay reference from the swing4-50 release. From the repository root on Jetson 253, run the setup in the runtime directory. [Release assets](https://github.com/TonyInvent/mac-gpc/releases/tag/opensprite-swing4-50-jetson-orin-nano)

```bash
cd runtime
python3 fetch_models.py
```

For offline installation, transfer this checkout and the release asset `opensprite-swing4-50-models.zip`. In place of the last command, run:

```bash
python3 fetch_models.py --archive /path/to/opensprite-swing4-50-models.zip
```

The installer verifies the archive and each file. The walking policy is `models/swing4-50/policy.onnx`, SHA-256 `d21166b71b331bf52c3885e0f50bb7a5ca5070beafd8d9abdcdf655b772e658b`. The second ONNX belongs to the sealed MacMimic reference bundle for the calibrated hardware contract. Keep the extracted directory layout. [File hashes](policy/models.sha256) · [Joint order, gains and model interface](policy/deployment.json)

## Build and replay recorded feedback

The Jetson needs a C++17 toolchain, CMake 3.17+ with CUDA Toolkit discovery, Python 3.10+ with NumPy, curl, and GPU-enabled Linux aarch64 ONNX Runtime 1.23.2 with matching headers, CUDA and cuDNN. The prepared lab unit supplies the KCAN driver, CPU-frequency lease service, Xbox and sensor devices. Select a Python environment with `SPRITE_PYTHON` if the system Python lacks NumPy. Use the same environment for preparation and commissioning.

```bash
cat /etc/nv_tegra_release
dpkg-query -W 'libcudnn*' 'cuda-cudart*'
find /home/tony /opt /usr/local -name libonnxruntime_providers_cuda.so -print 2>/dev/null
```

From `runtime/`, point these paths at the actual GPU installation. The core library and the CUDA and shared provider libraries must be in the same directory. On Jetson 253, select the 25 W power profile first. The standard preparation and Xbox launcher both use the same fixed clocks. The preparation builds the native executables and runs file-only replay. It may prompt for sudo in the operator terminal.

```bash
export SPRITE_ORT_INCLUDE=/path/to/ort-1.23.2/include
export SPRITE_ORT_LIBRARY=/path/to/gpu-ort/lib/libonnxruntime.so.1.23.2
bash prepare.sh
cat build/jetson-orin-nano/gpu-admission.json
```

If the unit only has CPU ONNX Runtime, build or install the CUDA edition in a separate prefix. For an Orin Nano with JetPack CUDA, cuDNN development headers and the upstream build prerequisites installed, this builds a shared library for SM 87. Adjust the CUDA and cuDNN paths to the installed toolkit. [ONNX Runtime Jetson build guide](https://onnxruntime.ai/docs/build/eps.html) · [CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```bash
git clone --recursive --depth 1 --branch v1.23.2 https://github.com/microsoft/onnxruntime.git "$HOME/ort-1.23.2-gpc"
ort_src="$HOME/ort-1.23.2-gpc"
(cd "$ort_src" && ./build.sh --config Release --build_shared_lib --parallel 2 --skip_tests \
  --use_cuda --cuda_home /usr/local/cuda --cudnn_home /usr/lib/aarch64-linux-gnu \
  --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES=87)
export SPRITE_ORT_INCLUDE="$ort_src/include/onnxruntime/core/session"
export SPRITE_ORT_LIBRARY="$ort_src/build/Linux/Release/libonnxruntime.so.1.23.2"
bash prepare.sh
```

Check that `passed` is true in `gpu-admission.json`. The `jetson_clocks` entry identifies the profile and the session log. The launcher verifies six CPUs at 1.344 GHz with the measured idle settings, GPU at 918 MHz, and EMC at 3.199 GHz with override active. A transient systemd service applies the NVIDIA clock tool and restores the previous settings after the final holder closes the session pipe. The raw before, active and restored settings are in `jetson-clocks.log`. A root-only recovery snapshot is retained under `/run/opensprite-clocks-*/clocks` until reboot. The short profile checks that matrix and attention operators ran on CUDA. The unprofiled pass compares 24,893 joint actions from 803 recorded frames, requires maximum absolute raw-action error at most 0.001 and allows zero missed 20 ms deadlines and checks the measured-pose handoff against the expected joint targets (maximum error 1e-9 rad). The on-robot controller separately measures feedback-to-target time under CAN and IMU load.

The reference actions come from the released ONNX on the Mac CPU with ONNX Runtime 1.23.2. A separate comparison with the training checkpoint found two frames out of 803 where the sampled motion tokens differed. The largest normalized action difference was 0.175. The Jetson check compares against the released ONNX reference across all 803 frames. If it fails, keep `gpu-admission.json` and the recorded output in the build directory for diagnosis and stop before powered testing.

## Jetson 253 replay and walking observations

For the paired 25 W fixed-clock benchmark, run `bash prepare-25w.sh --repeat 2` from this directory with the same ORT environment. Each run saves its own admission report and frame timings. [GPU inference timing for a 50 Hz controller](../docs/jetson-control-latency.md)

On December 10, 2026, Jetson 253 (Orin Nano, 25 W) ran the original swing4-50 FP32 ONNX policy with ORT CUDA 1.23.2 and TF32 disabled. CUDA Graph replays the inference kernels with fixed input and output buffers in CPU/GPU shared memory. The node-placement profile runs separately with graph capture disabled.

| Continuous replay, 15,301 frames | Before | Lab CUDA Graph run | Independent CUDA Graph rebuild |
| --- | ---: | ---: | ---: |
| Inference p99 | 14.14 ms | 13.52 ms | 13.66 ms |
| Maximum inference time | 22.78 ms | 14.83 ms | 22.98 ms |
| Maximum time from scheduled wake to completed target | 22.84 ms | 14.90 ms | 23.04 ms |
| Frames missing the 20 ms deadline | 2 | 0 | 1 |

To repeat the historical dynamic-clock measurement, run `bash prepare.sh --benchmark-only` using the ORT paths above with the board at its original clock settings. All three runs used the same recorded 803-frame input, repeated continuously at 50 Hz after 100 warmup frames, with two inference threads on CPUs 4 and 5 and their clock held at 1.344 GHz. Sampler and observation history carry across repeats. The longest frame finished 5.10 ms inside the deadline in the first optimized run. This interval includes wake-up latency and local processing. Physical CAN transmission is measured separately.

An independent build from the swing4-50 release with the CUDA Graph changes missed one deadline and failed admission. Frame 1800 (zero-based) woke 0.057 ms late and spent 22.979 ms in inference. The 803-frame check passed, and the full output digest matched in both optimized runs. That frame had no device trace. With the same 25 W mode and fixed CPU, GPU and memory clocks, an initial comparison and two formal repetitions each completed all 15,301 frames within 20 ms. Their inference p99 values were 10.74, 10.73 and 10.72 ms. The slowest target across the three finished in 17.55 ms.

The 803-frame check found a maximum absolute raw-action error of 3.34 × 10⁻⁶ against the released ONNX reference. Across all 15,301 frames the serialized observations, raw actions, action histories and joint targets matched the baseline byte for byte. Preparation records the long run under `continuous_replay` in `gpu-admission.json` and keeps per-frame timings in `continuous-gpu.timing.csv`. [Recorded measurements and output digest](policy/swing4-jetson-replay.json)

In the onsite Xbox trial using the lab's first-active-frame handoff to joystick control, the operator reported that the robot could walk and preferred MacMimic's handling. This was a qualitative observation. The replay measures timing and output parity.

On December 10, the operator walked the robot under Xbox control with the fixed 25 W clock profile and described the motion as aggressive. The lab checkout opened Xbox control on the first active frame and used a one-second LB+RB stop. The repository launcher opens joystick control after its standing checkpoint. The powered report for `trial-zuLNfS` recorded an Xbox operator disable request and `passed: false`. Feedback confirmed that all 31 drives were disabled at exit, and the clock service restored the previous settings.

## Qualify the build and test the Xbox controller

Keep the checkout at the same path. Actual disabled, injected-fault and powered phases each acquire the 25 W profile before IMU calibration and restore it on exit. The powered launcher accepts evidence from the same clock profile and build. After upgrading, run preparation and repeat qualification. A cache-only check reads the stored evidence without acquiring clocks. With the robot supported, drives disabled and Xbox connected, run the disabled feedback trial and the injected deadline-fault check. Both commands below use OpenIMU CAN FD by default. For SPI, pass `--imu-backend spi` consistently in all phases.

```bash
bash xbox.sh --qualify
bash xbox.sh --check-cache
```

After both checks pass, the onsite operator can run `bash xbox.sh` with fall support and the motor cutoff accessible. Enter `XBOX300` at the prompt. After stationary IMU calibration, 20 seconds of standing and `XBOX_WINDOW_OPEN`, center the sticks, release LT, then hold LT. The left stick controls planar velocity and the right stick controls yaw rate. Releasing LT ramps commanded velocity to zero. Release LB and RB once, then hold both continuously for one second to request disable. Confirm all 31 drives report disabled. For the first walk, use a small forward input, release LT to observe braking, then try a larger input if the operator judges the gait stable. LT release ramps down the command and can take up to four seconds from full forward speed. Use the hardware cutoff if immediate motor shutdown is needed.

If the standing gate fails, end that trial and retain its evidence. Record the release tag, IMU backend, observed startup motion, and the `Evidence:` directory printed by the launcher under `build/jetson-orin-nano/trial-*/`. The powered phase writes `powered-operator.log` in that directory. Leave the gate enabled when comparing runs.

## Runtime source and policy contract

The native control, feedback, protection, driver and commissioning sources and robot-specific calibration come from MacMimic revision `a8ca0bfb685df4071aaafe864da0915ca70b5b75`. This checkout includes the CoLA heading and history adapter, CUDA session, replay gate and model fingerprints directly in the runtime. The existing lab hostname, commissioning lock, KCAN identity and CPU-frequency checks still apply to the calibrated robot. [MacMimic at the imported revision](https://github.com/TonyInvent/MacMimic/tree/a8ca0bfb685df4071aaafe864da0915ca70b5b75) · [Runtime license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [ICM driver license](native/third_party/tdk_icm45686/LICENSE)

The FP32 actor accepts `hardware_input[1,998]`: ten frames of proprioception, a four-value local steering command and four sampler uniforms. Its normalized `raw_action[1,31]` passes through the 50-tick measured-pose startup blend, action affine, joint limits and impedance controller. The native actor and controller run in separate processes.

For historical reproduction, the earlier step-600 model and its matching runtime remain available from the [step-600 release](https://github.com/TonyInvent/mac-gpc/releases/tag/opensprite-step600-jetson-orin-nano-v2).
