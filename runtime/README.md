# OpenSprite joystick on the Jetson Orin Nano

This directory contains the native CUDA actor, CAN controller, ICM-45686 IMU reader, Xbox input handling, robot calibration and commissioning tools for the lab OpenSprite. The controller uses the Stage 3 step-600 CoLA policy at 50 Hz. **Hardware status: untested on the Jetson Orin Nano and the physical robot.** The Mac validation includes a 700-frame numerical comparison and a 73-second MuJoCo joystick rollout. [Parity measurements](policy/mac-validation.json) · [Xbox simulation](policy/xbox-simulation.json)

## Start from a fresh checkout

Run these commands on the lab Jetson Orin Nano. The runtime builds from this checkout. The release supplies two ONNX files. The top-level model drives the robot. The second belongs to MacMimic's sealed reference bundle and is used to verify the hardware contract and gains. [Step-600 model release](https://github.com/TonyInvent/mac-gpc/releases/tag/opensprite-step600-jetson-orin-nano-v2)

```bash
git clone https://github.com/TonyInvent/mac-gpc.git
cd mac-gpc/runtime
python3 fetch_models.py
```

From an existing checkout, enter `runtime/` and run the last command. The downloader checks the ZIP and each extracted file against pinned SHA-256 digests before installing under `models/step600/`. For an offline transfer, download the release asset `opensprite-step600-models.zip` on another machine and run `python3 fetch_models.py --archive /path/to/opensprite-step600-models.zip` on the lab machine. [Model hashes](policy/models.sha256) · [Model interface and joint order](policy/deployment.json)

## Build and replay recorded feedback

The Jetson needs a C++17 toolchain, CMake, Python 3.10+ with NumPy, curl, and GPU-enabled Linux aarch64 ONNX Runtime 1.23.2 with matching headers, CUDA and cuDNN. The prepared lab unit supplies the KCAN driver, CPU-frequency lease service, Xbox and sensor devices. Select a Python environment with `SPRITE_PYTHON` if the system Python lacks NumPy. Use the same environment for preparation and commissioning.

```bash
cat /etc/nv_tegra_release
dpkg-query -W 'libcudnn*' 'cuda-cudart*'
find /home/tony /opt /usr/local -name libonnxruntime_providers_cuda.so -print 2>/dev/null
```

From `runtime/`, point these paths at the actual GPU installation. The core library and the CUDA and shared provider libraries must be in the same directory. The first command sequence builds the native executables and runs file-only replay without opening robot devices.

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

Check that `passed` is true in `gpu-admission.json`. The short profile checks that matrix and attention operators ran on CUDA. The unprofiled pass compares 24,893 joint actions from 803 recorded frames, requires maximum absolute raw-action error at most 0.001 and allows zero missed 20 ms deadlines. The on-robot controller separately measures feedback-to-target time under CAN and IMU load.

## Qualify the build and test the Xbox controller

Keep the checkout at the same path. With the robot supported, drives disabled and Xbox connected, run the disabled feedback trial and the injected deadline-fault check. Both commands below use OpenIMU CAN FD by default. For SPI, pass `--imu-backend spi` consistently in all phases.

```bash
bash xbox.sh --qualify
bash xbox.sh --check-cache
```

After both checks pass, the onsite operator can run `bash xbox.sh` with fall support and the motor cutoff accessible. Enter `XBOX300` at the prompt. After stationary IMU calibration, 20 seconds of standing and `XBOX_WINDOW_OPEN`, center the sticks, release LT, then hold LT. The left stick controls planar velocity and the right stick controls yaw rate. Releasing LT ramps commanded velocity to zero. Release LB and RB once, then hold both for three seconds to request disable. Confirm all 31 drives report disabled. Reports are saved under `build/jetson-orin-nano/`.

## Runtime source and policy contract

The native control, feedback, protection, driver and commissioning sources and robot-specific calibration come from MacMimic revision `a8ca0bfb685df4071aaafe864da0915ca70b5b75`. This checkout includes the CoLA heading and history adapter, CUDA session, replay gate and model fingerprints directly in the runtime. The existing lab hostname, commissioning lock, KCAN identity and CPU-frequency checks still apply to the calibrated robot. [MacMimic at the imported revision](https://github.com/TonyInvent/MacMimic/tree/a8ca0bfb685df4071aaafe864da0915ca70b5b75) · [Runtime license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [ICM driver license](native/third_party/tdk_icm45686/LICENSE)

The FP32 actor accepts `hardware_input[1,998]`: ten frames of proprioception, a four-value local steering command and four sampler uniforms. Its normalized `raw_action[1,31]` passes through the existing 100-tick startup blend, action affine, joint limits and impedance controller. The native actor and controller run in separate processes.
