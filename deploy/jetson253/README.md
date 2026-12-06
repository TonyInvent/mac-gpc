# OpenSprite CoLA joystick on Jetson 253

This package contains the complete FP32 joystick policy from OpenSprite Stage 3 iteration 600. The four CoLA token decisions and the frozen Stage 1 action decoder run in one ONNX graph. The native actor requests ONNX Runtime's CUDA execution provider on device 0 with TF32 disabled. MacMimic supplies the Xbox, IMU, serial-joint, impedance and protected CAN paths. The target is the same calibrated Jetson 253 and 31-joint OpenSprite used for the MacMimic Xbox trial.

## Get the deployment archive on Jetson 253

The deployment archive is `opensprite-cola-600-jetson253.zip` (203,907,325 bytes). It includes the trained model, the native runtime patch and the recorded inputs for the file-only check. The lab's existing MacMimic commissioning build supplies the hardware binaries.

Check the [project releases](https://github.com/TonyInvent/mac-gpc/releases) for the tag `opensprite-jetson253-step600-v1`. If listed, download the named ZIP asset. If it is absent, copy the same ZIP directly from the training Mac, where it is stored at `runs/opensprite-stage3-joystick/lab/opensprite-cola-600-jetson253.zip`. The green Code download and GitHub's generated source ZIP contain repository source only.

From a writable directory containing the deployment ZIP on 253, verify and extract it in Bash. Keep the extracted directory for qualification and the trial.

```bash
echo '1f3d01c97bdc48b0c85b0ecbe8ff1b612c10f70bf941947d36d82b919c6897ae  opensprite-cola-600-jetson253.zip' | sha256sum --check -
unzip -q opensprite-cola-600-jetson253.zip
cd opensprite-cola-600-jetson253
sha256sum --check SHA256SUMS
```

The M4 Pro completed simulation and numerical parity checks. GPU latency, live feedback timing and powered walking with this policy still require measurement on 253. Record the GPU replay report and the disabled/fault commissioning results before the onsite operator starts a powered run. [Mac parity measurements](mac-validation.json) · [Simulated Xbox tracking](xbox-simulation.json) · [Model interface and joint order](deployment.json)

## Start in the lab

Extract the zip into a writable directory on 253 and enter the extracted directory. Identify the checkout that contains the existing, working MacMimic commissioning build. The following first command runs without opening robot devices.

```bash
bash prepare.sh /path/to/your/MacMimic
```

The package includes the required MacMimic sources, hardware calibration, bound hardware contract and recorded feedback from revision `a8ca0bfb685df4071aaafe864da0915ca70b5b75`. Preparation builds the new actor in a separate directory, verifies the original build's `trial.sha256`, and copies its CAN controller and IMU binaries. If the verified build is elsewhere, set `SPRITE_STOCK_BUILD` to the directory containing `trial.sha256`. The default Python for commissioning is `/home/tony/open_sprite_runtime/.venv/bin/python`. Set `SPRITE_PYTHON` if that environment moved. Keep the prepared directory at the same absolute path for subsequent launches.

**GPU dependency.** The package includes the model and adapter source. Jetson supplies a Linux aarch64 ONNX Runtime 1.23.2 shared library built with CUDA, matching C++ headers, CUDA and cuDNN. The original CPU installation alone cannot load the CUDA provider. Check the installed stack before choosing a build.

```bash
cat /etc/nv_tegra_release
dpkg-query -W 'nvidia-jetpack' 'libcudnn*' 'cuda-cudart*'
find /home/tony /opt /usr/local -name libonnxruntime_providers_cuda.so -print 2>/dev/null
```

If a matching GPU build exists, point to its **core library** and headers. Its CUDA and shared provider libraries must be in the same directory as the core library.

```bash
export SPRITE_ORT_LIBRARY=/path/to/gpu-ort/lib/libonnxruntime.so.1.23.2
export SPRITE_ORT_INCLUDE=/path/to/ort-1.23.2/include
bash prepare.sh /path/to/your/MacMimic
```

If only the original CPU build is installed, use a separate prefix for the GPU build. The following source-build example targets Jetson Orin (SM 87) with the JetPack CUDA toolkit, cuDNN development headers and the ORT build prerequisites installed. Build time and storage depend on the target. Adjust CUDA/cuDNN paths to match the preceding inventory. Keep the working robot Python environment available for commissioning.

```bash
git clone --recursive --depth 1 --branch v1.23.2 https://github.com/microsoft/onnxruntime.git "$HOME/ort-1.23.2-gpc"
ort_src="$HOME/ort-1.23.2-gpc"
(cd "$ort_src" && ./build.sh --config Release --build_shared_lib --parallel 2 --skip_tests \
  --use_cuda --cuda_home /usr/local/cuda --cudnn_home /usr/lib/aarch64-linux-gnu \
  --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES=87)
export SPRITE_ORT_INCLUDE="$ort_src/include/onnxruntime/core/session"
export SPRITE_ORT_LIBRARY="$ort_src/build/Linux/Release/libonnxruntime.so.1.23.2"
bash prepare.sh /path/to/your/MacMimic
```

CUDA and cuDNN versions must match the GPU build. The file-only phase checks shared-library dependencies, actual matrix-kernel placement, numerical output and latency. [ONNX Runtime CUDA provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) · [Upstream Jetson build instructions](https://onnxruntime.ai/docs/build/eps.html)

## Read the file-only result

Open `MacMimic/sim2real/build/jetson253/gpu-admission.json`. The eight-frame profile identifies the execution provider of every executed matrix/attention operator. The second pass disables profiling and replays 803 recorded frames at 50 Hz using the actor's own previous outputs. It compares all 24,893 raw joint actions against the packaged Mac reference. A passing result requires CUDA placement of the matrix work, maximum absolute raw error at most 0.001, finite targets throughout and zero missed 20 ms replay deadlines. Read both `inference_ms.p99` and `finish_lateness_ms.max`. Shape and indexing operations may be placed on CPU. The on-robot controller separately measures feedback-to-target deadlines under real CAN and IMU load.

## Run the supported Xbox trial

With the robot supported, drives disabled and the Xbox connected, use the same hardware setup as the working MacMimic trial. The default IMU is OpenIMU CAN FD. For SPI, pass `--imu-backend spi` consistently to all three commands.

```bash
bash xbox.sh --qualify
bash xbox.sh --check-cache
bash xbox.sh
```

Qualification runs a disabled feedback trial and an injected deadline fault for this model, runtime, controller and IMU. The last command starts the interactive operator prompt. With fall support in place and the motor cutoff accessible, type `XBOX300` to authorize the supported powered trial. The runtime starts with stationary IMU calibration and 20 seconds of standing. After `XBOX_WINDOW_OPEN`, center the sticks, release LT, then hold LT and use the left stick to translate and right-stick X to turn. Releasing LT ramps the velocity command to zero. The right stick integrates yaw rate into a held heading. The existing command limits are +0.70/−0.50 m/s longitudinal, ±0.50 m/s lateral and ±0.70 rad/s yaw. Release both bumpers once, then hold LB and RB together for three seconds to request disable of all 31 drives. Look for the individual disable confirmations. [Pinned MacMimic operator guide](https://github.com/TonyInvent/MacMimic/blob/a8ca0bfb685df4071aaafe864da0915ca70b5b75/sim2real/README.md)

## Export and evidence

`deployment.json` records the model hash, checkpoint hash, joint order, action affine, gains, policy period and interface. The fixed FP32 input is `hardware_input[1,998]`. It contains ten frames of relative positions, velocities, previous raw actions, body gyro and projected gravity in term-major order, then local planar velocity, cosine/sine of heading error and four categorical sampler uniforms. The output `raw_action[1,31]` is normalized. MacMimic applies the affine once, blends from measured position for 100 ticks and applies its joint limits and impedance controller. The source hardware contract's separate stock ONNX remains in the source archive for MacMimic bundle identity verification. The active model is the top-level `policy.onnx`.

`mac-validation.json` compares the exported hardware actor against the published step-600 simulator actor on the same 700 feedback samples and sampler draws. The hardware export drives the simulated joints at every tick, including startup. `xbox-simulation.json` contains a separate closed-loop run with MacMimic's native stick limits and slew rates. Both runs use MuJoCo on the Mac. `replay-actions.f32` is the full little-endian float32 native-replay reference. `reference-vectors.npz` contains 17 fixed input/output pairs for diagnosing differences independently of feedback history.

The replay and protected-IPC translation units were cross-compiled for Linux aarch64 using the official v1.23.2 C++ headers. The first GPU timing report, disabled commissioning evidence and powered trial belong to the lab unit. This package was prepared and validated locally on the M4 Pro. Source and license notices for MacMimic are included in `macmimic-253-source.tar`.
