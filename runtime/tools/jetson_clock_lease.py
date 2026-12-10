"""Hold the lab 25 W clock profile for the lifetime of a controller or replay."""

import re
import subprocess
import time
import uuid
from pathlib import Path

PROFILE = {"power_mode": "25W", "cpu_khz": 1344000, "gpu_hz": 918000000, "emc_hz": 3199000000}
TOOL = "/usr/bin/jetson_clocks"


def controls(text):
  """Keep configured limits and idle state, ignoring instantaneous frequency and fan PWM."""
  return [
    re.sub(r" CurrentFreq=\d+", "", line).strip()
    for line in text.splitlines()
    if re.match(r"^(cpu\d+:|GPU |EMC |Online CPUs:|Active GPU TPCs:|NV Power Mode:)", line)
  ]


def verify_active(text):
  lines = controls(text)
  if "NV Power Mode: 25W" not in lines:
    raise RuntimeError("Select the 25 W power mode before starting.")
  for i in range(6):
    cpu = next((s for s in lines if s.startswith(f"cpu{i}:")), "")
    if not all(
      s in cpu.split() for s in ("Online=1", "MinFreq=1344000", "MaxFreq=1344000", "WFI=0", "c7=0")
    ):
      raise RuntimeError(f"CPU {i} did not enter the qualified clock profile")
  gpu = next((s for s in text.splitlines() if s.startswith("GPU ")), "")
  emc = next((s for s in text.splitlines() if s.startswith("EMC ")), "")
  if not {"MinFreq=918000000", "MaxFreq=918000000", "CurrentFreq=918000000"} <= set(gpu.split()):
    raise RuntimeError("GPU did not enter the qualified 918 MHz profile")
  if not {"MaxFreq=3199000000", "CurrentFreq=3199000000", "FreqOverride=1"} <= set(emc.split()):
    raise RuntimeError("EMC did not enter the qualified 3.199 GHz profile")


class JetsonClockLease:
  """Systemd owns clock restoration. The actor inherits only the pipe's writing end."""

  def __init__(self, directory):
    mode = subprocess.check_output(["/usr/sbin/nvpmodel", "-q"], text=True)
    if "NV Power Mode: 25W" not in mode.splitlines():
      raise RuntimeError("Select the 25 W power mode before starting.")
    unit = f"opensprite-clocks-{uuid.uuid4().hex}"
    self.saved = f"/run/{unit}/clocks"
    self.log = Path(directory) / "jetson-clocks.log"
    # A regular file keeps shutdown evidence available if the client is killed.
    with self.log.open("x") as log:
      self.process = subprocess.Popen(
        [
          "sudo",
          "-n",
          "/usr/bin/systemd-run",
          "--quiet",
          "--wait",
          "--collect",
          "--pipe",
          "--unit",
          "opensprite-gpc-25w",
          "-p",
          f"RuntimeDirectory={unit}",
          "-p",
          "RuntimeDirectoryMode=0700",
          "-p",
          "RuntimeDirectoryPreserve=yes",
          "-p",
          f"ExecStartPre={TOOL} --show",
          "-p",
          f"ExecStartPre={TOOL} --store {self.saved}",
          "-p",
          f"ExecStartPre={TOOL}",
          "-p",
          f"ExecStartPre={TOOL} --show",
          "-p",
          f"ExecStopPost={TOOL} --restore {self.saved}",
          "-p",
          f"ExecStopPost={TOOL} --show",
          "/bin/cat",
        ],
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=log,
      )
    try:
      self.process.stdin.write(b"CLOCKS_READY\n")
      self.process.stdin.flush()
      deadline = time.monotonic() + 30
      while "CLOCKS_READY" not in self.log.read_text().splitlines():
        self.check()
        if time.monotonic() >= deadline:
          raise RuntimeError(f"Clock activation timed out. See {self.log}")
        time.sleep(0.05)
      before, active = self.snapshots()
      verify_active(active)
      self.before = controls(before)
      self.acquired = dict(status="acquired", profile=PROFILE, active=controls(active))
    except BaseException:
      self.process.stdin.close()
      self.process.wait(timeout=30)
      raise

  def snapshots(self):
    return self.log.read_text().split("SOC family:")[1:]

  def fileno(self):
    return self.process.stdin.fileno()

  def check(self):
    if self.process.poll() is not None:
      raise RuntimeError(f"Clock service exited. See {self.log}")

  def close(self, release=True):
    self.process.stdin.close()
    if not release:
      return dict(status="retained_by_actor_until_exit")
    try:
      rc = self.process.wait(timeout=30)
    except subprocess.TimeoutExpired as exc:
      raise RuntimeError(f"Clock restoration timed out. See {self.log}") from exc
    snapshots = self.snapshots()
    if rc or len(snapshots) != 3 or controls(snapshots[-1]) != self.before:
      raise RuntimeError(f"Clock restoration failed. See {self.log} and {self.saved}")
    return dict(status="restored", restored=controls(snapshots[-1]))
