"""Install the pinned OpenSprite model assets, optionally from an offline ZIP."""

import argparse
import fcntl
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent
RELEASE_URL = (
  "https://github.com/TonyInvent/mac-gpc/releases/download/"
  "opensprite-swing4-50-jetson-orin-nano/opensprite-swing4-50-models.zip"
)
ARCHIVE_SHA256 = "a1cd52b3faddb46adc18070f40be82bd712e067e95c43fea67d887e188a58eb3"


def digest(path):
  result = hashlib.sha256()
  with path.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
      result.update(block)
  return result.hexdigest()


def verify(directory, entries):
  for expected, name in entries:
    if digest(directory / name) != expected:
      raise ValueError(f"Model checksum mismatch: {name}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--archive", type=Path, help="use an already downloaded release asset")
  args = parser.parse_args()
  entries = [
    row.split(maxsplit=1) for row in (RUNTIME / "policy/models.sha256").read_text().splitlines()
  ]
  base = RUNTIME / "models"
  target = base / "swing4-50"
  base.mkdir(exist_ok=True)
  with (base / ".install.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not target.exists():
      with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp)
        archive = args.archive
        if archive is None:
          archive = stage / "download.zip"
          subprocess.run(
            ["curl", "-fL", "--retry", "3", "-o", str(archive), RELEASE_URL], check=True
          )
        if digest(archive) != ARCHIVE_SHA256:
          raise ValueError("Release archive SHA-256 mismatch")
        extracted = stage / "swing4-50"
        with zipfile.ZipFile(archive) as bundle:
          for _, name in entries:
            dest = extracted / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as source, dest.open("xb") as sink:
              shutil.copyfileobj(source, sink)
        verify(extracted, entries)
        extracted.rename(target)
    else:
      verify(target, entries)
  print(f"Verified {target}")


if __name__ == "__main__":
  main()
