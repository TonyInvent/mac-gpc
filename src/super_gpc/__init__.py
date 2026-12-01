# Modified for the mac-gpc Apple Silicon port.
"""Stage 1 tracker training for the Dollhouse G1 on MJLab."""

# Import MJLab first: it loads ``mjlab.tasks`` plugins (including this package's
# tasks) on import, which must not run while one of our modules is half-built.
from importlib.util import find_spec

if find_spec("mjlab") is not None:
  import mjlab  # noqa: F401
