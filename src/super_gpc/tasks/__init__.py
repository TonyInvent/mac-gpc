# Modified for the mac-gpc Apple Silicon port.
"""MJLab task plugin: importing this package registers the project tasks."""

from importlib.util import find_spec

if find_spec("mjlab") is not None:
  from mjlab.utils.lab_api.tasks.importer import import_packages

  import_packages(__name__, ["utils", ".mdp", ".rl"])
