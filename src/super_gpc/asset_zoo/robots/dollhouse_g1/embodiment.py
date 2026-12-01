"""Build the nominal training embodiment from the pinned Dollhouse XML."""

import re
import xml.etree.ElementTree as ET

from . import parameters as G1

VELOCITY_LIMIT_KEY = "dhr.miniverse.actuator_velocity_limit."


def training_xml(timestep: float, velocity_limit: float | None = None):
  source = G1.mjcf_path()
  G1.verify_asset()
  tree = ET.parse(source)
  root = tree.getroot()
  option = root.find("option")
  if option is None:
    option = ET.Element("option")
    root.insert(1, option)
  option.attrib.update(
    timestep=repr(timestep),
    integrator="implicitfast",
    cone="pyramidal",
    iterations="10",
    ls_iterations="20",
  )
  for joint in root.iter("joint"):
    name = joint.get("name")
    if name in G1.ACTUATION:
      joint.set("armature", repr(G1.ACTUATION[name].armature))
  foot = re.compile(G1.FOOT_GEOMS)
  for geom in root.iter("geom"):
    name = geom.get("name") or ""
    if foot.match(name):
      geom.attrib.update(
        friction=repr(G1.NOMINAL_FOOT_FRICTION),
        priority="1",
        condim="3",
        solref=f"{G1.FOOT_SOLREF_TIMECONST} {G1.FOOT_SOLREF_DAMPRATIO}",
      )
    elif re.match(r".*_collision", name):  # MJLab CollisionCfg prefix-match semantics
      geom.set("condim", "1")
  actuators = root.find("actuator")
  assert actuators is not None
  names = []
  for act in actuators:
    a = G1.ACTUATION[act.get("joint")]
    act.attrib.update(
      kp=repr(a.kp),
      kv=repr(a.kd),
      forcerange=f"{-a.effort_limit} {a.effort_limit}",
      forcelimited="true",
      ctrlrange="-1000000 1000000",
      ctrllimited="false",
    )
    names.append(act.get("name"))
  if velocity_limit is not None:
    custom = root.find("custom")
    if custom is None:
      custom = ET.SubElement(root, "custom")
    for n in names:
      ET.SubElement(custom, "numeric", name=VELOCITY_LIMIT_KEY + n, data=repr(velocity_limit))
  return tree, names
