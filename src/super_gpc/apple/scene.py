"""Native CPU MuJoCo training embodiment on a ground plane."""

import xml.etree.ElementTree as ET

import mujoco

from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.asset_zoo.robots.dollhouse_g1.embodiment import training_xml


def nominal_model(*, discard_visual=False):
  tree, _ = training_xml(0.005)
  root = tree.getroot()
  compiler = root.find("compiler")
  if discard_visual:
    compiler.set("discardvisual", "true")
  compiler.set("meshdir", str(G1.mjcf_path().parent / compiler.get("meshdir", "")))
  spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
  model = spec.compile()
  joints = tuple(model.joint(int(j)).name for j in model.actuator_trnid[:, 0])
  if joints != G1.ACTION_JOINT_NAMES:
    raise ValueError("actuator order differs from the G1 contract")
  return model
