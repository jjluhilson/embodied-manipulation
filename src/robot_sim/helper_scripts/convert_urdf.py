"""
One-off conversion: URDF -> native MJCF.

Your original URDF is never modified - it's read-only here. MuJoCo's
URDF importer doesn't understand ROS's package:// mesh URIs, so this
script resolves them (via rospkg, the same lookup RViz/robot_state_publisher
use internally) into a temporary copy, and loads that instead.

Needs: pip install rospkg   (works standalone, doesn't need rospy)
Must be run from a shell where ROS has been sourced (so rospkg can find
your catkin package) - this already happens automatically via .bashrc
in this container.

Run this once (and again any time you edit the URDF itself). The output
is a plain XML file you'll hand-edit afterwards to add actuators etc. -
see the checklist in chat for what to add/check.
"""

import re
import tempfile

import mujoco
import rospkg

URDF_PATH = "/root/ros_ws/src/robot_controller/urdf/henry.urdf"
OUTPUT_PATH = "/root/ros_ws/src/robot_sim/henry.xml"


def resolve_package_uris(urdf_text: str) -> str:
    """Replace every package://<pkg>/... with an absolute filesystem path."""
    rospack = rospkg.RosPack()
    pattern = re.compile(r"package://([^/]+)/")

    def replace(match):
        pkg_name = match.group(1)
        pkg_path = rospack.get_path(pkg_name)  # raises rospkg.ResourceNotFound if not found
        return pkg_path + "/"

    return pattern.sub(replace, urdf_text)


with open(URDF_PATH, "r") as f:
    original_urdf = f.read()

resolved_urdf = resolve_package_uris(original_urdf)

with tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False) as tmp:
    tmp.write(resolved_urdf)
    resolved_path = tmp.name

model = mujoco.MjModel.from_xml_path(resolved_path)
mujoco.mj_saveLastXML(OUTPUT_PATH, model)

print(f"Original URDF (untouched): {URDF_PATH}")
print(f"Converted -> {OUTPUT_PATH}")
print(f"Bodies: {model.nbody}, Joints: {model.njnt}, DOFs: {model.nv}")
print("Joint names found:", [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)])
