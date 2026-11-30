"""Uaibot UAV presets with separate, bundled body and rotor meshes."""

from base64 import b64encode
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from uaibot import MeshMaterial, Model3D, UAV

__all__ = ["create_crazyflie", "create_x500", "create_omnicopter"]

_MODELS = Path(__file__).resolve().parent / "models"


@lru_cache(maxsize=None)
def _obj_data_uri(path):
    return "data:text/plain;base64," + b64encode(path.read_bytes()).decode("ascii")


class _BundledOBJ(Model3D):
    """Emit an ordinary Uaibot OBJ with its mesh data embedded in the scene."""

    def __init__(self, path, htm=None):
        self._asset_path = path
        super().__init__(
            url=path.as_uri(),
            htm=np.eye(4) if htm is None else htm,
            mesh_material=MeshMaterial(color="white", metalness=0., roughness=.65),
        )

    def gen_code(self, name, port):
        material = self.mesh_material.gen_code(name, port=port)
        matrix = json.dumps(np.asarray(self.htm).ravel().tolist())
        url = json.dumps(_obj_data_uri(self._asset_path))
        return (
            material
            + f"material_{name}.vertexColors = true;\n"
            + f"const htm_{name} = new Matrix4().set(...{matrix});\n"
            + f"const object3d_{name} = {{url: {url}, scale: 1, "
              f"matrix: htm_{name}, type: 'obj', mesh_material: material_{name}}};\n"
        )


def _create(preset, htm, name, dt, visual):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    # Import lazily so a missing native binding produces a clear import error.
    import uaibot_cpp_bind as cpp

    folder = _MODELS / preset
    with (folder / "preset.json").open(encoding="utf-8") as source:
        data = json.load(source)

    p = cpp.UAVParameters()
    p.dt = dt
    p.mass = data["mass"]
    p.inertia_at_cg_body = data["inertia"]
    p.velocity_control = getattr(cpp.UAVVelocityControl, data["control"])
    # Source rotor-speed-dependent aerodynamics have no direct equivalent in
    # Uaibot's lumped body drag. Avoid carrying over the generic UAV defaults.
    p.linear_drag_body_at_reference_density = np.zeros(6)
    p.quadratic_drag_body_at_reference_density = np.zeros(6)

    rotors, lower, upper, lag = [], [], [], []
    visuals = [_BundledOBJ(folder / "body.obj")] if visual else []
    for spec in data["rotors"]:
        rotor = cpp.UAVRotor()
        rotor.position_body = spec["position_body"]
        rotor.thrust_axis_body = spec["thrust_axis_body"]
        rotor.reaction_moment_per_newton = spec["reaction_moment_per_newton"]
        rotors.append(rotor)
        lower.append(spec["thrust_min"])
        upper.append(spec["thrust_max"])
        lag.append(spec["time_constant"])
        if visual:
            visuals.append(_BundledOBJ(folder / spec["mesh"], spec["mesh_pose"]))

    p.actuation_matrix_body = cpp.uav_rotor_allocation_matrix(rotors)
    p.actuator_min = lower
    p.actuator_max = upper
    p.actuator_time_constants = lag
    return UAV(name=name, htm=htm, list_model_3d=visuals, parameters=p)


def create_crazyflie(htm=None, name="", *, dt=0.01, visual=True):
    """Create a Crazyflie 2.x in X configuration with the Gym-PyBullet physics."""
    return _create("crazyflie", htm, name, dt, visual)


def create_x500(htm=None, name="", *, dt=0.01, visual=True):
    """Create the four-rotor PX4 Gazebo x500 simulation model."""
    return _create("x500", htm, name, dt, visual)


def create_omnicopter(htm=None, name="", *, dt=0.01, visual=True):
    """Create the PX4 Gazebo Classic Omnicopter with reversible thrust."""
    return _create("omnicopter", htm, name, dt, visual)
