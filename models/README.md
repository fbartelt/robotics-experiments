# Uaibot UAV presets

Extract the ZIP and run the demo with an environment that has Uaibot's UAV
Python API and the corresponding C++ dynamics bindings installed.

```sh
python test_uav_models.py crazyflie
python test_uav_models.py x500
python test_uav_models.py omnicopter
```

Each call runs 1.5 seconds of kinematic and dynamic motion side by side.
Open the generated HTML in a browser. The kinematic vehicle starts at negative
world y and the dynamic vehicle at positive world y. Both receive the same
forward velocity command for one second, followed by a stop. The dynamic
vehicle starts with zero actuator output, so motor lag can cause an initial
drop. Use `--headless` to print displacement without generating HTML.

```python
from uav_presets import create_crazyflie, create_omnicopter, create_x500

uav = create_omnicopter(name="omni", dt=0.01)
state = uav.step([0.15, 0, 0, 0, 0, 0])
```

Each factory returns a Uaibot `UAV` and accepts an initial `htm`, a `name`,
and keyword arguments `dt` and `visual`. Use `visual=False` for physics-only
runs. Keep the `uav_presets/models` directory with the module. The demo embeds
the mesh bytes in the scene. Uaibot's normal browser libraries still load
from their CDNs.

## Model mapping

| Preset | Physics source | Configured plant |
| --- | --- | --- |
| Crazyflie 2.x (X) | Gym-PyBullet-Drones CF2X URDF | 0.027 kg, four positive-thrust inputs capped at about 0.149 N each, no actuator lag in the source model, `ThrustVectoring` |
| PX4 x500 | PX4 Gazebo x500 and x500_base SDFs | 2.0643 kg including the four rotor links, four positive-thrust inputs capped at 8.54858 N each, `ThrustVectoring` |
| PX4 Omnicopter | PX4 Gazebo Classic Omnicopter SDF | 1.555 kg including the rotor and IMU links, eight reversible inputs capped at ±30.3676 N each, `WrenchProjection` |

All thrust commands are in newtons. Each rotor column uses its force direction,
moment arm, and signed reaction-moment coefficient. PX4 link inertias are
combined about the aggregate center of mass using the parallel-axis theorem.
The two PX4 models use a single 18.75 ms first-order thrust time constant,
the mean of the source's 12.5/25 ms rise and fall constants for rotor speed.
The source simulators include rotor-speed-dependent aerodynamic effects.
Those effects are omitted here, and lumped body drag is set to zero.
These are ports of simulation parameters.

## Meshes and future rotor animation

The OBJ files use meters, body z-up and vertex colors. The PX4 meshes were
simplified for the browser. X500 surface colors were baked to vertices and
the small decal planes were omitted. The Omnicopter STL scale and visual
offset are baked into its body OBJ.

`body.obj` uses the vehicle origin. Every rotor OBJ uses a local pivot with
local +z as its spin axis. The PX4 presets reuse the appropriate CW or CCW
asset per rotor. Crazyflie has four individually split propeller meshes.
The per-rotor `mesh_pose` in each `preset.json` is the transform from rotor
mesh frame to body frame. The factory puts the body first in
`uav.list_model_3d`, followed by one independently placed rotor instance per
actuator in order. The Crazyflie Menagerie mesh and Gym physics have different
hub locations. The factory keeps visual pivots at the pictured hubs and
uses the source physics positions for the wrench map. Propellers are static
relative to the body in the current playback.

## Sources and asset notices

- Crazyflie visuals come from the [MuJoCo Menagerie Crazyflie 2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/bitcraze_crazyflie_2).
  Dynamics use [Gym-PyBullet-Drones CF2X](https://github.com/learnsyslab/gym-pybullet-drones/blob/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones/assets/cf2x.urdf).
- X500 comes from PX4's [x500 base and meshes](https://github.com/PX4/PX4-gazebo-models/tree/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500_base)
  and [x500 motor configuration](https://github.com/PX4/PX4-gazebo-models/blob/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500/model.sdf).
- The Omnicopter comes from the [PX4 Gazebo Classic Omnicopter](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/ab7dbc572b4519238f8263ef4a288e6eb80a6076/models/omnicopter)
  and its matching [Iris propeller assets](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/ab7dbc572b4519238f8263ef4a288e6eb80a6076/models/iris/meshes).
  Upstream credits Jaeyoung Lim for this model. The upstream package metadata
  declares BSD. A separate license notice for these mesh files was not found.

The available upstream notices are in `uav_presets/models/licenses`.
