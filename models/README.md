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
and keyword arguments `dt`, `visual`, and `asset_base`. Use `visual=False`
for physics-only runs. By default the presets read from the local
`uav_presets/models` directory. To host the models on GitHub, upload that
directory with its subfolders and pass its raw URL to the factory.

```python
base = (
    "https://raw.githubusercontent.com/fbartelt/robotics-experiments/"
    "refs/heads/main/models/uav_presets/models"
)
uav = create_omnicopter(name="omni", asset_base=base)
```

The scene embeds compressed meshes, MTL data, and textures. The supplied UAV
subclass loads them through the same Uaibot rigid-object playback used by the
original demo. A modern browser with gzip decompression support and access to
Uaibot's normal viewer CDNs is required.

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

The OBJ files use meters and body z-up. Each folder contains a body OBJ,
separate propeller OBJs, an MTL, and any images used by that MTL. Import
`body.obj` and the relevant rotor OBJs with their MTL in a mesh editor. Apply
each rotor's `mesh_pose` from `preset.json` to assemble the model. The factory
handles those transforms automatically.

- **Crazyflie:** the original six fixed visual parts share one body file.
  The four propellers use the Menagerie material colors and keep their own
  hubs. The Menagerie visual hubs and the Gym physics positions differ.
- **x500:** full source triangles for the frame, landing gear, flight controller,
  motor housings and spinning assemblies. The carbon-fiber texture and the
  three manufacturer decal planes come from the source. Each propeller and
  motor bell share the source rotor-link pivot. The fixed motor parts are
  in the body.
- **Omnicopter:** full original STL, including the small parts of the central
  assembly and the motor and frame hardware. The SDF's body scale and offset
  are baked in. The Iris propellers use the SDF's scale and each link's
  orientation. Their visual pivots are fitted to the eight circular shaft
  end caps in the STL, with 1 mm of seating along the shaft. These visual
  origins differ from the nominal SDF dynamics origins by about 26 to 51 mm.
  Dynamics continue to use the original rotor positions. The body and
  propellers use the SDF's Gazebo DarkGrey and Blue materials, translated
  to MTL. This model depicts the published simulation assembly. It does
  not add separate circuit boards or cabling absent from its CAD mesh.

The factory adds the body first to `uav.list_model_3d`, followed by one
independently placed rotor mesh per actuator in order. The local +z axis
of each rotor mesh is its spin axis. Propellers are static relative to the
body during the current playback.

## Sources and asset notices

- Crazyflie visuals come from the [MuJoCo Menagerie Crazyflie 2 model](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/bitcraze_crazyflie_2).
  Dynamics use [Gym-PyBullet-Drones CF2X](https://github.com/learnsyslab/gym-pybullet-drones/blob/781e4340fd1a83d643ae8f874b9ec0172d0a99d3/gym_pybullet_drones/assets/cf2x.urdf).
- X500 comes from PX4's [x500 base and meshes](https://github.com/PX4/PX4-gazebo-models/tree/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500_base)
  and [x500 motor configuration](https://github.com/PX4/PX4-gazebo-models/blob/e5997f455e33ec071c7c677fc59a65781de496a4/models/x500/model.sdf).
- The Omnicopter comes from the [PX4 Gazebo Classic Omnicopter](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/ab7dbc572b4519238f8263ef4a288e6eb80a6076/models/omnicopter)
  and its matching [Iris propeller assets](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/ab7dbc572b4519238f8263ef4a288e6eb80a6076/models/iris/meshes).
  Upstream credits Jaeyoung Lim for this model. The upstream package metadata
  declares BSD. A separate license notice for these mesh files was not found.
  The named [Gazebo Classic materials](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/media/materials/scripts/gazebo.material)
  supply the diffuse and specular values.

The available upstream notices are in `uav_presets/models/licenses`.
