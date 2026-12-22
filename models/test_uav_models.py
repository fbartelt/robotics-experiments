"""Run a short kinematic and dynamic translation for one UAV preset."""

import argparse
from pathlib import Path

import numpy as np
from uaibot import Simulation

from uaibot.robot._create_uavs import create_crazyflie, create_omnicopter, create_x500

class Aux:
    def __init__(self, model):
        self.model = model
        self.headless = False

default_model = "crazyflie"

def main():
    # parser = argparse.ArgumentParser(description=__doc__)
    factories = {
        "crazyflie": create_crazyflie,
        "x500": create_x500,
        "omnicopter": create_omnicopter,
    }
    # parser.add_argument("model", choices=factories, nargs="?", default="crazyflie")
    # parser.add_argument("--headless", action="store_true", help="Skip HTML generation")
    # args = parser.parse_args()
    args = Aux(default_model)

    dt = 0.01
    size = 0.15 if args.model == "crazyflie" else 0.55
    height, spacing = 0.75 * size, 1.5 * size
    k0, d0 = np.eye(4), np.eye(4)
    k0[:3, 3] = [0., -spacing / 2, height]
    d0[:3, 3] = [0., spacing / 2, height]
    create = factories[args.model]
    kinematic = create(k0, name="kinematic", dt=dt, visual=not args.headless)
    dynamic = create(d0, name="dynamic", dt=dt, visual=not args.headless)

    pose = k0.copy()
    for i in range(1, 151):
        # Translate along world x for one second, then request a stop.
        vx = 0.7 * size if i <= 100 else 0.
        pose[0, 3] += dt * vx
        kinematic.add_ani_frame(i * dt, pose)
        dynamic.step([vx, 0., 0., 0., 0., 0.])

    k_delta = np.asarray(kinematic.htm)[:3, 3] - k0[:3, 3]
    d_delta = np.asarray(dynamic.htm)[:3, 3] - d0[:3, 3]
    if not np.isfinite(d_delta).all() or d_delta[0] < 0.25 * k_delta[0]:
        raise RuntimeError("The dynamic model did not advance as expected.")
    print(f"Kinematic displacement (m): {k_delta.round(4)}")
    print(f"Dynamic displacement (m):   {d_delta.round(4)}")

    if not args.headless:
        scene = Simulation(
            [kinematic, dynamic], show_world_frame=False, show_grid=False,
            camera_start_pose=[2.6 * size, -3.6 * size, 2.6 * size,
                               0.35 * size, 0., height, 1.45],
        )
        html = Path(f"{args.model}_test.html")
        html.write_text(scene.gen_code(), encoding="utf-8")
        print(f"Open {html.resolve()} in a browser. Kinematic: negative y. Dynamic: positive y.")


if __name__ == "__main__":
    main()
