"""Show the RDD UDP warning panel and a simulated rear car braking together."""

import argparse
import json
import socket
from time import perf_counter_ns

import cv2
import mujoco
import numpy as np


WIDTH, HEIGHT = 960, 480
CRUISE = 80 / 3.6
TARGET = 0.0
BRAKE_ACCELERATION = 16.0
ROAD_LOOP = 240
WARNING_TYPE = "road_debris_warning"


def scene_xml():
    markings = "\n".join(
        f'<geom type="box" pos="{x} 0 0.008" size="2.0 0.055 0.008" rgba=".88 .9 .9 1"/>'
        for x in range(-120, 420, 12)
    )
    posts = "\n".join(
        f'<geom type="box" pos="{x} {y} 0.25" size=".06 .06 .25" rgba=".72 .75 .76 1"/>'
        for x in range(-120, 420, 8) for y in (-4.05, 4.05)
    )
    wheels = "\n".join(
        f'<geom type="cylinder" pos="{x} {y} .31" size=".30 .10" euler="90 0 0" rgba=".045 .05 .06 1" mass="0"/>'
        for x in (-1.27, 1.28) for y in (-.86, .86)
    )
    return f"""
    <mujoco model="RDD rear vehicle">
      <option timestep="0.01" gravity="0 0 0"/>
      <visual>
        <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
        <map znear=".00025" zfar=".7"/>
        <headlight ambient=".38 .4 .44" diffuse=".6 .6 .6" specular=".14 .14 .14"/>
        <rgba haze=".59 .68 .73 1"/>
      </visual>
      <asset>
        <texture name="sky" type="skybox" builtin="gradient" rgb1=".57 .71 .81" rgb2=".84 .9 .94" width="128" height="128"/>
        <texture name="roadtex" type="2d" builtin="flat" mark="random" markrgb=".31 .33 .34" rgb1=".22 .24 .26" rgb2=".23 .24 .26" random=".12" width="128" height="128"/>
        <material name="asphalt" texture="roadtex" texrepeat="180 4" specular="0" shininess="0"/>
      </asset>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <light directional="true" pos="0 -5 10" dir=".1 .4 -1" diffuse=".75 .72 .66"/>
        <geom type="plane" pos="0 0 -.03" size="500 100 .1" rgba=".30 .39 .30 1"/>
        <geom type="box" pos="150 0 -.035" size="290 4.5 .035" material="asphalt"/>
        <geom type="box" pos="150 -3.55 .008" size="280 .055 .008" rgba=".92 .90 .79 1"/>
        <geom type="box" pos="150 3.55 .008" size="280 .055 .008" rgba=".92 .90 .79 1"/>
        <geom type="box" pos="150 -4.05 .48" size="280 .06 .06" rgba=".58 .62 .65 1"/>
        <geom type="box" pos="150 4.05 .48" size="280 .06 .06" rgba=".58 .62 .65 1"/>
        {markings}
        {posts}
        <body name="rear_car" pos="0 -1.8 0">
          <joint name="travel" type="slide" axis="1 0 0"/>
          <geom type="box" pos="0 0 .48" size="2 .82 .24" rgba=".10 .34 .63 1" mass="1200"/>
          <geom type="box" pos=".08 0 .82" size="1.02 .69 .20" rgba=".16 .28 .38 1" mass="0"/>
          <geom type="box" pos=".12 0 1.04" size=".84 .68 .035" rgba=".16 .44 .75 1" mass="0"/>
          <geom type="box" pos="-2.005 0 .40" size=".045 .8 .065" rgba=".075 .08 .10 1" mass="0"/>
          <geom name="left_brake" type="box" pos="-2.005 .61 .58" size=".05 .15 .05" rgba=".45 .07 .06 1" mass="0"/>
          <geom name="right_brake" type="box" pos="-2.005 -.61 .58" size=".05 .15 .05" rgba=".45 .07 .06 1" mass="0"/>
          {wheels}
          <camera name="follow" pos="-7.9 -3.7 3.6" xyaxes=".252 -.968 0 .206 .054 .977" fovy="55"/>
        </body>
      </worldbody>
    </mujoco>
    """


class RearCar:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(scene_xml())
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.mass = self.model.body("rear_car").mass[0]
        self.brake_lights = [self.model.geom(name).id for name in ("left_brake", "right_brake")]
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[0] = CRUISE
        self.warning = None
        self.remaining = 0.0
        mujoco.mj_forward(self.model, self.data)

    def advance(self, seconds):
        self.remaining += seconds
        dt = self.model.opt.timestep
        while self.remaining + 1e-10 >= dt:
            acceleration = 0.0
            if self.warning is not None:
                acceleration = max(-BRAKE_ACCELERATION, min(0.0, (TARGET - self.data.qvel[0]) / dt))
            self.data.qfrc_applied[0] = acceleration * self.mass
            mujoco.mj_step(self.model, self.data)
            if self.warning is not None and self.data.qvel[0] <= TARGET + 1e-9:
                self.data.qvel[0] = TARGET
            if self.data.qpos[0] >= ROAD_LOOP:
                self.data.qpos[0] -= ROAD_LOOP
            self.remaining -= dt
        mujoco.mj_forward(self.model, self.data)

    def render(self):
        braking = self.warning is not None and self.data.qvel[0] > TARGET
        for light in self.brake_lights:
            self.model.geom_rgba[light] = (1.0, .12, .07, 1) if braking else (.45, .07, .06, 1)
        self.renderer.update_scene(self.data, camera="follow")
        scene = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        panel = cv2.copyMakeBorder(scene, 70, 90, 0, 0, cv2.BORDER_CONSTANT, value=(27, 23, 20))
        title = "SIMULATED REAR VEHICLE"
        status = "Cruising"
        accent = (216, 200, 147)
        detail = "Waiting for an RDD UDP warning"
        if self.warning is not None:
            status = "Braking" if braking else "Stopped"
            accent = (90, 139, 255)
            detail = "UDP road debris warning received"
            video_time = self.warning.get("video_time_s")
            if isinstance(video_time, (float, int)):
                detail += f"  |  Source video {video_time:.2f}s"
        text = (
            (title, (22, 40), .80, (239, 239, 237), 2),
            (f"{self.data.qvel[0] * 3.6:.0f} km/h", (750, 47), 1.25, accent, 2),
            (status, (22, HEIGHT + 103), .75, accent, 2),
            (detail, (22, HEIGHT + 139), .61, (225, 225, 224), 1),
            ("R  Reset   Esc  Exit", (747, HEIGHT + 139), .50, (205, 205, 204), 1),
        )
        for label, position, scale, color, thickness in text:
            cv2.putText(panel, label, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                        thickness, cv2.LINE_AA)
        return panel

    def close(self):
        self.renderer.close()


def rear_panel(status, detail, alert=False):
    panel = np.full((206, 390, 3), (34, 25, 17), dtype=np.uint8)
    background = (56, 44, 169) if alert else (59, 45, 30)
    cv2.rectangle(panel, (12, 12), (378, 136), background, -1)
    cv2.putText(panel, status, (25, 82), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, detail, (25, 173), cv2.FONT_HERSHEY_SIMPLEX,
                0.61, (235, 225, 215), 1, cv2.LINE_AA)
    return panel


def read_warnings(receiver):
    pending = []
    while True:
        try:
            packet, address = receiver.recvfrom(4096)
        except BlockingIOError:
            return pending
        received = perf_counter_ns()
        try:
            warning = json.loads(packet)
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(warning, dict) or warning.get("type") != WARNING_TYPE:
            continue
        warning_id = warning.get("warning_id")
        location = "on_road" if warning.get("area_mode") == "road_surface" else "in_ego_lane"
        if warning.get(location) is True and isinstance(warning_id, str) and len(warning_id) == 32:
            pending.append((warning, address, received))


def acknowledge(receiver, pending, displayed):
    for warning, address, received in pending:
        reply = {"type": "display_ack", "warning_id": warning["warning_id"],
                 "received_ns": received, "displayed_ns": displayed}
        receiver.sendto(json.dumps(reply).encode("utf-8"), address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--udp-port", type=int, default=5005)
    args = parser.parse_args()
    if not 1 <= args.udp_port <= 65535:
        parser.error("--udp-port must be between 1 and 65535")

    title = "RDD - MuJoCo Rear Vehicle"
    warning_title = "RDD - UDP Warning"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind((args.listen_host, args.udp_port))
            receiver.setblocking(False)
            car = RearCar()
            try:
                waiting_panel = rear_panel("WAITING FOR UDP", f"UDP port {args.udp_port}")
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(title, 800, 533)
                cv2.moveWindow(title, 12, 48)
                cv2.imshow(warning_title, waiting_panel)
                cv2.moveWindow(warning_title, 840, 48)
                warning_count = 0
                print(f"Waiting for RDD UDP on port {args.udp_port} | R reset | Esc exit", flush=True)
                last_time = perf_counter_ns()
                while True:
                    now = perf_counter_ns()
                    car.advance(min((now - last_time) / 1e9, 0.1))
                    last_time = now
                    pending = read_warnings(receiver)
                    if pending:
                        car.warning = pending[-1][0]
                        warning_count += len(pending)
                        detail = f"Warning {warning_count}"
                        video_time = car.warning.get("video_time_s")
                        if isinstance(video_time, (float, int)):
                            detail += f"   |   Video {video_time:.2f}s"
                        cv2.imshow(warning_title, rear_panel("ROAD DEBRIS AHEAD", detail, alert=True))
                    cv2.imshow(title, car.render())
                    key = cv2.waitKey(1) & 0xFF
                    acknowledge(receiver, pending, perf_counter_ns())
                    if pending:
                        print(f"Received and displayed {len(pending)} warning(s)", flush=True)
                    if key == 27:
                        break
                    try:
                        if any(cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                               for window in (title, warning_title)):
                            break
                    except cv2.error:
                        break
                    if key in (ord("r"), ord("R")):
                        car.reset()
                        warning_count = 0
                        cv2.imshow(warning_title, waiting_panel)
            finally:
                car.close()
                cv2.destroyAllWindows()
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Could not run the MuJoCo receiver: {error}\n")


if __name__ == "__main__":
    main()
