"""A simulated SO-101 with the real follower's names and units, for sim-vs-real comparisons.

Built from MuJoCo Menagerie's `robotstudio_so101` (Apache-2.0), downloaded at a pinned commit on
first use into ~/.cache/relia (never committed). The scene adds a floor, a light, a 4 x 4 x 6 cm
box and a fixed "front" camera to Menagerie's arm, which carries its own "wrist" camera.

It speaks lerobot's SO-101 follower interface: observations and actions are named
`shoulder_pan.pos` ... `gripper.pos`, joints in degrees and the gripper from 0 (closed) to 100
(open), so the same policy and the same relia placement schedule run here and on the real arm.
A placement puts the box on the printed sheet's grid: the sheet's origin sits `origin` metres
from the arm's base, x along the sheet runs sideways, y runs away from the robot. Success is the
box lifted `lift_m` above where it started.

Zeros follow `so101_new_calib` (the middle of each joint's range), as lerobot's degrees mode
does; `relia check-calibration` bounds how far a real arm's calibration sits from them."""

from __future__ import annotations

import hashlib
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"  # mujoco_menagerie, 2026-11
BASE = (
    f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}/robotstudio_so101"
)
MESHES = [
    "base_motor_holder_so101_v1.stl", "base_so101_v2.stl", "motor_holder_so101_base_v1.stl",
    "motor_holder_so101_wrist_v1.stl", "moving_jaw_so101_gripper_part0_v1.stl",
    "moving_jaw_so101_gripper_part1_v1.stl", "moving_jaw_so101_gripper_v1.stl",
    "moving_jaw_so101_v1.stl", "rotation_pitch_so101_v1.stl", "sts3215_03a_no_horn_v1.stl",
    "sts3215_03a_v1.stl", "under_arm_so101_v1.stl", "upper_arm_so101_v1.stl",
    "waveshare_mounting_plate_so101_v2.stl", "wrist_roll_follower_so101_camera_mount.stl",
    "wrist_roll_follower_so101_gripper_part0_v1.stl", "wrist_roll_follower_so101_gripper_v1.stl",
    "wrist_roll_follower_so101_v1.stl", "wrist_roll_pitch_so101_v2.stl",
]  # fmt: skip
# SHA-256 of every file at COMMIT: a download that differs is rejected, never cached.
SHA256 = dict(
    [
        (
            "so101.xml",
            "982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805",
        ),
        (
            "LICENSE",
            "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        ),
        (
            "assets/base_motor_holder_so101_v1.stl",
            "8cd2f241037ea377af1191fffe0dd9d9006beea6dcc48543660ed41647072424",
        ),
        (
            "assets/base_so101_v2.stl",
            "bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d",
        ),
        (
            "assets/motor_holder_so101_base_v1.stl",
            "31242ae6fb59d8b15c66617b88ad8e9bded62d57c35d11c0c43a70d2f4caa95b",
        ),
        (
            "assets/motor_holder_so101_wrist_v1.stl",
            "887f92e6013cb64ea3a1ab8675e92da1e0beacfd5e001f972523540545e08011",
        ),
        (
            "assets/moving_jaw_so101_gripper_part0_v1.stl",
            "3a92e115d1934d4c45cff808c4eff2ea10361a137a7f89940033a1f8a821b88c",
        ),
        (
            "assets/moving_jaw_so101_gripper_part1_v1.stl",
            "d10f6c671d26f62988ec95efee9370a0657b5833b3c5f8aad59fd69a87ef2aee",
        ),
        (
            "assets/moving_jaw_so101_gripper_v1.stl",
            "e8a5dc040b98e27453a5b74f9087d1dbca14589cf9a17c4de7868d5ab98413cd",
        ),
        (
            "assets/moving_jaw_so101_v1.stl",
            "785a9dded2f474bc1d869e0d3dae398a3dcd9c0c345640040472210d2861fa9d",
        ),
        (
            "assets/rotation_pitch_so101_v1.stl",
            "9be900cc2a2bf718102841ef82ef8d2873842427648092c8ed2ca1e2ef4ffa34",
        ),
        (
            "assets/sts3215_03a_no_horn_v1.stl",
            "75ef3781b752e4065891aea855e34dc161a38a549549cd0970cedd07eae6f887",
        ),
        (
            "assets/sts3215_03a_v1.stl",
            "a37c871fb502483ab96c256baf457d36f2e97afc9205313d9c5ab275ef941cd0",
        ),
        (
            "assets/under_arm_so101_v1.stl",
            "d01d1f2de365651dcad9d6669e94ff87ff7652b5bb2d10752a66a456a86dbc71",
        ),
        (
            "assets/upper_arm_so101_v1.stl",
            "475056e03a17e71919b82fd88ab9a0b898ab50164f2a7943652a6b2941bb2d4f",
        ),
        (
            "assets/waveshare_mounting_plate_so101_v2.stl",
            "e197e24005a07d01bbc06a8c42311664eaeda415bf859f68fa247884d0f1a6e9",
        ),
        (
            "assets/wrist_roll_follower_so101_camera_mount.stl",
            "58c457b33a26d9c9bb337aa351173e7123f84719a93f486541adef6eba57ae21",
        ),
        (
            "assets/wrist_roll_follower_so101_gripper_part0_v1.stl",
            "370eb470a6ab48b08febcaeb5274d2bcc91246692532ce12c795fb82977def72",
        ),
        (
            "assets/wrist_roll_follower_so101_gripper_v1.stl",
            "65f32debcf265420c0160afe004f8befc5df4b3e578fd59ebaa62eade0371224",
        ),
        (
            "assets/wrist_roll_follower_so101_v1.stl",
            "4b17b410a12d64ec39554abc3e8054d8a97384b2dc4a8d95a5ecb2a93670f5f4",
        ),
        (
            "assets/wrist_roll_pitch_so101_v2.stl",
            "6c7ec5525b4d8b9e397a30ab4bb0037156a5d5f38a4adf2c7d943d6c56eda5ae",
        ),
    ]
)
# Stage 2 of the failure trace: the box held 2 cm up. A 4 x 4 x 6 cm box balanced on a corner
# raises its centre about 1.1 cm (on an edge 0.6 cm), so a lower line counts a tip as a lift.
LIFT_STAGE_M = 0.02

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINTS = [f"{m}.pos" for m in MOTORS]


def fetch_model(cache: Path | None = None) -> Path:
    """so101.xml and its meshes at the pinned commit; downloaded once."""
    root = (cache or Path.home() / ".cache" / "relia" / "so101") / COMMIT
    files = ["so101.xml", "LICENSE"] + [f"assets/{m}" for m in MESHES]
    for f in files:
        dest = root / f
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(f"{BASE}/{f}", timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != SHA256[f]:
                raise ValueError(f"{f}: SHA-256 differs from the pinned file at {COMMIT[:12]}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
    return root / "so101.xml"


@dataclass
class Latest:
    is_success: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


class SO101Sim:
    """Duck-types the parts of lerobot's robot interface relia's driver uses, plus the sim hooks
    `start_episode`, `episode_ended` and `latest` (as lerobot's SimRobot has)."""

    robot_type = "so101_follower"

    def __init__(
        self, fps: int = 30, max_s: float = 20.0, size: tuple[int, int] = (480, 640),
        origin: tuple[float, float] = (0.12, -0.10), lift_m: float = 0.05,
        model: Path | None = None,
    ):  # fmt: skip
        import mujoco

        self._mj = mujoco
        spec = mujoco.MjSpec.from_file(str(model or fetch_model()))
        wb = spec.worldbody
        wb.add_light(pos=[0, 0, 2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                    rgba=[0.85, 0.85, 0.82, 1])  # fmt: skip
        box = wb.add_body(name="box", pos=[0.22, 0.0, 0.03])
        box.add_freejoint()
        box.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.03],
                     rgba=[0.1, 0.6, 0.2, 1], friction=[1, 0.03, 0.003], condim=3)  # fmt: skip
        wb.add_camera(name="front", pos=[0.55, 0.0, 0.35], xyaxes=[0, 1, 0, -0.5, 0, 0.87])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.fps, self.max_s, self.size = fps, max_s, size
        self.origin, self.lift_m = origin, lift_m
        self.substeps = max(1, round(1 / (fps * self.model.opt.timestep)))
        self._lo = self.model.actuator_ctrlrange[:, 0].copy()
        self._hi = self.model.actuator_ctrlrange[:, 1].copy()
        self._box_q = self.model.jnt_qposadr[self.model.body("box").jntadr[0]]
        self._box_geom = self.model.geom("box").id
        box_body = self.model.body("box").id
        self._robot_geoms = {g for g in range(self.model.ngeom)
                             if self.model.geom_bodyid[g] not in (0, box_body)}  # fmt: skip
        self._trace: list[int] = []
        self._run = self._hold = 0
        self._xy0 = np.zeros(2)
        self._moved = 0.0
        self._renderer = None
        self._z0 = 0.03
        self._steps = 0
        self.latest: Latest | None = None
        self.observation_features = {**dict.fromkeys(JOINTS, float),
                                     "front": (*size, 3), "wrist": (*size, 3)}  # fmt: skip
        self.action_features = dict.fromkeys(JOINTS, float)

    # units: lerobot's follower uses degrees for joints and 0..100 for the gripper
    def to_ctrl(self, action: dict[str, float]) -> np.ndarray:
        out = np.array([math.radians(action[j]) for j in JOINTS[:-1]] + [0.0])
        g = min(max(action[JOINTS[-1]], 0.0), 100.0) / 100.0
        out[-1] = self._lo[-1] + g * (self._hi[-1] - self._lo[-1])
        return np.clip(out, self._lo, self._hi)

    def from_qpos(self, q: np.ndarray) -> dict[str, float]:
        out = {j: math.degrees(float(q[i])) for i, j in enumerate(JOINTS[:-1])}
        out[JOINTS[-1]] = float(100 * (q[5] - self._lo[-1]) / (self._hi[-1] - self._lo[-1]))
        return out

    def place(self, placement: dict) -> None:
        """Put the box at a sheet placement (mm and degrees)."""
        x = self.origin[0] + placement.get("y_mm", 100.0) / 1000  # away from the robot
        y = self.origin[1] + placement.get("x_mm", 100.0) / 1000  # sideways
        yaw = math.radians(placement.get("yaw_deg", 0.0))
        a = self._box_q
        self.data.qpos[a : a + 3] = [x, y, self._z0]
        self.data.qpos[a + 3 : a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    @property
    def is_connected(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self.start_episode()

    def disconnect(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def start_episode(self, seed: int | None = None, placement: dict | None = None) -> None:
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.place(placement or {})
        self.data.ctrl[:] = np.clip(np.zeros(self.model.nu), self._lo, self._hi)
        mj.mj_forward(self.model, self.data)
        for _ in range(50):  # let the box settle on the floor
            mj.mj_step(self.model, self.data)
        a = self._box_q
        self._z0 = float(self.data.qpos[a + 2])
        self._xy0 = self.data.qpos[a : a + 2].copy()
        self._trace, self._run, self._hold, self._moved = [], 0, 0, 0.0
        self._steps = 0
        self.latest = Latest(np.array([False]), np.array([False]), np.array([False]))

    def _render(self, camera: str) -> np.ndarray:
        if self._renderer is None:
            self._renderer = self._mj.Renderer(self.model, *self.size)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def picture(self, pose: dict[str, float], size: tuple[int, int] = (360, 480)) -> np.ndarray:
        """The arm held at `pose`, seen from its front-left at a fixed angle, box out of sight:
        what the real arm should look like there (relia check-pose)."""
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.place({"x_mm": 2000.0})  # out of the picture
        self.data.qpos[:6] = self.to_ctrl(pose)
        mj.mj_forward(self.model, self.data)
        cam = mj.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.15, 0, 0.12], 0.75, 135, -20
        r = mj.Renderer(self.model, *size)
        try:
            r.update_scene(self.data, camera=cam)
            return r.render().copy()
        finally:
            r.close()

    def tip_height(self, pose: dict[str, float]) -> float:
        """Lowest point (m) of the wrist and gripper parts at `pose`, the arm held there."""
        mj = self._mj
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = self.to_ctrl(pose)
        mj.mj_forward(self.model, self.data)
        parts = {self.model.body(b).id for b in ("wrist", "gripper", "moving_jaw_so101_v1")}
        return min(float(self.data.geom_xpos[g][2]) for g in range(self.model.ngeom)
                   if self.model.geom_bodyid[g] in parts)  # fmt: skip

    def get_observation(self) -> dict:
        obs: dict = self.from_qpos(self.data.qpos[:6])
        obs["front"] = self._render("front")
        obs["wrist"] = self._render("wrist_cam")
        return obs

    def box_lift(self) -> float:
        return float(self.data.qpos[self._box_q + 2]) - self._z0

    def _touching(self) -> bool:
        """Any part of the arm in contact with the box (read only: physics is untouched)."""
        for c in self.data.contact[: self.data.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            if self._box_geom in pair and pair & self._robot_geoms:
                return True
        return False

    def _record(self, ok: bool) -> None:
        """One step of the failure trace: stage 3 lifted 5 cm, 2 lifted 2 cm, 1 touching, 0 not."""
        touching = self._touching()
        self._run = self._run + 1 if touching else 0
        self._hold = max(self._hold, self._run)
        xy = self.data.qpos[self._box_q : self._box_q + 2]
        self._moved = max(self._moved, float(np.hypot(*(xy - self._xy0))) * 1000)
        lift = self.box_lift()
        self._trace.append(3 if ok else 2 if lift >= LIFT_STAGE_M else 1 if touching else 0)

    def trace(self) -> tuple[list[int], int, float]:
        """This episode's stage per step, its longest run of steps touching the box, and the
        furthest the box slid across the floor (mm), for taxonomy's SO-101 pick rules."""
        return list(self._trace), self._hold, round(self._moved, 1)

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        if self.episode_ended:
            return action
        self.data.ctrl[:] = self.to_ctrl(action)
        for _ in range(self.substeps):
            self._mj.mj_step(self.model, self.data)
        self._steps += 1
        ok = self.box_lift() >= self.lift_m
        self._record(ok)
        out_of_time = self._steps >= self.max_s * self.fps
        self.latest = Latest(np.array([ok]), np.array([ok]), np.array([out_of_time and not ok]))
        return action

    @property
    def episode_ended(self) -> bool:
        return self.latest is not None and bool(
            self.latest.terminated[0] or self.latest.truncated[0]
        )
