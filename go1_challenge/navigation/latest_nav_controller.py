"""
NavController (ultra-simple): go-to-any-red.
- No fancy object detection. If we see red pixels, go to their centroid.
- Uses depth to place a world (x,y) target and stops ~0.35 m short.
- Keeps a minimal dead-reckoned pose (yaw from gyro if available).
- AprilTags are optional (we keep the detector but you can set USE_TAGS=False).

Turn debug on/off with self.DEBUG. To save overlay images, set self.DEBUG_SAVE_VIS=True.
"""

from __future__ import annotations

import os
import time
import math
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from pyapriltags import Detector


# ------------------------------ helpers ------------------------------
def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi

def _rotz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s],[s, c]], dtype=np.float32)


class NavController:
    def __init__(self, camera_params: tuple[float, float, float, float], tag_size: float = 0.16, tag_family: str = "tag36h11"):
        # intrinsics (fx, fy, cx, cy)
        self.camera_params = camera_params

        # --- minimal robot state ---
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [x,y,yaw] world
        self.last_cmd_body = np.zeros(3, dtype=np.float32)             # [vx,vy,wz] normalized
        self.last_update_time = 0.0
        self.goal: np.ndarray | None = None

        # --- controller scales (keep simple) ---
        self.VEL_SCALE = 1.0
        self.YAW_SCALE = 1.0
        self.K_V = 0.8
        self.K_W = 1.2
        self.MAX_V = 1.0
        self.MAX_W = 1.0
        self.GOAL_TOL = 0.15
        self.STANDOFF_M = 0.35

        # camera ~ body alignment for planar nav (if your camera has yaw offset, set a 2×2 rotation here)
        self.R_cam_to_body = np.eye(2, dtype=np.float32)

        # --- red mask thresholds (wide, “any shade”) ---
        # hue wraps, so split into two ranges; keep S/V low-ish to catch dark/matte red but avoid gray noise
        self.RED_LOW_1  = np.array([  0, 60, 50], dtype=np.uint8)
        self.RED_HIGH_1 = np.array([ 10,255,255], dtype=np.uint8)
        self.RED_LOW_2  = np.array([170, 60, 50], dtype=np.uint8)
        self.RED_HIGH_2 = np.array([180,255,255], dtype=np.uint8)
        self.MIN_RED_PIX = 200  # require at least this many red pixels to act

        # --- AprilTags kept (optional) just to help you later, but NOT required here ---
        self.USE_TAGS = False
        self.at_detector = Detector(families=tag_family, nthreads=1, quad_decimate=1.0, quad_sigma=0.0,
                                    refine_edges=1, decode_sharpening=0.25, debug=0)

        # --- debug ---
        self.DEBUG = True
        self.DEBUG_SAVE_VIS = False
        self.DEBUG_INTERVAL_S = 0.4
        self._last_dbg = 0.0
        if self.DEBUG_SAVE_VIS:
            os.makedirs("debug", exist_ok=True)

    # ------------------------------ utils ------------------------------
    def _uint8_rgb(self, img) -> np.ndarray:
        arr = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else img
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        return arr

    def _depth2d(self, depth) -> np.ndarray:
        if depth is None:
            return None
        dep = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else depth
        if dep.ndim == 3 and dep.shape[2] == 1:
            dep = dep[:, :, 0]
        return dep

    def _pixel_depth_to_world(self, u: int, v: int, z: float) -> np.ndarray:
        fx, fy, cx, cy = self.camera_params
        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        # assume camera≈body in 2D
        pt_body = self.R_cam_to_body @ np.array([x_cam, y_cam], dtype=np.float32)
        yaw = float(self.robot_pose[2])
        pt_world = self.robot_pose[:2] + (_rotz(yaw) @ pt_body)
        return pt_world

    # ------------------------------ core update ------------------------------
    def update(self, observations: dict[str, Any]) -> None:
        now = time.time()
        dt = (now - self.last_update_time) if self.last_update_time > 0 else 0.02
        self.last_update_time = now

        # last command (for dead-reckoning)
        cmd = observations.get("velocity_commands", None)
        if cmd is not None:
            self.last_cmd_body = np.asarray(cmd, dtype=np.float32)

        # yaw integration (prefer gyro)
        base_ang_vel = observations.get("base_ang_vel", None)
        wz = float(base_ang_vel[2]) if base_ang_vel is not None else float(self.last_cmd_body[2]) * self.YAW_SCALE

        # dead-reckon x,y from commanded body v
        vx_b = float(self.last_cmd_body[0]) * self.VEL_SCALE
        vy_b = float(self.last_cmd_body[1]) * self.VEL_SCALE
        yaw = float(self.robot_pose[2])
        v_world = _rotz(yaw) @ np.array([vx_b, vy_b], dtype=np.float32)
        self.robot_pose[:2] += v_world * dt
        self.robot_pose[2] = _wrap_pi(yaw + wz * dt)

        # --- RED PIXEL CHASER ---
        rgb = observations.get("camera_rgb", None)
        depth = observations.get("camera_distance", None)
        if rgb is None or depth is None:
            # no camera => keep current goal (or none)
            if self.DEBUG and now - self._last_dbg > self.DEBUG_INTERVAL_S:
                print("[RED] Missing rgb or depth; holding last goal." )
                self._last_dbg = now
            return

        img = self._uint8_rgb(rgb)
        dep = self._depth2d(depth)
        H, W = dep.shape[:2]

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, self.RED_LOW_1, self.RED_HIGH_1) | cv2.inRange(hsv, self.RED_LOW_2, self.RED_HIGH_2)
        # clean small speckles
        mask = cv2.medianBlur(mask, 5)

        red_count = int((mask > 0).sum())
        if red_count < self.MIN_RED_PIX:
            # not enough red: no goal
            self.goal = None
            if self.DEBUG and now - self._last_dbg > self.DEBUG_INTERVAL_S:
                print(f"[RED] Not enough red pixels ({red_count} < {self.MIN_RED_PIX}). No goal.")
                self._last_dbg = now
            if self.DEBUG_SAVE_VIS:
                ts = int(now * 1000); cv2.imwrite(f"debug/redmask_none_{ts}.png", mask)
            return

        # centroid of red
        M = cv2.moments(mask, binaryImage=True)
        if M["m00"] == 0:
            self.goal = None
            if self.DEBUG and now - self._last_dbg > self.DEBUG_INTERVAL_S:
                print("[RED] Moments m00=0. No goal.")
                self._last_dbg = now
            return

        u = int(M["m10"] / M["m00"])
        v = int(M["m01"] / M["m00"])
        u = int(np.clip(u, 0, W - 1)); v = int(np.clip(v, 0, H - 1))

        # depth at centroid (median 7x7)
        u0, u1 = max(0, u - 3), min(W, u + 4)
        v0, v1 = max(0, v - 3), min(H, v + 4)
        z = float(np.nanmedian(dep[v0:v1, u0:u1]))
        if not np.isfinite(z) or z <= 0.05:
            # fallback: assume 1.0 m if depth noisy
            z = 1.0

        # back-project to world and set target with standoff
        red_world = self._pixel_depth_to_world(u, v, z)
        dvec = red_world - self.robot_pose[:2]
        d = float(np.linalg.norm(dvec)) + 1e-6
        target = red_world - (self.STANDOFF_M * dvec / d)
        self.goal = target.astype(np.float32)

        if self.DEBUG and now - self._last_dbg > self.DEBUG_INTERVAL_S:
            print(f"[RED] pixels={red_count} centroid=({u},{v}) z={z:.2f}m -> world=({red_world[0]:.2f},{red_world[1]:.2f}) "
                  f"target=({self.goal[0]:.2f},{self.goal[1]:.2f}) pose=({self.robot_pose[0]:.2f},{self.robot_pose[1]:.2f},{self.robot_pose[2]:.2f})")
            self._last_dbg = now

        if self.DEBUG_SAVE_VIS:
            try:
                ts = int(now * 1000)
                overlay = img.copy()
                cv2.circle(overlay, (u, v), 7, (0,255,0), 2)
                cv2.imwrite(f"debug/redmask_{ts}.png", mask)
                cv2.imwrite(f"debug/redoverlay_{ts}.jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            except Exception:
                pass

    # ------------------------------ command ------------------------------
    def get_command(self) -> np.ndarray:
        # No goal -> slow spin & creep so we keep exploring
        if self.goal is None:
            cmd = np.array([0.12, 0.0, 0.35], dtype=np.float32)
            if self.DEBUG and time.time() - self._last_dbg > self.DEBUG_INTERVAL_S:
                print(f"[CMD][SEARCH] {cmd}")
                self._last_dbg = time.time()
            return cmd

        p = self.robot_pose[:2]
        yaw = float(self.robot_pose[2])
        to_goal_w = self.goal - p
        dist = float(np.linalg.norm(to_goal_w))
        if dist < self.GOAL_TOL:
            if self.DEBUG and time.time() - self._last_dbg > self.DEBUG_INTERVAL_S:
                print("[CMD] Goal reached. Stopping.")
                self._last_dbg = time.time()
            return np.zeros(3, dtype=np.float32)

        # heading + speed
        desired_yaw = math.atan2(to_goal_w[1], to_goal_w[0])
        heading_err = _wrap_pi(desired_yaw - yaw)
        base_v = min(self.MAX_V, self.K_V * dist)

        to_goal_b = (_rotz(-yaw) @ to_goal_w).astype(np.float32)
        nrm = float(np.linalg.norm(to_goal_b)) + 1e-6
        to_goal_b_unit = to_goal_b / nrm

        vx = float(np.clip(base_v * to_goal_b_unit[0], -1.0, 1.0))
        vy = float(np.clip(base_v * to_goal_b_unit[1], -1.0, 1.0))
        wz = float(np.clip(self.K_W * heading_err, -self.MAX_W, self.MAX_W))

        cmd = np.array([vx, vy, wz], dtype=np.float32)
        if self.DEBUG and time.time() - self._last_dbg > self.DEBUG_INTERVAL_S:
            print(f"[CMD] dist={dist:.2f} heading_err={heading_err:.2f} -> cmd={cmd}")
            self._last_dbg = time.time()
        return cmd

    # ------------------------------ housekeeping ------------------------------
    def reset(self) -> None:
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.last_cmd_body = np.zeros(3, dtype=np.float32)
        self.last_update_time = 0.0
        self.goal = None
        if self.DEBUG:
            print("[RESET] NavController simplified red-chaser reset.")

    def get_debug_info(self) -> dict[str, Any]:
        return {
            "robot_pose": self.robot_pose.tolist(),
            "goal": None if self.goal is None else self.goal.tolist(),
            "last_cmd": self.last_cmd_body.tolist(),
        }
