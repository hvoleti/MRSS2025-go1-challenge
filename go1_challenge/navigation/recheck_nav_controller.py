"""
Navigation Controller for Go1 Challenge (Plan S: No CrossFormer) with DEBUG.

What this does:
- Localize with AprilTags (IDs 0..7 are fixed landmarks; others treated as obstacle markers)
- Convert camera detections into world-frame info using depth & intrinsics
- Navigate to a goal with simple go-to-goal + obstacle repulsion
- Detect a RED bowl (color + roundness + size-from-depth) and set goal to its world (x,y)
- Debug prints + optional saved overlays to verify everything works

Inputs expected from env (observations dict):
- 'camera_rgb': (H,W,3) RGB tensor/ndarray, uint8 or [0,1]
- 'camera_distance': (H,W,1) or (H,W) depth (meters)
- 'base_ang_vel': (3,) [roll_rate, pitch_rate, yaw_rate] rad/s
- 'velocity_commands': (3,) last command [vx, vy, wz] normalized [-1,1]
- 'goal_position': (2,) optional goal [x,y] in world (if not tracking bowl)
- 'robot_pose': (3,) GT pose [x, y, yaw] (SIM ONLY, for debug)

Outputs to env:
- get_command() -> np.ndarray(3,) normalized [vx, vy, wz] in BODY frame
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

# --------------------------- Landmark Tag Map ---------------------------
# Fixed LANDMARKS used for localization (world frame, meters).
# Any detected tag ID NOT in this dict is treated as a moving OBSTACLE marker.
TAG_POSITIONS: Dict[int, List[float]] = {
    0: [ 1.25,  2.40, 0.5],
    1: [-1.25,  2.40, 0.5],
    2: [-2.40,  1.25, 0.5],
    3: [-2.40, -1.25, 0.5],
    4: [ 2.40,  1.25, 0.5],
    5: [ 2.40, -1.25, 0.5],
    6: [ 1.25, -2.40, 0.5],
    7: [-1.25, -2.40, 0.5],
}

# --------------------------- Bowl Detection Config ---------------------------
# Red wraps around hue in HSV, so we use two ranges.
RED_LOW_1  = np.array([  0, 120, 120], dtype=np.uint8)
RED_HIGH_1 = np.array([ 10, 255, 255], dtype=np.uint8)
RED_LOW_2  = np.array([170, 120, 120], dtype=np.uint8)
RED_HIGH_2 = np.array([180, 255, 255], dtype=np.uint8)

BOWL_MIN_AREA   = 600     # minimal red blob area
BOWL_MIN_SCORE  = 0.40    # confidence threshold
BOWL_STANDOFF_M = 0.35    # stop this far from bowl center (meters)

# Physical prior (top opening radius in meters). Adjust to your bowl.
BOWL_OPENING_DIAM_M = 0.18
BOWL_OPENING_RAD_M  = BOWL_OPENING_DIAM_M * 0.5

# HoughCircles fallback params (optional)
HOUGH_DP          = 1.2
HOUGH_MIN_DIST    = 40
HOUGH_PARAM1      = 120
HOUGH_PARAM2      = 22
HOUGH_MIN_RADIUS  = 15
HOUGH_MAX_RADIUS  = 120


# --------------------------- Small Math Utils ---------------------------
def _wrap_pi(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rotz(theta: float) -> np.ndarray:
    """2x2 rotation about Z (planar)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s],
                     [s,  c]], dtype=np.float32)


class NavController:
    """
    Navigation Controller for Go1 with AprilTag localization and simple vision target.
    """

    def __init__(
        self,
        camera_params: tuple[float, float, float, float],
        tag_size: float = 0.16,
        tag_family: str = "tag36h11",
    ):
        """
        Args:
            camera_params: (fx, fy, cx, cy)
            tag_size: AprilTag black square size in meters
            tag_family: e.g., "tag36h11"
        """
        # --- Camera / Tag detector ---
        self.camera_params = camera_params
        self.tag_size = tag_size
        self.tag_family = tag_family
        self.at_detector = Detector(
            families=tag_family,
            nthreads=1,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
            debug=0,
        )

        # --- Robot state ---
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [x, y, yaw] world
        self.pose_covariance = np.eye(3, dtype=np.float32) * 0.1
        self.goal: np.ndarray | None = None

        # Landmark map cache
        self.landmark_map: Dict[int, np.ndarray] = {
            lid: np.asarray(pos, dtype=np.float32) for lid, pos in TAG_POSITIONS.items()
        }

        # Time and last commanded velocities (normalized)
        self.last_update_time: float = 0.0
        self.last_cmd_body = np.zeros(3, dtype=np.float32)  # [vx, vy, wz]

        # Control/tuning
        self.VEL_SCALE = 1.0     # normalized -> approx m/s
        self.YAW_SCALE = 1.0     # normalized -> approx rad/s
        self.MAX_V = 1.0         # clip linear command
        self.MAX_W = 1.0         # clip angular command
        self.K_V = 0.8           # go-to-goal linear gain
        self.K_W = 1.2           # turn-to-goal yaw gain
        self.GOAL_TOL = 0.15     # meters

        # Pose fusion
        self.TAG_FUSE_BETA = 0.35  # 0=dead-reckoning only, 1=trust tags

        # Obstacle repulsion (from non-landmark tags)
        self.REPULSE_GAIN = 0.6
        self.REPULSE_RADIUS = 1.2  # meters
        self.REPULSE_EPS = 1e-2
        self._obs_repulse_body = np.zeros(2, dtype=np.float32)

        # Camera->Body planar rotation (assume aligned; tweak if camera yaw offset exists)
        self.R_cam_to_body = np.eye(2, dtype=np.float32)

        # Bowl tracking
        self.track_bowl = True          # turn on to chase red bowl
        self.bowl_goal_world = None
        self.bowl_goal_ema = None
        self.BOWL_EMA_ALPHA = 0.35     # smooth bowl goal
        self.bowl_seen_time = 0.0

        # Search behavior when no goal visible
        self.SCAN_WZ = 0.35            # slow spin
        self.FORWARD_SEARCH_V = 0.15   # creep forward

        # ---------------- DEBUG SETTINGS ----------------
        self.DEBUG = True                   # toggle console prints
        self.DEBUG_SAVE_VIS = False         # toggle saving images to disk
        self.DEBUG_INTERVAL_S = 0.35        # throttle prints
        self._last_debug_t = 0.0

        # Last bowl debug info
        self._last_bowl_debug = {}

        # Ensure debug dir exists if saving
        if self.DEBUG_SAVE_VIS:
            os.makedirs("debug", exist_ok=True)

    # --------------------------- AprilTag Detection ---------------------------

    def detect_apriltags(self, rgb_image: torch.Tensor | np.ndarray, visualize: bool = False) -> dict[int, dict]:
        """
        Detect AprilTags and return a dict: {
            tag_id: {
                "corners": ...,
                "center": ...,
                "pose": {"position": [x,y,z] (cam frame), "rotation_matrix": 3x3},
                "distance": float (m),
                "confidence": float
            }, ...
        }
        """
        try:
            img = rgb_image.detach().cpu().numpy() if isinstance(rgb_image, torch.Tensor) else rgb_image
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

            if img.ndim == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            else:
                gray = img

            tags = self.at_detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=self.camera_params,
                tag_size=self.tag_size,
            )

            detected: Dict[int, dict] = {}
            for tag in tags:
                pos = tag.pose_t.flatten()  # cam->tag translation (x,y,z) in cam frame
                R = tag.pose_R
                dist = float(np.linalg.norm(pos))
                detected[tag.tag_id] = {
                    "corners": tag.corners.tolist(),
                    "center": tag.center.tolist(),
                    "pose": {"position": pos.tolist(), "rotation_matrix": R.tolist()},
                    "distance": dist,
                    "confidence": float(tag.decision_margin),
                }

            if visualize or self.DEBUG_SAVE_VIS:
                try:
                    ts = int(time.time() * 1000)
                    if img.ndim == 3:
                        vis = img.copy()
                    else:
                        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    for tid, info in detected.items():
                        c = np.array(info["center"]).astype(int)
                        cv2.circle(vis, tuple(c), 5, (0, 255, 0), 2)
                        cv2.putText(vis, f"ID:{tid} d:{info['distance']:.2f}m", (c[0]-30, c[1]-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    cv2.imwrite(f"debug/tags_{ts}.jpg", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                except Exception as _:
                    pass

            return detected

        except Exception as e:
            if self.DEBUG:
                print(f"[ERROR] AprilTag detection failed: {e}")
            return {}

    # --------------------------- Bowl Detection Helpers ---------------------------

    def _to_uint8_rgb(self, img) -> np.ndarray:
        arr = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else img
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        return arr

    def _depth2d(self, depth) -> np.ndarray:
        dep = depth.detach().cpu().numpy() if isinstance(depth, torch.Tensor) else depth
        if dep.ndim == 3 and dep.shape[2] == 1:
            dep = dep[:, :, 0]
        return dep

    def _ema(self, old, new, alpha):
        if old is None:
            return np.asarray(new, dtype=np.float32)
        return (1.0 - alpha) * np.asarray(old, dtype=np.float32) + alpha * np.asarray(new, dtype=np.float32)

    def _pixel_depth_to_world(self, u: int, v: int, z: float) -> np.ndarray:
        """Back-project pixel (u,v) with depth z (m) -> world (x,y)."""
        fx, fy, cx, cy = self.camera_params
        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy
        pt_body = self.R_cam_to_body @ np.array([x_cam, y_cam], dtype=np.float32)
        yaw = float(self.robot_pose[2])
        R_bw = _rotz(yaw)
        pt_world = self.robot_pose[:2] + (R_bw @ pt_body)
        return pt_world

    def _detect_bowl_hsv(self, rgb_image, depth_image):
        """
        Return (u, v, z, score) or None.
        Uses red HSV + circularity + size-from-depth + floor band heuristic.
        Also logs detailed reasons if rejected, and saves overlays if enabled.
        """
        if rgb_image is None or depth_image is None:
            if self.DEBUG:
                print("[BOWL] Missing rgb or depth.")
            return None

        img = self._to_uint8_rgb(rgb_image)
        dep = self._depth2d(depth_image)
        H, W = dep.shape[:2]

        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[BOWL] Frame size: {W}x{H}")
            self._last_debug_t = time.time()

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        mask1 = cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1)
        mask2 = cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2)
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.medianBlur(mask, 5)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[BOWL] Red contours: {len(cnts)}")
            self._last_debug_t = time.time()

        if not cnts:
            self._last_bowl_debug = {"reason": "no_contours"}
            if self.DEBUG_SAVE_VIS:
                ts = int(time.time() * 1000)
                cv2.imwrite(f"debug/bowl_mask_{ts}.png", mask)
            return None

        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < BOWL_MIN_AREA:
            self._last_bowl_debug = {"reason": "area_small", "area": float(area)}
            if self.DEBUG:
                print(f"[BOWL] Rejected: area too small ({area:.1f} < {BOWL_MIN_AREA})")
            return None

        M = cv2.moments(c)
        if M["m00"] == 0:
            self._last_bowl_debug = {"reason": "m00_zero"}
            if self.DEBUG:
                print("[BOWL] Rejected: contour moments m00=0")
            return None
        u = int(M["m10"] / M["m00"])
        v = int(M["m01"] / M["m00"])
        u = int(np.clip(u, 0, W - 1))
        v = int(np.clip(v, 0, H - 1))

        z = float(dep[v, u])
        if not np.isfinite(z) or z <= 0.05:
            u0, u1 = max(0, u-3), min(W, u+4)
            v0, v1 = max(0, v-3), min(H, v+4)
            z = float(np.nanmedian(dep[v0:v1, u0:u1]))
            if not np.isfinite(z) or z <= 0.05:
                self._last_bowl_debug = {"reason": "bad_depth", "u": u, "v": v}
                if self.DEBUG:
                    print("[BOWL] Rejected: invalid depth at centroid")
                return None

        peri = cv2.arcLength(c, True)
        circ = 0.0 if peri == 0 else 4.0 * math.pi * area / (peri * peri)
        if circ < 0.55:
            self._last_bowl_debug = {"reason": "low_circularity", "circ": float(circ)}
            if self.DEBUG:
                print(f"[BOWL] Rejected: circularity {circ:.2f} < 0.55")
            return None

        r_px = math.sqrt(area / math.pi)
        fx, fy, cx, cy = self.camera_params
        r_exp_px = fx * BOWL_OPENING_RAD_M / z
        size_ok = (0.5 * r_exp_px <= r_px <= 2.0 * r_exp_px)

        if v < int(0.35 * H):
            self._last_bowl_debug = {"reason": "too_high_in_image", "v": int(v)}
            if self.DEBUG:
                print(f"[BOWL] Rejected: centroid too high in image (v={v})")
            return None

        if not size_ok:
            self._last_bowl_debug = {
                "reason": "size_mismatch",
                "r_px": float(r_px),
                "r_exp_px": float(r_exp_px),
                "z": float(z),
            }
            if self.DEBUG:
                print(f"[BOWL] Rejected: size mismatch r_px={r_px:.1f} vs exp={r_exp_px:.1f} at z={z:.2f}m")
            return None

        size_ratio = np.clip(r_px / (r_exp_px + 1e-6), 0.0, 2.0)
        size_score = 1.0 - abs(1.0 - size_ratio)
        score = 0.5 * np.clip(circ, 0.0, 1.0) + 0.5 * np.clip(size_score, 0.0, 1.0)

        if self.DEBUG:
            print(f"[BOWL] OK: u={u} v={v} z={z:.2f}m area={area:.0f} circ={circ:.2f} "
                  f"r_px={r_px:.1f} r_exp={r_exp_px:.1f} score={score:.2f}")

        if self.DEBUG_SAVE_VIS:
            try:
                ts = int(time.time() * 1000)
                overlay = img.copy()
                cv2.circle(overlay, (u, v), int(r_px), (0, 255, 0), 2)
                cv2.putText(overlay, f"z={z:.2f}m s={score:.2f}", (u-40, v-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
                cv2.imwrite(f"debug/bowl_overlay_{ts}.jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                cv2.imwrite(f"debug/bowl_mask_{ts}.png", mask)
            except Exception:
                pass

        self._last_bowl_debug = {
            "reason": "accepted",
            "u": int(u), "v": int(v), "z": float(z),
            "area": float(area), "circ": float(circ),
            "r_px": float(r_px), "r_exp_px": float(r_exp_px),
            "score": float(score),
        }
        return (u, v, z, float(score))

    def _detect_bowl_hough(self, rgb_image, depth_image):
        """Optional fallback via HoughCircles. Return (u, v, z, score) or None."""
        if rgb_image is None or depth_image is None:
            return None
        img = self._to_uint8_rgb(rgb_image)
        dep = self._depth2d(depth_image)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 1.2)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=HOUGH_DP, minDist=HOUGH_MIN_DIST,
            param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
            minRadius=HOUGH_MIN_RADIUS, maxRadius=HOUGH_MAX_RADIUS
        )
        if circles is None:
            return None
        circles = np.uint16(np.around(circles[0]))
        c = max(circles, key=lambda x: x[2])
        u, v, r = int(c[0]), int(c[1]), int(c[2])
        H, W = dep.shape[:2]
        u = int(np.clip(u, 0, W - 1)); v = int(np.clip(v, 0, H - 1))
        z = float(dep[v, u])
        if not np.isfinite(z) or z <= 0.05:
            return None
        score = float(np.clip(r / float(HOUGH_MAX_RADIUS), 0.0, 1.0))
        if self.DEBUG:
            print(f"[BOWL][HOUGH] u={u} v={v} z={z:.2f} score={score:.2f}")
        return (u, v, z, score)

    # --------------------------- Core Localization & Planning ---------------------------

    def update(self, observations: dict[str, Any]) -> None:
        """
        Update internal state from sensors (called every step).
        """
        now = time.time()
        dt = (now - self.last_update_time) if self.last_update_time > 0 else 0.02
        self.last_update_time = now

        # Goal from env (if not using bowl tracking)
        goal_position = observations.get("goal_position", None)
        if (goal_position is not None) and (not self.track_bowl):
            self.goal = np.asarray(goal_position, dtype=np.float32)

        # Last commanded vel (for dead-reckoning)
        cmd = observations.get("velocity_commands", None)
        if cmd is not None:
            self.last_cmd_body = np.asarray(cmd, dtype=np.float32)

        # Yaw rate from gyro (fallback to commanded wz)
        base_ang_vel = observations.get("base_ang_vel", None)
        yaw_rate = float(base_ang_vel[2]) if base_ang_vel is not None else float(self.last_cmd_body[2]) * self.YAW_SCALE

        # Dead-reckoning prediction
        vx_b = float(self.last_cmd_body[0]) * self.VEL_SCALE
        vy_b = float(self.last_cmd_body[1]) * self.VEL_SCALE
        yaw = float(self.robot_pose[2])
        v_world = _rotz(yaw) @ np.array([vx_b, vy_b], dtype=np.float32)
        pred_xy = self.robot_pose[:2] + v_world * dt
        pred_yaw = _wrap_pi(yaw + yaw_rate * dt)

        # Tag detection
        rgb_image = observations.get("camera_rgb", None)
        detected_tags: Dict[int, dict] = {}
        if rgb_image is not None:
            detected_tags = self.detect_apriltags(rgb_image, visualize=False)
        else:
            if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
                print("[UPDATE] camera_rgb is None")
                self._last_debug_t = time.time()

        # Split known landmarks vs obstacle tags
        known_meas: List[Tuple[np.ndarray, float, float]] = []  # (world_xy, range, weight)
        obstacle_meas: List[Tuple[np.ndarray, float]] = []      # (body_xy, range)
        for tid, info in detected_tags.items():
            rng = float(info["distance"])
            conf = float(info["confidence"])
            pos_cam = np.asarray(info["pose"]["position"], dtype=np.float32)  # (x,y,z) cam frame
            tag_body_xy = (self.R_cam_to_body @ pos_cam[:2]).astype(np.float32)
            if tid in TAG_POSITIONS:
                world_xy = np.asarray(TAG_POSITIONS[tid][:2], dtype=np.float32)
                w = max(0.1, min(conf / 40.0, 1.0))  # weight by confidence
                known_meas.append((world_xy, rng, w))
            else:
                obstacle_meas.append((tag_body_xy, rng))

        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[TAGS] seen={len(detected_tags)} known={len(known_meas)} obstacles={len(obstacle_meas)}")
            self._last_debug_t = time.time()

        # Fuse position: trilateration if >=2 landmarks
        fused_xy = pred_xy.copy()
        if len(known_meas) >= 2:
            trilat_xy = self._range_only_trilaterate(known_meas, init_xy=pred_xy)
            fused_xy = (1.0 - self.TAG_FUSE_BETA) * pred_xy + self.TAG_FUSE_BETA * trilat_xy

        # Commit pose
        self.robot_pose[:2] = fused_xy
        self.robot_pose[2] = pred_yaw

        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[POSE] pred=({pred_xy[0]:.2f},{pred_xy[1]:.2f}) fused=({fused_xy[0]:.2f},{fused_xy[1]:.2f}) "
                  f"yaw={pred_yaw:.2f}rad")
            self._last_debug_t = time.time()

        # Obstacle repulsion (BODY frame)
        rep = np.zeros(2, dtype=np.float32)
        for body_xy, rng in obstacle_meas:
            d = float(np.linalg.norm(body_xy)) + 1e-6
            if d < self.REPULSE_RADIUS:
                rep += (-body_xy) / (d * d)
        if np.any(rep):
            rep /= (np.linalg.norm(rep) + 1e-6)
            rep *= self.REPULSE_GAIN
        self._obs_repulse_body = rep

        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[REPULSE] body=({rep[0]:.2f},{rep[1]:.2f})")
            self._last_debug_t = time.time()

        # Bowl detection + goal setting
        if self.track_bowl:
            depth = observations.get("camera_distance", None)
            bowl = self._detect_bowl_hsv(rgb_image, depth)
            if bowl is None:
                bowl = self._detect_bowl_hough(rgb_image, depth)  # optional fallback

            if bowl is not None:
                u, v, z, score = bowl
                pt_world = self._pixel_depth_to_world(u, v, z)
                direction = pt_world - self.robot_pose[:2]
                d = float(np.linalg.norm(direction)) + 1e-6
                target = pt_world - (BOWL_STANDOFF_M * direction / d)  # stop short of rim
                self.bowl_goal_world = target.astype(np.float32)
                self.bowl_goal_ema = self._ema(self.bowl_goal_ema, self.bowl_goal_world, self.BOWL_EMA_ALPHA)
                self.goal = self.bowl_goal_ema.copy()
                self.bowl_seen_time = now

                if self.DEBUG:
                    print(f"[GOAL][BOWL] world=({pt_world[0]:.2f},{pt_world[1]:.2f}) "
                          f"target=({self.goal[0]:.2f},{self.goal[1]:.2f}) score={score:.2f}")
            else:
                if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
                    reason = self._last_bowl_debug.get("reason", "none")
                    print(f"[BOWL] Not found. Reason: {reason}")
                    self._last_debug_t = time.time()

        # (Optional) Debug GT:
        # robot_pose_gt = observations.get("robot_pose", None)
        # if robot_pose_gt is not None and self.DEBUG:
        #     err = np.linalg.norm(self.robot_pose[:2] - robot_pose_gt[:2])
        #     print(f"[GT] err_xy={err:.2f}m")

    def _range_only_trilaterate(
        self,
        known_meas: List[Tuple[np.ndarray, float, float]],
        init_xy: np.ndarray,
        iters: int = 8,
    ) -> np.ndarray:
        """
        Estimate 2D position from landmark ranges via Gauss-Newton.
        known_meas: list of (world_xy, range, weight)
        """
        x = init_xy.astype(np.float32).copy()
        for _ in range(iters):
            J, r, W = [], [], []
            for world_xy, rng, w in known_meas:
                dx = x[0] - world_xy[0]
                dy = x[1] - world_xy[1]
                dist = math.hypot(dx, dy) + 1e-6
                r.append(dist - rng)
                J.append([dx / dist, dy / dist])
                W.append(w)
            J = np.asarray(J, dtype=np.float32)
            r = np.asarray(r, dtype=np.float32)
            W = np.asarray(W, dtype=np.float32)
            H = J.T @ np.diag(W) @ J + 1e-6 * np.eye(2, dtype=np.float32)
            b = - J.T @ np.diag(W) @ r
            dx = np.linalg.solve(H, b)
            x += dx
            if float(np.linalg.norm(dx)) < 1e-4:
                break
        return x

    # --------------------------- Action ---------------------------

    def get_command(self) -> np.ndarray:
        """
        Return normalized [vx, vy, wz] in BODY frame (each in [-1, 1]).
        """
        # No goal → search
        if self.goal is None:
            cmd = np.array([self.FORWARD_SEARCH_V, 0.0, self.SCAN_WZ], dtype=np.float32)
            if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
                print(f"[CMD][SEARCH] {cmd}")
                self._last_debug_t = time.time()
            return cmd

        # Stop near goal
        p = self.robot_pose[:2]
        yaw = float(self.robot_pose[2])
        to_goal_w = self.goal - p
        dist = float(np.linalg.norm(to_goal_w))
        if dist < self.GOAL_TOL:
            if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
                print("[CMD] Goal reached. Stopping.")
                self._last_debug_t = time.time()
            return np.zeros(3, dtype=np.float32)

        # Heading error & base speed
        desired_yaw = math.atan2(to_goal_w[1], to_goal_w[0])
        heading_err = _wrap_pi(desired_yaw - yaw)
        base_v = min(self.MAX_V, self.K_V * dist)

        # World -> Body linear direction
        to_goal_b = (_rotz(-yaw) @ to_goal_w).astype(np.float32)
        nrm = float(np.linalg.norm(to_goal_b)) + 1e-6
        to_goal_b_unit = to_goal_b / nrm

        v_lin_b = base_v * to_goal_b_unit + self._obs_repulse_body
        wz = np.clip(self.K_W * heading_err, -self.MAX_W, self.MAX_W)

        vx = float(np.clip(v_lin_b[0], -1.0, 1.0))
        vy = float(np.clip(v_lin_b[1], -1.0, 1.0))
        wz = float(np.clip(wz, -1.0, 1.0))

        cmd = np.array([vx, vy, wz], dtype=np.float32)
        if self.DEBUG and time.time() - self._last_debug_t > self.DEBUG_INTERVAL_S:
            print(f"[CMD] dist={dist:.2f} heading_err={heading_err:.2f} -> cmd={cmd} rep={self._obs_repulse_body}")
            self._last_debug_t = time.time()
        return cmd

    # --------------------------- Reset & Debug ---------------------------

    def reset(self) -> None:
        """Reset controller state."""
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.pose_covariance = np.eye(3, dtype=np.float32) * 0.1
        self.goal = None
        self.last_cmd_body = np.zeros(3, dtype=np.float32)
        self.last_update_time = 0.0
        self._obs_repulse_body = np.zeros(2, dtype=np.float32)
        # bowl state
        self.bowl_goal_world = None
        self.bowl_goal_ema = None
        self.bowl_seen_time = 0.0
        self._last_bowl_debug = {}
        if self.DEBUG:
            print("[RESET] Controller reset.")

    def get_debug_info(self) -> dict[str, Any]:
        """Return debug info for logs/visualization."""
        return {
            "robot_pose": self.robot_pose.tolist(),
            "pose_covariance": self.pose_covariance.tolist(),
            "landmark_count": len(self.landmark_map),
            "camera_params": self.camera_params,
            "tag_size": self.tag_size,
            "tag_family": self.tag_family,
            "obs_repulse_body": self._obs_repulse_body.tolist(),
            "goal": None if self.goal is None else self.goal.tolist(),
            "bowl_goal_world": None if self.bowl_goal_world is None else self.bowl_goal_world.tolist(),
            "last_bowl_debug": self._last_bowl_debug,
        }
