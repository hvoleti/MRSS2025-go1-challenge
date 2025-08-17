"""
Navigation Controller base class for Go1 Challenge.

This class handles robot localization and navigation command generation.
@MRSS25: You have to implement the core methods to complete the navigation system.
"""

from __future__ import annotations

import numpy as np
import torch
import cv2
import time
import os
import math
from typing import Any, Dict, List, Tuple

from pyapriltags import Detector

save_dir = "robot_camera_images"
os.makedirs(save_dir, exist_ok=True)

# Position of the tags in the arena (world frame, meters).
# NOTE: These are your fixed LANDMARKS. Any detected tag ID NOT in this dict
# is treated as a moving OBSTACLE marker.
TAG_POSITIONS: Dict[int, List[float]] = {
    0: [1.25,  2.40, 0.5],
    1: [-1.25, 2.40, 0.5],
    2: [-2.40, 1.25, 0.5],
    3: [-2.40,-1.25, 0.5],
    4: [ 2.40, 1.25, 0.5],
    5: [ 2.40,-1.25, 0.5],
    6: [ 1.25,-2.40, 0.5],
    7: [-1.25,-2.40, 0.5],
}  # Tags that are not here are obstacles, not landmarks


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rotz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s],
                     [s,  c]], dtype=np.float32)


class NavController:
    """
    Base Navigation Controller for Go1 robot navigation with AprilTag localization.

    The controller receives observations at regular intervals and maintains internal
    state for robot pose estimation and navigation planning.
    """

    def __init__(
        self,
        camera_params: tuple[float, float, float, float],
        tag_size: float = 0.16,
        tag_family: str = "tag36h11",
    ):
        """
        Initialize the navigation controller.

        Args:
            camera_params: Camera intrinsics (fx, fy, cx, cy) for AprilTag detection
            tag_size: Physical size of AprilTags in meters (length of black square)
            tag_family: AprilTag family name (e.g., "tag36h11")
        """
        # --- Camera / AprilTag ---
        self.camera_params = camera_params
        self.frame_counter = 0 
        self.red_goal_active = False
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

        # --- Robot state (world frame) ---
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [x, y, yaw]
        self.pose_covariance = np.eye(3, dtype=np.float32) * 0.1

        # Goal (world frame)
        self.goal: np.ndarray | None = None

        # Landmarks map (optional cache)
        self.landmark_map: Dict[int, np.ndarray] = {
            lid: np.asarray(pos, dtype=np.float32) for lid, pos in TAG_POSITIONS.items()
        }

        # Timing and last command for dead-reckoning
        self.last_update_time: float = 0.0
        self.last_cmd_body = np.zeros(3, dtype=np.float32)  # [vx, vy, wz] last commanded

        # --- Control / dynamics scales (tune if needed) ---
        self.VEL_SCALE = 1.0     # normalized -> m/s (approx)
        self.YAW_SCALE = 1.0     # normalized -> rad/s (approx)
        self.MAX_V = 1.0         # clip linear speed (m/s normalized scale)
        self.MAX_W = 1.0         # clip angular speed

        # Gains
        self.K_V = 0.8           # gain toward goal (linear)
        self.K_W = 1.2           # yaw gain to face goal
        self.GOAL_SLOW_DIST = 0.6   # start slowing near goal (m)
        self.GOAL_TOL = 0.15        # consider reached (m)

        # Complementary fusion weight for tag-based position correction
        self.TAG_FUSE_BETA = 0.35  # 0=dead-reckon only, 1=trust tags fully

        # Obstacle repulsion
        self.REPULSE_GAIN = 0.6
        self.REPULSE_RADIUS = 1.2  # (m) influence distance
        self.REPULSE_EPS = 1e-2

        # Camera-to-robot extrinsic (approx). If camera is roughly at head, forward-facing:
        # We assume camera frame ~= robot body frame for 2D nav (x forward, y left).
        # For more accuracy, set a measured transform here.
        self.R_cam_to_body = np.eye(2, dtype=np.float32)

        # Cache of latest obstacle vectors in BODY frame (for get_command)
        self._obs_repulse_body = np.zeros(2, dtype=np.float32)

    # --------------------------- AprilTag utils ---------------------------

    def detect_apriltags(self, rgb_image: torch.Tensor, visualize: bool = False) -> dict[int, dict]:
        """
        Detect AprilTags in RGB image and estimate their poses.

        Returns a dictionary keyed by tag_id with:
          - pose.position: [x,y,z] in camera frame
          - pose.rotation_matrix: 3x3
          - distance: float
          - confidence: float
        """
        try:
            # Convert tensor to numpy and ensure correct format
            if isinstance(rgb_image, torch.Tensor):
                image_np = rgb_image.detach().cpu().numpy()
            else:
                image_np = rgb_image

            # Ensure uint8
            if image_np.dtype != np.uint8:
                if image_np.max() <= 1.0:
                    image_np = (image_np * 255).astype(np.uint8)
                else:
                    image_np = image_np.astype(np.uint8)

            # Gray
            if len(image_np.shape) == 3:
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_np

            tags = self.at_detector.detect(
                gray, estimate_tag_pose=True,
                camera_params=self.camera_params, tag_size=self.tag_size
            )

            detected_tags: Dict[int, dict] = {}
            for tag in tags:
                pos = tag.pose_t.flatten()  # camera->tag translation in camera frame
                R = tag.pose_R
                dist = float(np.linalg.norm(pos))
                detected_tags[tag.tag_id] = {
                    "corners": tag.corners.tolist(),
                    "center": tag.center.tolist(),
                    "pose": {
                        "position": pos.tolist(),
                        "rotation_matrix": R.tolist(),
                    },
                    "distance": dist,
                    "confidence": float(tag.decision_margin),
                }

            if visualize:
                self._save_visualization_image(
                    image_np, tags, f"tags_{'_'.join(map(str, sorted(detected_tags.keys())))}"
                )
            return detected_tags

        except Exception as e:
            print(f"[ERROR] AprilTag detection failed: {e}")
            return {}

    def _save_visualization_image(self, image_np: np.ndarray, tags: list, prefix: str):
        """Save visualization image with detected tags to disk."""
        try:
            if len(image_np.shape) == 3:
                gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
                vis_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            else:
                vis_image = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)

            for tag in tags:
                corners = tag.corners.astype(int)
                for idx in range(len(corners)):
                    cv2.line(vis_image, tuple(corners[idx - 1]), tuple(corners[idx]), (0, 255, 0), 2)
                center = tag.center.astype(int)
                cv2.putText(vis_image, f"ID:{tag.tag_id}",
                            org=(center[0] - 20, center[1] - 10),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.6,
                            color=(0, 0, 255), thickness=2)
                distance = np.linalg.norm(tag.pose_t)
                cv2.putText(vis_image, f"{distance:.2f}m",
                            org=(center[0] - 20, center[1] + 15),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5,
                            color=(255, 0, 0), thickness=1)

            timestamp = int(time.time() * 1000)
            os.makedirs("apriltag_detection/", exist_ok=True)
            filename = f"apriltag_detection/{prefix}_{timestamp}.jpg"
            vis_image_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filename, vis_image_bgr)
            print(f"[INFO] Saved visualization to {filename}")
        except Exception as e:
            print(f"[WARNING] Failed to save visualization: {e}")

    # --------------------------- @MRSS25: core logic ---------------------------

    def update(self, observations: dict[str, Any]) -> None:
        """
        Update internal navigation state based on sensor observations.

        Args:
            observations dict may include:
             - 'base_ang_vel': (3,) [roll_rate, pitch_rate, yaw_rate]  rad/s
             - 'velocity_commands': (3,) last commanded normalized [vx, vy, wz]
             - 'goal_position': (2,) goal [x,y] in world
             - 'robot_pose': (3,) GT [x,y,yaw] (SIM ONLY; for debugging)
             - 'camera_rgb': (H,W,3) image
        """
        now = time.time()
        dt = (now - self.last_update_time) if self.last_update_time > 0 else 0.02
        self.last_update_time = now

        # Goal update
        goal_position = observations.get("goal_position", None)
        if goal_position is not None:
            self.goal = np.asarray(goal_position, dtype=np.float32)

        # Read last commanded (for dead-reckoning). If not provided, keep previous.
        cmd = observations.get("velocity_commands", None)
        if cmd is not None:
            self.last_cmd_body = np.asarray(cmd, dtype=np.float32)

        # Yaw integration (gyro preferred)
        yaw_rate_meas = 0.0
        base_ang_vel = observations.get("base_ang_vel", None)
        if base_ang_vel is not None:
            yaw_rate_meas = float(base_ang_vel[2])
        else:
            # fallback to commanded wz (scaled)
            yaw_rate_meas = float(self.last_cmd_body[2]) * self.YAW_SCALE

        # Dead-reckoning prediction (integrate body vel -> world)
        vx_b = float(self.last_cmd_body[0]) * self.VEL_SCALE
        vy_b = float(self.last_cmd_body[1]) * self.VEL_SCALE
        yaw = float(self.robot_pose[2])
        R_bw = _rotz(yaw)  # body->world
        v_world = R_bw @ np.array([vx_b, vy_b], dtype=np.float32)

        pred_xy = self.robot_pose[:2] + v_world * dt
        pred_yaw = _wrap_pi(yaw + yaw_rate_meas * dt)

        # AprilTag detection (for correction)
        detected_tags: Dict[int, dict] = {}
        rgb_image = observations.get("camera_rgb", None)
        if rgb_image is not None:
            print("rgb is not none, can see image")
            #trying not to use april tags but dynamic goal approach - red pixels
            red_goal = self._detect_red_blob(rgb_image)
            self.frame_counter += 1
            bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            filename = f"{save_dir}/frame_{self.frame_counter:04d}.png"
            cv2.imwrite(filename, bgr_image)

            if red_goal is not None:
                self.red_goal_active = True
                # Red found → set goal in world frame in front of robot
                goal_direction = red_goal / (np.linalg.norm(red_goal) + 1e-6)
                self.goal = self.robot_pose[:2] + 1.0 * goal_direction  # Fixed 1m forward
                print(f"[INFO] red_goal vector: {red_goal}")
                print(f"[INFO] setting goal to: {self.goal}")

                if np.linalg.norm(self.goal - self.robot_pose[:2]) < 0.2:
                    print("Close by, reached goal")

            elif self.red_goal_active:
                # Keep the previous red goal until robot reaches it
                if np.linalg.norm(self.goal - self.robot_pose[:2]) < 0.2:  # threshold for "reached"
                    self.red_goal_active = False
                    # pick next AprilTag goal
                    tag_ids = list(TAG_POSITIONS.keys())
                    tag_id = tag_ids[self.frame_counter % len(tag_ids)]
                    self.goal = np.asarray(TAG_POSITIONS[tag_id][:2], dtype=np.float32)
                    # else: keep current red goal
            else:
                # No red detected and no active red goal → explore using AprilTags
                tag_ids = list(TAG_POSITIONS.keys())
                tag_id = tag_ids[self.frame_counter % len(tag_ids)]
                self.goal = np.asarray(TAG_POSITIONS[tag_id][:2], dtype=np.float32)
            # if red_goal is None:
            #     # No red detected, maybe put a default very far so agent stops or waits
            #     red_goal = np.array([0.0, 0.0])  # or some safe default direction

            # # Overwrite goal with red-object direction, scaled some meters ahead
            # observations["goal_position"] = (self.robot_pose[:2] + 1.5 * red_goal).astype(np.float32)
            # #detected_tags = self.detect_apriltags(rgb_image, visualize=False)

        # Split known-landmark tags vs obstacle tags
        known_meas: List[Tuple[np.ndarray, float, float]] = []  # (world_xy, range, weight)
        obstacle_meas: List[Tuple[np.ndarray, float]] = []      # (body_xy, range)

        for tid, info in detected_tags.items():
            rng = float(info["distance"])
            conf = float(info["confidence"])
            pos_cam = np.asarray(info["pose"]["position"], dtype=np.float32)  # cam->tag (cam frame)

            # For obstacles, we only need repulsion in BODY frame.
            # Approx camera frame ~= body frame for planar nav:
            tag_body_xy = (self.R_cam_to_body @ pos_cam[:2]).astype(np.float32)

            if tid in TAG_POSITIONS:
                world_xy = np.asarray(TAG_POSITIONS[tid][:2], dtype=np.float32)
                # weight by confidence, clip range
                w = max(0.1, min(conf / 40.0, 1.0))
                known_meas.append((world_xy, rng, w))
            else:
                obstacle_meas.append((tag_body_xy, rng))

        # Position correction using range-only multilateration (>=2 known tags)
        fused_xy = pred_xy.copy()
        if len(known_meas) >= 2:
            fused_xy = self._range_only_trilaterate(known_meas, init_xy=pred_xy)
            # complementary fusion
            fused_xy = (1.0 - self.TAG_FUSE_BETA) * pred_xy + self.TAG_FUSE_BETA * fused_xy

        # Update state
        self.robot_pose[:2] = fused_xy
        self.robot_pose[2] = pred_yaw

        # Build obstacle repulsion vector in BODY frame for get_command()
        rep = np.zeros(2, dtype=np.float32)
        for body_xy, rng in obstacle_meas:
            d = max(self.REPULSE_EPS, float(np.linalg.norm(body_xy)))
            if d < self.REPULSE_RADIUS:
                # repulse along negative direction of obstacle vector
                rep += (-body_xy / (d**2 + 1e-6)).astype(np.float32)
        # Scale
        if np.any(rep):
            nrm = float(np.linalg.norm(rep)) + 1e-6
            rep = self.REPULSE_GAIN * rep / nrm
        self._obs_repulse_body = rep

        # Optional: print detections for debug
        # if detected_tags:
        #     print(f"[NavController] Tags seen: {list(detected_tags.keys())}  Pose est: {self.robot_pose}")

        # (SIM ONLY) You can compare to GT if provided
        # robot_pose_gt = observations.get("robot_pose", None)
        # if robot_pose_gt is not None:
        #     pass  # e.g., log error

    def _range_only_trilaterate(
        self,
        known_meas: List[Tuple[np.ndarray, float, float]],
        init_xy: np.ndarray,
        iters: int = 8,
    ) -> np.ndarray:
        """
        Estimate 2D position from landmark ranges via Gauss-Newton least squares.
        known_meas: list of (world_xy, range, weight)
        """
        x = init_xy.astype(np.float32).copy()
        for _ in range(iters):
            J = []
            r = []
            W = []
            for world_xy, rng, w in known_meas:
                dx = x[0] - world_xy[0]
                dy = x[1] - world_xy[1]
                dist = math.hypot(dx, dy) + 1e-6
                # residual: predicted - measured
                r.append(dist - rng)
                J.append([dx / dist, dy / dist])  # gradient wrt x,y
                W.append(w)
            J = np.asarray(J, dtype=np.float32)
            r = np.asarray(r, dtype=np.float32)
            W = np.asarray(W, dtype=np.float32)
            # Weighted normal equations: (J^T W J) dx = -J^T W r
            Wmat = np.diag(W)
            H = J.T @ Wmat @ J + 1e-6 * np.eye(2, dtype=np.float32)
            b = - J.T @ Wmat @ r
            dx = np.linalg.solve(H, b)
            x += dx
            if float(np.linalg.norm(dx)) < 1e-4:
                break
        return x

    def get_command(self) -> np.ndarray:
        """
        Generate velocity command based on current navigation state.

        Returns:
            np.ndarray(3,) = [lin_vel_x, lin_vel_y, ang_vel_z] in BODY frame, each in [-1, 1].
        """
        # If no goal yet -> stop
        if self.goal is None:
            return np.zeros(3, dtype=np.float32)

        # Vector to goal in WORLD
        p = self.robot_pose[:2]
        yaw = float(self.robot_pose[2])
        to_goal_w = self.goal - p
        dist = float(np.linalg.norm(to_goal_w))

        # Stop near goal
        if dist < self.GOAL_TOL:
            return np.zeros(3, dtype=np.float32)

        # Desired heading in WORLD and heading error
        desired_yaw = math.atan2(to_goal_w[1], to_goal_w[0])
        heading_err = _wrap_pi(desired_yaw - yaw)

        # Base forward speed: ramp with distance, capped
        base_v = min(self.MAX_V, self.K_V * dist)
        # Convert desired world direction into BODY frame linear components
        to_goal_b = (_rotz(-yaw) @ to_goal_w).astype(np.float32)
        if np.linalg.norm(to_goal_b) > 1e-6:
            to_goal_b_unit = to_goal_b / (np.linalg.norm(to_goal_b) + 1e-6)
        else:
            to_goal_b_unit = np.zeros_like(to_goal_b)

        # Linear command toward goal (body frame)
        v_lin_b = base_v * to_goal_b_unit

        # Add obstacle repulsion (already BODY frame)
        v_lin_b += self._obs_repulse_body

        # Angular command to face goal
        wz = self.K_W * heading_err

        # Clip to normalized ranges [-1,1] (env expects normalized commands)
        vx = float(np.clip(v_lin_b[0], -1.0, 1.0))
        vy = float(np.clip(v_lin_b[1], -1.0, 1.0))
        wz = float(np.clip(wz, -self.MAX_W, self.MAX_W))

        return np.array([vx, vy, wz], dtype=np.float32)

    def reset(self) -> None:
        """
        Reset the navigation controller state.
        """
        # Pose and covariance
        self.robot_pose = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.pose_covariance = np.eye(3, dtype=np.float32) * 0.1

        # Goal cleared (env will set it on next update)
        self.goal = None

        # Last command, timers, repulsion
        self.last_cmd_body = np.zeros(3, dtype=np.float32)
        self.last_update_time = 0.0
        self._obs_repulse_body = np.zeros(2, dtype=np.float32)

    def get_debug_info(self) -> dict[str, Any]:
        """Get debug information for visualization/logging."""
        return {
            "robot_pose": self.robot_pose.tolist(),
            "pose_covariance": self.pose_covariance.tolist(),
            "landmark_count": len(self.landmark_map),
            "camera_params": self.camera_params,
            "tag_size": self.tag_size,
            "tag_family": self.tag_family,
            "obs_repulse_body": self._obs_repulse_body.tolist(),
            "goal": None if self.goal is None else self.goal.tolist(),
        }

    def _detect_red_blob(self, rgb_image: np.ndarray) -> np.ndarray | None:
        """
        Detect the largest red blob in the image and estimate its direction in robot frame.
        Returns a 2D direction vector [x, y] in robot (body) frame if found, else None.
        """
        try:
            if rgb_image is None:
                print("[DEBUG] rgb_image is None")
                return None

            # Convert RGB -> BGR for OpenCV
            bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

            # Red hue range (two parts)
            lower_red1 = np.array([0, 120, 70])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 120, 70])
            upper_red2 = np.array([180, 255, 255])

            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask = mask1 | mask2

            # Save mask for debugging
            cv2.imwrite(f"debug_mask.png", mask)

            # Find largest contour (biggest red object)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                print("[DEBUG] No red contours found")
                return None

            largest = max(contours, key=cv2.contourArea)
            M = cv2.moments(largest)
            if M["m00"] == 0:
                print("[DEBUG] Largest contour has zero area")
                return None

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            print(f"[DEBUG] Red blob centroid: ({cx}, {cy})")

            # Back-project pixel (cx, cy) to a ray in camera frame
            fx, fy, cx0, cy0 = self.camera_params
            x_cam = (cx - cx0) / fx
            y_cam = (cy - cy0) / fy

            # Direction vector in camera frame (z=1)
            dir_cam = np.array([x_cam, y_cam, 1.0], dtype=np.float32)

            # Simplify: just use x,y direction in BODY frame
            goal_body = dir_cam[:2] / np.linalg.norm(dir_cam[:2])
            print(f"[DEBUG] Goal direction (body frame): {goal_body}")

            return goal_body
        except Exception as e:
            print(f"[ERROR] Red detection failed: {e}")
            return None
