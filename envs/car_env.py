import math
import os
from contextlib import contextmanager
from typing import Optional

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces


class SimpleCarEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None, max_steps: int = 400):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0] * 8 + [-math.pi, -1.0], dtype=np.float32),
            high=np.array([1.0] * 8 + [math.pi, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.client_id = -1
        self.robot_id = None
        self.goal_id = None
        self.obstacle_ids = []
        self.plane_id = None
        self.wall_ids = []

        self.left_wheels = [2, 4]
        self.right_wheels = [3, 5]

        self.goal_position = np.zeros(3, dtype=np.float32)
        self.previous_goal_distance = 0.0
        self.step_count = 0
        self.np_random = None

        self.ray_angles = np.deg2rad([-75, -45, -15, 0, 15, 45, 75])
        self.ray_length = 3.0
        self.forward_speed = 12.0
        self.turn_delta = 5.0

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if self.client_id < 0:
            self._connect()
        self.np_random, _ = gym.utils.seeding.np_random(seed)

        # PyBullet's bundled Husky URDF emits repeated inertial warnings on load.
        # Silence that narrow section so PPO logs stay readable for training.
        with self._suppress_pybullet_output():
            p.resetSimulation(physicsClientId=self.client_id)
            p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
            p.setGravity(0, 0, -9.8, physicsClientId=self.client_id)
            p.setTimeStep(1.0 / 30.0, physicsClientId=self.client_id)

            self.plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client_id)
            self.robot_id = p.loadURDF(
                "husky/husky.urdf",
                basePosition=[0.0, 0.0, 0.1],
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, 0.0]),
                physicsClientId=self.client_id,
            )

            self._build_walls()
            self._spawn_obstacles()
            self._spawn_goal()

        self.step_count = 0
        self.previous_goal_distance = self._goal_distance()
        self._apply_action(0)

        observation = self._get_observation()
        info = {"goal_distance": self.previous_goal_distance}
        return observation, info

    def step(self, action):
        self.step_count += 1
        self._apply_action(int(action))

        for _ in range(8):
            p.stepSimulation(physicsClientId=self.client_id)
            if self.render_mode == "human":
                self._update_camera()

        observation = self._get_observation()
        goal_distance = self._goal_distance()
        progress = self.previous_goal_distance - goal_distance
        self.previous_goal_distance = goal_distance

        collision = self._has_collision()
        reached_goal = goal_distance < 0.6
        truncated = self.step_count >= self.max_steps
        terminated = collision or reached_goal

        reward = 0.02 + 3.0 * progress
        if collision:
            reward -= 10.0
        if reached_goal:
            reward += 20.0
        if abs(progress) < 1e-3:
            reward -= 0.01

        info = {
            "goal_distance": goal_distance,
            "progress": progress,
            "collision": collision,
            "reached_goal": reached_goal,
        }
        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            return None

        width, height, view_matrix, proj_matrix = self._camera_matrices()
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client_id,
        )
        rgb = np.reshape(rgba, (height, width, 4))[:, :, :3]
        return rgb

    def close(self):
        if self.client_id >= 0:
            p.disconnect(self.client_id)
            self.client_id = -1

    def _connect(self):
        connection_mode = p.GUI if self.render_mode == "human" else p.DIRECT
        self.client_id = p.connect(connection_mode)

    @contextmanager
    def _suppress_pybullet_output(self):
        stdout_fd = os.dup(1)
        stderr_fd = os.dup(2)
        try:
            with open(os.devnull, "w", encoding="utf-8") as devnull:
                os.dup2(devnull.fileno(), 1)
                os.dup2(devnull.fileno(), 2)
                yield
        finally:
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)

    def _build_walls(self):
        self.wall_ids = []
        wall_half_extents = [5.5, 0.1, 0.3]
        wall_shape = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=wall_half_extents, physicsClientId=self.client_id
        )
        wall_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=wall_half_extents,
            rgbaColor=[0.2, 0.2, 0.2, 1.0],
            physicsClientId=self.client_id,
        )
        placements = [
            ([0.0, 5.5, 0.3], 0.0),
            ([0.0, -5.5, 0.3], 0.0),
            ([5.5, 0.0, 0.3], math.pi / 2),
            ([-5.5, 0.0, 0.3], math.pi / 2),
        ]
        for position, yaw in placements:
            wall_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=wall_shape,
                baseVisualShapeIndex=wall_visual,
                basePosition=position,
                baseOrientation=p.getQuaternionFromEuler([0.0, 0.0, yaw]),
                physicsClientId=self.client_id,
            )
            self.wall_ids.append(wall_id)

    def _spawn_obstacles(self):
        self.obstacle_ids = []
        obstacle_count = 3
        for _ in range(obstacle_count):
            half_x = float(self.np_random.uniform(0.2, 0.45))
            half_y = float(self.np_random.uniform(0.2, 0.45))
            collision_shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[half_x, half_y, 0.3],
                physicsClientId=self.client_id,
            )
            visual_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[half_x, half_y, 0.3],
                rgbaColor=[0.8, 0.3, 0.3, 1.0],
                physicsClientId=self.client_id,
            )

            while True:
                x = float(self.np_random.uniform(-3.5, 3.5))
                y = float(self.np_random.uniform(-3.5, 3.5))
                if np.linalg.norm([x, y]) > 1.8:
                    break

            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=[x, y, 0.3],
                physicsClientId=self.client_id,
            )
            self.obstacle_ids.append(obstacle_id)

    def _spawn_goal(self):
        while True:
            x = float(self.np_random.uniform(2.5, 4.5))
            y = float(self.np_random.uniform(-3.5, 3.5))
            if np.linalg.norm([x, y]) > 2.5:
                break

        self.goal_position = np.array([x, y, 0.1], dtype=np.float32)
        visual_shape = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=0.35,
            length=0.1,
            rgbaColor=[0.2, 0.8, 0.2, 1.0],
            physicsClientId=self.client_id,
        )
        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=visual_shape,
            basePosition=self.goal_position.tolist(),
            physicsClientId=self.client_id,
        )

    def _apply_action(self, action: int):
        left_speed = self.forward_speed
        right_speed = self.forward_speed

        if action == 1:
            left_speed -= self.turn_delta
            right_speed += self.turn_delta
        elif action == 2:
            left_speed += self.turn_delta
            right_speed -= self.turn_delta

        for joint in self.left_wheels:
            p.setJointMotorControl2(
                self.robot_id,
                joint,
                p.VELOCITY_CONTROL,
                targetVelocity=left_speed,
                force=35,
                physicsClientId=self.client_id,
            )
        for joint in self.right_wheels:
            p.setJointMotorControl2(
                self.robot_id,
                joint,
                p.VELOCITY_CONTROL,
                targetVelocity=right_speed,
                force=35,
                physicsClientId=self.client_id,
            )

    def _get_observation(self):
        base_position, base_orientation = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client_id
        )
        _, _, yaw = p.getEulerFromQuaternion(base_orientation)
        linear_velocity, _ = p.getBaseVelocity(self.robot_id, physicsClientId=self.client_id)
        speed = float(np.linalg.norm(linear_velocity[:2]))

        goal_vector = self.goal_position[:2] - np.array(base_position[:2], dtype=np.float32)
        goal_distance = float(np.linalg.norm(goal_vector))
        goal_angle = math.atan2(goal_vector[1], goal_vector[0]) - yaw
        goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))

        ray_distances = self._raycast_distances(np.array(base_position), yaw)
        normalized_goal_distance = min(goal_distance / 5.0, 1.0)
        normalized_speed = float(np.clip(speed / 5.0, -1.0, 1.0))

        observation = np.array(
            list(ray_distances) + [normalized_goal_distance, goal_angle, normalized_speed],
            dtype=np.float32,
        )
        return observation

    def _raycast_distances(self, base_position: np.ndarray, yaw: float):
        ray_from = []
        ray_to = []
        origin = np.array([base_position[0], base_position[1], 0.2], dtype=np.float32)

        for angle in self.ray_angles:
            ray_yaw = yaw + angle
            direction = np.array([math.cos(ray_yaw), math.sin(ray_yaw), 0.0], dtype=np.float32)
            ray_from.append(origin.tolist())
            ray_to.append((origin + direction * self.ray_length).tolist())

        results = p.rayTestBatch(ray_from, ray_to, physicsClientId=self.client_id)
        distances = []
        for result in results:
            hit_fraction = result[2]
            distances.append(float(hit_fraction))
        return distances

    def _goal_distance(self) -> float:
        base_position, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client_id
        )
        return float(np.linalg.norm(self.goal_position[:2] - np.array(base_position[:2])))

    def _has_collision(self) -> bool:
        for obstacle_id in self.obstacle_ids:
            if p.getContactPoints(
                bodyA=self.robot_id,
                bodyB=obstacle_id,
                physicsClientId=self.client_id,
            ):
                return True

        for wall_id in self.wall_ids:
            if p.getContactPoints(
                bodyA=self.robot_id,
                bodyB=wall_id,
                physicsClientId=self.client_id,
            ):
                return True

        return False

    def _update_camera(self):
        width, height, view_matrix, proj_matrix = self._camera_matrices()
        p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client_id,
        )

    def _camera_matrices(self):
        base_position, _ = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client_id
        )
        target = [base_position[0], base_position[1], 0.0]
        camera = [base_position[0] - 4.0, base_position[1], 4.5]
        view_matrix = p.computeViewMatrix(camera, target, [0.0, 0.0, 1.0])
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60.0, aspect=960 / 720, nearVal=0.1, farVal=100.0
        )
        return 960, 720, view_matrix, proj_matrix
