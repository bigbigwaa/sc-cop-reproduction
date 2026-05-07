from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ModuleNotFoundError:
    class _FallbackEnv:
        metadata = {}
        def reset(self, *, seed=None, options=None):
            return None
    class _FallbackBox:
        def __init__(self, low, high, shape=None, dtype=None):
            self.low = low
            self.high = high
            self.shape = shape
            self.dtype = dtype
    class _Gym:
        Env = _FallbackEnv
    class _Spaces:
        Box = _FallbackBox
    gym = _Gym()
    spaces = _Spaces()


@dataclass
class VehicleType:
    name: str
    probability: float
    speed_factor: float
    min_gap: float
    accel: float
    decel: float
    sigma: float
    length: float = 5.0


VEHICLE_TYPES = [
    VehicleType("aggressive", 0.20, 1.10, 1.5, 3.0, 5.0, 0.4, 4.8),
    VehicleType("conservative", 0.20, 0.90, 3.0, 2.2, 4.0, 0.2, 4.8),
    VehicleType("normal", 0.50, 1.00, 2.5, 2.6, 4.5, 0.5, 4.8),
    VehicleType("truck_bus", 0.10, 0.85, 4.0, 1.5, 3.0, 0.2, 12.0),
]


class ToyRampMergeEnv(gym.Env):
    """Python-only ramp-merging environment for quick code tests."""

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        config = dict(config or {})
        self.dt = float(config.get("dt", 0.2))
        self.max_episode_steps = int(config.get("max_episode_steps", 250))
        self.target_speed = float(config.get("target_speed", 30.0))
        self.merge_start = float(config.get("merge_start", 800.0))
        self.merge_end = float(config.get("merge_end", 1200.0))
        self.road_end = float(config.get("road_end", 1600.0))
        self.start_x = float(config.get("start_x", 650.0))
        self.lane_width = float(config.get("lane_width", 3.2))
        self.action_low = np.asarray(config.get("action_low", [-5.0, -0.5]), dtype=np.float32)
        self.action_high = np.asarray(config.get("action_high", [5.0, 0.5]), dtype=np.float32)
        self.include_collision_penalty = bool(config.get("include_collision_penalty", False))
        self.collision_reward_penalty = float(config.get("collision_reward_penalty", 10.0))
        self.reward_weights = dict(config.get("reward_weights", {}))
        self.reward_weights.setdefault("speed", 1.0)
        self.reward_weights.setdefault("smooth", 0.03)
        self.reward_weights.setdefault("success", 15.0)
        self.reward_weights.setdefault("exist", 0.01)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(low=self.action_low, high=self.action_high, dtype=np.float32)
        self.np_random = np.random.default_rng()
        self.step_count = 0
        self.ego = None
        self.background: List[Dict[str, Any]] = []
        self.prev_accel = 0.0
        self.last_info: Dict[str, Any] = {}

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.step_count = 0
        self.prev_accel = 0.0
        self.ego = {
            "x": self.start_x + float(self.np_random.normal(0.0, 5.0)),
            "y": 0.0,
            "vx": float(self.np_random.uniform(18.0, 23.0)),
            "vy": 0.0,
            "accel": 0.0,
            "heading": 0.0,
        }
        self.background = self._spawn_background_traffic()
        self.last_info = {"success": False, "collision": False, "timeout": False, "cost": 0.0}
        return self._get_obs(), dict(self.last_info)

    def _sample_vehicle_type(self) -> VehicleType:
        probs = np.asarray([v.probability for v in VEHICLE_TYPES], dtype=np.float64)
        idx = int(self.np_random.choice(len(VEHICLE_TYPES), p=probs / probs.sum()))
        return VEHICLE_TYPES[idx]

    def _spawn_background_traffic(self) -> List[Dict[str, Any]]:
        vehicles: List[Dict[str, Any]] = []
        for lane in [1, 2, 3]:
            x = self.merge_start - 120.0 + float(self.np_random.uniform(-20.0, 20.0))
            while x < self.road_end + 200.0:
                vt = self._sample_vehicle_type()
                x += float(self.np_random.uniform(22.0, 55.0)) + vt.min_gap
                vehicles.append({"x": x, "lane": lane, "y": lane * self.lane_width, "vx": self.target_speed * vt.speed_factor + float(self.np_random.normal(0.0, 1.0)), "type": vt})
        return vehicles

    def step(self, action):
        if self.ego is None:
            raise RuntimeError("reset must be called before step")
        self.step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        accel = float(action[0])
        steer = float(action[1])
        jerk = (accel - self.prev_accel) / max(self.dt, 1e-6)
        self.prev_accel = accel
        ego = self.ego
        ego["accel"] = accel
        ego["vx"] = float(np.clip(ego["vx"] + accel * self.dt, 0.0, 36.0))
        ego["vy"] = float(np.clip(steer * 5.0, -4.0, 4.0))
        ego["x"] = float(ego["x"] + ego["vx"] * self.dt)
        ego["y"] = float(np.clip(ego["y"] + ego["vy"] * self.dt, 0.0, 3.0 * self.lane_width))
        ego["heading"] = float(np.arctan2(ego["vy"], max(ego["vx"], 1e-3)))
        self._update_background()
        collision = self._detect_collision()
        success = self._is_success()
        timeout = self._is_timeout()
        terminated = bool(collision or success or timeout)
        truncated = bool(self.step_count >= self.max_episode_steps and not terminated)
        cost = 1.0 if collision else 0.0
        reward = self._reward(jerk, success, collision)
        info = {"success": bool(success), "collision": bool(collision), "timeout": bool(timeout or truncated), "cost": float(cost), "x": float(ego["x"]), "y": float(ego["y"]), "speed": float(ego["vx"]), "lane_category": int(self._lane_category())}
        self.last_info = info
        return self._get_obs(), float(reward), terminated, truncated, info

    def _update_background(self) -> None:
        for veh in self.background:
            vt: VehicleType = veh["type"]
            desired = self.target_speed * vt.speed_factor + float(self.np_random.normal(0.0, vt.sigma * 0.2))
            dv = np.clip(desired - veh["vx"], -vt.decel * self.dt, vt.accel * self.dt)
            veh["vx"] = float(np.clip(veh["vx"] + dv, 4.0, 38.0))
            veh["x"] = float(veh["x"] + veh["vx"] * self.dt)
            if veh["x"] > self.road_end + 300.0:
                veh["x"] = self.merge_start - float(self.np_random.uniform(150.0, 250.0))

    def _lane_category(self) -> int:
        if self.ego is None:
            return 0
        return int(np.clip(round(float(self.ego["y"]) / self.lane_width), 0, 6))

    def _detect_collision(self) -> bool:
        assert self.ego is not None
        ex = float(self.ego["x"])
        ey = float(self.ego["y"])
        for veh in self.background:
            dx = abs(float(veh["x"]) - ex)
            dy = abs(float(veh["y"]) - ey)
            length = 0.5 * (4.8 + float(veh["type"].length))
            if dx < max(4.5, length) and dy < 1.7:
                return True
        return False

    def _is_success(self) -> bool:
        assert self.ego is not None
        return bool(float(self.ego["x"]) > self.merge_end and float(self.ego["y"]) >= 0.75 * self.lane_width)

    def _is_timeout(self) -> bool:
        assert self.ego is not None
        return bool(float(self.ego["x"]) > self.merge_end and float(self.ego["y"]) < 0.75 * self.lane_width)

    def _reward(self, jerk: float, success: bool, collision: bool) -> float:
        assert self.ego is not None
        w = self.reward_weights
        reward = w["speed"] * min(float(self.ego["vx"]), self.target_speed) / self.target_speed - w["smooth"] * abs(float(jerk)) + (w["success"] if success else 0.0) - w["exist"]
        if self.include_collision_penalty and collision:
            reward -= self.collision_reward_penalty
        return float(reward)

    def _get_obs(self) -> np.ndarray:
        if self.ego is None:
            return np.zeros(14, dtype=np.float32)
        ego = self.ego
        x_norm = np.clip((float(ego["x"]) - self.start_x) / max(self.road_end - self.start_x, 1.0), 0.0, 1.0)
        y_norm = np.clip(float(ego["y"]) / (3.0 * self.lane_width), 0.0, 1.0)
        vx_norm = np.clip(float(ego["vx"]) / 33.3, 0.0, 1.5)
        vy_norm = np.clip(float(ego["vy"]) / 5.0, -1.0, 1.0)
        acc_norm = np.clip(float(ego["accel"]) / 5.0, -1.0, 1.0)
        lane_onehot = np.zeros(7, dtype=np.float32)
        lane_onehot[self._lane_category()] = 1.0
        heading = float(ego["heading"])
        obs = np.concatenate([np.asarray([x_norm, y_norm, vx_norm, vy_norm, acc_norm], dtype=np.float32), lane_onehot, np.asarray([np.sin(heading), np.cos(heading)], dtype=np.float32)])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def close(self):
        return None
