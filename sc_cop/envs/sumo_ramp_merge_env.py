from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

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

from .build_sumo_net import build_network


class SumoRampMergeEnv(gym.Env):
    """SUMO ramp-merging environment for SC-COP reproduction."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()
        config = dict(config or {})
        self.config = config
        self.sumo_cfg = Path(config.get("sumo_cfg", "sumo/generated/ramp_merge.sumocfg"))
        self.gui = bool(config.get("gui", False))
        self.build_if_missing = bool(config.get("build_if_missing", True))
        self.max_episode_steps = int(config.get("max_episode_steps", 600))
        self.dt = float(config.get("dt", 0.2))
        self.target_speed = float(config.get("target_speed", 30.0))
        self.merge_start = float(config.get("merge_start", 800.0))
        self.merge_end = float(config.get("merge_end", 1200.0))
        self.road_end = float(config.get("road_end", 2000.0))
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
        self.traci = None
        self.conn = None
        self.label = f"sc_cop_{uuid.uuid4().hex[:8]}"
        self.step_count = 0
        self.prev_accel = 0.0
        self.ego_id = "ego"
        self.last_info: Dict[str, Any] = {}

    def _ensure_sumo(self) -> None:
        try:
            import traci  # type: ignore
        except ImportError as exc:
            raise RuntimeError("traci is not installed. Install SUMO Python tools and requirements.txt.") from exc
        self.traci = traci
        if not self.sumo_cfg.exists():
            if not self.build_if_missing:
                raise FileNotFoundError(self.sumo_cfg)
            build_network(self.sumo_cfg.parent)

    def _sumo_binary(self) -> str:
        binary_name = "sumo-gui" if self.gui else "sumo"
        sumo_home = os.environ.get("SUMO_HOME")
        if sumo_home:
            candidate = Path(sumo_home) / "bin" / binary_name
            if candidate.exists():
                return str(candidate)
        found = shutil.which(binary_name)
        if found:
            return found
        raise RuntimeError(f"Could not find {binary_name}. Install SUMO or set SUMO_HOME.")

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self._ensure_sumo()
        if self.conn is not None:
            self.close()
        cmd = [
            self._sumo_binary(),
            "-c", str(self.sumo_cfg),
            "--step-length", str(self.dt),
            "--seed", str(int(seed if seed is not None else np.random.randint(0, 10000000))),
            "--no-warnings", "true",
        ]
        assert self.traci is not None
        self.traci.start(cmd, label=self.label)
        self.conn = self.traci.getConnection(self.label)
        self.step_count = 0
        self.prev_accel = 0.0
        self._add_ego_vehicle()
        self.conn.simulationStep()
        self.last_info = {"success": False, "collision": False, "timeout": False, "cost": 0.0}
        return self._get_obs(), dict(self.last_info)

    def _add_ego_vehicle(self) -> None:
        assert self.conn is not None
        if "ego_route" not in set(self.conn.route.getIDList()):
            self.conn.route.add("ego_route", ["ramp", "merge", "main_post"])
        self.conn.vehicle.add(vehID=self.ego_id, routeID="ego_route", typeID="ego_cav", depart="0", departLane="0", departSpeed="20.0", departPos="0.0")
        try:
            self.conn.vehicle.setColor(self.ego_id, (255, 0, 0, 255))
            self.conn.vehicle.setSpeedMode(self.ego_id, 31)
            self.conn.vehicle.setLaneChangeMode(self.ego_id, 1621)
        except Exception:
            pass

    def step(self, action):
        if self.conn is None:
            raise RuntimeError("reset must be called before step")
        self.step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), self.action_low, self.action_high)
        accel = float(action[0])
        steer = float(action[1])
        jerk = (accel - self.prev_accel) / max(self.dt, 1e-6)
        self.prev_accel = accel
        if self._ego_exists():
            try:
                self.conn.vehicle.setAcceleration(self.ego_id, accel, self.dt)
            except Exception:
                speed = self.conn.vehicle.getSpeed(self.ego_id)
                self.conn.vehicle.setSpeed(self.ego_id, max(0.0, speed + accel * self.dt))
            self._apply_lateral_control(steer)
        self.conn.simulationStep()
        collision = self._ego_collision()
        success = self._is_success()
        timeout = self._is_timeout()
        terminated = bool(collision or success or timeout)
        truncated = bool(self.step_count >= self.max_episode_steps and not terminated)
        cost = 1.0 if collision else 0.0
        reward = self._reward(jerk, success, collision)
        info = self._info(success, collision, timeout or truncated, cost)
        self.last_info = info
        return self._get_obs(), float(reward), terminated, truncated, info

    def _apply_lateral_control(self, steer: float) -> None:
        assert self.conn is not None
        if not self._ego_exists():
            return
        try:
            self.conn.vehicle.changeSublane(self.ego_id, float(steer) * 1.5)
            return
        except Exception:
            pass
        if steer > 0.15:
            try:
                self.conn.vehicle.changeLaneRelative(self.ego_id, 1, 2.0)
            except Exception:
                pass
        elif steer < -0.15:
            try:
                self.conn.vehicle.changeLaneRelative(self.ego_id, -1, 2.0)
            except Exception:
                pass

    def _ego_exists(self) -> bool:
        assert self.conn is not None
        return self.ego_id in set(self.conn.vehicle.getIDList())

    def _ego_collision(self) -> bool:
        assert self.conn is not None
        try:
            if self.ego_id in set(self.conn.simulation.getCollidingVehiclesIDList()):
                return True
        except Exception:
            pass
        if not self._ego_exists():
            return not bool(self.last_info.get("success", False))
        return False

    def _position(self) -> tuple[float, float]:
        assert self.conn is not None
        if not self._ego_exists():
            return 0.0, 0.0
        x, y = self.conn.vehicle.getPosition(self.ego_id)
        return float(x), float(y)

    def _lane_category(self) -> int:
        assert self.conn is not None
        if not self._ego_exists():
            return 0
        edge = self.conn.vehicle.getRoadID(self.ego_id)
        lane_index = int(self.conn.vehicle.getLaneIndex(self.ego_id))
        if edge == "ramp":
            return 0
        if edge == "merge":
            return int(np.clip(lane_index, 0, 6))
        if edge == "main_post":
            return int(np.clip(lane_index + 1, 0, 6))
        return int(np.clip(lane_index, 0, 6))

    def _is_success(self) -> bool:
        assert self.conn is not None
        if not self._ego_exists():
            return False
        x, _ = self._position()
        edge = self.conn.vehicle.getRoadID(self.ego_id)
        return bool((edge == "main_post" or x > self.merge_end) and self._lane_category() >= 1)

    def _is_timeout(self) -> bool:
        assert self.conn is not None
        if not self._ego_exists():
            return False
        x, _ = self._position()
        return bool(x > self.merge_end and self._lane_category() == 0)

    def _reward(self, jerk: float, success: bool, collision: bool) -> float:
        speed = 0.0
        if self.conn is not None and self._ego_exists():
            speed = max(0.0, float(self.conn.vehicle.getSpeed(self.ego_id)))
        w = self.reward_weights
        reward = w["speed"] * min(speed, self.target_speed) / self.target_speed - w["smooth"] * abs(jerk) + (w["success"] if success else 0.0) - w["exist"]
        if self.include_collision_penalty and collision:
            reward -= self.collision_reward_penalty
        return float(reward)

    def _get_obs(self) -> np.ndarray:
        if self.conn is None or not self._ego_exists():
            return np.zeros(14, dtype=np.float32)
        x, y = self._position()
        speed = float(self.conn.vehicle.getSpeed(self.ego_id))
        accel = float(self.conn.vehicle.getAcceleration(self.ego_id))
        angle_deg = float(self.conn.vehicle.getAngle(self.ego_id))
        heading = np.deg2rad(90.0 - angle_deg)
        vx = speed * np.cos(heading)
        vy = speed * np.sin(heading)
        x_norm = np.clip(x / max(self.road_end, 1.0), 0.0, 1.0)
        y_norm = np.clip((y + 20.0) / 40.0, 0.0, 1.0)
        vx_norm = np.clip(vx / 33.3, -1.5, 1.5)
        vy_norm = np.clip(vy / 33.3, -1.0, 1.0)
        acc_norm = np.clip(accel / 5.0, -1.0, 1.0)
        lane_onehot = np.zeros(7, dtype=np.float32)
        lane_onehot[self._lane_category()] = 1.0
        obs = np.concatenate([np.asarray([x_norm, y_norm, vx_norm, vy_norm, acc_norm], dtype=np.float32), lane_onehot, np.asarray([np.sin(heading), np.cos(heading)], dtype=np.float32)])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def _info(self, success: bool, collision: bool, timeout: bool, cost: float) -> Dict[str, Any]:
        x, y = self._position() if self.conn is not None and self._ego_exists() else (0.0, 0.0)
        speed = float(self.conn.vehicle.getSpeed(self.ego_id)) if self.conn is not None and self._ego_exists() else 0.0
        lane_category = int(self._lane_category()) if self.conn is not None and self._ego_exists() else 0
        return {"success": bool(success), "collision": bool(collision), "timeout": bool(timeout), "cost": float(cost), "x": float(x), "y": float(y), "speed": float(speed), "lane_category": lane_category}

    def close(self) -> None:
        if self.traci is not None and self.conn is not None:
            try:
                self.conn.close(False)
            except Exception:
                try:
                    self.traci.close(False)
                except Exception:
                    pass
        self.conn = None
