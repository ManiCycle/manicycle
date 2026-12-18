"""Real xArm7 joint-position and velocity controller with bounded servo ramping."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Sequence
import warnings

import numpy as np

DEFAULT_LEFT_ARM_IP = "192.0.2.10"
DEFAULT_RIGHT_ARM_IP = "192.0.2.11"
DEFAULT_XARM7_QPOS_DEG = (0.0, 0.0, 0.0, 0.0, 180.0, 90.0, 0.0)
DEFAULT_XARM7_QPOS = tuple(float(v) for v in np.deg2rad(DEFAULT_XARM7_QPOS_DEG))


def _as_joint_array(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != 7:
        raise ValueError(f"{name} must contain 7 values; got {arr.size}")
    return arr


def _check_code(result: Any, action: str) -> None:
    code = result[0] if isinstance(result, (tuple, list)) else result
    if code not in (None, 0):
        raise RuntimeError(f"Failed to {action}: xArm SDK returned code {code}")


def _call_if_present(obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(obj, method_name, None)
    return None if method is None else method(*args, **kwargs)


def _require_xarm_api() -> Any:
    try:
        from xarm import XArmAPI as api
        return api
    except ImportError:
        try:
            from xarm.wrapper import XArmAPI as api
            return api
        except ImportError as exc:
            raise RuntimeError("Install `xarm-python-sdk` to control a physical xArm7.") from exc


@dataclass
class XArm7Config:
    """Connection and motion-limiting configuration for a single xArm7 arm."""

    arm_ip: str = DEFAULT_RIGHT_ARM_IP
    control_dt: float = 1.0 / 30.0
    internal_control_dt: float = 1.0 / 250.0
    report_type: str = "real"
    report_state_max_age_s: float = 0.2
    use_servo_control: bool = True
    mode: int | None = None
    enable_on_connect: bool = True
    clear_errors_on_connect: bool = False
    mode_wait_timeout: float = 1.0
    default_qpos: Sequence[float] = field(default_factory=lambda: list(DEFAULT_XARM7_QPOS))
    pid_kp: Sequence[float] = field(default_factory=lambda: [10.0, 10.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    pid_ki: Sequence[float] = field(default_factory=lambda: [0.0] * 7)
    pid_kd: Sequence[float] = field(default_factory=lambda: [0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25])
    velocity_limits: Sequence[float] = field(default_factory=lambda: [0.4, 0.4, 0.4, 0.4, 0.5, 0.5, 1.5])
    servo_velocity_limit: float = 3.0

    @property
    def xarm_mode(self) -> int:
        if self.mode is not None:
            return int(self.mode)
        return 1 if self.use_servo_control else 4


class PIDController:
    """Per-joint PID controller for velocity-mode joint tracking."""

    def __init__(self, kp: Sequence[float], ki: Sequence[float], kd: Sequence[float]) -> None:
        self.kp = _as_joint_array(kp, "kp")
        self.ki = _as_joint_array(ki, "ki")
        self.kd = _as_joint_array(kd, "kd")
        self._prev_err: np.ndarray | None = None
        self._cum_err = np.zeros(7, dtype=np.float64)

    def reset(self) -> None:
        self._prev_err = None
        self._cum_err[:] = 0.0

    def control(self, err: Sequence[float], dt: float) -> np.ndarray:
        err_arr = _as_joint_array(err, "err")
        if dt <= 0:
            raise ValueError("dt must be positive")
        if self._prev_err is None:
            self._prev_err = err_arr.copy()
        output = self.kp * err_arr + self.kd * (err_arr - self._prev_err) / dt + self.ki * self._cum_err
        self._prev_err = err_arr.copy()
        self._cum_err += dt * err_arr
        return output


class RealXArm7:
    """Thread-safe xArm7 controller with bounded servo ramping and G2 gripper support."""

    NUM_JOINTS = 7

    def __init__(
        self,
        arm_ip: str | None = None,
        config: XArm7Config | None = None,
        start: bool = False,
    ) -> None:
        if config is None:
            config = XArm7Config(arm_ip=arm_ip or DEFAULT_RIGHT_ARM_IP)
        elif arm_ip is not None:
            config.arm_ip = arm_ip
        self.config = config
        self.control_dt = float(config.control_dt)
        self.internal_control_dt = float(config.internal_control_dt)
        self.report_state_max_age_s = float(config.report_state_max_age_s)
        self.max_joint_velocity = _as_joint_array(config.velocity_limits, "velocity_limits")
        self.servo_velocity_limit = float(config.servo_velocity_limit)
        self.pid = PIDController(config.pid_kp, config.pid_ki, config.pid_kd)

        api = _require_xarm_api()
        self.arm = api(config.arm_ip, is_radian=True, report_type=config.report_type)
        self._sdk_lock = threading.RLock()
        self._target_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._target_qpos: np.ndarray | None = None
        self._latest_qpos: np.ndarray | None = None
        self._latest_qpos_monotonic: float | None = None
        self._last_servo_cmd: np.ndarray | None = None
        self._thread_error: BaseException | None = None
        self._control_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._closed = False

        register_cb = getattr(self.arm, "register_report_location_callback", None)
        if register_cb is not None:
            register_cb(callback=self._handle_report_location, report_cartesian=False, report_joints=True)
        if config.enable_on_connect:
            self.reset()
        if start:
            self.start()

    def reset(self) -> None:
        self._ensure_open()
        with self._sdk_lock:
            if self.config.clear_errors_on_connect:
                _check_code(_call_if_present(self.arm, "clean_warn"), "clear xArm warning")
                _check_code(_call_if_present(self.arm, "clean_error"), "clear xArm error")
            _check_code(self.arm.motion_enable(enable=True), "enable xArm motion")
            _check_code(self.arm.set_mode(self.config.xarm_mode), f"set mode {self.config.xarm_mode}")
            _check_code(self.arm.set_state(state=0), "set xArm state 0")
        self.pid.reset()
        self._last_servo_cmd = None

    def get_joint_positions(self) -> np.ndarray:
        self._ensure_open()
        with self._sdk_lock:
            code, state = self.arm.get_joint_states(is_radian=True)
            _check_code(code, "read xArm joint states")
            qpos = _as_joint_array(state[0], "joint positions")
        self._cache_measured_qpos(qpos)
        return qpos

    def get_latest_joint_positions(self) -> np.ndarray | None:
        self._ensure_open()
        with self._state_lock:
            qpos = None if self._latest_qpos is None else self._latest_qpos.copy()
            stamp = self._latest_qpos_monotonic
        if qpos is None or stamp is None:
            return None
        age = time.monotonic() - stamp
        if self.config.use_servo_control and age > self.report_state_max_age_s:
            raise RuntimeError(f"xArm real-time joint report is stale ({age:.3f}s)")
        return qpos

    def control_joint_positions(self, qpos: Sequence[float]) -> np.ndarray:
        self._ensure_open()
        target = _as_joint_array(qpos, "qpos")
        with self._target_lock:
            self._target_qpos = target.copy()
        return target

    def set_gripper_position_mm(self, position_mm: float, *, speed: int = 100, force: int = 50, wait: bool = False) -> None:
        self._ensure_open()
        width = int(round(float(np.clip(position_mm, 0.0, 84.0))))
        with self._sdk_lock:
            method = getattr(self.arm, "set_gripper_g2_position", None)
            if method is not None:
                _check_code(method(width, speed=speed, force=force, wait=wait, wait_motion=False), "set G2 gripper")
            else:
                _check_code(self.arm.set_gripper_position(width * 10, wait=wait, speed=speed), "set gripper")

    def get_g2_gripper_position_mm(self) -> float:
        self._ensure_open()
        with self._sdk_lock:
            code, position = self.arm.get_gripper_g2_position()
        _check_code(code, "read G2 gripper position")
        width = float(np.asarray(position, dtype=np.float64).reshape(-1)[0])
        if not np.isfinite(width) or not 0.0 <= width <= 84.0:
            raise RuntimeError(f"Measured G2 width out of range [0, 84] mm: {width}")
        return width

    def start(self) -> None:
        self._ensure_open()
        if self._control_thread is not None and self._control_thread.is_alive():
            return
        if self._target_qpos is None:
            self.control_joint_positions(self.get_joint_positions())
        self._thread_error = None
        self._stop_event.clear()
        self._control_thread = threading.Thread(target=self._control_loop, name="xarm7-control", daemon=True)
        self._control_thread.start()

    def stop(self) -> None:
        if self._closed:
            return
        self._stop_event.set()
        if self._control_thread is not None and self._control_thread.is_alive():
            self._control_thread.join(timeout=2.0)
        self._control_thread = None

    def disconnect(self) -> None:
        if self._closed:
            return
        self.stop()
        _call_if_present(self.arm, "release_report_location_callback", self._handle_report_location)
        _call_if_present(self.arm, "disconnect")
        self._closed = True

    def _control_loop(self) -> None:
        last_t = time.perf_counter()
        try:
            while not self._stop_event.is_set():
                now = time.perf_counter()
                dt = max(now - last_t, 1e-4)
                last_t = now
                with self._target_lock:
                    target = None if self._target_qpos is None else self._target_qpos.copy()
                if target is not None:
                    self._send_step(target, dt)
                remaining = self.internal_control_dt - (time.perf_counter() - now)
                if remaining > 0 and self._stop_event.wait(remaining):
                    break
        except BaseException as exc:
            self._thread_error = exc
            self._stop_event.set()

    def _handle_report_location(self, report: dict[str, Any]) -> None:
        joints = report.get("joints")
        if joints is None:
            return
        try:
            self._cache_measured_qpos(_as_joint_array(joints, "reported joints"))
        except (TypeError, ValueError):
            return

    def _cache_measured_qpos(self, qpos: np.ndarray) -> None:
        with self._state_lock:
            self._latest_qpos = qpos.copy()
            self._latest_qpos_monotonic = time.monotonic()

    def _send_step(self, target: np.ndarray, dt: float) -> None:
        with self._sdk_lock:
            if self.config.use_servo_control:
                if self._last_servo_cmd is None:
                    self._last_servo_cmd = self.get_joint_positions()
                max_step = max(self.servo_velocity_limit, 0.0) * dt
                safe_cmd = self._last_servo_cmd + np.clip(target - self._last_servo_cmd, -max_step, max_step)
                self._last_servo_cmd = safe_cmd
                _check_code(self.arm.set_servo_angle_j(angles=safe_cmd), "send xArm servo target")
            else:
                current = self.get_joint_positions()
                qvel = self.pid.control(target - current, dt)
                overshoot = float(np.max(np.abs(qvel) / self.max_joint_velocity))
                if overshoot > 1.0:
                    qvel = qvel / overshoot
                _check_code(self.arm.vc_set_joint_velocity(qvel), "send xArm joint velocity")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("xArm connection is closed")
        if self._thread_error is not None:
            raise RuntimeError("xArm control thread failed") from self._thread_error

    def __enter__(self) -> RealXArm7:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()
