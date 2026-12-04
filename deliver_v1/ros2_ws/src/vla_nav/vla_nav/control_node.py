#!/usr/bin/env python3
"""control_node —— /cmd_out → CK 串口协议（差速底盘，2026-11-04 真机版）。

## 底盘协议（CK_simple.py 2026-10-13 实测，帧格式逐字节保持一致）

    b'#M,M,' + bytes([left]) + b',' + bytes([right]) + b',' +
    bytes([direction]) + bytes([seq]) + b'\\r\\n'

- direction：1 前进 / 2 倒车 / 3 左转 / 4 右转（**mode 型，不支持弧线**）
- left/right = PWM 字节（0-25；PCB 保护边界 pwm_cap=25，实测 30 偶发重置）
- seq 1-255 循环；持续运动须 ≥10 Hz 重复发送（100 ms 间隔）
- 标定：pwm_per_v=123.2（pwm25→0.203 m/s）、pwm_per_w=7.64（pwm12→1.571 rad/s）

## (v, ω) → mode 近似：前转/原地转按占空比抖动（dither）

mode 型底盘发不出 (v,ω) 复合指令，用时间上的占空比近似弧线：
  turn_ratio = |ω| / blend_w_max（0~1）
每 100 ms 一帧，累计器 ≥1 就发一帧原地转，其余发前进帧。
纯对准/搜索（v≈0）自然退化为连续原地转。

## 安全

- 看门狗：500 ms 收不到 /cmd_out → 立即停车帧
- 限幅：无论上游发什么，先夹到 [v_min_rev, v_max]×[±w_max]（与训练分布一致）
- 退出时补发停车帧
"""
import math
import threading

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class CKChassis:
    """CK 串口（与 CK_simple.py 逐字节对齐；方向反了改 invert_turn）。"""

    DIR_FWD, DIR_REV, DIR_LEFT, DIR_RIGHT = 1, 2, 3, 4

    def __init__(self, port, baud, pwm_cap, invert_turn=False):
        self.invert_turn = invert_turn
        self.ser = None
        self.seq = 1
        self.pwm_cap = pwm_cap
        try:
            import serial
            self.ser = serial.Serial(port, baud, timeout=0.01)
        except Exception as e:
            raise RuntimeError(f"底盘串口 {port} 打不开: {e}")

    def _send(self, pwm: int, direction: int):
        if self.ser is None:
            return
        pwm = int(max(0, min(self.pwm_cap, pwm)))
        if self.invert_turn and direction in (self.DIR_LEFT, self.DIR_RIGHT):
            direction = (self.DIR_RIGHT if direction == self.DIR_LEFT
                         else self.DIR_LEFT)
        frame = (b"#M,M," + bytes([pwm]) + b"," + bytes([pwm]) + b"," +
                 bytes([direction]) + bytes([self.seq]) + b"\r\n")
        self.ser.write(frame)
        self.seq = (self.seq % 255) + 1

    def stop(self):
        self._send(0, self.DIR_FWD)

    def forward(self, pwm: int, reverse=False):
        self._send(pwm, self.DIR_REV if reverse else self.DIR_FWD)

    def pivot(self, pwm: int, ccw: bool):
        self._send(pwm, self.DIR_LEFT if ccw else self.DIR_RIGHT)

    def close(self):
        if self.ser is not None:
            try:
                self.stop()
                self.ser.close()
            except Exception:
                pass


class ControlNode(Node):
    def __init__(self):
        super().__init__("control_node")
        # 限幅（与训练动作分布一致，不得放大）
        self.declare_parameter("v_max", 0.35)
        self.declare_parameter("w_max", 1.60)
        self.declare_parameter("v_min_rev", -0.10)
        # CK 串口与标定（robot.yaml control.chassis 同源）
        self.declare_parameter("port", "/dev/ttyS3")
        self.declare_parameter("baud", 115200)
        self.declare_parameter("pwm_per_v", 123.2)
        self.declare_parameter("pwm_per_w", 7.64)
        self.declare_parameter("pwm_cap", 25)
        self.declare_parameter("invert_turn", False)
        # dither 参数
        self.declare_parameter("blend_w_max", 1.0)   # |ω| 达此值 → 全部帧原地转
        self.declare_parameter("min_move_pwm", 3)    # 低于此 pwm 视为不动
        self.declare_parameter("watchdog_s", 0.5)

        self.v_max = float(self.get_parameter("v_max").value)
        self.w_max = float(self.get_parameter("w_max").value)
        self.v_min = float(self.get_parameter("v_min_rev").value)
        self.pwm_per_v = float(self.get_parameter("pwm_per_v").value)
        self.pwm_per_w = float(self.get_parameter("pwm_per_w").value)
        self.pwm_cap = int(self.get_parameter("pwm_cap").value)
        self.blend_w = float(self.get_parameter("blend_w_max").value)
        self.min_pwm = int(self.get_parameter("min_move_pwm").value)
        self.watchdog = float(self.get_parameter("watchdog_s").value)

        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Twist, "/cmd_out", self.on_cmd, 10)
        self.create_timer(0.1, self.tick)            # 100 ms，与 CK 发送间隔一致

        self._lock = threading.Lock()
        self._last_cmd = (0.0, 0.0)
        self._last_t = 0.0
        self._acc = 0.0
        self._stopping = True

        try:
            self.chassis = CKChassis(
                self.get_parameter("port").value,
                int(self.get_parameter("baud").value),
                int(self.get_parameter("pwm_cap").value),
                bool(self.get_parameter("invert_turn").value))
            self.get_logger().info("control_node：CK 串口已连接，10Hz dither 模式")
        except RuntimeError as e:
            self.chassis = None
            self.get_logger().error("control_node 骨架模式（无底盘）: " + str(e))

    def on_cmd(self, msg: Twist):
        import time
        v = max(self.v_min, min(self.v_max, msg.linear.x))
        w = max(-self.w_max, min(self.w_max, msg.angular.z))
        # 域差下 VLA 搜索层会输出 v≈0.03~0.08 的怠速指令：0.05 阈值时
        # 0.05~0.08 穿透 → 0.08 m/s 永久爬行（2026-11-18 P2 实测）。低于
        # 0.10 m/s 一律视为停车指令（align_v=0.08 会被归零：plan 对准分支
        # 停靠窗口内本就应停；approach v=0.33 / 末段 ramp ≥0.16 不受影响）。
        if abs(v) < 0.10:
            v = 0.0
        if abs(w) < 0.10:
            w = 0.0
        with self._lock:
            self._last_cmd = (v, w)
            self._last_t = time.monotonic()

    def tick(self):
        import time
        with self._lock:
            v, w = self._last_cmd
            stale = (time.monotonic() - self._last_t) > self.watchdog
        if stale:
            v, w = 0.0, 0.0

        if self.chassis is None:
            return

        fwd_pwm = int(round(abs(v) * self.pwm_per_v))
        turn_pwm = max(int(round(abs(w) * self.pwm_per_w)), self.min_pwm)
        turn_ratio = min(abs(w) / max(self.blend_w, 1e-6), 1.0)

        moving_v = fwd_pwm >= self.min_pwm
        moving_w = abs(w) >= 0.1

        if not (moving_v or moving_w):               # 停车（含看门狗超时）
            if not self._stopping:
                self.chassis.stop()
                self._stopping = True
            return
        self._stopping = False

        if moving_v:
            self._acc += turn_ratio
            if self._acc >= 1.0:                     # 该帧让给原地转
                self._acc -= 1.0
                self.chassis.pivot(turn_pwm, ccw=(w > 0))
            else:
                self.chassis.forward(min(fwd_pwm, self.pwm_cap),
                                     reverse=(v < 0))
        else:                                        # 纯原地转（对准/搜索）
            self.chassis.pivot(turn_pwm, ccw=(w > 0))

    def destroy_node(self):
        if self.chassis is not None:
            self.chassis.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
