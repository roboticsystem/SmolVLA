#!/usr/bin/env python3
"""lidar_node —— D6 官方驱动话题 → 统一 120 束 /scan（适配器，2026-11-04 真机版）。

## 链路

    m1ct_d2 驱动（官方 C++，发布 `scan`，启动时 remap 成 `/d6_scan`）
      → 本节点：重采样 120 束 + 裁剪 [0.15, 12] m + NaN/inf→12
      → 发布 ROS 标准约定（angle_min=-π，逆时针递增）的 `/scan`
      → vla_bridge 再重排成「车头为 0、逆时针」的训练口径

两处约定必须成对（与训练 `sensors.lidar_scan` 一致），否则动作方位参考系错位。

## 安装对准（现场核验，同 camera.mirror 一样是方向类校准）

- **yaw_offset_deg**：D6 的 0° 未必对准车头。核验：正前方放障碍物，
  看 bridge 侧（车头口径）index n/2 附近距离是否 ≈ 实测距离；整体偏转
  就把偏角填进该参数（右偏为正）。
- **reverse**：左右镜像核验——障碍只在左前方时，右半束不应变近。
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

TWO_PI = 2.0 * math.pi


class LidarNode(Node):
    def __init__(self):
        super().__init__("lidar_node")
        self.declare_parameter("in_topic", "/d6_scan")
        self.declare_parameter("beams", 120)
        self.declare_parameter("range_max", 12.0)
        self.declare_parameter("range_min", 0.15)
        self.declare_parameter("yaw_offset_deg", 0.0)
        self.declare_parameter("reverse", False)
        self.n = int(self.get_parameter("beams").value)
        self.r_max = float(self.get_parameter("range_max").value)
        self.r_min = float(self.get_parameter("range_min").value)
        self.yaw = math.radians(float(self.get_parameter("yaw_offset_deg").value))
        self.reverse = bool(self.get_parameter("reverse").value)
        self.sub = self.create_subscription(
            LaserScan, self.get_parameter("in_topic").value, self.on_scan, 10)
        self.pub = self.create_publisher(LaserScan, "/scan", 10)
        self.get_logger().info(
            f"lidar_node 适配器：{self.get_parameter('in_topic').value} → 120束/scan "
            f"(yaw_offset={self.yaw_deg:.1f}° reverse={self.reverse})")

    @property
    def yaw_deg(self):
        return math.degrees(self.yaw)

    def on_scan(self, msg: LaserScan):
        raw = np.asarray(msg.ranges, dtype=np.float32)
        n_raw = raw.size
        if n_raw == 0:
            return
        ang = msg.angle_min + msg.angle_increment * np.arange(n_raw)
        if self.reverse:
            ang = -ang
        ang = ang + self.yaw

        # 目标 120 束：均匀 ±π（逆时针），逐束找圆周距离最近的原始角
        tgt = -math.pi + TWO_PI / self.n * np.arange(self.n)
        d = tgt[:, None] - ang[None, :]
        d = (d + math.pi) % TWO_PI - math.pi
        idx = np.abs(d).argmin(axis=1)
        r = raw[idx]

        r = np.where(np.isfinite(r), r, self.r_max)
        r = np.clip(r, self.r_min, self.r_max)

        out = LaserScan()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "laser"
        out.angle_min = -math.pi
        out.angle_max = -math.pi + TWO_PI / self.n * (self.n - 1)
        out.angle_increment = TWO_PI / self.n
        out.time_increment = 0.0
        out.scan_time = msg.scan_time if msg.scan_time > 0 else 0.1
        out.range_min = self.r_min
        out.range_max = self.r_max
        out.ranges = r.tolist()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = LidarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
