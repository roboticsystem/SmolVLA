from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    common = {"package": "vla_nav", "output": "screen"}
    # 2026-11-04 真机参数（P18）：
    # - camera /dev/video8 = C70 USB（v4l2-ctl 实测），640x480 与标定口径一致
    # - bridge server = 笔电 infer_server（出站直连 10.23.69.242:8000，实测可达；
    #   笔电 IP 变了就同步改这里）
    # - D6 驱动 m1ct_d2 不在本包：先单独 ros2 run m1ct_d2 m1ct_d2 --ros-args
    #   -r scan:=/d6_scan -p port:=/dev/ttyUSB0，再启动本 launch
    return LaunchDescription([
        Node(**common, executable="camera_node",
             parameters=[{"device": "/dev/video8",
                          "width": 640, "height": 480, "fps": 30.0}]),
        Node(**common, executable="lidar_node",
             parameters=[{"in_topic": "/d6_scan",
                          "beams": 120, "range_max": 12.0,
                          "yaw_offset_deg": 0.0, "reverse": False}]),
        Node(**common, executable="odom_node",
             parameters=[{"use_scan_match": False}]),
        Node(**common, executable="control_node",
             parameters=[{"port": "/dev/ttyS3", "baud": 115200,
                          "pwm_per_v": 123.2, "pwm_per_w": 7.64,
                          "pwm_cap": 25, "invert_turn": False,
                          "blend_w_max": 1.0, "watchdog_s": 0.5}]),
        Node(**common, executable="vla_bridge_node",
             parameters=[{"server": "http://10.23.69.242:8000/infer",
                          "instruction": "去red的箱子旁边",
                          "chunk_execute": True}]),
    ])
