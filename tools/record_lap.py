#!/usr/bin/env python3
"""只读录制器（不接触电机/相机设备，只订阅话题）。

用途：在人工驾驶原版程序时，把真实画面和控制指令录下来，供离线复现与算法验证。

订阅（全部只读）:
    /image_raw                 -> frames/NNNNNN.jpg   10 Hz
    /line_follower/debug_image -> debug/NNNNNN.jpg     5 Hz
    /cmd_vel (Twist)           -> events.jsonl
    /odom                     -> events.jsonl
    /line_follower/lane_bias   -> events.jsonl
    /line_follower/track_state -> events.jsonl
    /line_follower/centroid    -> events.jsonl

用法:
    python3 record_lap.py [输出目录] [--seconds 1200] [--raw-hz 10] [--debug-hz 5]
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path

import cv2
import rclpy
from ai_msgs.msg import PerceptionTargets
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

MIN_FREE_BYTES = 1_500_000_000


class Recorder(Node):
    def __init__(self, out_dir: Path, raw_hz: float, debug_hz: float, jpeg_quality: int):
        super().__init__("turnright_lap_recorder")
        self.out_dir = out_dir
        self.frames_dir = out_dir / "frames"
        self.debug_dir = out_dir / "debug"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = out_dir / "events.jsonl"
        self.events = self.events_path.open("w", buffering=1)
        self.bridge = CvBridge()
        self.raw_period = 1.0 / max(1.0, raw_hz)
        self.debug_period = 1.0 / max(1.0, debug_hz)
        self.jpeg_quality = jpeg_quality
        self.origin = time.monotonic()
        self.last_raw = 0.0
        self.last_debug = 0.0
        self.last_odom = 0.0
        self.raw_count = 0
        self.debug_count = 0
        self.cmd_count = 0
        self.running = True
        cv2.setNumThreads(1)

        self.create_subscription(Image, "/image_raw", self.on_raw, qos_profile_sensor_data)
        self.create_subscription(
            Image, "/line_follower/debug_image", self.on_debug, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Float32, "/line_follower/lane_bias", self.on_bias, 10)
        self.create_subscription(String, "/line_follower/track_state", self.on_state, 20)
        self.create_subscription(Point, "/line_follower/centroid", self.on_centroid, 20)
        # 数字识别原始检测框：事后判断是模型读错还是决策逻辑错。
        self.create_subscription(
            PerceptionTargets, "/hobot_dnn_detection", self.on_detection, 10)
        self.get_logger().info(f"recording into {out_dir}")

    # ---- helpers -------------------------------------------------
    def log(self, kind, **values):
        values.update(t=round(time.monotonic() - self.origin, 3), kind=kind)
        self.events.write(json.dumps(values) + "\n")

    def save_jpeg(self, directory: Path, index: int, image) -> bool:
        path = directory / f"{index:06d}.jpg"
        ok = cv2.imwrite(
            str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return bool(ok)

    def free_bytes(self) -> int:
        stat = os.statvfs(str(self.out_dir))
        return stat.f_bavail * stat.f_frsize

    # ---- callbacks -----------------------------------------------
    def on_raw(self, msg):
        now = time.monotonic()
        if now - self.last_raw < self.raw_period:
            return
        self.last_raw = now
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as error:  # noqa: BLE001
            self.get_logger().warning(f"raw decode failed: {error}")
            return
        if self.save_jpeg(self.frames_dir, self.raw_count, image):
            self.log(
                "frame",
                index=self.raw_count,
                stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                capture=round(now - self.origin, 3),
            )
            self.raw_count += 1

    def on_debug(self, msg):
        now = time.monotonic()
        if now - self.last_debug < self.debug_period:
            return
        self.last_debug = now
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as error:  # noqa: BLE001
            self.get_logger().warning(f"debug decode failed: {error}")
            return
        if self.save_jpeg(self.debug_dir, self.debug_count, image):
            self.debug_count += 1

    def on_cmd(self, msg):
        self.cmd_count += 1
        self.log(
            "cmd_vel",
            linear=round(msg.linear.x, 4),
            angular=round(msg.angular.z, 4),
        )

    def on_odom(self, msg):
        now = time.monotonic()
        if now - self.last_odom < 0.10:
            return
        self.last_odom = now
        pose = msg.pose.pose
        self.log(
            "odom", x=round(pose.position.x, 4), y=round(pose.position.y, 4),
            qz=round(pose.orientation.z, 5), qw=round(pose.orientation.w, 5),
            forward=round(msg.twist.twist.linear.x, 4),
        )

    def on_bias(self, msg):
        self.log("lane_bias", bias=round(msg.data, 4))

    def on_state(self, msg):
        self.log("state", state=msg.data)

    def on_centroid(self, msg):
        self.log("centroid", x=round(msg.x, 4), y=round(msg.y, 4))

    def on_detection(self, msg):
        rois = [
            [r.type, round(float(r.confidence), 3),
             int(r.rect.x_offset), int(r.rect.y_offset),
             int(r.rect.width), int(r.rect.height)]
            for target in msg.targets for r in target.rois
        ]
        if rois:
            self.log("detection", rois=rois)

    def close(self):
        self.events.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", nargs="?", default=None)
    parser.add_argument("--seconds", type=float, default=1200.0)
    parser.add_argument("--raw-hz", type=float, default=10.0)
    parser.add_argument("--debug-hz", type=float, default=5.0)
    parser.add_argument("--jpeg-quality", type=int, default=82)
    args = parser.parse_args()

    out_dir = Path(args.out_dir or
                   Path.home() / "ws_turnright_1127" / "runs" /
                   time.strftime("lap_%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Recorder(out_dir, args.raw_hz, args.debug_hz, args.jpeg_quality)

    stop = {"flag": False}

    def on_sig(_sig, _frame):
        stop["flag"] = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_sig)

    deadline = time.monotonic() + args.seconds
    next_report = time.monotonic() + 10
    reason = "timeout"
    try:
        while rclpy.ok() and not stop["flag"]:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if now >= deadline:
                reason = "seconds limit"
                break
            if node.free_bytes() < MIN_FREE_BYTES:
                reason = "low disk"
                break
            if now >= next_report:
                next_report = now + 10
                node.log("status", frames=node.raw_count, debug=node.debug_count,
                         cmds=node.cmd_count, free_gb=round(node.free_bytes() / 1e9, 2))
                print(f"[rec] frames={node.raw_count} debug={node.debug_count} "
                      f"cmd={node.cmd_count} free={node.free_bytes()/1e9:.2f}GB", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        reason = "signal"
    finally:
        node.log("stop", reason=reason, frames=node.raw_count, debug=node.debug_count)
        meta = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": args.seconds,
            "raw_hz": args.raw_hz,
            "debug_hz": args.debug_hz,
            "frames": node.raw_count,
            "debug_frames": node.debug_count,
            "stop_reason": reason,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print(f"[rec] stopped ({reason}) frames={node.raw_count} -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
