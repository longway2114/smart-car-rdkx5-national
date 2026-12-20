#!/usr/bin/env python3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>小车识别画面</title>
<style>body{margin:20px;background:#14171c;color:#eee;font:16px system-ui}
main{display:flex;flex-wrap:wrap;gap:16px}figure{margin:0;flex:1 1 450px}
img{width:100%;max-width:640px;background:#222}figcaption{padding:10px 0}</style>
<h1>小车识别画面</h1><main>
<figure><figcaption>摄像头原图</figcaption><img src="/stream/raw"></figure>
<figure><figcaption>道路、黄线与红色目标</figcaption><img src="/stream/road"></figure>
<figure><figcaption>数字检测框与识别结果</figcaption><img src="/stream/digits"></figure>
</main></html>"""

class Images(Node):
    def __init__(self):
        super().__init__("zip_original_live_images")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.frames = {}
        self.last_encoded = {}
        self.subscriptions_list = []
        topics = {
            "raw": "/image_raw",
            "road": "/line_follower/debug_image",
            "digits": "/yolo_detection_image",
        }
        for key, topic in topics.items():
            self.subscriptions_list.append(self.create_subscription(
                Image, topic, lambda msg, name=key: self.receive(name, msg),
                qos_profile_sensor_data))

    def receive(self, name, message):
        now = time.monotonic()
        if now - self.last_encoded.get(name, 0) < 0.2:
            return
        self.last_encoded[name] = now
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.lock:
                    self.frames[name] = data.tobytes()
        except (cv2.error, ValueError) as error:
            self.get_logger().warning(str(error))

def main():
    rclpy.init()
    node = Images()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            name = self.path.removeprefix("/stream/")
            if name not in ("raw", "road", "digits"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while rclpy.ok():
                    with node.lock:
                        data = node.frames.get(name)
                    if data:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(data)).encode() + b"\r\n\r\n"
                                         + data + b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.2)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    server = ThreadingHTTPServer(("0.0.0.0", 8082), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("识别画面已启动，端口 8082", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
