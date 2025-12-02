#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import argparse
import time

try:
    import numpy as np
except Exception:
    np = None


class FakeDepthPublisher(Node):
    def __init__(self, topic, width, height, depth_value, rate_hz):
        super().__init__('fake_depth_publisher')
        self.pub = self.create_publisher(Image, topic, 1)
        self.width = int(width)
        self.height = int(height)
        self.depth_value = float(depth_value)
        self.rate_hz = float(rate_hz)

    def make_image_msg(self):
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_depth_frame'
        msg.height = self.height
        msg.width = self.width
        msg.encoding = '32FC1'
        msg.is_bigendian = 0
        msg.step = self.width * 4

        count = self.width * self.height
        if np is not None:
            arr = np.full((self.height, self.width), self.depth_value, dtype=np.float32)
            msg.data = arr.tobytes()
        else:
            # Fallback without numpy: pack floats
            import struct
            msg.data = struct.pack('<' + 'f' * count, *([self.depth_value] * count))

        return msg

    def run(self):
        rate_sec = 1.0 / max(0.1, self.rate_hz)
        self.get_logger().info(f'Publishing fake depth to topic at {self.rate_hz} Hz')
        try:
            while rclpy.ok():
                msg = self.make_image_msg()
                msg.header.stamp = self.get_clock().now().to_msg()
                self.pub.publish(msg)
                time.sleep(rate_sec)
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', type=str, default='/camera/depth/image_raw')
    parser.add_argument('--rate', type=float, default=5.0)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--depth', type=float, default=5.0)
    args = parser.parse_args()

    rclpy.init()
    node = FakeDepthPublisher(args.topic, args.width, args.height, args.depth, args.rate)
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
