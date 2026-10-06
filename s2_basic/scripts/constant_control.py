#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool

class TurtleNode(Node):
    def __init__(self) -> None:
        super().__init__("node_name")
        self.timer = self.create_timer(0.2, self.print_message)
        self.publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.subscription = self.create_subscription(Bool, "/kill", self.kill, 10)

    def print_message(self):
        # print("sending constant control...")
        msg = Twist()
        msg.linear.x = 1.0
        msg.angular.x = 1.0

        self.publisher.publish(msg)

    def kill(self, msg: Bool):
        if msg.data:
            self.timer.cancel()
            msg = Twist()
            msg.linear.x = 0.0
            msg.angular.x = 0.0
    
            self.publisher.publish(msg)


if __name__ == "__main__":
    rclpy.init()
    node = TurtleNode()
    rclpy.spin(node)
    rclpy.shutdown()