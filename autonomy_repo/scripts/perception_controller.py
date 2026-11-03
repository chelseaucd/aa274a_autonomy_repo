#!/usr/bin/env python3
import numpy as np
import rclpy

from asl_tb3_lib.control import BaseHeadingController
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from std_msgs.msg import Bool

class PerceptionController(BaseHeadingController):
    def __init__(self, node_name="perception_controller"):
        super().__init__(node_name=node_name)
        self.declare_parameter("kp", 2.0)
        self.declare_parameter("active", True)
        self.image_detected = False
        self.subscription = self.create_subscription(
            Bool, "/detector_bool", self.stop_callback, 10
        )

    def stop_callback(self, msg: Bool):
        if msg.data:
            self.image_detected = msg.data

    @property
    def kp(self):
        return self.get_parameter("kp").value

    @property
    def active(self):
        return self.get_parameter("active").value

    def compute_control_with_goal(self, current_state: TurtleBotState, desired_state: TurtleBotState) -> TurtleBotControl:
        heading_error = wrap_angle(desired_state.theta - current_state.theta)

        angular_velocity = self.kp * heading_error

        msg = TurtleBotControl()

        if self.image_detected:
            msg.omega = 0.0
        else:
            msg.omega = 0.2

        return msg


if __name__ == "__main__":
    rclpy.init()
    perception_controller = PerceptionController()
    rclpy.spin(perception_controller)
    rclpy.shutdown()