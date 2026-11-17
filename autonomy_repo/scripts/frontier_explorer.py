#!/usr/bin/env python3
"""HW5 Section prep: frontier exploration node.

Repeatedly sends the closest frontier state to the navigator on /cmd_nav, waits for
/nav_success, and picks another frontier when a plan fails, until no frontier is left.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from scipy.signal import convolve2d

from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_msgs.msg import TurtleBotState
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool

def window_counts(mask, window_size):
    counts = convolve2d(mask.astype(float), np.ones((window_size, window_size)), mode='same', boundary='fill', fillvalue=0)
    return counts


def explore(occupancy, window_size=11, min_unknown=0.25, min_free=0.35, occupied_thresh=50):
    probs = occupancy.probs
    unknown_mask = (probs == -1)
    occupied_mask = (probs >= occupied_thresh)
    free_mask = (probs < occupied_thresh) & (probs != -1)
    N = window_size ** 2
    frontier_mask = (
        (window_counts(unknown_mask, window_size) >= min_unknown * N) &
        (window_counts(occupied_mask, window_size) == 0) &
        (window_counts(free_mask, window_size) >= min_free * N)
    )
    ky, kx = np.nonzero(frontier_mask)
    frontier_states = occupancy.grid2state(np.column_stack((kx, ky)))
    return frontier_states


def closest_frontier(frontier_states, current_state):
    if frontier_states.size == 0:
        return None, np.inf
    else:
        distances = np.linalg.norm(frontier_states - current_state, axis=1)
        min_index = np.argmin(distances)
        return frontier_states[min_index], distances[min_index]

class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("frontier_explorer")
        self.state = None          
        self.occupancy = None 
        self.goal = None           
        self.failed_goals = []    
        self.started = False
        self.failed_radius = 0.5  
        self.min_goal_dist = 0.3  

        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)
        self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)
        self.create_subscription(OccupancyGrid, "/map", self.map_callback, 10)
        self.create_subscription(Bool, "/nav_success", self.nav_success_callback, 10)

        self.create_timer(1.0, self.start_callback)

    def state_callback(self, msg: TurtleBotState):
        self.state = msg

    def map_callback(self, msg: OccupancyGrid):
        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=9,
            probs=msg.data,
        )

    def start_callback(self):
        if not self.started and self.state is not None and self.occupancy is not None:
            self.started = True
            self.get_logger().info("Starting frontier exploration")
            self.send_next_goal()

    def nav_success_callback(self, msg: Bool):
        if not self.started:
            return
        if not msg.data and self.goal is not None:
            self.get_logger().warn(
                f"Navigation to ({self.goal[0]:.2f}, {self.goal[1]:.2f}) failed, picking another frontier")
            self.failed_goals.append(self.goal)
        self.send_next_goal()

    def send_next_goal(self):
        if self.state is None or self.occupancy is None:
            return
        frontier = explore(self.occupancy)
        current = np.array([self.state.x, self.state.y])

        if len(frontier) > 0 and self.failed_goals:
            failed = np.array(self.failed_goals)                         
            d_failed = np.linalg.norm(frontier[:, None, :] - failed[None, :, :], axis=2) 
            frontier = frontier[d_failed.min(axis=1) >= self.failed_radius]
        if len(frontier) > 0:
            frontier = frontier[np.linalg.norm(frontier - current, axis=1) >= self.min_goal_dist]

        goal, dist = closest_frontier(frontier, current)

        if goal is None:
            self.goal = None
            self.get_logger().info("Exploration finished: no frontier left")
            return

        self.goal = goal
        self.get_logger().info(f"New frontier goal ({goal[0]:.2f}, {goal[1]:.2f}), {dist:.2f} m away")
        self.cmd_nav_pub.publish(
            TurtleBotState(x=float(goal[0]), y=float(goal[1]), theta=float(self.state.theta)))


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
