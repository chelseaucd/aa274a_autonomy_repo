#!/usr/bin/env python3
"""
Frontier exploration node (HW5 section prep).

Subscribes:  /state (TurtleBotState), /map (OccupancyGrid), /nav_success (Bool)
Publishes:   /cmd_nav (TurtleBotState)  -> goal for the navigator

Loop: pick the closest frontier state, send it to the navigator, wait for /nav_success.
  - success  -> pick the next frontier
  - failure  -> remember the goal as "bad" and pick another one instead of stopping
  - timeout  -> treat as a failure
Stops when no frontier is left for a few seconds in a row. If frontiers remain
but every candidate is blocked or previously failed, retries are bounded.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from scipy.signal import convolve2d
from scipy.ndimage import label

from asl_tb3_msgs.msg import TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool


def window_counts(mask, window_size):
    kernel = np.ones((window_size, window_size), dtype=int)
    return convolve2d(mask.astype(int), kernel, mode="same")


def explore(occupancy, window_size=11, min_unknown=0.25, min_free=0.35, occupied_thresh=50):
    probs = occupancy.probs
    unknown_mask = probs == -1
    occupied_mask = probs >= occupied_thresh
    free_mask = (probs != -1) & (probs < occupied_thresh)

    unknown_counts = window_counts(unknown_mask, window_size)
    occupied_counts = window_counts(occupied_mask, window_size)
    free_counts = window_counts(free_mask, window_size)

    n = window_size ** 2
    frontier_mask = (unknown_counts >= min_unknown * n) & \
                    (occupied_counts == 0) & \
                    (free_counts >= min_free * n)

    ky, kx = np.nonzero(frontier_mask)
    return occupancy.grid2state(np.column_stack((kx, ky)))


def closest_frontier(frontier_states, current_state):
    if frontier_states.size == 0:
        return None, np.inf
    
    distances = np.linalg.norm(frontier_states - current_state, axis=1)
    i = np.argmin(distances)
    return frontier_states[i], distances[i]


def reachable_mask(occupancy, robot_xy, escape_radius=0.3, occupied_thresh=50):
    """
    Cells the navigator's A* can reach from the robot: connected (8-neighbors) through
    cells that pass occupancy.is_free, plus cells within escape_radius of the robot that
    are not occupied themselves (same rule as the navigator's ESCAPE_RADIUS).
    Returns None if the robot's own cell is blocked (then no filtering is done).
    """
    probs = occupancy.probs
    # is_free: 1 - prod(1 - p) over the window < thresh, with unknown (-1) counted as 0
    p = np.clip(probs, 0, 99.9) / 100.0
    w = occupancy.window_size
    log_free = convolve2d(np.log(1.0 - p), np.ones((w, w)), mode="same")
    free = (1.0 - np.exp(log_free)) < occupancy.thresh

    rx, ry = occupancy.state2grid(robot_xy)
    rx = int(np.clip(rx, 0, probs.shape[1] - 1))
    ry = int(np.clip(ry, 0, probs.shape[0] - 1))
    ky, kx = np.indices(probs.shape)
    near = np.hypot(kx - rx, ky - ry) * occupancy.resolution <= escape_radius
    free |= near & (probs < occupied_thresh)

    labels, _ = label(free, structure=np.ones((3, 3)))
    if labels[ry, rx] == 0:
        return None
    return labels == labels[ry, rx]


def choose_goal(occupancy, robot_xy, bad_goals, window_size, min_goal_dist, bad_goal_radius):
    """
    Closest frontier state that is
      - not too close to the robot (the navigator rejects very short plans),
      - not near a goal that already failed,
      - reachable from the robot through free space (frontier cells seen through gaps
        narrower than the robot would make every plan fail),
      - free according to the navigator's own collision check (occupancy.is_free).
    Returns (goal_xy or None, number of raw frontier states).
    """
    frontier = explore(occupancy, window_size=window_size)
    num_raw = len(frontier)
    if num_raw == 0:
        return None, 0

    keep = np.linalg.norm(frontier - robot_xy, axis=1) >= min_goal_dist
    reach = reachable_mask(occupancy, robot_xy)
    if reach is not None:
        k = occupancy.state2grid(frontier)
        k[:, 0] = np.clip(k[:, 0], 0, reach.shape[1] - 1)
        k[:, 1] = np.clip(k[:, 1], 0, reach.shape[0] - 1)
        keep &= reach[k[:, 1], k[:, 0]]
    for bad in bad_goals:
        keep &= np.linalg.norm(frontier - bad, axis=1) >= bad_goal_radius
    frontier = frontier[keep]

    order = np.argsort(np.linalg.norm(frontier - robot_xy, axis=1))
    for i in order:
        if occupancy.is_free(frontier[i]):
            return frontier[i], num_raw
    return None, num_raw


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("frontier_explorer")

        self.declare_parameter("window_size", 11)
        self.declare_parameter("nav_window_size", 9)
        self.declare_parameter("min_goal_dist", 0.3)
        self.declare_parameter("bad_goal_radius", 0.3)
        self.declare_parameter("goal_timeout", 60.0)
        self.declare_parameter("settle_time", 1.0)
        self.declare_parameter("done_ticks", 5)
        self.declare_parameter("max_retries", 2)
        # only a real map expansion (not SLAM noise) resets the retry/done counters
        self.declare_parameter("min_map_growth", 100)

        self.state = None
        self.occupancy = None
        self.goal = None
        self.goal_sent_time = None
        self.next_goal_time = None
        self.bad_goals = []
        self.no_frontier_ticks = 0
        self.done = False
        self.stalled = False
        self.retry_count = 0
        self.known_cells = 0

        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)
        self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)
        self.create_subscription(OccupancyGrid, "/map", self.map_callback, 10)
        self.create_subscription(Bool, "/nav_success", self.nav_success_callback, 10)
        self.create_timer(1.0, self.timer_callback)

        self.get_logger().info("Frontier explorer started")

    def param(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def state_callback(self, msg: TurtleBotState):
        self.state = msg

    def map_callback(self, msg: OccupancyGrid):
        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=self.param("nav_window_size"),
            probs=msg.data,
        )
        known_cells = int(np.count_nonzero(self.occupancy.probs >= 0))
        if known_cells >= self.known_cells + self.param("min_map_growth"):
            self.known_cells = known_cells
            self.retry_count = 0
            self.no_frontier_ticks = 0
            if self.stalled:
                self.stalled = False
                self.bad_goals.clear()
                self.get_logger().info("Map expanded; resuming exploration")

    def nav_success_callback(self, msg: Bool):
        if self.goal is None or self.done:
            return
        if msg.data:
            self.retry_count = 0
            self.get_logger().info(f"Reached goal ({self.goal[0]:.2f}, {self.goal[1]:.2f})")
        else:
            self.get_logger().warn(
                f"Navigation to ({self.goal[0]:.2f}, {self.goal[1]:.2f}) failed, picking another goal")
            self.bad_goals.append(self.goal.copy())
        self.goal = None
        self.next_goal_time = self.now() + self.param("settle_time")

    def timer_callback(self):
        if self.done or self.stalled or self.state is None or self.occupancy is None:
            return

        if self.goal is not None:
            if self.now() - self.goal_sent_time > self.param("goal_timeout"):
                self.get_logger().warn("Goal timed out, picking another goal")
                self.bad_goals.append(self.goal.copy())
                self.goal = None
                self.stop_navigation()
                self.next_goal_time = self.now() + self.param("settle_time")
                return
            else:
                return

        if self.next_goal_time is not None and self.now() < self.next_goal_time:
            return

        self.send_next_goal()

    def stop_navigation(self):
        self.cmd_nav_pub.publish(TurtleBotState(
            x=float(self.state.x), y=float(self.state.y), theta=float(self.state.theta)))

    def send_next_goal(self):
        robot_xy = np.array([self.state.x, self.state.y])
        goal, num_raw = choose_goal(
            self.occupancy, robot_xy, self.bad_goals,
            window_size=self.param("window_size"),
            min_goal_dist=self.param("min_goal_dist"),
            bad_goal_radius=self.param("bad_goal_radius"),
        )

        if goal is None:
            self.no_frontier_ticks += 1
            if self.no_frontier_ticks >= self.param("done_ticks"):
                self.stop_navigation()
                if num_raw == 0:
                    self.done = True
                    self.get_logger().info("Exploration complete: no frontier left")
                elif self.retry_count < self.param("max_retries"):
                    self.retry_count += 1
                    self.bad_goals.clear()
                    self.no_frontier_ticks = 0
                    self.get_logger().warn(
                        f"{num_raw} frontier states remain; retry round {self.retry_count}")
                else:
                    self.stalled = True
                    self.get_logger().warn(
                        f"Exploration stalled: {num_raw} frontier states remain after "
                        f"{self.retry_count} retry rounds")
            return
        self.no_frontier_ticks = 0

        theta = float(np.arctan2(goal[1] - robot_xy[1], goal[0] - robot_xy[0]))
        msg = TurtleBotState(x=float(goal[0]), y=float(goal[1]), theta=theta)
        self.cmd_nav_pub.publish(msg)

        self.goal = np.asarray(goal, dtype=float)
        self.goal_sent_time = self.now()
        self.get_logger().info(
            f"New goal ({goal[0]:.2f}, {goal[1]:.2f}), "
            f"{np.linalg.norm(goal - robot_xy):.2f} m away, {num_raw} frontier states")


if __name__ == "__main__":
    rclpy.init()
    node = FrontierExplorer()
    rclpy.spin(node)
    rclpy.shutdown()
