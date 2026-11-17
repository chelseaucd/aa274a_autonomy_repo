#!/usr/bin/env python3
"""HW2 Problem 4: A* planning and differential-flatness trajectory tracking."""

import heapq
import itertools
from typing import Optional

import numpy as np
import rclpy
from scipy.interpolate import splev, splrep

from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_lib.navigation import BaseNavigator, NavMode, TrajectoryPlan
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from std_msgs.msg import Bool


class AStar:
    """Eight-connected A* on a grid anchored at the current robot position."""

    ESCAPE_RADIUS = 0.3  # [m] around the start, see is_free

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal,
                 occupancy, resolution=0.1):
        self.statespace_lo = np.asarray(statespace_lo, dtype=float)
        self.statespace_hi = np.asarray(statespace_hi, dtype=float)
        self.x_offset = np.asarray(x_init, dtype=float)
        self.resolution = float(resolution)
        if self.resolution <= 0:
            raise ValueError("Planning resolution must be positive")
        self.occupancy = occupancy
        self.x_init = self.snap_to_grid(x_init)
        self.x_goal = self.snap_to_grid(x_goal)
        self.path = None
        self._free_cache = {}

    def _index(self, x):
        return tuple(np.rint((np.asarray(x) - self.x_offset)
                             / self.resolution).astype(int))

    def _state(self, index):
        return tuple(self.x_offset + self.resolution * np.asarray(index))

    def snap_to_grid(self, x):
        return self._state(self._index(x))

    def is_free(self, x):
        point = np.asarray(x, dtype=float)
        if np.any(point < self.statespace_lo) or np.any(point > self.statespace_hi):
            return False
        # The course occupancy helper alone does not reject out-of-map points.
        if hasattr(self.occupancy, "origin_xy"):
            map_lo = np.asarray(self.occupancy.origin_xy)
            map_hi = map_lo + self.occupancy.resolution * self.occupancy.size_xy
            if np.any(point < map_lo) or np.any(point >= map_hi):
                return False
        key = tuple(point)
        if key not in self._free_cache:
            if self.distance(point, self.x_init) <= self.ESCAPE_RADIUS:
                # Near the robot only reject cells that are occupied themselves, so a
                # robot that ended up next to an obstacle can still plan its way out
                # instead of every plan failing at the start.
                self._free_cache[key] = self._cell_is_free(point)
            else:
                self._free_cache[key] = bool(self.occupancy.is_free(point))
        return self._free_cache[key]

    def _cell_is_free(self, point):
        if not hasattr(self.occupancy, "probs"):
            return bool(self.occupancy.is_free(point))
        kx, ky = self.occupancy.state2grid(point)
        kx = int(np.clip(kx, 0, self.occupancy.probs.shape[1] - 1))
        ky = int(np.clip(ky, 0, self.occupancy.probs.shape[0] - 1))
        return self.occupancy.probs[ky, kx] < 50   # unknown (-1) or free

    @staticmethod
    def distance(x1, x2):
        return float(np.linalg.norm(np.asarray(x1) - np.asarray(x2)))

    def heuristic(self, x):
        return self.distance(x, self.x_goal)

    def _edge_is_free(self, start, end):
        # Also inspect cells between waypoints when the map is finer than A*.
        step = min(self.resolution, getattr(self.occupancy, "resolution",
                                           self.resolution)) / 2.0
        count = max(1, int(np.ceil(self.distance(start, end) / step)))
        return all(self.is_free(p) for p in np.linspace(start, end, count + 1))

    def get_neighbors(self, x):
        index = self._index(x)
        neighbors = []
        for dx, dy in itertools.product((-1, 0, 1), repeat=2):
            if dx == dy == 0:
                continue
            neighbor = self._state((index[0] + dx, index[1] + dy))
            if dx and dy:
                # Do not cut diagonally through occupied corners.
                if not (self.is_free(self._state((index[0] + dx, index[1])))
                        and self.is_free(self._state((index[0], index[1] + dy)))):
                    continue
            if self._edge_is_free(x, neighbor):
                neighbors.append(neighbor)
        return neighbors

    def solve(self):
        self.path = None
        if not self.is_free(self.x_init) or not self.is_free(self.x_goal):
            return False
        start, goal = self._index(self.x_init), self._index(self.x_goal)
        counter = itertools.count()
        frontier = [(self.heuristic(self.x_init), next(counter), start)]
        costs, parents, closed = {start: 0.0}, {}, set()
        while frontier:
            _, _, current = heapq.heappop(frontier)
            if current in closed:
                continue
            if current == goal:
                indices = [current]
                while indices[-1] != start:
                    indices.append(parents[indices[-1]])
                self.path = [self._state(i) for i in reversed(indices)]
                return True
            closed.add(current)
            state = self._state(current)
            for neighbor in self.get_neighbors(state):
                index = self._index(neighbor)
                if index in closed:
                    continue
                cost = costs[current] + self.distance(state, neighbor)
                if cost < costs.get(index, np.inf):
                    costs[index], parents[index] = cost, current
                    heapq.heappush(frontier, (cost + self.heuristic(neighbor),
                                             next(counter), index))
        return False


class Navigator(BaseNavigator):
    HOLD_THRESH = 0.05  # [m] goal this close to the robot = hold in place

    def __init__(self):
        super().__init__()
        self.kp = 2.0
        self.kpx = self.kpy = 1.0
        self.kdx = self.kdy = 2.0
        self.v_desired = 0.15
        # Interpolating cubic splines keep the endpoints on the planned path.
        self.spline_alpha = 0.0
        self.V_PREV_THRESH = 1e-4
        self.V_prev = self.om_prev = self.t_prev = 0.0

        # Section 7: frontier_explorer_stop.py (stop_method "pause_topic") publishes
        # True on /nav_pause to stop the robot at a stop sign, False to release it.
        self.paused = False
        self.create_subscription(Bool, "/nav_pause", self.pause_callback, 10)

    def pause_callback(self, msg: Bool):
        if msg.data != self.paused:
            self.get_logger().info("Paused" if msg.data else "Unpaused")
        self.paused = msg.data
        if self.paused:
            self.stop()

    def compute_control(self) -> TurtleBotControl:
        # Skip state transitions and replanning while the stop-sign pause is active.
        if self.paused:
            return TurtleBotControl()
        return super().compute_control()

    def replan(self, goal: TurtleBotState) -> None:
        if self.state is None:
            return
        distance = np.hypot(goal.x - self.state.x, goal.y - self.state.y)
        # A current-pose command is the explorer's stop/cancel command. Use a small
        # fixed threshold (not near_thresh) so real frontier goals are never
        # reported as reached without moving.
        if distance < self.HOLD_THRESH:
            self.stop()
            self.goal = goal
            self.plan = None
            self.is_planned = True
            self.switch_mode(NavMode.PARK)
            self.nav_success_pub.publish(Bool(data=True))
            return
        super().replan(goal)

    def map_callback(self, msg) -> None:
        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=9, probs=msg.data,
        )
        # A current-pose hold has no trajectory. Otherwise retain the library's
        # original waypoint check and replanning behavior.
        if (self.is_planned and self.plan is not None
                and not all(self.occupancy.is_free(s) for s in self.plan.path[1:])):
            self.is_planned = False
            self.replan(self.goal)

    def compute_heading_control(self, state: TurtleBotState,
                                goal: TurtleBotState) -> TurtleBotControl:
        if self.paused:
            return TurtleBotControl(v=0.0, omega=0.0)
        error = wrap_angle(goal.theta - state.theta)
        return TurtleBotControl(v=0.0, omega=float(self.kp * error))

    def compute_trajectory_tracking_control(self, state: TurtleBotState,
                                            plan: TrajectoryPlan,
                                            t: float) -> TurtleBotControl:
        if self.paused:
            # stand still; the explorer resends the goal afterwards, which replans
            self.V_prev = self.om_prev = 0.0
            self.t_prev = float(t)
            return TurtleBotControl(v=0.0, omega=0.0)
        dt = max(float(t) - self.t_prev, 0.0)
        sample_t = float(np.clip(t, 0.0, plan.duration))
        x_d, xd_d, xdd_d = [float(splev(sample_t, plan.path_x_spline, der=d))
                            for d in range(3)]
        y_d, yd_d, ydd_d = [float(splev(sample_t, plan.path_y_spline, der=d))
                            for d in range(3)]

        # The flatness map is singular at zero forward speed.
        velocity = self.V_prev
        if abs(velocity) < self.V_PREV_THRESH:
            velocity = np.copysign(self.V_PREV_THRESH, velocity)
        cos_th, sin_th = np.cos(state.theta), np.sin(state.theta)
        xd, yd = velocity * cos_th, velocity * sin_th
        virtual_control = np.array([
            xdd_d + self.kpx * (x_d - state.x) + self.kdx * (xd_d - xd),
            ydd_d + self.kpy * (y_d - state.y) + self.kdy * (yd_d - yd),
        ])
        jacobian = np.array([[cos_th, -velocity * sin_th],
                             [sin_th, velocity * cos_th]])
        acceleration, omega = np.linalg.solve(jacobian, virtual_control)
        v = velocity + acceleration * dt

        self.t_prev = float(t)
        # Remember the applied speed, including the base class's saturation.
        self.V_prev = float(np.clip(v, -self.v_max, self.v_max))
        self.om_prev = float(np.clip(omega, -self.om_max, self.om_max))
        return TurtleBotControl(v=float(v), omega=float(omega))

    def compute_trajectory_plan(self, state: TurtleBotState, goal: TurtleBotState,
                                occupancy: StochOccupancyGrid2D,
                                resolution: float,
                                horizon: float) -> Optional[TrajectoryPlan]:
        start = np.array([state.x, state.y], dtype=float)
        target = np.array([goal.x, goal.y], dtype=float)
        # plan_horizon is the full width of the square search region.
        planner = AStar(start - horizon / 2.0, start + horizon / 2.0,
                        start, target, occupancy, resolution)
        if not planner.solve() or len(planner.path) < 4:
            self.get_logger().warn("No A* path with at least four waypoints")
            return None

        path = np.asarray(planner.path, dtype=float)
        distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
        times = np.concatenate(([0.0], np.cumsum(distances) / self.v_desired))
        x_spline = splrep(times, path[:, 0], k=3, s=self.spline_alpha)
        y_spline = splrep(times, path[:, 1], k=3, s=self.spline_alpha)

        # Check the spline too: cubic interpolation can cut obstacle corners.
        sample_step = min(resolution, getattr(occupancy, "resolution", resolution)) / 2.0
        sample_times = np.concatenate([
            np.linspace(times[i], times[i + 1],
                        max(2, int(np.ceil(distances[i] / sample_step)) + 1))
            for i in range(len(distances))
        ])
        smooth = np.column_stack((splev(sample_times, x_spline),
                                  splev(sample_times, y_spline)))
        if not all(planner.is_free(point) for point in smooth):
            self.get_logger().warn("Cubic spline intersects an occupied cell")
            return None

        self.V_prev = self.om_prev = self.t_prev = 0.0
        return TrajectoryPlan(path=path, path_x_spline=x_spline,
                              path_y_spline=y_spline, duration=float(times[-1]))


def main(args=None):
    rclpy.init(args=args)
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
