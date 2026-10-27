#!/usr/bin/env python3

import rclpy
import numpy as np
import typing as T

from rclpy.node import Node
from asl_tb3_msgs.msg import TurtleBotState, TurtleBotControl
from asl_tb3_lib.navigation import BaseNavigator, TrajectoryPlan
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_lib.grids import StochOccupancyGrid2D
from scipy.interpolate import splev, splrep

class AStar(object):
    """Represents a motion planning problem to be solved using A*"""

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal, occupancy, resolution=1,
                 heuristic="l2", heuristic_weight=1.0):
        self.statespace_lo = statespace_lo         # state space lower bound (e.g., [-5, -5])
        self.statespace_hi = statespace_hi         # state space upper bound (e.g., [5, 5])
        self.occupancy = occupancy                 # occupancy grid (a DetOccupancyGrid2D object)
        self.resolution = resolution               # resolution of the discretization of state space (cell/m)
        self.heuristic_type = heuristic            # norm used by the heuristic: "l1", "l2", or "linf"
        self.heuristic_weight = heuristic_weight   # weight w >= 1 on the heuristic (w > 1 gives weighted A*)
        self.x_offset = x_init                     
        self.x_init = self.snap_to_grid(x_init)    # initial state
        self.x_goal = self.snap_to_grid(x_goal)    # goal state

        self.closed_set = set()    # the set containing the states that have been visited
        self.open_set = set()      # the set containing the states that are condidate for future expension

        self.est_cost_through = {}  # dictionary of the estimated cost from start to goal passing through state (often called f score)
        self.cost_to_arrive = {}    # dictionary of the cost-to-arrive at state from start (often called g score)
        self.came_from = {}         # dictionary keeping track of each state's parent to reconstruct the path

        self.open_set.add(self.x_init)
        self.cost_to_arrive[self.x_init] = 0
        self.est_cost_through[self.x_init] = self.heuristic(self.x_init)

        self.path = None        # the final path as a list of states

    def is_free(self, x):
        """
        Checks if a give state x is free, meaning it is inside the bounds of the map and
        is not inside any obstacle.
        Inputs:
            x: state tuple
        Output:
            Boolean True/False
        Hint: self.occupancy is a DetOccupancyGrid2D object, take a look at its methods for what might be
              useful here
        """
        ########## Code starts here ##########
        x1, x2 = x
        if (self.statespace_lo[0] <= x1 <= self.statespace_hi[0]) and \
            (self.statespace_lo[1] <= x2 <= self.statespace_hi[1]):
            return self.occupancy.is_free(np.asarray(x))
        return False
        ########## Code ends here ##########

    def distance(self, x1, x2):
        """
        Computes the Euclidean distance between two states. This is the cost of
        traveling along the edge between two neighboring states, and it is used
        for the cost-to-arrive. It should NOT depend on self.heuristic_type.
        Inputs:
            x1: First state tuple
            x2: Second state tuple
        Output:
            Float Euclidean distance

        HINT: This should take one line. Tuples can be converted to numpy arrays using np.array().
        """
        ########## Code starts here ##########
        return np.linalg.norm(np.array(x1) - np.array(x2))
        ########## Code ends here ##########

    def heuristic(self, x):
        """
        Computes the weighted heuristic estimate of the cost-to-go from state x
        to self.x_goal, i.e. w * ||x - x_goal||, where w = self.heuristic_weight
        and the norm is selected by self.heuristic_type:
            "l1":   sum of absolute coordinate differences
            "l2":   Euclidean norm
            "linf": largest absolute coordinate difference
        Input:
            x: state tuple
        Output:
            Float heuristic value

        HINT: np.linalg.norm accepts an `ord` argument. Raise a ValueError for
              an unrecognized self.heuristic_type.
        """
        ########## Code starts here ##########
        if self.heuristic_type == "l1":
            return self.heuristic_weight * np.linalg.norm(np.array(x) - np.array(self.x_goal), ord=1)
        elif self.heuristic_type == "l2":
            return self.heuristic_weight * np.linalg.norm(np.array(x) - np.array(self.x_goal), ord=2)
        elif self.heuristic_type == "linf":
            return self.heuristic_weight * np.linalg.norm(np.array(x) - np.array(self.x_goal), ord=np.inf)
        else:
            raise ValueError("Unrecognized heuristic type")
        ########## Code ends here ##########

    def snap_to_grid(self, x):
        """ Returns the closest point on a discrete state grid
        Input:
            x: tuple state
        Output:
            A tuple that represents the closest point to x on the discrete state grid
        """
        return (
            self.resolution * round((x[0] - self.x_offset[0]) / self.resolution) + self.x_offset[0],
            self.resolution * round((x[1] - self.x_offset[1]) / self.resolution) + self.x_offset[1],
        )

    def get_neighbors(self, x):
        """
        Gets the FREE neighbor states of a given state x. Assumes a motion model
        where we can move up, down, left, right, or along the diagonals by an
        amount equal to self.resolution.
        Input:
            x: tuple state
        Ouput:
            List of neighbors that are free, as a list of TUPLES

        HINTS: Use self.is_free to check whether a given state is indeed free.
               Use self.snap_to_grid (see above) to ensure that the neighbors
               you compute are actually on the discrete grid, i.e., if you were
               to compute neighbors by adding/subtracting self.resolution from x,
               numerical errors could creep in over the course of many additions
               and cause grid point equality checks to fail. To remedy this, you
               should make sure that every neighbor is snapped to the grid as it
               is computed.
        """
        neighbors = []
        ########## Code starts here ##########
        for dx in [-self.resolution, 0, self.resolution]:
            for dy in [-self.resolution, 0, self.resolution]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = self.snap_to_grid((x[0] + dx, x[1] + dy))
                if self.is_free(neighbor):
                    neighbors.append(neighbor)
        ########## Code ends here ##########
        return neighbors

    def find_best_est_cost_through(self):
        """
        Gets the state in open_set that has the lowest est_cost_through
        Output: A tuple, the state found in open_set that has the lowest est_cost_through
        """
        return min(self.open_set, key=lambda x: self.est_cost_through[x])

    def reconstruct_path(self):
        """
        Use the came_from map to reconstruct a path from the initial location to
        the goal location
        Output:
            A list of tuples, which is a list of the states that go from start to goal
        """
        path = [self.x_goal]
        current = path[-1]
        while current != self.x_init:
            path.append(self.came_from[current])
            current = path[-1]
        return list(reversed(path))

    def solve(self):
        """
        Solves the planning problem using the A* search algorithm. It places
        the solution as a list of tuples (each representing a state) that go
        from self.x_init to self.x_goal inside the variable self.path
        Input:
            None
        Output:
            Boolean, True if a solution from x_init to x_goal was found

        HINTS:  We're representing the open and closed sets using python's built-in
                set() class. This allows easily adding and removing items using
                .add(item) and .remove(item) respectively, as well as checking for
                set membership efficiently using the syntax "if item in set".

                Use self.distance for edge costs (cost-to-arrive) and
                self.heuristic for the estimated cost-to-go, as in Algorithm 1
                of the handout.
        """
        ########## Code starts here ##########
        while self.open_set:
            current = self.find_best_est_cost_through()
            if current == self.x_goal:
                self.path = self.reconstruct_path()
                return True

            self.open_set.remove(current)
            self.closed_set.add(current)

            for neighbor in self.get_neighbors(current):
                if neighbor in self.closed_set:
                    continue

                tentative_cost_to_arrive = self.cost_to_arrive[current] + self.distance(current, neighbor)

                if neighbor not in self.open_set:
                    self.open_set.add(neighbor)
                elif tentative_cost_to_arrive > self.cost_to_arrive[neighbor]:
                    continue

                self.came_from[neighbor] = current
                self.cost_to_arrive[neighbor] = tentative_cost_to_arrive
                self.est_cost_through[neighbor] = tentative_cost_to_arrive + self.heuristic(neighbor)
        return False
        ########## Code ends here ##########


class MyNavigator(BaseNavigator):
    def __init__(self):
        super().__init__(node_name='my_navigator')
        self.declare_parameter("kp", 2.0)
        self.declare_parameter("kpx", 1.0)
        self.declare_parameter("kpy", 1.0)
        self.declare_parameter("kdx", 2.0)
        self.declare_parameter("kdy", 2.0)
        self.declare_parameter("v_desired", 0.15)
        self.declare_parameter("spline_alpha", 0.05)

        self.V_PREV_THRESH = 0.0001
        self.reset_tracking()

    def reset_tracking(self):
        self.V_prev = 0.0
        self.om_prev = 0.0
        self.t_prev = 0.0

    @property
    def kp(self):
        return self.get_parameter("kp").value

    @property
    def kpx(self):
        return self.get_parameter("kpx").value

    @property
    def kpy(self):
        return self.get_parameter("kpy").value

    @property
    def kdx(self):
        return self.get_parameter("kdx").value

    @property
    def kdy(self):
        return self.get_parameter("kdy").value

    @property
    def v_desired(self):
        return self.get_parameter("v_desired").value

    @property
    def spline_alpha(self):
        return self.get_parameter("spline_alpha").value

    def compute_heading_control(self, state: TurtleBotState, goal: TurtleBotState) -> TurtleBotControl:
        heading_error = wrap_angle(goal.theta - state.theta)

        angular_velocity = self.kp * heading_error

        msg = TurtleBotControl()
        msg.omega = angular_velocity

        return msg

    def compute_trajectory_tracking_control(self, state: TurtleBotState, plan: TrajectoryPlan, t: float) -> TurtleBotControl:
        x, y, th = state.x, state.y, state.theta

        if t < self.t_prev:
            self.reset_tracking()
        dt = max(0.0, t - self.t_prev)

        sample_t = float(np.clip(t, 0.0, plan.duration))
        x_d, xd_d, xdd_d = [float(splev(sample_t, plan.path_x_spline, der=i)) for i in range(3)]
        y_d, yd_d, ydd_d = [float(splev(sample_t, plan.path_y_spline, der=i)) for i in range(3)]

        # avoid singularity
        if abs(self.V_prev) < self.V_PREV_THRESH:
            self.V_prev = self.V_PREV_THRESH

        xd = self.V_prev*np.cos(th)
        yd = self.V_prev*np.sin(th)

        # compute virtual controls
        u = np.array([xdd_d + self.kpx*(x_d-x) + self.kdx*(xd_d-xd),
                      ydd_d + self.kpy*(y_d-y) + self.kdy*(yd_d-yd)])

        # compute real controls
        J = np.array([[np.cos(th), -self.V_prev*np.sin(th)],
                          [np.sin(th), self.V_prev*np.cos(th)]])
        a, om = np.linalg.solve(J, u)
        V = self.V_prev + a*dt

        # save the commands that were applied and the time
        self.t_prev = t
        self.V_prev = V
        self.om_prev = om

        return TurtleBotControl(v=V, omega=om)

    def compute_trajectory_plan(self,
        state: TurtleBotState,
        goal: TurtleBotState,
        occupancy: StochOccupancyGrid2D,
        resolution: float,
        horizon: float,
    ) -> T.Optional[TrajectoryPlan]:
        start = np.array([state.x, state.y])
        target = np.array([goal.x, goal.y])

        if not occupancy.is_free(target):
            return None

        astar = AStar(start - horizon / 2, start + horizon / 2, start, target, occupancy, resolution)

        if not astar.solve() or len(astar.path) < 4:
            return None

        self.reset_tracking()

        path = np.asarray(astar.path)

        distances = np.linalg.norm(np.diff(path, axis=0), axis=1)
        ts = np.concatenate(([0.0], np.cumsum(distances / self.v_desired)))

        path_x_spline = splrep(ts, path[:, 0], s=self.spline_alpha)
        path_y_spline = splrep(ts, path[:, 1], s=self.spline_alpha)

        trajectory_plan = TrajectoryPlan(
            path=path,
            path_x_spline=path_x_spline,
            path_y_spline=path_y_spline,
            duration=ts[-1],
        )

        return trajectory_plan


if __name__ == "__main__":
    rclpy.init()
    navigator = MyNavigator()
    rclpy.spin(navigator)
    rclpy.shutdown()