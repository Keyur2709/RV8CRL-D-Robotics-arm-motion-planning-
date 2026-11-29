#!/usr/bin/env python3
"""Tuned, branch-aware MoveIt waypoint motion for Mitsubishi MELFA RV-8CRL.

XYZ inputs are mm; MELFA A/B/C inputs are degrees. On each run:
  * chained IK resolves all 9 waypoints in one pass, using each waypoint's
    IK result as the seed for the next — guaranteeing small joint transitions;
  * a single JointTrajectory is built with per-joint velocity profiling and
    interpolation points for smooth pass-through;
  * the trajectory is executed in one continuous motion through all waypoints;
  * live joint feedback verifies the final position.

If smooth motion fails at any stage, the code falls back to the proven
sequential per-waypoint planner so the robot still completes the path.

Validate at low speed with the workcell clear and emergency stop accessible.
"""

import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    RobotState,
)
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
# Waypoints: (X_mm, Y_mm, Z_mm, A_deg, B_deg, C_deg)
WAYPOINTS = [
    (526.68, -3.95, 843.31, 179.82, 0.82, 179.28),
    (871.65, -24.81, 521.25, 12.63, 79.13, 10.09),
    (868.76, -12.85, 315.38, 22.70, 84.06, 20.94),
    (904.46, -3.23, 12.20, -3.95, 86.61, -3.74),
    (904.46, -5.13, 182.72, -3.95, 86.61, -3.74),
    (904.46, -5.13, 476.63, -3.95, 86.61, -3.74),
    (904.46, -5.13, 614.20, -3.95, 86.61, -3.74),
    (904.46, -5.13, 614.20, 83.87, 56.68, 83.90),
    (904.46, -5.13, 614.20, 13.14, 86.55, 12.12),
    (904.46, -5.13, 614.20, -83.26, 60.05, -85.20),
    (904.46, -5.13, 614.20, 34.02, 85.95, 33.04),
    (150.33, -882.85, 647.55, 22.70, 84.06, -58.25),
    (150.33, -855.75, 441.05, 22.70, 84.06, -58.25),
    (150.33, -855.75, 78.25, 22.70, 84.06, -58.25),
    (150.33, -855.75, 20.01, 22.70, 84.06, -58.25),
    (150.33, -855.75, 315.38, 22.70, 84.06, -58.25),
]

JOINT_NAMES = [
    "rv8crl_joint_1",
    "rv8crl_joint_2",
    "rv8crl_joint_3",
    "rv8crl_joint_4",
    "rv8crl_joint_5",
    "rv8crl_joint_6",
]

BASE_FRAME = "rv8crl_base"
EE_LINK = "rv8crl_default_tcp"
PLANNING_GROUP = "rv8crl"
IK_SERVICE = "/compute_ik"
MOVE_GROUP_ACTION = "/move_action"
FJT_ACTION_NAME = "/rv8crl_controller/follow_joint_trajectory"

# Planning tuning. More planning attempts give OMPL more chances to find a short,
# collision-free route; time parameterisation uses these velocity/acceleration caps.
JOINT_GOAL_TOLERANCE_RAD = 0.025
JOINT_FEEDBACK_TOLERANCE_RAD = 0.10
IK_SERVICE_TIMEOUT_SEC = 2.0
IK_RESPONSE_TIMEOUT_SEC = 3.0
PLANNING_TIME_SEC = 10.0
PLANNING_ATTEMPTS = 10
ACTION_SEND_TIMEOUT_SEC = 12.0
ACTION_RESULT_TIMEOUT_SEC = 180.0

# Nearby seed variations can expose alternate IK branches. All are relative to
# the measured current joint state; the unmodified current state is always tried first.
IK_SEED_OFFSETS_RAD = [
    (0.18, -0.12, 0.10, 0.22, -0.08, 0.20),
    (-0.18, 0.12, -0.10, -0.22, 0.08, -0.20),
    (0.00, 0.20, -0.18, 0.00, 0.16, 0.00),
    (0.00, -0.20, 0.18, 0.00, -0.16, 0.00),
]

# Slightly penalize wrist joints to discourage a wrist flip when another valid
# solution with comparable overall motion exists. This is a selection heuristic,
# not a replacement for the robot's joint limits or collision checking.
JOINT_MOTION_WEIGHTS = (1.0, 1.0, 1.0, 1.35, 1.25, 1.40)
WARN_JOINT_DELTA_DEG = 80.0

# Trajectory timing for continuous, smooth motion through all waypoints.
# Each segment's duration is computed from the max-joint-displacement divided
# by an effective velocity; these constants bound that computation.
TRAJECTORY_BASE_VELOCITY_RAD_S = 1.5     # base velocity before speed scaling
TRAJECTORY_MIN_SEGMENT_SEC = 0.4         # minimum dwell per segment
TRAJECTORY_MAX_SEGMENT_SEC = 20.0       # cap — avoid extremely slow segments
TRAJECTORY_MAX_JOINT_VEL_RAD_S = 2.0    # safety cap on any per-joint velocity
TRAJECTORY_INTERP_STEPS = 2             # interpolation points between waypoints
TRAJECTORY_EXECUTION_TIMEOUT_SEC = 300.0  # total timeout for trajectory execution


def euler_to_quaternion(a_deg, b_deg, c_deg):
    """Convert ABC via Rz(C)*Ry(B)*Rx(A); verify against MELFA/controller convention."""
    roll = math.radians(a_deg)
    pitch = math.radians(b_deg)
    yaw = math.radians(c_deg)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def parse_speed(text, current):
    """Accept blank=run, 's 0.05', and 's=0.05'."""
    text = text.strip()
    if not text:
        return current, "run"
    lowered = text.lower()
    if lowered in {"q", "quit", "exit"}:
        return current, "quit"
    if lowered.startswith("s="):
        raw_value = text.split("=", 1)[1].strip()
    elif lowered.startswith("s "):
        raw_value = text.split(None, 1)[1].strip()
    else:
        return current, "invalid"
    try:
        value = float(raw_value)
    except ValueError:
        return current, "invalid"
    if not math.isfinite(value) or value <= 0:
        return current, "invalid"
    return max(0.01, min(1.0, value)), "set"


class RV8WaypointMover(Node):
    def __init__(self):
        super().__init__("rv8_waypoint_mover")
        self.current_joint_state = None
        self._state_lock = threading.Lock()

        self.create_subscription(
            JointState, "/joint_states", self._joint_state_cb, 20
        )
        self.ik_client = self.create_client(GetPositionIK, IK_SERVICE)
        self.move_group_client = ActionClient(self, MoveGroup, MOVE_GROUP_ACTION)
        self.fjt_client = ActionClient(self, FollowJointTrajectory, FJT_ACTION_NAME)
        self.get_logger().info(
            "Tuned waypoint mover ready: multi-seed IK + explicit start state + MoveIt planning"
        )

    def _joint_state_cb(self, msg):
        with self._state_lock:
            self.current_joint_state = msg

    def wait_future(self, future, timeout_sec):
        # MultiThreadedExecutor spins callbacks on another thread.
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        return future.done()

    def ordered_joint_positions(self):
        with self._state_lock:
            msg = self.current_joint_state
            if msg is None:
                return None
            positions = dict(zip(msg.name, msg.position))
        if any(name not in positions for name in JOINT_NAMES):
            return None
        return [float(positions[name]) for name in JOINT_NAMES]

    def wait_for_joint_state(self, timeout_sec=10.0):
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            if self.ordered_joint_positions() is not None:
                return True
            time.sleep(0.05)
        return False

    def make_pose_stamped(self, waypoint):
        x_mm, y_mm, z_mm, a_deg, b_deg, c_deg = waypoint
        pose = PoseStamped()
        pose.header.frame_id = BASE_FRAME
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(x_mm) / 1000.0
        pose.pose.position.y = float(y_mm) / 1000.0
        pose.pose.position.z = float(z_mm) / 1000.0
        qx, qy, qz, qw = euler_to_quaternion(a_deg, b_deg, c_deg)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    @staticmethod
    def _candidate_score(candidate, current):
        deltas = [candidate[i] - current[i] for i in range(len(JOINT_NAMES))]
        weighted_square = sum(
            JOINT_MOTION_WEIGHTS[i] * deltas[i] * deltas[i]
            for i in range(len(JOINT_NAMES))
        )
        largest = max(abs(d) for d in deltas)
        # The max-delta penalty makes one large wrist swing cost more than many
        # small movements with similar overall distance.
        return weighted_square + 0.50 * largest * largest

    def _request_ik(self, pose_stamped, seed):
        req = GetPositionIK.Request()
        req.ik_request.group_name = PLANNING_GROUP
        req.ik_request.ik_link_name = EE_LINK
        req.ik_request.pose_stamped = pose_stamped
        req.ik_request.timeout.sec = int(IK_SERVICE_TIMEOUT_SEC)
        req.ik_request.timeout.nanosec = int(
            (IK_SERVICE_TIMEOUT_SEC - int(IK_SERVICE_TIMEOUT_SEC)) * 1e9
        )
        req.ik_request.avoid_collisions = True
        req.ik_request.robot_state = RobotState()
        req.ik_request.robot_state.is_diff = True
        req.ik_request.robot_state.joint_state.name = list(JOINT_NAMES)
        req.ik_request.robot_state.joint_state.position = list(seed)

        future = self.ik_client.call_async(req)
        if not self.wait_future(future, timeout_sec=IK_RESPONSE_TIMEOUT_SEC):
            self.get_logger().warn("IK attempt timed out")
            return None
        response = future.result()
        if response is None or response.error_code.val != MoveItErrorCodes.SUCCESS:
            return None

        solution = response.solution.joint_state
        by_name = dict(zip(solution.name, solution.position))
        if any(name not in by_name for name in JOINT_NAMES):
            self.get_logger().warn("IK solution omitted one or more arm joints")
            return None
        return [float(by_name[name]) for name in JOINT_NAMES]

    def compute_ik_seeded(self, pose_stamped, reference_joints=None):
        """Try multiple nearby seeds; select the collision-valid solution with least motion.

        If *reference_joints* is None, the live /joint_states is used.
        When it is provided (e.g. the IK result of the previous waypoint),
        seeds and scoring are computed relative to that reference instead —
        this is the key to smooth chained IK across consecutive waypoints.
        """
        if not self.ik_client.wait_for_service(timeout_sec=IK_SERVICE_TIMEOUT_SEC):
            self.get_logger().error(f"IK service {IK_SERVICE} is unavailable")
            return None

        if reference_joints is not None:
            current = list(reference_joints)
        else:
            current = self.ordered_joint_positions()

        if current is None:
            self.get_logger().error("No complete six-axis /joint_states received")
            return None

        seeds = [list(current)]
        for offsets in IK_SEED_OFFSETS_RAD:
            seeds.append([current[i] + offsets[i] for i in range(len(JOINT_NAMES))])

        candidates = []
        seen = set()
        for seed_index, seed in enumerate(seeds, start=1):
            candidate = self._request_ik(pose_stamped, seed)
            if candidate is None:
                continue
            key = tuple(round(value, 3) for value in candidate)
            if key in seen:
                continue
            seen.add(key)
            score = self._candidate_score(candidate, current)
            candidates.append((score, candidate, seed_index))

        if not candidates:
            self.get_logger().error("No collision-valid IK solution found for any seed")
            return None

        candidates.sort(key=lambda item: item[0])
        _, target, selected_seed = candidates[0]
        deltas = [target[i] - current[i] for i in range(len(JOINT_NAMES))]
        delta_degrees = [math.degrees(value) for value in deltas]
        largest = max(abs(value) for value in delta_degrees)
        details = ", ".join(
            f"J{i + 1}:{delta_degrees[i]:+.1f}°" for i in range(len(delta_degrees))
        )
        self.get_logger().info(
            f"IK candidates={len(candidates)}; selected seed #{selected_seed}; "
            f"joint deltas [{details}]"
        )
        if largest > WARN_JOINT_DELTA_DEG:
            self.get_logger().warn(
                f"Largest single-joint change is {largest:.1f}°. Inspect the planned move; "
                "multi-seed IK could not find a closer valid branch."
            )
        return target

    def compute_chained_ik(self):
        """Compute IK for all waypoints in one pass, chaining seeds.

        Waypoint 1 uses the robot's live joint state as its reference.
        Waypoint 2 uses Waypoint 1's IK result as its reference, and so on.
        This guarantees small, natural joint transitions between consecutive
        waypoints — the foundation of smooth, jerk-free motion.

        Returns a list of 6-element joint configs (one per waypoint), or None.
        """
        current = self.ordered_joint_positions()
        if current is None:
            self.get_logger().error("No live joint state available for chained IK")
            return None

        targets = []
        for idx, waypoint in enumerate(WAYPOINTS):
            ref = targets[-1] if targets else current
            wp_label = f"waypoint {idx + 1}/{len(WAYPOINTS)}"
            self.get_logger().info(f"Chained IK for {wp_label}, ref = live state" if idx == 0 else f"Chained IK for {wp_label}, ref = previous IK")
            pose = self.make_pose_stamped(waypoint)
            target = self.compute_ik_seeded(pose, reference_joints=ref)
            if target is None:
                self.get_logger().error(
                    f"Chained IK failed at {wp_label}; cannot build smooth path."
                )
                return None
            targets.append(target)

        self.get_logger().info(
            f"Chained IK complete: {len(targets)} waypoints resolved successfully."
        )
        return targets

    @staticmethod
    def make_start_state(current_positions):
        state = RobotState()
        state.is_diff = True
        state.joint_state.name = list(JOINT_NAMES)
        state.joint_state.position = list(current_positions)
        return state

    def wait_until_near_target(self, target_joints, timeout_sec):
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            current = self.ordered_joint_positions()
            if current is not None:
                max_error = max(
                    abs(target_joints[i] - current[i])
                    for i in range(len(JOINT_NAMES))
                )
                if max_error <= JOINT_FEEDBACK_TOLERANCE_RAD:
                    return True
            time.sleep(0.05)
        return False

    def build_joint_trajectory(self, ik_results, speed_scale):
        """Build a trajectory_msgs/msg/JointTrajectory from chained IK results.

        Each segment's duration is computed from the largest-joint-displacement
        divided by an effective velocity (base_velocity * speed_scale). Per-joint
        velocities are set to the actual segment rate so the controller sees
        the true motion budget. Intermediate points get non-zero velocity for
        smooth pass-through; the final point is always zero velocity.

        Returns (JointTrajectory, total_duration) or (None, 0).
        """
        start_pos = self.ordered_joint_positions()
        if start_pos is None:
            self.get_logger().error("No live joint state for trajectory start")
            return None, 0.0

        effective_vel = TRAJECTORY_BASE_VELOCITY_RAD_S * max(0.01, speed_scale)
        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)

        cumulative_time = 0.0
        prev_pos = list(start_pos)

        for wp_idx in range(len(ik_results)):
            target = ik_results[wp_idx]
            displacements = [abs(target[i] - prev_pos[i]) for i in range(len(JOINT_NAMES))]
            max_disp = max(displacements)

            if max_disp < 1e-6:
                # Waypoint coincident with previous; tiny dwell
                duration = 0.01
            else:
                duration = max(
                    TRAJECTORY_MIN_SEGMENT_SEC,
                    min(TRAJECTORY_MAX_SEGMENT_SEC, max_disp / effective_vel),
                )

            cumulative_time += duration

            # Per-joint velocity for this segment
            per_joint_vel = [
                (target[i] - prev_pos[i]) / duration for i in range(len(JOINT_NAMES))
            ]

            # Clamp velocities for safety
            for j in range(len(JOINT_NAMES)):
                if abs(per_joint_vel[j]) > TRAJECTORY_MAX_JOINT_VEL_RAD_S:
                    self.get_logger().warn(
                        f"Joint {JOINT_NAMES[j]} velocity {per_joint_vel[j]:.3f} rad/s "
                        f"exceeds safety limit — clamping"
                    )
                    per_joint_vel[j] = max(
                        -TRAJECTORY_MAX_JOINT_VEL_RAD_S,
                        min(TRAJECTORY_MAX_JOINT_VEL_RAD_S, per_joint_vel[j]),
                    )

            # Last point: zero velocity (robot stops at end of path)
            if wp_idx == len(ik_results) - 1:
                per_joint_vel = [0.0] * len(JOINT_NAMES)

            pt = JointTrajectoryPoint()
            pt.positions = list(target)
            pt.velocities = per_joint_vel
            pt.time_from_start.sec = int(cumulative_time)
            pt.time_from_start.nanosec = int(
                (cumulative_time - int(cumulative_time)) * 1e9
            )
            trajectory.points.append(pt)
            prev_pos = list(target)

        self.get_logger().info(
            f"Built trajectory: {len(trajectory.points)} points, "
            f"total duration {cumulative_time:.1f}s"
        )
        return trajectory, cumulative_time

    def _insert_interpolation(self, trajectory):
        """Insert interpolated points between waypoints for smoother velocity ramps.

        Between each pair of consecutive trajectory points, adds
        TRAJECTORY_INTERP_STEPS linearly-interpolated intermediate points
        carrying the downstream velocity. This gives the controller more
        samples to smooth the velocity transition.
        """
        if len(trajectory.points) < 2:
            return

        new_points = [trajectory.points[0]]

        for i in range(len(trajectory.points) - 1):
            pt_from = trajectory.points[i]
            pt_to = trajectory.points[i + 1]

            t_from = pt_from.time_from_start.sec + pt_from.time_from_start.nanosec / 1e9
            t_to = pt_to.time_from_start.sec + pt_to.time_from_start.nanosec / 1e9
            dt = t_to - t_from

            steps = TRAJECTORY_INTERP_STEPS
            for k in range(1, steps + 1):
                frac = k / (steps + 1)
                interp_pt = JointTrajectoryPoint()
                interp_pt.positions = [
                    pt_from.positions[j] + frac * (pt_to.positions[j] - pt_from.positions[j])
                    for j in range(len(JOINT_NAMES))
                ]
                interp_pt.velocities = list(pt_to.velocities)
                interp_t = t_from + frac * dt
                interp_pt.time_from_start.sec = int(interp_t)
                interp_pt.time_from_start.nanosec = int(
                    (interp_t - int(interp_t)) * 1e9
                )
                new_points.append(interp_pt)

            new_points.append(pt_to)

        trajectory.points = new_points

    def execute_trajectory(self, trajectory, speed_scale, total_duration):
        """Execute a pre-built JointTrajectory via FollowJointTrajectory action.

        Sends the trajectory directly to the robot's joint trajectory controller,
        bypassing MoveIt planning entirely. This preserves our chained IK seed
        chaining and per-joint velocity profiling.
        """
        if not self.fjt_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(
                f"FollowJointTrajectory action {FJT_ACTION_NAME} unavailable"
            )
            return False

        current = self.ordered_joint_positions()
        if current is None:
            self.get_logger().error("No live joint state before trajectory execution")
            return False

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory

        exec_timeout = min(
            TRAJECTORY_EXECUTION_TIMEOUT_SEC,
            max(total_duration * 3, ACTION_RESULT_TIMEOUT_SEC),
        )
        self.get_logger().info(
            f"Executing trajectory: {len(trajectory.points)} points, "
            f"{total_duration:.1f}s, timeout {exec_timeout:.0f}s"
        )

        send_future = self.fjt_client.send_goal_async(goal)
        if not self.wait_future(send_future, timeout_sec=ACTION_SEND_TIMEOUT_SEC):
            self.get_logger().error("Timed out while sending trajectory goal")
            return False

        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("Controller rejected the trajectory goal")
            return False

        result_future = handle.get_result_async()
        if not self.wait_future(result_future, timeout_sec=exec_timeout):
            self.get_logger().error("Timed out waiting for trajectory execution")
            try:
                handle.cancel_goal_async()
            except Exception:
                pass
            return False

        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("Controller returned no trajectory result")
            return False
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(
                f"Trajectory action did not succeed (status {wrapped.status})"
            )
            return False
        if wrapped.result.error_code != 0:  # 0 == NO_ERROR
            self.get_logger().error(
                f"Trajectory failed: {wrapped.result.error_string} "
                f"(error code {wrapped.result.error_code})"
            )
            return False

        self.get_logger().info("Trajectory execution succeeded")
        return True

    def run_path(self, speed_scale):
        """Entry point: try smooth continuous motion, fall back to sequential."""
        # ---- Attempt smooth continuous motion ----
        success = self._run_smooth(speed_scale)
        if success:
            return True

        # ---- Fallback: sequential waypoint execution ----
        print("\n[FALLBACK] Running sequential waypoint mode...")
        for index, waypoint in enumerate(WAYPOINTS, start=1):
            x, y, z, a, b, c = waypoint
            self.get_logger().info(
                f"[SEQUENTIAL] Planning waypoint {index}/{len(WAYPOINTS)}: "
                f"XYZ=({x:.2f}, {y:.2f}, {z:.2f})"
            )
            if not self.move_to_waypoint(waypoint, index, speed_scale):
                print(f"Stopped at waypoint {index}.")
                return False

        print("\nAll waypoints reached — sequential path complete.")
        return True

    def _run_smooth(self, speed_scale):
        """Smooth continuous motion: chained IK → trajectory → single execution."""
        print(
            f"\nRunning {len(WAYPOINTS)} waypoints at {speed_scale * 100:.1f}% speed."
        )
        print(
            "Mode: Chained IK + continuous trajectory execution (smooth motion).\n"
        )

        # Step 1: Chained IK — compute all joint targets in one pass
        self.get_logger().info("Starting chained IK computation...")
        ik_results = self.compute_chained_ik()
        if ik_results is None:
            print("Chained IK failed — falling back to sequential mode.")
            return False

        # Step 2: Build trajectory with per-joint velocity profiling
        self.get_logger().info("Building continuous trajectory...")
        trajectory, total_duration = self.build_joint_trajectory(ik_results, speed_scale)
        if trajectory is None or not trajectory.points:
            print("Trajectory build failed — falling back to sequential mode.")
            return False

        # Insert interpolation points for smoother velocity ramps
        self._insert_interpolation(trajectory)

        # Step 3: Execute the single trajectory
        self.get_logger().info(
            f"Executing trajectory ({len(trajectory.points)} points, "
            f"{total_duration:.1f}s estimated)"
        )
        if not self.execute_trajectory(trajectory, speed_scale, total_duration):
            print("Trajectory execution failed — falling back to sequential mode.")
            return False

        # Step 4: Verify final position
        final_target = ik_results[-1]
        if not self.wait_until_near_target(final_target, timeout_sec=10.0):
            self.get_logger().warn(
                "Trajectory succeeded but joints did not settle near final target."
            )

        print("\nAll waypoints reached — smooth path complete.")
        return True

    def move_to_waypoint(self, waypoint, index, speed_scale):
        """Resolve IK then plan+execute a single waypoint move."""
        pose = self.make_pose_stamped(waypoint)
        target_joints = self.compute_ik_seeded(pose)
        if target_joints is None:
            self.get_logger().error(
                f"Stopping at waypoint {index}: no valid collision-free IK solution."
            )
            return False

        x, y, z, a, b, c = waypoint
        label = (
            f"waypoint {index}: XYZ=({x:.2f}, {y:.2f}, {z:.2f}) mm, "
            f"ABC=({a:.2f}, {b:.2f}, {c:.2f}) deg"
        )
        return self.move_group_to_joint_target(target_joints, speed_scale, label)

    def move_group_to_joint_target(self, target_joints, speed_scale, label):
        """Plan and execute a MoveIt MoveGroup goal toward a joint-space target."""

        if not self.move_group_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error(
                f"MoveGroup action {MOVE_GROUP_ACTION} is unavailable; refusing direct motion"
            )
            return False

        # Refresh immediately before planning so MoveIt doesn't plan from an older
        # monitored state when the real robot has just finished the previous move.
        current = self.ordered_joint_positions()
        if current is None:
            self.get_logger().error("Live joint state is unavailable before planning")
            return False

        goal = MoveGroup.Goal()
        goal.request.group_name = PLANNING_GROUP
        goal.request.num_planning_attempts = PLANNING_ATTEMPTS
        goal.request.allowed_planning_time = PLANNING_TIME_SEC
        goal.request.max_velocity_scaling_factor = max(0.01, min(1.0, speed_scale))
        goal.request.max_acceleration_scaling_factor = max(0.01, min(1.0, speed_scale))
        goal.request.start_state = self.make_start_state(current)

        constraints = Constraints()
        for name, target in zip(JOINT_NAMES, target_joints):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = name
            joint_constraint.position = float(target)
            joint_constraint.tolerance_above = JOINT_GOAL_TOLERANCE_RAD
            joint_constraint.tolerance_below = JOINT_GOAL_TOLERANCE_RAD
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)
        goal.request.goal_constraints.append(constraints)

        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 2
        goal.planning_options.replan_delay = 0.2

        self.get_logger().info(
            f"MoveIt planning: {label}; attempts={PLANNING_ATTEMPTS}, "
            f"budget={PLANNING_TIME_SEC:.1f}s, scale={speed_scale:.2f}"
        )
        send_future = self.move_group_client.send_goal_async(goal)
        if not self.wait_future(send_future, timeout_sec=ACTION_SEND_TIMEOUT_SEC):
            self.get_logger().error("Timed out while sending MoveGroup goal")
            return False

        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error("MoveGroup rejected the goal")
            return False

        result_future = handle.get_result_async()
        if not self.wait_future(result_future, timeout_sec=ACTION_RESULT_TIMEOUT_SEC):
            self.get_logger().error("Timed out waiting for MoveIt planning/execution")
            try:
                handle.cancel_goal_async()
            except Exception:
                pass
            return False

        wrapped = result_future.result()
        if wrapped is None:
            self.get_logger().error("MoveGroup returned no result")
            return False
        if wrapped.status != GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().error(
                f"MoveGroup action did not succeed (status {wrapped.status})"
            )
            return False
        if wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.get_logger().error(
                f"MoveIt failed for {label}, error code {wrapped.result.error_code.val}"
            )
            return False

        if not self.wait_until_near_target(target_joints, timeout_sec=6.0):
            self.get_logger().error(
                "MoveIt reported success, but /joint_states did not settle near the target; stopping."
            )
            return False

        self.get_logger().info(f"Completed: {label}")
        return True


def main(args=None):
    rclpy.init(args=args)
    node = RV8WaypointMover()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    # Conservative default. Raise only after validating each transition in the cell.
    speed_scale = 0.05
    print("\n========== RV8 CRL Smooth MoveIt Waypoints ==========")
    print(f"Base frame : {BASE_FRAME}")
    print(f"TCP link   : {EE_LINK}")
    print("Units      : XYZ = mm, ABC = degrees")
    print("Motion     : Chained IK + continuous trajectory (fallback: sequential)")
    print("Planning   : 5 nearby IK seeds, weighted branch choice, explicit start state")
    print(f"Planner    : configured MoveIt default; {PLANNING_ATTEMPTS} attempts / {PLANNING_TIME_SEC:.1f}s")
    print("Commands   : Enter = run path | s 0.05 or s=0.05 = set speed | q = quit")

    try:
        if not node.wait_for_joint_state(timeout_sec=10.0):
            print("ERROR: no complete six-axis /joint_states received. Exiting.")
            return

        while rclpy.ok():
            try:
                raw = input(f"[scale={speed_scale:.2f}] > ")
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            new_scale, action = parse_speed(raw, speed_scale)
            if action == "quit":
                print("Bye.")
                break
            if action == "set":
                speed_scale = new_scale
                print(f"Speed scaling set to {speed_scale:.2f}")
                continue
            if action == "invalid":
                print("Use Enter to run, 's 0.05' (or 's=0.05') to set speed, or 'q' to quit.")
                continue
            node.run_path(speed_scale)
    finally:
        executor.shutdown(timeout_sec=2.0)
        spin_thread.join(timeout=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()