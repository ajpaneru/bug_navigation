import time
import numpy as np
from mbot_bridge.api import MBot

# Control parameters
POS_TOL = 0.05
ANG_TOL = np.deg2rad(7)
GOAL_CLEARANCE = 0.45
GOAL_SLICE = np.deg2rad(30)
DRIVE_KP = 0.9
ANG_KP = 1.8
MAX_V = 0.3
MAX_WZ = 1.0
FINAL_ROT_DIST = 0.25
LOOP_DT = 0.05
PRINT_PERIOD = 0.5

WALL_DESIRED = 0.45
WALL_FRONT_CLEAR = 0.35
WALL_FWD_SPEED = 0.15
WALL_VY_KP = 0.8
WALL_WZ_KP = 1.0
WALL_MAX_VY = 0.25

robot = MBot()
# Reset the robot odometry to zero at the beginning of the run.
robot.reset_odometry()


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def clamp(value, limit):
    return max(-limit, min(limit, value))


def find_min_ray_in_slice(ranges, thetas, target_angle, slice_size):
    """Return (min_range, angle) for rays within target_angle +/- slice_size/2."""
    min_range = None
    min_theta = None
    half_slice = slice_size / 2.0
    for rng, theta in zip(ranges, thetas):
        if rng <= 0:
            continue
        ang_diff = wrap_angle(theta - target_angle)
        if abs(ang_diff) <= half_slice:
            if min_range is None or rng < min_range:
                min_range = rng
                min_theta = theta
    return min_range, min_theta


def drive_to_goal_command(pose, goal):
    """Compute velocity command to drive toward the goal."""
    x, y, theta = pose
    gx, gy, gtheta = goal
    dx = gx - x
    dy = gy - y
    distance = np.hypot(dx, dy)
    heading_to_goal = np.arctan2(dy, dx)
    goal_heading_error = wrap_angle(gtheta - theta)

    # Use goal direction for heading, switch to final orientation when close.
    heading_error = wrap_angle(heading_to_goal - theta)
    if distance < FINAL_ROT_DIST:
        heading_error = goal_heading_error

    err_x_body = np.cos(theta) * dx + np.sin(theta) * dy
    err_y_body = -np.sin(theta) * dx + np.cos(theta) * dy

    vx_cmd = clamp(DRIVE_KP * err_x_body, MAX_V)
    vy_cmd = clamp(DRIVE_KP * err_y_body, MAX_V)
    wz_cmd = clamp(ANG_KP * heading_error, MAX_WZ)
    return vx_cmd, vy_cmd, wz_cmd, distance, goal_heading_error, heading_to_goal


def wall_follow_command(ranges, thetas):
    """Simple left-hand wall following to skirt around obstacles."""
    front_dist, _ = find_min_ray_in_slice(ranges, thetas, 0.0, np.deg2rad(40))
    left_dist, _ = find_min_ray_in_slice(ranges, thetas, np.pi / 2.0, np.deg2rad(50))

    vx = WALL_FWD_SPEED
    vy = 0.0
    wz = 0.0

    if front_dist is not None and front_dist < WALL_FRONT_CLEAR:
        vx = 0.05
        wz = -0.8  # turn right to clear the obstacle

    if left_dist is not None:
        vy = clamp((left_dist - WALL_DESIRED) * WALL_VY_KP, WALL_MAX_VY)
        wz += clamp((WALL_DESIRED - left_dist) * WALL_WZ_KP, 0.8)
    else:
        wz += 0.4  # keep searching for the wall on the left
        vy += 0.05

    return vx, vy, clamp(wz, MAX_WZ)


def main():
    goal_x = float(input("Enter goal x (meters): "))
    goal_y = float(input("Enter goal y (meters): "))
    goal_theta = float(input("Enter goal theta (radians): "))
    goal = (goal_x, goal_y, goal_theta)

    state_drive = "DRIVE_TO_GOAL"
    state_wall = "WALL_FOLLOW"
    state_reached = "REACHED_GOAL"
    state = state_drive

    closest_distance = None
    last_print = 0.0
    final_pose = None

    try:
        while True:
            odom = robot.read_odometry()
            if len(odom) < 3:
                time.sleep(LOOP_DT)
                continue

            ranges, thetas = robot.read_lidar()
            ranges = ranges if ranges is not None else []
            thetas = thetas if thetas is not None else []

            vx_cmd, vy_cmd, wz_cmd, dist_to_goal, goal_heading_error, heading_to_goal = drive_to_goal_command(
                odom, goal
            )

            relative_goal_angle = wrap_angle(heading_to_goal - odom[2])
            min_range_to_goal, _ = find_min_ray_in_slice(
                ranges, thetas, relative_goal_angle, GOAL_SLICE
            )
            goal_blocked = (
                min_range_to_goal is not None and min_range_to_goal < GOAL_CLEARANCE
            )

            if dist_to_goal < POS_TOL and abs(goal_heading_error) < ANG_TOL:
                state = state_reached
                final_pose = odom
                print("State: REACHED_GOAL")
                break

            if state == state_drive:
                if goal_blocked:
                    state = state_wall
                    closest_distance = dist_to_goal
                    print("State: WALL_FOLLOW (obstacle detected)")
                robot.drive(vx_cmd, vy_cmd, wz_cmd)

            elif state == state_wall:
                closest_distance = (
                    min(closest_distance, dist_to_goal)
                    if closest_distance is not None
                    else dist_to_goal
                )
                vx_cmd, vy_cmd, wz_cmd = wall_follow_command(ranges, thetas)
                robot.drive(vx_cmd, vy_cmd, wz_cmd)

                # Leave wall following when path is clear and we are closer than when we started following.
                if (not goal_blocked) and dist_to_goal < (closest_distance - 0.05):
                    state = state_drive
                    print("State: DRIVE_TO_GOAL (path clear)")

            if time.time() - last_print > PRINT_PERIOD:
                path_info = (
                    f"obstacle_to_goal={min_range_to_goal:.2f}m"
                    if min_range_to_goal
                    else "no_obs"
                )
                print(
                    f"State: {state} | dist={dist_to_goal:.2f}m | "
                    f"goal_heading_err={goal_heading_error:.2f}rad | {path_info}"
                )
                last_print = time.time()

            time.sleep(LOOP_DT)
    finally:
        robot.stop()
        final_pose = final_pose if final_pose is not None else robot.read_odometry()
        if len(final_pose) >= 3:
            print(
                f"Final odometry: x={final_pose[0]:.3f}, y={final_pose[1]:.3f}, "
                f"theta={final_pose[2]:.3f}"
            )


if __name__ == "__main__":
    main()
