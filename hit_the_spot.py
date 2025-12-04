import time
import numpy as np
from mbot_bridge.api import MBot


def drive_to_pose(goal_x, goal_y, goal_theta, robot):
    """Drive to the goal pose [goal_x, goal_y, goal_theta] using odometry
    feedback and simple proportional control."""
    def wrap_angle(angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def clamp(value, limit):
        return max(-limit, min(limit, value))

    pos_tolerance = 0.05  # meters
    theta_tolerance = np.deg2rad(5)  # radians
    k_translation = 0.8
    k_rotation = 1.5
    max_linear_speed = 0.3  # m/s
    max_ang_speed = 1.2  # rad/s
    control_dt = 0.05

    while True:
        odom = robot.read_odometry()
        if len(odom) < 3:
            time.sleep(control_dt)
            continue

        x, y, theta = odom
        dx = goal_x - x
        dy = goal_y - y
        distance = np.hypot(dx, dy)

        # Convert position error into the robot frame so vx, vy make sense.
        err_x_body = np.cos(theta) * dx + np.sin(theta) * dy
        err_y_body = -np.sin(theta) * dx + np.cos(theta) * dy
        heading_error = wrap_angle(goal_theta - theta)

        if distance < pos_tolerance and abs(heading_error) < theta_tolerance:
            robot.stop()
            return [x, y, theta]

        vx_cmd = clamp(k_translation * err_x_body, max_linear_speed)
        vy_cmd = clamp(k_translation * err_y_body, max_linear_speed)
        wz_cmd = clamp(k_rotation * heading_error, max_ang_speed)

        robot.drive(vx_cmd, vy_cmd, wz_cmd)
        time.sleep(control_dt)


robot = MBot()
# Gains and parameters are set inside drive_to_pose().

# Reset the robot odometry to zero at the beginning of the run.
robot.reset_odometry()

goals = [
    (0.5, 0.0, 0.0),
    (0.5, 0.5, np.pi / 2.0),
    (0.0, 0.0, 0.0),
]

for idx, (gx, gy, gtheta) in enumerate(goals, start=1):
    final_pose = drive_to_pose(gx, gy, gtheta, robot)
    print(
        f"Reached goal {idx}: target=({gx:.2f}, {gy:.2f}, {gtheta:.2f}) "
        f"odom=({final_pose[0]:.2f}, {final_pose[1]:.2f}, {final_pose[2]:.2f})"
    )
    time.sleep(0.5)

# Stop the robot before exiting.
robot.stop()

final_odom = robot.read_odometry()
if len(final_odom) >= 3:
    print(
        f"Final odometry: x={final_odom[0]:.3f}, y={final_odom[1]:.3f}, "
        f"theta={final_odom[2]:.3f}"
    )
else:
    print("Final odometry unavailable.")
