# Implement the second move model for the Lego robot.
# The difference to the first implementation is:
# - added a scanner displacement
# - added a different start pose (measured in the real world)
# - result is now output to a file, as "F" ("filtered") records.
#
# 02_b_filter_motor_file
# Claus Brenner, 09 NOV 2012
from math import sin, cos, pi
from lego_robot import *

# This function takes the old (x, y, heading) pose and the motor ticks
# (ticks_left, ticks_right) and returns the new (x, y, heading).
def filter_step(old_pose, motor_ticks, ticks_to_mm, robot_width,
                scanner_displacement):

    # Find out if there is a turn at all.
    if motor_ticks[0] == motor_ticks[1]:
        # Get into the robots center pose.
        old_pose = (old_pose[0] - scanner_displacement*cos(old_pose[2]),
                    old_pose[1] - scanner_displacement*sin(old_pose[2]),
                    old_pose[2])

        r = motor_ticks[0]*ticks_to_mm
        theta = old_pose[2]
        x = old_pose[0] + r*cos(theta)
        y = old_pose[1] + r*sin(theta)

        # Get back to the LiDAR pose from the center pose.
        x = x + scanner_displacement*cos(theta)
        y = y + scanner_displacement*sin(theta)

        return (x, y, theta)

    else:
        # Get into the robots center pose.
        old_pose = (old_pose[0] - scanner_displacement*cos(old_pose[2]),
                    old_pose[1] - scanner_displacement*sin(old_pose[2]),
                    old_pose[2])

        # Turn. Compute alpha, R, etc.
        w = robot_width
        r = motor_ticks[1]*ticks_to_mm
        l = motor_ticks[0]*ticks_to_mm

        alpha = (r-l)/w
        R = l/alpha

        cx = old_pose[0] - (R+ w/2.)*sin(old_pose[2])
        cy = old_pose[1] + (R+ w/2.)*cos(old_pose[2])

        theta = (old_pose[2] + alpha) % (2*pi)

        x = cx + (R+ w/2.)*sin(theta)
        y = cy - (R+ w/2.)*cos(theta)

        # Get back to the LiDAR pose from the center pose.
        x = x + scanner_displacement*cos(theta)
        y = y + scanner_displacement*sin(theta)

        return (x, y, theta)


if __name__ == '__main__':
    # Empirically derived distance between scanner and assumed
    # center of robot.
    scanner_displacement = 30.0

    # Empirically derived conversion from ticks to mm.
    ticks_to_mm = 0.349

    # Measured width of the robot (wheel gauge), in mm.
    robot_width = 150.0

    # Measured start position.
    pose = (1850.0, 1897.0, 213.0 / 180.0 * pi)

    # Read data.
    logfile = LegoLogfile()
    logfile.read("slam_a/robot4_motors.txt")

    # Loop over all motor tick records generate filtered position list.
    filtered = []
    for ticks in logfile.motor_ticks:
        pose = filter_step(pose, ticks, ticks_to_mm, robot_width,
                           scanner_displacement)

        # change frame orientation
        # pose[1] = -pose[1]
        filtered.append(pose)

    # Write all filtered positions to file.
    f = open("slam_a/poses_from_ticks.txt", "w")
    for pose in filtered:
        print("F %f %f %f" % pose, file=f)
    f.close()
