import select
import sys
import termios
import tty

import rospy

from robot_controller.msg import EndEffectorDelta


def get_key(settings, timeout):
    """
    Reads a single keypress from the terminal without blocking.
    """
    tty.setraw(sys.stdin.fileno())
    # The select module waits for input on stdin up to the specified timeout
    rlist, _, _ = select.select([sys.stdin], [], [], timeout)

    if rlist:
        key = sys.stdin.read(1)
    else:
        key = ""

    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def main():
    rospy.init_node("keyboard_to_cartesian_node")

    # --- Configurable Parameters ---
    # You can change these via rosrun or a launch file
    step_size_m = 0.01
    step_size_rad = 0.05  # 2.86 deg
    frequency = 10.0  # Hz

    pub = rospy.Publisher("/end_effector_delta", EndEffectorDelta, queue_size=10)

    # Save terminal settings to restore them later
    settings = termios.tcgetattr(sys.stdin)

    # Initial position
    pump = False
    solenoid = False

    rate = rospy.Rate(frequency)
    timeout = 1.0 / frequency

    print("Control the Cartesian Position!")
    print("-------------------------------")
    print("w / s : +x / -x")
    print("a / d : +y / -y")
    print("q / e : +z / -z")
    print("\nCTRL-C to quit")

    try:
        while not rospy.is_shutdown():
            # Get key with a timeout matching our loop frequency
            key = get_key(settings, timeout)

            # Update position based on input
            if key == "w":
                delta_x = step_size_m
            elif key == "s":
                delta_x = -step_size_m
            else:
                delta_x = 0

            if key == "a":
                delta_y = step_size_m
            elif key == "d":
                delta_y = -step_size_m
            else:
                delta_y = 0

            if key == "q":
                delta_z = step_size_m
            elif key == "e":
                delta_z = -step_size_m
            else:
                delta_z = 0

            if key == "r":
                delta_ee_orientation = step_size_rad
            elif key == "f":
                delta_ee_orientation = -step_size_rad
            else:
                delta_ee_orientation = 0

            if key == "1":
                pump = not pump

            if key == "2":
                solenoid = True
                pump = False
            else:
                solenoid = False

            if key == "\x03":  # Hex code for CTRL-C
                break

            # Populate and publish the message
            msg = EndEffectorDelta()
            msg.delta_ee_x = delta_x
            msg.delta_ee_y = delta_y
            msg.delta_ee_z = delta_z
            msg.delta_ee_orientation = delta_ee_orientation
            msg.pump = pump
            msg.solenoid = solenoid
            pub.publish(msg)

            # Ensures we maintain the specified loop frequency
            rate.sleep()

    except Exception as e:
        rospy.logerr(f"Error reading keyboard input: {e}")

    finally:
        # Crucial: Restore standard terminal behavior before exiting
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        print("\r\nNode cleanly shut down.")


if __name__ == "__main__":
    main()
