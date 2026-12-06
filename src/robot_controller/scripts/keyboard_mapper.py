import select
import sys
import termios
import tty

import rospy

from robot_controller.msg import EndEffectorCommandMsg, RobotStateDeltaMsg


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

    step_size_m = 0.01  # m (direct or arc-length for heading)
    step_size_rad = 0.05  # 2.86 deg
    frequency = 10.0  # Hz

    pub = rospy.Publisher("/robot_state_delta", RobotStateDeltaMsg, queue_size=10)

    # Save terminal settings to restore them later
    settings = termios.tcgetattr(sys.stdin)

    # Initial position
    pump = False
    solenoid = False

    rate = rospy.Rate(frequency)
    timeout = 1.0 / frequency

    print(
        "\nKeyboard teleoperation\n"
        "----------------------\n"
        "w / s : reach out / in\n"
        "a / d : turn base left / right\n"
        "q / e : raise / lower arm\n"
        "r / f : increase / decrease gripper pitch\n"
        "1     : toggle vacuum pump\n"
        "2     : release object\n"
        "\nCTRL-C to quit\n",
        flush=True,
    )

    try:
        while not rospy.is_shutdown():
            # Get key with a timeout matching our loop frequency
            key = get_key(settings, timeout)

            # Update position based on input
            if key == "w":
                delta_radius = step_size_m
            elif key == "s":
                delta_radius = -step_size_m
            else:
                delta_radius = 0

            if key == "a":
                delta_heading = step_size_m
            elif key == "d":
                delta_heading = -step_size_m
            else:
                delta_heading = 0

            if key == "q":
                delta_height = step_size_m
            elif key == "e":
                delta_height = -step_size_m
            else:
                delta_height = 0

            if key == "r":
                delta_ee_pitch = step_size_rad
            elif key == "f":
                delta_ee_pitch = -step_size_rad
            else:
                delta_ee_pitch = 0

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
            msg = RobotStateDeltaMsg()
            msg.delta_radius = delta_radius
            msg.delta_heading = delta_heading
            msg.delta_height = delta_height
            msg.delta_pitch = delta_ee_pitch

            msg.ee_command = EndEffectorCommandMsg()
            msg.ee_command.pump = pump
            msg.ee_command.solenoid = solenoid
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
