cmake_minimum_required(VERSION 3.0.2)
project(robot_controller)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  std_msgs
  message_generation
)

catkin_python_setup()

add_message_files(
  FILES
  PadData.msg
  EndEffectorCommandMsg.msg
  RobotStateMsg.msg
  CartesianGoalMsg.msg
  RobotStateDeltaMsg.msg
  RobotCommand.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  sensor_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs message_runtime
)

catkin_install_python(
  PROGRAMS scripts/publish_pad_data.py scripts/pad_mapper.py scripts/keyboard_mapper.py scripts/action_calculator.py scripts/action_executor.py scripts/send_joint_states_to_mujoco.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY urdf
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)