#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import JointState

rospy.init_node("dummy_joint_publisher")

pub = rospy.Publisher("/joint_states", JointState, queue_size=10)
rate = rospy.Rate(10)
t = 0.0

while not rospy.is_shutdown():
    msg = JointState()
    msg.header.stamp = rospy.Time.now()
    msg.name = ["joint1", "joint2", "joint3", "joint4"]
    # msg.position = [math.sin(t), math.sin(t + math.pi / 2),  math.sin(t + math.pi)]
    msg.position = [0, 0, 0, 0]
    pub.publish(msg)
    t += 0.05
    rate.sleep()
