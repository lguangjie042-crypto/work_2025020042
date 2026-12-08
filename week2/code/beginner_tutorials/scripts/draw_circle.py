#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import Twist


def draw_circle():
    rospy.init_node('draw_circle', anonymous=True)
    pub = rospy.Publisher('/turtle1/cmd_vel', Twist, queue_size=10)
    rate = rospy.Rate(10)
    msg = Twist()
    msg.linear.x = 1.0
    msg.angular.z = 1.0
    while not rospy.is_shutdown():
        pub.publish(msg)
        rate.sleep()


if __name__ == '__main__':
    try:
        draw_circle()
    except rospy.ROSInterruptException:
        pass
