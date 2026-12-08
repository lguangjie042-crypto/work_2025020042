#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy


def main():
    rospy.init_node('hello_ros', anonymous=True)
    rospy.loginfo('Hello ROS')
    rospy.loginfo('Hello World from beginner_tutorials/hello_ros.py')
    rate = rospy.Rate(1)
    while not rospy.is_shutdown():
        rospy.loginfo('hello_ros is running')
        rate.sleep()


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
