#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from std_msgs.msg import String


def callback(data):
    rospy.loginfo('I heard %s', data.data)


def listener():
    # anonymous=True 让节点名自动加后缀，避免重名冲突。
    # 作业观察：删掉 anonymous=True 后，若再启动第二个 listener，
    # 同名节点会被踢掉/替换，日志里通常只剩一个 /listener。
    rospy.init_node('listener', anonymous=True)
    rospy.Subscriber('chatter', String, callback)
    rospy.spin()


if __name__ == '__main__':
    listener()
