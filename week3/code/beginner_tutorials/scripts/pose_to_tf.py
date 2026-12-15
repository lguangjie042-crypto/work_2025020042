#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from turtlesim.msg import Pose


class PoseToTF(object):
    def __init__(self):
        self.origin = None
        self.br = tf2_ros.TransformBroadcaster()
        self.sub = rospy.Subscriber("/turtle1/pose", Pose, self.on_pose, queue_size=10)

    def on_pose(self, msg):
        if self.origin is None:
            self.origin = (msg.x, msg.y)
            rospy.loginfo("以第一帧作为原点: x=%.3f, y=%.3f", msg.x, msg.y)

        t = TransformStamped()
        t.header.stamp = rospy.Time.now()
        t.header.frame_id = "odom"
        t.child_frame_id = "base_link"
        t.transform.translation.x = msg.x - self.origin[0]
        t.transform.translation.y = msg.y - self.origin[1]
        t.transform.translation.z = 0.0

        half = msg.theta * 0.5
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = math.sin(half)
        t.transform.rotation.w = math.cos(half)
        self.br.sendTransform(t)


def main():
    rospy.init_node("pose_to_tf")
    PoseToTF()
    rospy.loginfo("pose_to_tf 已启动，发布 odom -> base_link")
    rospy.spin()


if __name__ == "__main__":
    main()
