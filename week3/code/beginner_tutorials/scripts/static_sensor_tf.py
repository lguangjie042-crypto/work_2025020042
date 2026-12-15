#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math

import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def make_static(parent, child, xyz, rpy):
    t = TransformStamped()
    t.header.stamp = rospy.Time.now()
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = xyz[0]
    t.transform.translation.y = xyz[1]
    t.transform.translation.z = xyz[2]
    qx, qy, qz, qw = quat_from_rpy(*rpy)
    t.transform.rotation.x = qx
    t.transform.rotation.y = qy
    t.transform.rotation.z = qz
    t.transform.rotation.w = qw
    return t


def main():
    rospy.init_node("static_sensor_tf")
    broadcaster = tf2_ros.StaticTransformBroadcaster()
    transforms = [
        make_static("base_link", "camera_link", (0.20, 0.0, 0.30), (0.0, 0.0, 0.0)),
        make_static("base_link", "laser", (0.15, 0.0, 0.20), (0.0, 0.0, 0.0)),
        make_static("base_link", "imu_link", (0.0, 0.0, 0.10), (0.0, 0.0, 0.0)),
        make_static(
            "camera_link",
            "camera_optical_frame",
            (0.0, 0.0, 0.0),
            (-math.pi / 2.0, 0.0, -math.pi / 2.0),
        ),
    ]
    broadcaster.sendTransform(transforms)
    rospy.loginfo("已发布静态 TF: camera_link, laser, imu_link, camera_optical_frame")
    rospy.spin()


if __name__ == "__main__":
    main()
