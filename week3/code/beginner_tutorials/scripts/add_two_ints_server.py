#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from beginner_tutorials.srv import AddTwoInts, AddTwoIntsResponse


def handle_add_two_ints(req):
    result = req.a + req.b
    rospy.loginfo("收到请求: a=%d, b=%d，计算结果 sum=%d", req.a, req.b, result)
    return AddTwoIntsResponse(result)


def main():
    rospy.init_node("add_two_ints_server")
    rospy.Service("add_two_ints", AddTwoInts, handle_add_two_ints)
    rospy.loginfo("服务端已就绪，等待 /add_two_ints 请求")
    rospy.spin()


if __name__ == "__main__":
    main()
