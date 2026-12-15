#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys

import rospy
from beginner_tutorials.srv import AddTwoInts


def main():
    if len(sys.argv) != 3:
        print("用法: rosrun beginner_tutorials add_two_ints_client.py <a> <b>")
        sys.exit(1)

    try:
        a = int(sys.argv[1])
        b = int(sys.argv[2])
    except ValueError:
        print("两个参数都必须是整数")
        sys.exit(1)

    rospy.init_node("add_two_ints_client")
    rospy.loginfo("等待服务 /add_two_ints ...")
    rospy.wait_for_service("add_two_ints")

    try:
        add_two_ints = rospy.ServiceProxy("add_two_ints", AddTwoInts)
        resp = add_two_ints(a, b)
    except rospy.ServiceException as exc:
        rospy.logerr("服务调用失败: %s", exc)
        sys.exit(1)

    print("客户端发出请求: a=%d, b=%d" % (a, b))
    print("服务端返回结果: sum=%d" % resp.sum)


if __name__ == "__main__":
    main()
