# Week3 代码说明

姓名：李光劼　　组号：1　　学号：2025020042

本目录是 Week3 提交用的代码，是从实验时实际使用的工作空间 ~/Week2/catkin_ws/src/beginner_tutorials/ 复制出来的副本，内容与原文件一致。原功能包中的文件没有移动或删除。

~~~text
code/
└── beginner_tutorials/
    ├── CMakeLists.txt                 含 add_service_files、generate_messages 和 catkin_install_python
    ├── package.xml                    含 message_generation / message_runtime、tf2_ros、turtlesim 依赖
    ├── srv/
    │   └── AddTwoInts.srv             任务1：请求 int64 a、b，响应 int64 sum
    ├── scripts/
    │   ├── add_two_ints_server.py     任务1：服务端，注册 /add_two_ints
    │   ├── add_two_ints_client.py     任务1：客户端，从命令行读取两个整数
    │   ├── pose_to_tf.py              任务2：订阅 /turtle1/pose，发布动态 TF odom → base_link
    │   └── static_sensor_tf.py        任务2：发布传感器静态 TF（/tf_static）
    ├── urdf/
    │   └── week3_car.urdf             任务4：四轮车模型，含四轮滑移转向驱动插件
    ├── worlds/
    │   └── week3.world                任务4：地面、阳光和一个红色方块
    ├── launch/
    │   └── week3_gazebo.launch        任务4：加载 week3.world 并生成 week3_car
    ├── bags/
    │   └── week3_motion_turn.bag      任务4：录制的运动（直行、后退、转向、停车）
    └── task4_playback.rviz            任务4：RViz 回放配置（Fixed Frame odom，Odometry 订阅 /odom，Keep 20000）
~~~

第一次录制的 bags/week3_motion.bag 只有直行和后退、没有转向，所以没有放进本目录，仍保留在 catkin_ws 的功能包中。任务 2 的 frames.pdf 放在 Week3/ 根目录下。

## 运行环境

- 宿主机：Ubuntu 22.04.5 LTS，Docker
- 容器：ros_noetic（镜像 osrf/ros:noetic-desktop-full，Ubuntu 20.04.6 + ROS Noetic 1.17.4）
- 挂载：宿主机 ~/Week2 → 容器 /root/Week2

每个新终端进入容器后先加载环境：

~~~bash
docker exec -it ros_noetic bash
source /opt/ros/noetic/setup.bash
source /root/Week2/catkin_ws/devel/setup.bash
~~~

运行时使用 catkin_ws 中的功能包。宿主机的 ~/Week3 没有挂载进容器，容器里看不到这个目录。如果 catkin_ws 里的源码被改动或丢失，可以先在宿主机上把副本复制进 ~/Week2，再在容器里放回功能包：

~~~bash
# 宿主机
cp -r ~/Week3/code/beginner_tutorials/. ~/Week2/week3_code_restore/

# 容器内
cp -r /root/Week2/week3_code_restore/. /root/Week2/catkin_ws/src/beginner_tutorials/
cd /root/Week2/catkin_ws && catkin_make
~~~

## 任务 1：服务

~~~bash
roscore
rosrun beginner_tutorials add_two_ints_server.py
rosrun beginner_tutorials add_two_ints_client.py 3 5
~~~

## 任务 2：TF 树

~~~bash
rosparam set /use_sim_time false
rosrun turtlesim turtlesim_node
rosrun turtlesim turtle_teleop_key
rosrun beginner_tutorials pose_to_tf.py
rosrun beginner_tutorials static_sensor_tf.py
rosrun tf tf_echo odom base_link
rosrun tf view_frames
~~~

## 任务 3：RViz

~~~bash
rosrun rviz rviz
~~~

## 任务 4：Gazebo 与 rosbag 回放

~~~bash
roslaunch beginner_tutorials week3_gazebo.launch
rosrun teleop_twist_keyboard teleop_twist_keyboard.py
cd /root/Week2/catkin_ws/src/beginner_tutorials/bags
rosbag record -O week3_motion_turn.bag /cmd_vel /odom /tf /tf_static
rosbag info week3_motion_turn.bag
~~~

关闭 Gazebo 和键盘控制后回放：

~~~bash
rosparam set /use_sim_time true
rosrun rviz rviz -d /root/Week2/catkin_ws/src/beginner_tutorials/task4_playback.rviz
rosbag play --clock -r 2 week3_motion_turn.bag
~~~
