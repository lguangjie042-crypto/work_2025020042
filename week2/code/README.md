# Week2 代码说明

姓名：李光劼　　组号：1　　学号：2025020042

本目录是 Week2 提交用的代码，内容和实验时实际运行的代码一致。

```text
code/
├── README.md                      本说明
├── hello.py                       任务2：输出 Hello, Python!
├── sum.py                         任务2：读取两个整数并输出两数之和
└── beginner_tutorials/            任务4、任务5、附加题：ROS1 功能包
    ├── CMakeLists.txt             含 catkin_install_python，安装 scripts 下的四个脚本
    ├── package.xml
    ├── launch/
    │   └── multi_turtle.launch    附加题：在 sim1 / sim2 命名空间下各启动一只乌龟
    └── scripts/
        ├── hello_ros.py
        ├── talker.py
        ├── listener.py
        └── draw_circle.py         任务5：让小乌龟画圆
```

## 1. 在宿主机运行 Python 脚本（任务2）

`hello.py` 和 `sum.py` 不依赖 ROS，直接在宿主机（Ubuntu 22.04，Python 3）上运行即可。进入本目录后执行：

```bash
cd ~/Week2/code
python3 hello.py
```

成功时应输出 `Hello, Python!`。

```bash
python3 sum.py
```

程序会依次提示「请输入第一个整数:」「请输入第二个整数:」，分别输入后输出「两数之和: ...」。例如输入 2 和 3，输出 5；输入 -2 和 5，输出 3。

## 2. ROS 功能包 beginner_tutorials 与 catkin_ws 的关系

- 宿主机是 Ubuntu 22.04，ROS1 Noetic 运行在 Docker 容器 `ros_noetic` 中。容器把宿主机的 `~/Week2` 挂载到容器内的 `/root/Week2`。
- 实验时创建和编译的工作空间是 `~/Week2/catkin_ws/`（容器内为 `/root/Week2/catkin_ws/`），实际运行的节点都来自 `catkin_ws/src/beginner_tutorials/`。
- 本目录下的 `beginner_tutorials/` 是整理出来的提交副本，源码与 `catkin_ws/src/beginner_tutorials/` 相同。运行 ROS 节点时请使用 `catkin_ws`，不需要在 `code/` 下编译。

如果 `catkin_ws` 里的源码被改动或丢失，可以把本目录的功能包复制回去再编译：

```bash
# 容器内
cp -r /root/Week2/code/beginner_tutorials /root/Week2/catkin_ws/src/
cd /root/Week2/catkin_ws
catkin_make
```

## 3. 在容器中运行 ROS 节点

每个新终端进入容器后，先加载 ROS 和工作空间：

```bash
# 宿主机：需要显示 TurtleSim、rqt 等图形窗口时
xhost +local:docker
docker start ros_noetic
docker exec -it ros_noetic bash

# 容器内
source /opt/ros/noetic/setup.bash
source /root/Week2/catkin_ws/devel/setup.bash
```

**talker / listener（任务4）**：分别开三个终端，都进入容器并加载环境：

```bash
roscore
rosrun beginner_tutorials talker.py
rosrun beginner_tutorials listener.py
```

talker 持续输出 `hello world <时间戳>`，listener 持续输出 `I heard hello world <时间戳>`。用 `rosrun rqt_graph rqt_graph` 可以看到 talker → `/chatter` → listener。

**hello_ros（任务4）**：

```bash
rosrun beginner_tutorials hello_ros.py
```

**draw_circle（任务5）**：一个终端运行乌龟，另一个终端运行画圆节点：

```bash
rosrun turtlesim turtlesim_node
rosrun beginner_tutorials draw_circle.py
```

**multi_turtle.launch（附加题）**：

```bash
roslaunch beginner_tutorials multi_turtle.launch
```

`roslaunch` 会自动启动 ROS Master，并打开两个 TurtleSim 窗口，节点为 `/sim1/sim` 和 `/sim2/sim`。另开一个终端，加载环境后可以分别控制：

```bash
# 只控制 sim1
rostopic pub -r 2 /sim1/turtle1/cmd_vel geometry_msgs/Twist "{linear: {x: 1.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"

# 只控制 sim2
rostopic pub -r 2 /sim2/turtle1/cmd_vel geometry_msgs/Twist "{linear: {x: 1.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

观察节点和曲线：

```bash
rqt_graph
rqt_plot /sim1/turtle1/pose/x /sim1/turtle1/pose/y
```
