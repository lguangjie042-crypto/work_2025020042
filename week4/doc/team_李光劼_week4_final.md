# week4 实验报告

## 文件地址
https://github.com/lguangjie042-crypto/work_2025020042.git

## 1. 本周任务

这周从教师统一发放的车载录包里，找出两帧图像之间可能对应的 ORB 特征点。输入固定为 `project1_camera_loop.bag`（2026-12-16），按包内 `image0` 的读取顺序从 0 编号，A、B、C 固定取第 162、174、199 帧。全班使用原始分辨率，ORB 设置 `nfeatures=1000`、`WTA_K=2`，其余默认。

具体要做这些事：

1. 任务 1：读取 `/ascamera_hp60c_ln_1/rgb/` 下的 `image0` 与 `camera_info`，按 `header.stamp` 精确配对，保存无损 PNG，提取 ORB，在三帧上标出关键点，并写出 `frames.json` 与 NPZ。
2. 任务 2：对 A–B 自行实现汉明距离、最近邻和双向一致性筛选；提交筛选前后连线图；各选一条保留和剔除记录，列出往返编号并比较三处局部纹理；说明互选仍可能出错的原因。
3. 任务 3：把 B 换成 C 复测，比较相隔 12 帧与 37 帧的保留率、位移和空间分布；交付 `match_pairs_ab.csv` 与 `match_pairs.csv`；说明优先尝试哪一对。
4. 报告里记录一处调整的理由和复测前后结果。

环境和前几周一样。电脑是 Lenovo ThinkBook 14 G7+，宿主机 Ubuntu 22.04.5 LTS。ROS1 Noetic 跑在 Docker 容器 `ros_noetic` 里（`osrf/ros:noetic-desktop-full`），容器内是 Ubuntu 20.04、Python 3.8.10、OpenCV 4.2.0、NumPy 1.17.4。`~/week4` 没有挂进容器，容器里对应的是另一份 `/root/week4`，两边用 `docker cp` 同步。

提交文件夹仍按第一周分成三层：`code/`、`doc/`、`imgs/`。录包放在 `data/`，**不提交到 GitHub**。按本周任务书，报告终稿命名为 `team_李光劼_week4_final.md`，放在 `doc/`。

看报告时用 VS Code 打开整个 `week4` 文件夹，再打开 `doc` 里的 Markdown，按 Ctrl+Shift+V 预览。图片用相对路径 `../imgs/...`。

目录大致是：

```text
week4/
├── code/
│   ├── README.md
│   ├── task1_read_extract.py
│   ├── task23_match.py
│   ├── redraw_keypoints.py
│   ├── adjustment_nfeatures.py
│   ├── task2_texture_and_distribution.py
│   ├── frames.json
│   ├── orb_features_abc.npz
│   ├── frames/frame_0162.png | frame_0174.png | frame_0199.png
│   ├── match_pairs_ab.csv
│   ├── match_pairs.csv
│   ├── candidates_ab.csv / candidates_ac.csv
│   ├── match_summary.json
│   └── texture_distribution_report.json
├── data/
│   └── project1_camera_loop.bag   # 本地放置，不进仓库
├── doc/
│   └── team_李光劼_week4_final.md
├── imgs/
├── experiments/
│   └── adjustment_nfeatures500/   # nfeatures=500 调整复测的结果
└── logs/
```

录包本地放置方法（仓库只记这些，不上传 bag 本身）：

- 文件名：`project1_camera_loop.bag`
- SHA-256：`800e211820b4312325470c9653a8589960d1f41782dc99062a236a093c36ea1f`
- 路径：`~/week4/data/project1_camera_loop.bag`

## 2. 实现过程

每新开一个容器终端：

```bash
docker exec -it ros_noetic bash
source /opt/ros/noetic/setup.bash
cd /root/week4
```

### 2.1 任务 1：读取观测并提取特征

运行：

```bash
python3 code/task1_read_extract.py
```

脚本用 `rosbag` 同时读 `image0` 和 `camera_info`。`image0` 有 **1248** 条，`camera_info` 有 **1249** 条。配对规则是 `header.stamp` 完全相等。多出来的那条标定时间戳是 `1797413128897752394`，落在最后一张图之后，对不上任何图像，因此忽略它；如果某张被选中的图找不到同戳标定，脚本会抛出 `RuntimeError` 并以退出码 1 结束。这一点单独测过：把 `task1_read_extract.py` 原样复制到容器的 `/tmp/week4_missing_calib_test/code/`，另做一个测试包，只删掉与 A 帧（第 162 帧）同戳的那 1 条 `camera_info`，原包和正式结果都不动。运行 `python3 code/task1_read_extract.py /tmp/week4_missing_calib_test/test_missing_A_camera_info.bag` 后，脚本报出 `RuntimeError: frame 162 (stamp 1797413041316726882) has no camera_info with the same header.stamp`，退出码 1。同一份副本读原包则正常跑完，退出码 0。命令、完整输出和退出码见 `logs/missing_camera_info_test.log`。

三帧信息（摘自 `code/frames.json`）：

| 标签 | 帧号 | 尺寸 | frame_id | 关键点数 | stamp_ns |
|---|---|---|---|---|---|
| A | 162 | 640×480 | color0 | 996 | 1797413041316726882 |
| B | 174 | 640×480 | color0 | 984 | 1797413042288473581 |
| C | 199 | 640×480 | color0 | 954 | 1797413044307722123 |

编码是 `bgr8`，畸变模型 `plumb_bob`，`D` 全 0。内参 K 为：

```text
573.6620, 0, 326.9280
0, 573.2323, 239.8735
0, 0, 1
```

原图存成无损 PNG（写回后再读，像素一致）。ORB 实际参数写进了 `frames.json`：`nfeatures=1000`，`WTA_K=2`，`scaleFactor≈1.2`，`nlevels=8`，`patchSize=31` 等。

**从 A 帧指出一个像素及同编号描述子：** 取编号 `A#1`，像素 `(u,v)=(341.0, 353.0)`。同次提取的 32 字节描述子（uint8）为：

```text
244, 245, 253, 228, 172, 78, 87, 156, 18, 242, 164, 40, 83, 119, 73, 51,
81, 212, 125, 122, 104, 71, 251, 8, 251, 139, 229, 61, 160, 250, 86, 122
```

十六进制：`f4f5fde4ac4e579c12f2a4285377493351d47d7a6847fb08fb8be53da0fa567a`。

关键点图一开始用 `DRAW_RICH_KEYPOINTS` 画，圆太大、互相重叠，后来改成半径 2 的小圆点重画。这只改了显示，特征和匹配结果不变，所以不算第 2.4 节记录的调整。现在的三帧特征图：

![A keypoints](../imgs/frame_0162_A_keypoints.png)

![B keypoints](../imgs/frame_0174_B_keypoints.png)

![C keypoints](../imgs/frame_0199_C_keypoints.png)

### 2.2 任务 2：汉明距离、最近邻与双向筛选

运行：

```bash
python3 code/task23_match.py
```

汉明距离用 NumPy 的按位异或再统计 1 的个数实现，没有调用 OpenCV 的匹配器。对 A 的每个点，在 B 里找距离最小的点；距离并列时取编号较小的那个。每个 A 点产生一个候选。再从 B 反查 A：只有 B 的这个点反查回来仍是原来的 A 点，才保留。

A–B（间隔 12 帧）结果：

| 项目 | 数值 |
|---|---|
| 候选数 | 996 |
| 保留数 | 526 |
| 剔除数 | 470 |
| 保留率 | 0.5281 |
| 保留点位移中位数 | 7.53 px |

独立核对：对保留对 `A#1 → B#64`，矩阵异或统计与 `unpackbits` 查表都得到汉明距离 **34**，与 CSV 一致。

**保留记录：** `A#1 → B#64`（hamming 34），`B#64` 反查回到 `A#1`。像素 A `(341.00, 353.00)`，B `(341.00, 349.00)`。

**剔除记录：** `A#0 → B#192`（hamming 66），`B#192` 反查回到 `A#42`，不是 `A#0`。像素 A `(568.00, 315.00)`，B `(597.00, 253.00)`，反查点 A#42 `(604.00, 260.00)`。

三处局部纹理（31×31，中心打红十字）对比图：

![texture compare](../imgs/texture_compare_ab_kept_rejected.png)

保留那一行里，A 点与反向结果是同一个位置，纹理一致；B 上的正向候选也是走廊里相近的一块区域，位移只有大约 4 个像素。剔除那一行里，A#0 附近和 B#192 附近看起来并不像同一块局部结构，反向落到的 A#42 又在另一处，三块纹理对不上。这说明「描述子最近」不等于「同一物理点」。

筛选前（绿=后来保留，红=被剔除）与筛选后：

![AB before](../imgs/matches_ab_before.png)

![AB after](../imgs/matches_ab_after.png)

**为什么互选仍可能出错：** 双向最近邻只保证「在描述子空间里彼此是对方的最近邻」，不保证几何上对应同一点。走廊里有重复纹理（地板反光、门框、海报边缘），两个不同位置的局部块汉明距离也可能很小。从筛选后的连线图也能看到：大部分线接近水平，但仍有一些明显斜过去的线，那些就是互选通过、几何上却不可信的错配。Week5 才做几何检验，这周先把这些点对交出去。

### 2.3 任务 3：换成 C 复测并比较间隔

同一套提取参数，固定 A，把第二幅图换成 C（间隔 37 帧）：

| 项目 | A–B（12 帧） | A–C（37 帧） |
|---|---|---|
| 候选数 | 996 | 996 |
| 保留数 | 526 | 429 |
| 剔除数 | 470 | 567 |
| 保留率 | 0.5281 | 0.4307 |
| 位移中位数 | 7.53 px | 14.14 px |
| 位移 P90 | 23.79 px | 77.66 px |

A–C 筛选后连线：

![AC after](../imgs/matches_ac_after.png)

**保留点在 A 上的空间分布**（不是只看外接矩形）：

A–B 保留 526 个点，四象限（TL/TR/BL/BR）为 **175 / 46 / 49 / 256**，更集中在左上与右下。按 3×4 网格（行从上到下、列从左到右）计数为：

```text
[[50, 20, 0, 11],
 [92, 31, 89, 19],
 [27,  4,125, 58]]
```

A–C 保留 429 个点，四象限 **121 / 48 / 31 / 229**，右下仍最多，但左上明显变少。网格：

```text
[[30, 14, 0, 11],
 [61, 27, 86, 29],
 [16,  4,119, 32]]
```

分布图（绿点为保留点在 A 上的位置，灰线为网格）：

![dist AB](../imgs/kept_distribution_ab.png)

![dist AC](../imgs/kept_distribution_ac.png)

CSV 列名均为 `image_a,image_b,idx_a,idx_b,u_a,v_a,u_b,v_b,hamming`。读回第一行并按编号核对像素与距离：

- `match_pairs_ab.csv` 第一行：`A#1–B#64`，`(341,353)–(341,349)`，hamming 34，与 NPZ 一致。
- `match_pairs.csv` 第一行：`A#1–C#199`，`(341,353)–(341,352)`，hamming 28，与 NPZ 一致。

**优先尝试哪一对：** 先试 **A–B**。理由直接来自上面测到的数：保留率更高（0.528 对 0.431），位移中位数更小（7.53 对 14.14），连线图里明显斜线也更少。间隔 12 帧时画面变化小，外观相似更容易落到几何上也较近的点上；间隔 37 帧时保留点更少、大位移比例更高，更适合作为对照，而不是 Week5 几何检验时优先使用的一对。

### 2.4 一处调整与复测

**调整内容：** 临时把 ORB 的 `nfeatures` 从 1000 改成 500，其余设置不变，重新提取并重新匹配。正式提交的特征、匹配表和匹配图仍然用任务书规定的 `nfeatures=1000`、`WTA_K=2`，没有被这次复测覆盖。

**理由：** `nfeatures` 决定每帧最多保留多少个响应较强的角点。把它减半，提取到的点会少一些，而且少掉的是响应偏弱的那部分。我想看看点数变少以后，双向筛选留下多少、保留率和位移中位数怎么变。之前报告里记的是关键点图的画法，那只改了显示，特征数和匹配数都没变，不能算对提取或匹配的复测，所以换成这一处。

**做法：** 用 `code/adjustment_nfeatures.py`。它读同一份三帧无损 PNG，按 BGR 转灰度，分别用 `nfeatures=1000` 和 `nfeatures=500` 提取（`WTA_K=2`，其余默认），再用 `task23_match.py` 里同一套汉明距离、最近邻和双向一致性函数匹配 A–B 和 A–C。结果单独写到 `experiments/adjustment_nfeatures500/`。先用 `nfeatures=1000` 重跑一遍作为对照：得到的关键点和描述子与正式的 `orb_features_abc.npz` 完全一致，写出的两张匹配表与正式的 `match_pairs_ab.csv`、`match_pairs.csv` 的 md5 也相同，说明复测用的流程和正式结果是同一套。

运行：

```bash
python3 code/adjustment_nfeatures.py
```

**复测前后：**

| 项目 | 调整前 nfeatures=1000 | 调整后 nfeatures=500 |
|---|---|---|
| 关键点数 A / B / C | 996 / 984 / 954 | 500 / 500 / 500 |
| A–B 候选数 | 996 | 500 |
| A–B 保留数 | 526 | 263 |
| A–B 剔除数 | 470 | 237 |
| A–B 保留率 | 0.5281 | 0.5260 |
| A–B 位移中位数 | 7.53 px | 4.64 px |
| A–B 保留点中位移大于 30 px 的 | 35（6.65%） | 15（5.70%） |
| A–C 候选数 | 996 | 500 |
| A–C 保留数 | 429 | 238 |
| A–C 剔除数 | 567 | 262 |
| A–C 保留率 | 0.4307 | 0.4760 |
| A–C 位移中位数 | 14.14 px | 6.08 px |
| A–C 保留点中位移大于 30 px 的 | 149（34.73%） | 65（27.31%） |

表里的数是从 `experiments/adjustment_nfeatures500/adjustment_nfeatures_summary.json` 读出来的，保留数和位移中位数又用该目录下的 CSV 重新数了一遍，结果一致。按坐标去重后，`nfeatures=500` 的关键点都包含在 `nfeatures=1000` 的关键点里。

**怎么看这个变化：** 点数减半后，A–B 的保留率几乎没变（0.5281 对 0.5260），A–C 的保留率反而从 0.4307 升到 0.4760。两对的位移中位数都变小了，A–C 从 14.14 px 降到 6.08 px，位移大于 30 px 的保留点比例也下降。我的理解是，响应较弱的角点更容易落在纹理弱或者重复的地方，去掉它们以后，留下来的互选点在位置上更集中。不过点数也少了一半，A–C 只剩 238 个保留点。另外位移小只说明两帧之间点移动得少，不等于几何上一定对，这还要等 Week5 的几何检验。所以正式结果继续用任务书规定的 `nfeatures=1000`。记录见 `logs/adjustment.log`。

A 帧关键点，左为 `nfeatures=1000`，右为 `nfeatures=500`：

![A nfeatures 1000](../experiments/adjustment_nfeatures500/frame_0162_A_keypoints_nfeatures1000.png)

![A nfeatures 500](../experiments/adjustment_nfeatures500/frame_0162_A_keypoints_nfeatures500.png)

A–C 筛选后连线，上为 `nfeatures=1000`，下为 `nfeatures=500`：

![AC nfeatures 1000](../experiments/adjustment_nfeatures500/matches_ac_after_nfeatures1000.png)

![AC nfeatures 500](../experiments/adjustment_nfeatures500/matches_ac_after_nfeatures500.png)

## 3. 遇到的问题

**问题 1：一开始把「程序跑完」当成「任务做完」。**

现象：任务 1～3 的脚本和 CSV、匹配图都有了，但任务书还要求三处局部纹理对比、保留点空间分布、优先尝试哪一对的理由，以及报告里的一处调整复测。这些当时都还没有。

原因：脚本输出的是中间结果，不等于检查清单上的每一项都齐了。

解决方法：按任务书的「提交与检查」逐条对照，把缺的纹理图、分布图和说明补进 `code/task2_texture_and_distribution.py` 和这份报告。

**问题 2：报告里记的「一处调整」其实没有复测提取或匹配。**

现象：之前 2.4 节记的调整是关键点图的画法，从 `DRAW_RICH_KEYPOINTS` 改成半径 2 的小圆点。对照任务书「记录一处调整的理由和复测前后结果」时发现，这次改动画的是同一份 NPZ，特征数仍是 996、984、954，匹配保留数仍是 526 和 429，前后只有图片显示不同。

原因：当时只注意到图看不清，就把让图变清楚的那一步当成了调整，没有考虑调整应该能在提取或匹配的结果上看出变化。

解决方法：保留小圆点画法，因为它确实让点更容易看清，但只作为显示上的小改动说明。另外临时把 `nfeatures` 从 1000 改成 500 重新提取、重新匹配，把前后的关键点数、候选数、保留数、保留率和位移中位数写进 2.4 节，结果单独放在 `experiments/adjustment_nfeatures500/`，`logs/adjustment.log` 也改成这次复测的记录。

**问题 3：宿主机 `~/week4` 和容器 `/root/week4` 不是同一份目录。**

现象：在容器里跑完脚本，宿主机文件夹里看不到新文件；在宿主机上看报告图片时，也可能还是旧的。

原因：这周没有像 `~/Week2` 那样把目录挂进容器，两边是拷贝关系。

解决方法：改代码或出结果后用 `docker cp` 同步。进容器前先确认要跑的脚本已经拷进去；跑完再拷回宿主机。`docker` 命令只在宿主机终端用。

**问题 4：`camera_info` 比 `image0` 多一条。**

现象：话题统计是 1249 对 1248。

原因：多出的标定时间戳在最后一张图之后，没有对应图像。

解决方法：配对时按 stamp 精确匹配；对不上的标定忽略。若被选中的 A/B/C 缺标定，则报错退出，不静默跳过。之前报告写「已用单独用例确认报错文案」，但 `logs/` 里找不到这次测试的记录。后来按 2.1 节说的方法补做了测试，命令和输出存在 `logs/missing_camera_info_test.log`。

## 4. 结果展示

### 4.1 任务 1

- 录包 SHA-256 与任务书一致。
- `frames.json` 含帧号、原图相对路径、纳秒时间戳、尺寸、坐标系、K、D、畸变模型、软件版本和 ORB 参数。
- 三帧特征图见 2.1；描述子样例见 2.1 的 A#1。

### 4.2 任务 2

- 候选 996，保留 526，剔除 470。
- 筛选前后连线图见 2.2。
- 保留 / 剔除往返编号与三处纹理见 2.2 与 `imgs/texture_compare_ab_kept_rejected.png`。
- 独立距离核对：保留对 hamming 34 一致。

### 4.3 任务 3

- 对照表见 2.3。
- 分布图见 `imgs/kept_distribution_ab.png`、`imgs/kept_distribution_ac.png`。
- `match_pairs_ab.csv` 526 行，`match_pairs.csv` 429 行；读回第一行均一致。
- 优先尝试 A–B，理由见 2.3。

### 4.4 调整

- `nfeatures` 从 1000 临时改为 500 的复测前后结果见 2.4 与 `logs/adjustment.log`。

## 5. 感悟心得

这周没有开 Gazebo，主要是在录包上算特征。看起来步骤不多，但检查清单比「脚本跑通」细：每个点都要能追到原图、时间和描述子，匹配还要能说清为什么留下、为什么去掉。双向最近邻能去掉明显不对称的候选，却去不掉重复纹理造成的互选错配，所以连线图里仍能看到斜线。先做间隔更小的 A–B，再拿 A–C 对照，数值和分布都更说得过去。另外，宿主机和容器目录不同步这件事前面几周也碰到过，这周还是要每次拷贝后核对文件时间，避免报告引用到旧图。
