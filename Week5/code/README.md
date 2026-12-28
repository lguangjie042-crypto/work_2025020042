# Week5 运行说明｜初始稀疏地图构建与质量分析

姓名：李光劼　学号：2025020042　组一

## 输入

- 录包：`project1_camera_loop.bag`，SHA-256 `800e211820b4312325470c9653a8589960d1f41782dc99062a236a093c36ea1f`
- 本地放置：`~/Week5/data/project1_camera_loop.bag`（容器内 `/root/Week5/data/project1_camera_loop.bag`）。原始录包不提交到仓库。
- 使用时段：图像序号 162–199（选 D 时查看了 150–230）。A=162，B=174，C=199，D=186。序号从 0 开始。
- Week4 同一次运行的输入复制在 `inputs/week4/`：`frames.json`、`orb_features_abc.npz`、`match_pairs.csv`（A–C）、`match_pairs_ab.csv`（A–B）、`frames/frame_0162.png`、`frame_0174.png`、`frame_0199.png`。`~/week4` 原文件没有改动。

## 环境

Docker 容器 `ros_noetic`（osrf/ros:noetic-desktop-full）：Python 3.8.10，OpenCV 4.2.0，NumPy 1.17.4，matplotlib 3.1.2。

```bash
docker start ros_noetic
docker cp ~/Week5/. ros_noetic:/root/Week5/
docker exec -it ros_noetic bash
cd /root/Week5
```

## 运行顺序

```bash
python3 code/survey_d_candidates.py                 # 选 D 的调查，输出候选帧统计
python3 code/task1_select_d.py 186                  # 新建 D，A-D 匹配，三组对照表
# 预测写在 doc/task1_prediction.md，写于任务2、任务3之前
python3 code/task2_pose.py                          # 标定核对、本质矩阵、相对位姿、两阶段掩码
python3 code/task3_triangulate.py results/task3/parallax_before 1.0
python3 code/task3_triangulate.py results/task3/parallax_after 2.0   # 只改视差下限
python3 code/task2_epipolar.py                      # 最终候选 A-C 的对极线
python3 code/task3_map_display.py a_c results/task3/parallax_before
python3 code/task4_write_map.py
python3 code/map_reader.py map --trace 0            # 另开进程读回
python3 code/task4_error_tests.py                   # 两个异常副本
python3 code/summarize_tables.py
```

`task4_write_map.py` 会重写 `map/`。如果 `map/` 已设为只读，需要先恢复写权限。`task4_error_tests.py` 会重建 `results/task4/` 下的两个副本。

同步回宿主机：

```bash
docker cp ros_noetic:/root/Week5/results ~/Week5/
docker cp ros_noetic:/root/Week5/code ~/Week5/
docker cp ros_noetic:/root/Week5/imgs ~/Week5/
docker cp ros_noetic:/root/Week5/map ~/Week5/
```

如果 `inputs/week4` 在容器里是只读的，不要用 `docker cp ros_noetic:/root/Week5/. ~/Week5/` 整体覆盖，按上面分目录复制。

## 阈值

| 项目 | 值 | 单位 |
|---|---|---|
| ORB | nfeatures=1000，WTA_K=2，其余默认 | 与 Week4 相同 |
| 匹配 | 汉明距离最近邻，双向一致才保留，并列取较小编号 | 位 |
| A 图网格 | 8 列 × 6 行，每格 80×80 像素 | 像素 |
| findEssentialMat RANSAC | threshold=1.0，prob=0.999，seed=0 | 去畸变像素，内部按 Sampson 距离判断 |
| 齐次分母 | \|W\| > 1e-6 | 无量纲 |
| 正深度 | 两个相机中 Z > 0 | 相对尺度 |
| 视差下限 | 1.0 度；复测改为 2.0 度 | 两条视线夹角，度 |
| 重投影误差 | 每幅图 ≤ 2.0 | 去畸变像素 |

## 目录

- `code/` 源码、D 的原图和特征、A–D 匹配表、补充清单
- `inputs/week4/` Week4 输入副本
- `results/task1`、`results/task2`、`results/task3/parallax_before`、`results/task3/parallax_after`、`results/task3/selected_map`、`results/task4`
- `map/` 正常地图与观测索引（只读）。Week6 使用这里的正常地图，PLY 只用于展示
- `imgs/` 图
- `logs/` 运行日志
- `doc/` 报告和任务1预测

## 图的重画（只改标注和显示，不改数据）

```bash
python3 code/redraw_epipolar_labels.py       # 对极线图：标注移到各条线远离对极点的一端，并加图例
python3 code/redraw_pointcloud_cameras.py   # 三维对照图：下方增加相机附近的局部放大图
```

两个脚本都读取已保存的 `results/task2/epipolar_samples_a_c.csv` 和 `results/task3/parallax_before/points_a_c.npz`。修改前的图和报告备份在 `logs/before_fix_backup/`。
