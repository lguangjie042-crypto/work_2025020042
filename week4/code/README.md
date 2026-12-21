# week4 代码说明

## 统一输入（不要提交到 GitHub）

- 文件名：`project1_camera_loop.bag`
- SHA-256：`800e211820b4312325470c9653a8589960d1f41782dc99062a236a093c36ea1f`
- 本地放置：`~/week4/data/project1_camera_loop.bag`
- 容器内对应路径：`/root/week4/data/project1_camera_loop.bag`（宿主机与容器是两份副本，改完后用 `docker cp` 同步）

原包由教师统一分发，仓库只记录文件名、校验值与本地放置方法，不要把 bag 推进 Git。

## 环境

在 Docker 容器 `ros_noetic` 中运行（Python 3.8、OpenCV 4.2.0、NumPy 1.17.4、ROS Noetic）：

```bash
docker exec -it ros_noetic bash
source /opt/ros/noetic/setup.bash
cd /root/week4
```

## 脚本

| 脚本 | 作用 |
|---|---|
| `inspect_bag.py` | 检查 bag 话题与消息数 |
| `task1_read_extract.py` | 任务1：按 stamp 配对、存 PNG、提 ORB、画关键点 |
| `task23_match.py` | 任务2/3：自实现汉明距离 + 双向最近邻，写 CSV 与连线图 |
| `redraw_keypoints.py` | 仅根据已有 PNG+NPZ 重画关键点（只改显示画法，不改特征） |
| `adjustment_nfeatures.py` | 调整复测：临时把 nfeatures 从 1000 改为 500，重新提取和匹配，结果写到 `experiments/adjustment_nfeatures500/`，不改正式结果 |
| `task2_texture_and_distribution.py` | 局部纹理三处对比 + 保留点空间分布图 |

## 运行顺序

```bash
python3 code/task1_read_extract.py
python3 code/task23_match.py
# 重画关键点图（可选；会覆盖 imgs 里的关键点图）
DRAW_STYLE=rich python3 code/redraw_keypoints.py   # 生成 *_before_rich.png
DRAW_STYLE=small python3 code/redraw_keypoints.py  # 生成小圆点关键点图
python3 code/task2_texture_and_distribution.py
python3 code/adjustment_nfeatures.py   # 调整复测，只写 experiments/adjustment_nfeatures500/
```

同步回宿主机：

```bash
exit
docker cp ros_noetic:/root/week4/. ~/week4/
```

## 主要结果文件

- `code/frames.json`、`code/orb_features_abc.npz`、`code/frames/frame_0162.png` 等
- `code/match_pairs_ab.csv`、`code/match_pairs.csv`
- `code/texture_distribution_report.json`
- `imgs/` 下特征图、匹配图、纹理对比图、分布图

## 报告与日志

- 报告终稿：`doc/team_李光劼_week4_final.md`（按任务书的 `team_姓名_week4_final.md` 命名）
- 缺标定报错测试：`logs/missing_camera_info_test.log`
- 调整复测记录：`logs/adjustment.log`
