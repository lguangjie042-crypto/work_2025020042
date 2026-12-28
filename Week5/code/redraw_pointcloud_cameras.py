#!/usr/bin/env python3
# 重画 A-C 筛选前后三维对照图：点、相机位姿都取自已保存的结果，不重新计算。
# 显示改动：
#   1. 每个子图下方有相机附近的局部放大图，放大图里两个相机中心和光轴用大标记和粗线画出。
#   2. 上方两个主图里，相机中心标记加大，光轴加粗；两个标签分开放置，并用虚线引线连回各自的相机中心。
# 两个主图的坐标轴和显示范围仍然相同；两个放大图的范围也彼此相同。
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = 'a_c'
z = np.load(os.path.join(ROOT, 'results', 'task3', 'parallax_before', 'points_%s.npz' % TAG))
p = np.load(os.path.join(ROOT, 'results', 'task2', 'pose_%s.npz' % TAG))
X1 = z['X1']; kept = z['kept']; finite = z['finite_before_filter']
R = z['R']; t = z['t'].ravel(); C2 = -R.T @ t
frame2 = int(p['frame_2'])
Xb = X1[finite]; Xk = X1[kept]
print('points before filtering (finite pose inliers):', len(Xb), ' kept:', len(Xk))
print('camera2 center -R^T t:', np.round(C2, 6).tolist())

allp = np.vstack([Xb, Xk, np.zeros(3), C2])
lo = allp.min(0); hi = allp.max(0)
span = (hi - lo).max()
ctr = (hi + lo) / 2
lim = [(c - span / 2 * 1.05, c + span / 2 * 1.05) for c in ctr]
axis_len = span * 0.15
main_axis_len = span * 0.36   # 主图里光轴画长一些，末端伸出近处点团，便于辨认方向；方向不变

mid = C2 / 2
half = 3.0
zoom = [(mid[0] - half, mid[0] + half), (mid[2] - half, mid[2] + half), (-mid[1] - half, -mid[1] + half)]
zoom_axis_len = 2.2

def draw_cameras(ax, axis_len, big):
    for C, Rc, name, col in [(np.zeros(3), np.eye(3), 'cam A 162', 'r'), (C2, R.T, 'cam2 %d' % frame2, 'b')]:
        ax.scatter([C[0]], [C[2]], [-C[1]], c=col, s=160 if big else 260, marker='^', depthshade=False, edgecolors='k', linewidths=0.8)
        d = Rc @ np.array([0, 0, axis_len])
        E_ = C + d
        ax.plot([C[0], E_[0]], [C[2], E_[2]], [-C[1], -E_[1]], color=col, lw=3.5 if big else 4.0)
        ax.scatter([E_[0]], [E_[2]], [-E_[1]], c=col, s=30 if big else 25, marker='o', depthshade=False)
        if not big:
            ax.scatter([E_[0]], [E_[2]], [-E_[1]], facecolors='none', edgecolors=col, s=160, marker='o', linewidths=2.2, depthshade=False)
        if big:
            off = {'cam A 162': (-1.6, -0.9), 'cam2 %d' % frame2: (0.3, 0.5)}[name]
            ax.text(C[0] + off[0], C[2] + off[1], -C[1], name, color=col, fontsize=11, weight='bold')
        else:
            # 主图绘图坐标为 (X, Z, -Y)。两个标签分开放，虚线引线连回相机中心。
            if name.startswith('cam A'):
                lp = (-15.0, -1.0, -10.0)     # 左下方
                end = (lp[0] + 5.0, lp[1], lp[2] + 0.8)
            else:
                lp = (15.0, -1.0, 16.0)        # 右上方，避开光轴末端的圆圈
                end = (lp[0] - 0.5, lp[1], lp[2] - 0.8)
            ax.plot([C[0], end[0]], [C[2], end[1]], [-C[1], end[2]], color=col, lw=1.0, ls='--')
            ax.text(lp[0], lp[1], lp[2], name, color=col, fontsize=12, weight='bold')

fig = plt.figure(figsize=(13, 11), dpi=100)
for i, (pts, title) in enumerate([(Xb, 'before filtering: finite pose-inlier points (%d)' % len(Xb)),
                                  (Xk, 'after filtering: kept points (%d)' % len(Xk))]):
    ax = fig.add_subplot(2, 2, i + 1, projection='3d')
    ax.scatter(pts[:, 0], pts[:, 2], -pts[:, 1], s=6, c=pts[:, 2], cmap='viridis')
    draw_cameras(ax, main_axis_len, big=False)
    ax.set_xlim(lim[0]); ax.set_ylim(lim[2]); ax.set_zlim(-lim[1][1], -lim[1][0])
    ax.set_xlabel('X (relative)'); ax.set_ylabel('Z forward (relative)'); ax.set_zlabel('-Y up (relative)')
    ax.set_title(title + '\nmonocular relative scale, not meters')
    ax.view_init(elev=25, azim=-60)

    az = fig.add_subplot(2, 2, i + 3, projection='3d')
    az.scatter(pts[:, 0], pts[:, 2], -pts[:, 1], s=14, c=pts[:, 2], cmap='viridis', alpha=0.8)
    draw_cameras(az, zoom_axis_len, big=True)
    az.set_xlim(zoom[0]); az.set_ylim(zoom[1]); az.set_zlim(zoom[2])
    az.set_xlabel('X (relative)'); az.set_ylabel('Z forward (relative)'); az.set_zlabel('-Y up (relative)')
    az.set_title('zoom near cameras, same points (%d)\nzoom range identical for both panels' % len(pts))
    az.view_init(elev=22, azim=-60)

fig.suptitle('A-%d sparse points in camera A frame; main axes and range identical; triangles = camera centers, thick lines = optical axes' % frame2)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out = os.path.join(ROOT, 'results', 'task3', 'selected_map', 'pointcloud_before_after_%s.png' % TAG)
fig.savefig(out)
plt.close(fig)
print('main lim X', np.round(lim[0], 3), 'Z', np.round(lim[2], 3), '-Y', np.round([-lim[1][1], -lim[1][0]], 3))
print('zoom lim', np.round(zoom, 3).tolist())
print('wrote', out)
