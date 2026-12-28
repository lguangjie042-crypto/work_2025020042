#!/usr/bin/env python3
# Week5 任务3：只对最终选中的 A-C（视差下限 1.0 度）做三维对照、导出 PLY，并抽查一个点的两次投影。
# 用法：python3 code/task3_map_display.py <选中图对标签，如 a_c> <结果目录>
import os, sys, csv, json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = sys.argv[1] if len(sys.argv) > 1 else 'a_c'
SRC = sys.argv[2] if len(sys.argv) > 2 else 'results/task3/parallax_before'
OUT = os.path.join(ROOT, 'results', 'task3', 'selected_map')
os.makedirs(OUT, exist_ok=True)

z = np.load(os.path.join(ROOT, SRC, 'points_%s.npz' % TAG))
p = np.load(os.path.join(ROOT, 'results', 'task2', 'pose_%s.npz' % TAG))
X1 = z['X1']; kept = z['kept']; finite = z['finite_before_filter']
R = z['R']; t = z['t'].ravel(); C2 = -R.T @ t
rows = z['row']
frame2 = int(p['frame_2'])
print('selected pair A-%d, source %s' % (frame2, SRC))
print('finite points before filtering (pose inliers, finite):', int(finite.sum()), ' kept:', int(kept.sum()))

# 筛选前的有限点：recoverPose 内点且坐标有限。若有极远点，显示范围会被拉爆，这里记录范围。
Xb = X1[finite]; Xk = X1[kept]
print('before-filter finite coordinate range X %s Y %s Z %s' % (np.round([Xb[:,0].min(), Xb[:,0].max()],2), np.round([Xb[:,1].min(), Xb[:,1].max()],2), np.round([Xb[:,2].min(), Xb[:,2].max()],2)))
allp = np.vstack([Xb, Xk, np.zeros(3), C2])
lo = allp.min(0); hi = allp.max(0)
span = (hi - lo).max()
ctr = (hi + lo) / 2
lim = [(c - span / 2 * 1.05, c + span / 2 * 1.05) for c in ctr]

axis_len = span * 0.15
fig = plt.figure(figsize=(13, 6), dpi=100)
for i, (pts, title) in enumerate([(Xb, 'before filtering: finite pose-inlier points (%d)' % len(Xb)),
                                  (Xk, 'after filtering: kept points (%d)' % len(Xk))]):
    ax = fig.add_subplot(1, 2, i + 1, projection='3d')
    ax.scatter(pts[:, 0], pts[:, 2], -pts[:, 1], s=6, c=pts[:, 2], cmap='viridis')
    # 相机中心与光轴。绘图坐标用 (X, Z, -Y)，使竖直方向朝上
    for C, Rc, name, col in [(np.zeros(3), np.eye(3), 'cam A 162', 'r'), (C2, R.T, 'cam2 %d' % frame2, 'b')]:
        ax.scatter([C[0]], [C[2]], [-C[1]], c=col, s=60, marker='^')
        ax.text(C[0], C[2], -C[1], name, color=col)
        d = Rc @ np.array([0, 0, axis_len])   # 光轴方向：相机自身 z 轴在第一相机系中的方向
        E_ = C + d
        ax.plot([C[0], E_[0]], [C[2], E_[2]], [-C[1], -E_[1]], color=col, lw=2)
    ax.set_xlim(lim[0]); ax.set_ylim(lim[2]); ax.set_zlim(-lim[1][1], -lim[1][0])
    ax.set_xlabel('X (relative)'); ax.set_ylabel('Z forward (relative)'); ax.set_zlabel('-Y up (relative)')
    ax.set_title(title + '\nmonocular relative scale, not meters')
    ax.view_init(elev=25, azim=-60)
fig.suptitle('A-%d sparse points in camera A frame; axes and range identical' % frame2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'pointcloud_before_after_%s.png' % TAG))
plt.close(fig)

# 另画俯视图，便于看两个相机中心的前后关系
fig, ax = plt.subplots(figsize=(6.5, 6), dpi=100)
ax.scatter(Xb[:, 0], Xb[:, 2], s=8, c='lightgray', label='finite before filtering (%d)' % len(Xb))
ax.scatter(Xk[:, 0], Xk[:, 2], s=10, c='g', label='kept (%d)' % len(Xk))
for C, Rc, name, col in [(np.zeros(3), np.eye(3), 'cam A', 'r'), (C2, R.T, 'cam2', 'b')]:
    ax.scatter([C[0]], [C[2]], c=col, marker='^', s=80)
    d = Rc @ np.array([0, 0, axis_len])
    ax.arrow(C[0], C[2], d[0], d[2], color=col, width=0.05, length_includes_head=True)
    ax.text(C[0] + 0.2, C[2], name, color=col)
ax.set_xlim(lim[0]); ax.set_ylim(lim[2])
ax.set_aspect('equal')
ax.set_xlabel('X (relative)'); ax.set_ylabel('Z (relative)')
ax.set_title('Top view A-%d, monocular relative scale' % frame2)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'pointcloud_topview_%s.png' % TAG))
plt.close(fig)

# PLY：只写保留点
ply = os.path.join(OUT, 'map_points_%s.ply' % TAG)
ids = np.where(kept)[0]
with open(ply, 'w') as f:
    f.write('ply\nformat ascii 1.0\n')
    f.write('comment frame: camera A (frame 162) coordinates\n')
    f.write('comment scale: monocular relative scale, not meters; baseline |t| = 1\n')
    f.write('element vertex %d\n' % len(ids))
    f.write('property float x\nproperty float y\nproperty float z\nend_header\n')
    for k in ids:
        f.write('%.6f %.6f %.6f\n' % tuple(X1[k]))
txt = open(ply).read().splitlines()
hdr_n = int([l for l in txt if l.startswith('element vertex')][0].split()[-1])
body = txt[txt.index('end_header') + 1:]
print('PLY', os.path.relpath(ply, ROOT), 'header vertex', hdr_n, 'body lines', len(body), 'kept', int(kept.sum()),
      'equal:', hdr_n == len(body) == int(kept.sum()))
# 读回 PLY 坐标与逐点结果比对
back = np.array([[float(v) for v in l.split()] for l in body])
print('PLY coordinates max abs diff vs kept points: %.3e' % np.abs(back - Xk).max())
print('camera2 center -R^T t =', np.round(C2, 6).tolist(), ' optical axis cam2 in cam1 =', np.round(R.T @ np.array([0, 0, 1.0]), 6).tolist())

# 抽查一个保留点：用保存的 R、t 和观测重新三角化并投影
tab = list(csv.DictReader(open(os.path.join(ROOT, SRC, 'points_%s.csv' % TAG))))
kept_rows = [r for r in tab if r['kept'] == '1']
r = kept_rows[len(kept_rows) // 2]
k = int(r['row'])
K1, K2 = p['K1'], p['K2']
P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
u1 = p['pts1_undist'][k]; u2 = p['pts2_undist'][k]
X4 = cv2.triangulatePoints(P1, P2, u1.reshape(2, 1), u2.reshape(2, 1)).ravel()
X = X4[:3] / X4[3]
X2 = R @ X + t
def proj(K, Xc):
    q = K @ Xc
    return q[:2] / q[2]
q1 = proj(K1, X); q2 = proj(K2, X2)
rec = dict(row=k, csv_line=k + 2, idx_a=int(r['idx_a']), idx_b=int(r['idx_b']), W=float(X4[3]),
           X_recomputed=X.tolist(), X_saved=[float(r['X']), float(r['Y']), float(r['Z'])],
           depth_cam1=float(X[2]), depth_cam2=float(X2[2]),
           observation1_undist=u1.tolist(), projection1=q1.tolist(), err1_px=float(np.linalg.norm(q1 - u1)),
           observation2_undist=u2.tolist(), projection2=q2.tolist(), err2_px=float(np.linalg.norm(q2 - u2)),
           saved_err1_px=float(r['reproj_err1_px']), saved_err2_px=float(r['reproj_err2_px']),
           parallax_deg=float(r['parallax_deg']), status=r['status'])
print('spot check:', json.dumps(rec, ensure_ascii=False))
with open(os.path.join(OUT, 'projection_spot_check.json'), 'w', encoding='utf-8') as f:
    json.dump(rec, f, ensure_ascii=False, indent=2)
