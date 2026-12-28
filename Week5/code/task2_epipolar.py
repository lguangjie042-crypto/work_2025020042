#!/usr/bin/env python3
# Week5 任务2 对极线：对最终候选 A-C，在去畸变像素坐标中计算 l2 = F x1，F = K2^-T E K1^-1，
# 抽取分布在不同位置的匹配，用原行号标注第一幅图的点和第二幅图的对应线，并记录点线距离。
import os, csv, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIR, TAG = 'A-C', 'a_c'
z = np.load(os.path.join(ROOT, 'results', 'task2', 'pose_%s.npz' % TAG))
E, K1, K2, R = z['E'], z['K1'], z['K2'], z['R']
F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
F_saved_diff = float(np.abs(F - z['F']).max())
u1, u2 = z['pts1_undist'], z['pts2_undist']
o1, o2 = z['pts1_orig'], z['pts2_orig']
ess = z['mask_essential'] > 0
pose = z['mask_recoverpose'] > 0
n = len(u1)
x1 = np.c_[u1, np.ones(n)]
l2 = (F @ x1.T).T
denom = np.hypot(l2[:, 0], l2[:, 1])
valid = denom >= 1e-9
dist = np.where(valid, np.abs(l2[:, 0] * u2[:, 0] + l2[:, 1] * u2[:, 1] + l2[:, 2]) / np.where(valid, denom, 1), np.nan)

# 逐点结果
with open(os.path.join(ROOT, 'results', 'task2', 'epipolar_distances_%s_all.csv' % TAG), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['row', 'csv_line', 'idx_a', 'idx_b', 'a', 'b', 'c', 'sqrt_a2_b2', 'line_valid', 'u2_undist', 'v2_undist',
                'point_line_distance_px', 'essential_ransac_inlier', 'recoverpose_inlier'])
    for k in range(n):
        w.writerow([k, k + 2, int(z['idx_a'][k]), int(z['idx_b'][k]), '%.6e' % l2[k, 0], '%.6e' % l2[k, 1], '%.6e' % l2[k, 2],
                    '%.6e' % denom[k], int(valid[k]), '%.4f' % u2[k, 0], '%.4f' % u2[k, 1],
                    '%.4f' % dist[k] if valid[k] else 'invalid', int(ess[k]), int(pose[k])])

# 抽样：在 A 图上按 3x3 区域，每个区域取一个 pose 内点（离区域中心最近），再加偏差最大的一行
sel = []
for gy in range(3):
    for gx in range(3):
        cx, cy = (gx + 0.5) * 640 / 3, (gy + 0.5) * 480 / 3
        m = pose & (o1[:, 0] >= gx * 640 / 3) & (o1[:, 0] < (gx + 1) * 640 / 3) & (o1[:, 1] >= gy * 480 / 3) & (o1[:, 1] < (gy + 1) * 480 / 3)
        ids = np.where(m)[0]
        if len(ids):
            k = ids[np.argmin(np.hypot(o1[ids, 0] - cx, o1[ids, 1] - cy))]
            sel.append((int(k), 'region_%d_%d_pose_inlier' % (gx, gy)))
worst = int(np.nanargmax(dist))
if worst not in [s[0] for s in sel]:
    sel.append((worst, 'largest_deviation'))
# 再加一个本质矩阵内点但被 recoverPose 去掉的行（如果有）
ch = np.where(ess & ~pose)[0]
if len(ch):
    sel.append((int(ch[len(ch) // 2]), 'essential_inlier_but_cheirality_rejected'))

with open(os.path.join(ROOT, 'results', 'task2', 'epipolar_samples_%s.csv' % TAG), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sample_type', 'row', 'csv_line', 'idx_a', 'idx_b', 'u1_orig', 'v1_orig', 'u2_orig', 'v2_orig',
                'a', 'b', 'c', 'point_line_distance_px', 'essential_ransac_inlier', 'recoverpose_inlier'])
    for k, typ in sel:
        w.writerow([typ, k, k + 2, int(z['idx_a'][k]), int(z['idx_b'][k]), '%.2f' % o1[k, 0], '%.2f' % o1[k, 1], '%.2f' % o2[k, 0], '%.2f' % o2[k, 1],
                    '%.6e' % l2[k, 0], '%.6e' % l2[k, 1], '%.6e' % l2[k, 2], '%.4f' % dist[k], int(ess[k]), int(pose[k])])
        print('%s row %d (csv line %d) idx_a %d idx_b %d A(%.1f,%.1f) C(%.1f,%.1f) line=(%.3e, %.3e, %.3e) dist=%.4f px E_inlier=%d pose_inlier=%d' %
              (typ, k, k + 2, z['idx_a'][k], z['idx_b'][k], o1[k, 0], o1[k, 1], o2[k, 0], o2[k, 1], l2[k, 0], l2[k, 1], l2[k, 2], dist[k], ess[k], pose[k]))

img1 = cv2.imread(os.path.join(ROOT, 'inputs', 'week4', 'frames', 'frame_0162.png'))
img2 = cv2.imread(os.path.join(ROOT, 'inputs', 'week4', 'frames', 'frame_0199.png'))
canvas = np.hstack([img1, img2]).copy()
palette = [(255, 0, 0), (0, 180, 0), (0, 0, 255), (255, 128, 0), (255, 0, 255), (0, 200, 200), (128, 0, 255), (0, 128, 255), (80, 80, 80), (0, 0, 0), (200, 200, 0)]
for i, (k, typ) in enumerate(sel):
    col = (255, 255, 255) if typ == 'largest_deviation' else palette[i % len(palette)]
    if typ == 'largest_deviation':
        col = (0, 0, 255)
    p = (int(round(o1[k, 0])), int(round(o1[k, 1])))
    cv2.circle(canvas, p, 6, col, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'r%d' % k, (p[0] + 7, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    a, b, c = l2[k]
    # 线 a*u + b*v + c = 0 与图像左右边界的交点；畸变为 0，去畸变像素=原像素
    pts = []
    if abs(b) > 1e-12:
        pts.append((0.0, -c / b)); pts.append((639.0, -(c + a * 639.0) / b))
    else:
        pts.append((-c / a, 0.0)); pts.append((-c / a, 479.0))
    q1 = (int(round(pts[0][0])) + 640, int(round(pts[0][1])))
    q2 = (int(round(pts[1][0])) + 640, int(round(pts[1][1])))
    cv2.line(canvas, q1, q2, col, 1, cv2.LINE_AA)
    q = (int(round(o2[k, 0])) + 640, int(round(o2[k, 1])))
    cv2.drawMarker(canvas, q, col, cv2.MARKER_CROSS, 12, 2)
    cv2.putText(canvas, 'r%d d=%.2f' % (k, dist[k]), (q[0] + 6, q[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
cv2.putText(canvas, 'A 162: sampled points (row id)', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(canvas, 'C 199: epipolar lines l2=F x1, x = matched point', (650, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(canvas, 'red = largest deviation row %d' % worst, (650, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
out = os.path.join(ROOT, 'imgs', 'task2_epipolar_A_C.png')
cv2.imwrite(out, canvas)
print('F recomputed vs saved max diff %.3e; invalid lines: %d' % (F_saved_diff, int((~valid).sum())))
print('wrote', out)
