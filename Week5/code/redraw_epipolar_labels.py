#!/usr/bin/env python3
# 重画 A-C 对极线标注图：样本、线、距离都取自已保存的 results/task2/epipolar_samples_a_c.csv，不重新计算。
# 改动只在标注位置：第二幅图的行号和距离放到各条线远离对极点的一端，并加引线，避免在对极点附近重叠。
import os, csv
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'task2', 'epipolar_samples_a_c.csv'))))
img1 = cv2.imread(os.path.join(ROOT, 'inputs', 'week4', 'frames', 'frame_0162.png'))
img2 = cv2.imread(os.path.join(ROOT, 'inputs', 'week4', 'frames', 'frame_0199.png'))
H, W = 480, 640
LEG_H = 150
canvas = np.zeros((H + LEG_H, W * 2, 3), np.uint8)
canvas[:H, :W] = img1
canvas[:H, W:] = img2

palette = [(255, 0, 0), (0, 180, 0), (0, 0, 255), (255, 128, 0), (255, 0, 255), (0, 200, 200),
           (128, 0, 255), (0, 128, 255), (80, 80, 80), (0, 0, 255), (200, 200, 0)]
L = np.array([[float(r['a']), float(r['b']), float(r['c'])] for r in rows])
_, _, vt = np.linalg.svd(L)
epi = vt[-1][:2] / vt[-1][2]
print('epipole in image C (undistorted px):', np.round(epi, 2).tolist())

def border_points(a, b, c):
    pts = []
    for u in (0.0, W - 1.0):
        if abs(b) > 1e-12:
            v = -(c + a * u) / b
            if 0 <= v <= H - 1:
                pts.append(np.array([u, v]))
    for v in (0.0, H - 1.0):
        if abs(a) > 1e-12:
            u = -(c + b * v) / a
            if 0 <= u <= W - 1:
                pts.append(np.array([u, v]))
    return pts

def text_box(text, org, scale, thick):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return [org[0], org[1] - th, org[0] + tw, org[1] + base]

def overlap(b1, b2, pad=3):
    return not (b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or b1[3] + pad < b2[1] or b2[3] + pad < b1[1])

placed = []   # boxes already used on the right image, in canvas coords
samples = []
for i, r in enumerate(rows):
    typ = r['sample_type']
    col = (0, 0, 255) if typ == 'largest_deviation' else palette[i % len(palette)]
    samples.append((r, col))

# 先画线
for r, col in samples:
    a, b, c = float(r['a']), float(r['b']), float(r['c'])
    bp = border_points(a, b, c)
    if len(bp) >= 2:
        cv2.line(canvas, (int(round(bp[0][0])) + W, int(round(bp[0][1]))), (int(round(bp[-1][0])) + W, int(round(bp[-1][1]))), col, 1, cv2.LINE_AA)

# 第一幅图：点和行号
left_placed = []
for r, col in samples:
    k = int(r['row'])
    p = (int(round(float(r['u1_orig']))), int(round(float(r['v1_orig']))))
    cv2.circle(canvas, p, 6, col, 2, cv2.LINE_AA)
    txt = 'r%d' % k
    for dx, dy in ((7, -5), (7, 16), (-40, -5), (-40, 16), (7, -20), (-40, -20), (12, 30), (-46, 30)):
        org = (p[0] + dx, p[1] + dy)
        box = text_box(txt, org, 0.5, 2)
        if not any(overlap(box, pb) for pb in left_placed):
            break
    left_placed.append(box)
    cv2.putText(canvas, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    print('image A row %d label offset' % k, (dx, dy))

# 第二幅图：匹配点和标注。标注放在离对极点最远的边界交点附近，若与已有标注重叠则沿线向内移动
for r, col in samples:
    k = int(r['row'])
    a, b, c = float(r['a']), float(r['b']), float(r['c'])
    q = np.array([float(r['u2_orig']), float(r['v2_orig'])])
    cv2.drawMarker(canvas, (int(round(q[0])) + W, int(round(q[1]))), col, cv2.MARKER_CROSS, 12, 2)
    bp = border_points(a, b, c)
    far = max(bp, key=lambda p: np.linalg.norm(p - epi))
    d = epi - far
    d = d / np.linalg.norm(d)
    text = 'r%d d=%.2f' % (k, float(r['point_line_distance_px']))
    chosen = None
    for step in range(0, 30):
        anchor = far + d * (14 + step * 12)
        # 标签放在线的一侧
        n = np.array([-d[1], d[0]])
        for side in (1, -1):
            pos = anchor + n * side * 16
            org = (int(round(pos[0])) + W, int(round(pos[1])))
            box = text_box(text, org, 0.5, 1)
            if box[0] < W + 2 or box[2] > 2 * W - 2 or box[1] < 30 or box[3] > H - 4:
                continue
            if any(overlap(box, pb) for pb in placed):
                continue
            chosen = (org, box, anchor)
            break
        if chosen:
            break
    if not chosen:
        raise RuntimeError('no label position for row %d' % k)
    org, box, anchor = chosen
    placed.append(box)
    cv2.rectangle(canvas, (box[0] - 2, box[1] - 2), (box[2] + 2, box[3] + 2), (0, 0, 0), -1)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.line(canvas, (int(round(anchor[0])) + W, int(round(anchor[1]))), (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)), col, 1, cv2.LINE_AA)
    print('row %d label at' % k, org, 'distance', r['point_line_distance_px'])

# 检查右侧标注两两不重叠
bad = [(i, j) for i in range(len(placed)) for j in range(i + 1, len(placed)) if overlap(placed[i], placed[j])]
print('overlapping label pairs on image C:', bad)

cv2.putText(canvas, 'A 162: sampled points (row id)', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.putText(canvas, 'C 199: epipolar lines l2=F x1, x = matched point', (W + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
cv2.drawMarker(canvas, (int(round(epi[0])) + W, int(round(epi[1]))), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 1)

# 图例：颜色、行号、距离、类型
names = {'largest_deviation': 'largest deviation', 'essential_inlier_but_cheirality_rejected': 'E inlier, removed by recoverPose'}
for i, (r, col) in enumerate(samples):
    cx = 10 + (i % 5) * 255
    cy = H + 28 + (i // 5) * 40
    cv2.line(canvas, (cx, cy - 5), (cx + 28, cy - 5), col, 3)
    typ = names.get(r['sample_type'], 'pose inlier')
    cv2.putText(canvas, 'r%s  d=%s px' % (r['row'], r['point_line_distance_px']), (cx + 34, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, typ, (cx + 34, cy + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
cv2.putText(canvas, 'labels on C are placed at the outer end of each line; white x = epipole; d = point-to-line distance (undistorted px)',
            (10, H + LEG_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
out = os.path.join(ROOT, 'imgs', 'task2_epipolar_A_C.png')
cv2.imwrite(out, canvas)
print('wrote', out, canvas.shape)
