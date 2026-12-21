#!/usr/bin/env python3
# 只重画任务2 的三处局部纹理对比图，不改匹配结果，也不改分布图。
# 三处：A 上的原点、B 上的正向候选、B 反查回 A 得到的点。
# 局部块取 ORB 默认 patchSize=31 的邻域，按最近邻放大 8 倍显示，不插值改像素。
from __future__ import print_function
import os, csv
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'code')
IMGS = os.path.join(ROOT, 'imgs')
PATCH = 31
SCALE = 8

def load_candidates(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            rows.append({
                'idx_a': int(r['idx_a']),
                'idx_b': int(r['idx_b']),
                'back_idx_a': int(r['back_idx_a']),
                'hamming': int(r['hamming']),
                'kept': r['kept'] in ('1', 'True', 'true'),
            })
    return rows

def crop_patch(img, u, v, half=PATCH // 2):
    h, w = img.shape[:2]
    x, y = int(round(u)), int(round(v))
    x0, x1 = max(0, x - half), min(w, x + half + 1)
    y0, y1 = max(0, y - half), min(h, y + half + 1)
    patch = img[y0:y1, x0:x1].copy()
    big = cv2.resize(patch, (patch.shape[1] * SCALE, patch.shape[0] * SCALE),
                     interpolation=cv2.INTER_NEAREST)
    cx = (x - x0) * SCALE + SCALE // 2
    cy = (y - y0) * SCALE + SCALE // 2
    cv2.drawMarker(big, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_CROSS,
                   markerSize=28, thickness=2)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), (40, 40, 40), 1)
    return big, (x, y)

def text_wh(s, scale, thick):
    (w, h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return w, h + base

def make_row(title, items):
    # items: list of (patch, label)
    lab_scale, lab_thick = 0.75, 2
    title_scale, title_thick = 0.85, 2
    gap = 24
    cols = []
    for p, lab in items:
        tw, th = text_wh(lab, lab_scale, lab_thick)
        cols.append(max(p.shape[1], tw) + gap)
    content_w = sum(cols) + gap
    ttw, tth = text_wh(title, title_scale, title_thick)
    total_w = max(content_w, ttw + 2 * gap)
    banner_h = 52
    label_h = 44
    ph = max(p.shape[0] for p, _ in items)
    body_h = label_h + ph + gap
    canvas = np.full((banner_h + body_h, total_w, 3), 255, dtype=np.uint8)
    canvas[:banner_h] = (235, 235, 235)
    cv2.putText(canvas, title, (gap, 36), cv2.FONT_HERSHEY_SIMPLEX,
                title_scale, (0, 0, 0), title_thick, cv2.LINE_AA)
    x = gap
    for (p, lab), cw in zip(items, cols):
        cv2.putText(canvas, lab, (x, banner_h + 30), cv2.FONT_HERSHEY_SIMPLEX,
                    lab_scale, (0, 0, 0), lab_thick, cv2.LINE_AA)
        px = x + (cw - gap - p.shape[1]) // 2
        py = banner_h + label_h
        canvas[py:py + p.shape[0], px:px + p.shape[1]] = p
        x += cw
    # record extents so caller can assert labels fit
    return canvas, {'title_right': gap + ttw, 'width': total_w}

def main():
    feat = np.load(os.path.join(CODE, 'orb_features_abc.npz'))
    imgA = cv2.imread(os.path.join(CODE, 'frames', 'frame_0162.png'))
    imgB = cv2.imread(os.path.join(CODE, 'frames', 'frame_0174.png'))
    kpA, kpB = feat['kp_A'], feat['kp_B']
    rows = load_candidates(os.path.join(CODE, 'candidates_ab.csv'))
    kept = next(r for r in rows if r['kept'] and r['idx_a'] == 1)
    rej = next(r for r in rows if (not r['kept']) and r['idx_a'] == 0)
    assert (kept['idx_a'], kept['idx_b'], kept['back_idx_a'], kept['hamming']) == (1, 64, 1, 34)
    assert (rej['idx_a'], rej['idx_b'], rej['back_idx_a'], rej['hamming']) == (0, 192, 42, 66)

    def three(rec, other_img):
        i, j, back = rec['idx_a'], rec['idx_b'], rec['back_idx_a']
        pA, cA = crop_patch(imgA, kpA[i, 0], kpA[i, 1])
        pB, cB = crop_patch(other_img, kpB[j, 0], kpB[j, 1])
        pR, cR = crop_patch(imgA, kpA[back, 0], kpA[back, 1])
        return [
            (pA, 'A#%d  (u,v)=(%d,%d)' % (i, cA[0], cA[1])),
            (pB, 'B#%d forward  (u,v)=(%d,%d)' % (j, cB[0], cB[1])),
            (pR, 'A#%d reverse  (u,v)=(%d,%d)' % (back, cR[0], cR[1])),
        ], (cA, cB, cR)

    items_k, coords_k = three(kept, imgB)
    items_r, coords_r = three(rej, imgB)
    title_k = 'Kept: A#%d -> B#%d (hamming %d); reverse B#%d -> A#%d' % (
        kept['idx_a'], kept['idx_b'], kept['hamming'], kept['idx_b'], kept['back_idx_a'])
    title_r = 'Rejected: A#%d -> B#%d (hamming %d); reverse B#%d -> A#%d' % (
        rej['idx_a'], rej['idx_b'], rej['hamming'], rej['idx_b'], rej['back_idx_a'])
    row_k, ext_k = make_row(title_k, items_k)
    row_r, ext_r = make_row(title_r, items_r)
    W = max(row_k.shape[1], row_r.shape[1])

    def padw(im):
        if im.shape[1] == W:
            return im
        out = np.full((im.shape[0], W, 3), 255, dtype=np.uint8)
        out[:, :im.shape[1]] = im
        return out

    note_h = 40
    note = np.full((note_h, W, 3), 255, dtype=np.uint8)
    cv2.putText(note, 'Each patch: 31x31 px around the keypoint, shown 8x (nearest). Red cross = keypoint.',
                (24, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
    grid = np.vstack([
        padw(row_k),
        np.full((10, W, 3), 180, dtype=np.uint8),
        padw(row_r),
        note,
    ])
    out = os.path.join(IMGS, 'texture_compare_ab_kept_rejected.png')
    cv2.imwrite(out, grid)
    print('kept coords', coords_k)
    print('rejected coords', coords_r)
    print('title extents', ext_k, ext_r)
    print('wrote', out, grid.shape[1], 'x', grid.shape[0])

if __name__ == '__main__':
    main()
