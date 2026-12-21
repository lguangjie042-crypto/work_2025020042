#!/usr/bin/env python3
# Week4: 任务2 局部纹理对比 + 任务3 保留点空间分布
# 只读已有 frames / npz / candidates，不重新提取 ORB，不改匹配结果。
from __future__ import print_function
import os, json, csv
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, 'code')
IMGS = os.path.join(ROOT, 'imgs')
PATCH = 31  # ORB 默认 patchSize

def load_candidates(path):
    rows = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            kept = r['kept'] in ('1', 'True', 'true')
            rows.append({
                'idx_a': int(r['idx_a']),
                'idx_b': int(r['idx_b']),
                'back_idx_a': int(r['back_idx_a']),
                'hamming': int(r['hamming']),
                'kept': kept,
            })
    return rows

def crop_patch(img, u, v, half=PATCH // 2):
    h, w = img.shape[:2]
    x, y = int(round(u)), int(round(v))
    x0, x1 = x - half, x + half + 1
    y0, y1 = y - half, y + half + 1
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    patch = img[y0c:y1c, x0c:x1c].copy()
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r,
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
    out = patch.copy()
    c = half
    cv2.drawMarker(out, (c, c), (0, 0, 255), markerType=cv2.MARKER_CROSS,
                   markerSize=12, thickness=1)
    return out, (x, y)

def make_row(title, patches_labels):
    h = max(p.shape[0] for p, _ in patches_labels)
    parts = []
    for p, lab in patches_labels:
        canvas = np.full((h + 36, max(p.shape[1], 160), 3), 255, dtype=np.uint8)
        canvas[30:30 + p.shape[0], :p.shape[1]] = p
        cv2.putText(canvas, lab, (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        parts.append(canvas)
    row = np.hstack(parts)
    banner = np.full((28, row.shape[1], 3), 240, dtype=np.uint8)
    cv2.putText(banner, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([banner, row])

def hamming_popcount(a, b):
    x = np.bitwise_xor(a, b)
    return int(np.unpackbits(x).sum())

def spatial_stats(pts):
    u, v = pts[:, 0], pts[:, 1]
    cols, rows = 4, 3
    wu, hv = 640.0 / cols, 480.0 / rows
    grid = np.zeros((rows, cols), dtype=int)
    for x, y in pts:
        c = min(cols - 1, int(x / wu))
        r = min(rows - 1, int(y / hv))
        grid[r, c] += 1
    quads = {
        'TL': int(((u < 320) & (v < 240)).sum()),
        'TR': int(((u >= 320) & (v < 240)).sum()),
        'BL': int(((u < 320) & (v >= 240)).sum()),
        'BR': int(((u >= 320) & (v >= 240)).sum()),
    }
    return {
        'count': int(len(pts)),
        'u_min': float(u.min()), 'u_max': float(u.max()),
        'v_min': float(v.min()), 'v_max': float(v.max()),
        'u_mean': float(u.mean()), 'v_mean': float(v.mean()),
        'u_std': float(u.std()), 'v_std': float(v.std()),
        'u_median': float(np.median(u)), 'v_median': float(np.median(v)),
        'quadrants_TL_TR_BL_BR': [quads['TL'], quads['TR'], quads['BL'], quads['BR']],
        'grid_3x4_row0_to_row2': grid.tolist(),
    }

def draw_distribution(img_a, pts, title, out_path):
    vis = img_a.copy()
    for x, y in pts:
        cv2.circle(vis, (int(round(x)), int(round(y))), 3, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    for x in (160, 320, 480):
        cv2.line(vis, (x, 0), (x, 479), (80, 80, 80), 1)
    for y in (160, 320):
        cv2.line(vis, (0, y), (639, y), (80, 80, 80), 1)
    cv2.putText(vis, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)
    dens = np.zeros_like(img_a)
    for x, y in pts:
        cv2.circle(dens, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1)
    for x in (160, 320, 480):
        cv2.line(dens, (x, 0), (x, 479), (60, 60, 60), 1)
    for y in (160, 320):
        cv2.line(dens, (0, y), (639, y), (60, 60, 60), 1)
    dens_path = out_path.replace('.png', '_density.png')
    cv2.imwrite(dens_path, dens)
    return dens_path

def main():
    os.makedirs(IMGS, exist_ok=True)
    feat = np.load(os.path.join(CODE, 'orb_features_abc.npz'))
    img = {
        'A': cv2.imread(os.path.join(ROOT, 'code/frames/frame_0162.png')),
        'B': cv2.imread(os.path.join(ROOT, 'code/frames/frame_0174.png')),
        'C': cv2.imread(os.path.join(ROOT, 'code/frames/frame_0199.png')),
    }
    assert img['A'] is not None
    kp = {L: feat['kp_%s' % L] for L in 'ABC'}
    desc = {L: feat['desc_%s' % L] for L in 'ABC'}
    rows_ab = load_candidates(os.path.join(CODE, 'candidates_ab.csv'))

    kept = next(r for r in rows_ab if r['kept'] and r['idx_a'] == 1)
    rej = next(r for r in rows_ab if (not r['kept']) and r['idx_a'] == 0)

    i_k, j_k = kept['idx_a'], kept['idx_b']
    rev_k = kept['back_idx_a']
    i_r, j_r = rej['idx_a'], rej['idx_b']
    rev_r = rej['back_idx_a']

    ind_k = hamming_popcount(desc['A'][i_k], desc['B'][j_k])
    ind_r = hamming_popcount(desc['A'][i_r], desc['B'][j_r])

    print('KEPT: A#%d -> B#%d hamming=%d; reverse -> A#%d' % (i_k, j_k, kept['hamming'], rev_k))
    print('  A(%.2f,%.2f) B(%.2f,%.2f) revA(%.2f,%.2f)' % (
        kp['A'][i_k, 0], kp['A'][i_k, 1], kp['B'][j_k, 0], kp['B'][j_k, 1],
        kp['A'][rev_k, 0], kp['A'][rev_k, 1]))
    print('  independent hamming', ind_k, 'csv', kept['hamming'], 'ok', ind_k == kept['hamming'])
    print('REJECTED: A#%d -> B#%d hamming=%d; reverse -> A#%d' % (i_r, j_r, rej['hamming'], rev_r))
    print('  A(%.2f,%.2f) B(%.2f,%.2f) revA(%.2f,%.2f)' % (
        kp['A'][i_r, 0], kp['A'][i_r, 1], kp['B'][j_r, 0], kp['B'][j_r, 1],
        kp['A'][rev_r, 0], kp['A'][rev_r, 1]))
    print('  independent hamming', ind_r, 'csv', rej['hamming'], 'ok', ind_r == rej['hamming'])

    pA_k, cA_k = crop_patch(img['A'], kp['A'][i_k, 0], kp['A'][i_k, 1])
    pB_k, cB_k = crop_patch(img['B'], kp['B'][j_k, 0], kp['B'][j_k, 1])
    pR_k, cR_k = crop_patch(img['A'], kp['A'][rev_k, 0], kp['A'][rev_k, 1])
    pA_r, cA_r = crop_patch(img['A'], kp['A'][i_r, 0], kp['A'][i_r, 1])
    pB_r, cB_r = crop_patch(img['B'], kp['B'][j_r, 0], kp['B'][j_r, 1])
    pR_r, cR_r = crop_patch(img['A'], kp['A'][rev_r, 0], kp['A'][rev_r, 1])

    row_k = make_row(
        'Kept A#%d->B#%d (hamming %d); reverse B#%d->A#%d' % (i_k, j_k, kept['hamming'], j_k, rev_k),
        [
            (pA_k, 'A#%d @(%d,%d)' % (i_k, cA_k[0], cA_k[1])),
            (pB_k, 'B#%d forward @(%d,%d)' % (j_k, cB_k[0], cB_k[1])),
            (pR_k, 'A#%d reverse @(%d,%d)' % (rev_k, cR_k[0], cR_k[1])),
        ])
    row_r = make_row(
        'Rejected A#%d->B#%d (hamming %d); reverse B#%d->A#%d' % (i_r, j_r, rej['hamming'], j_r, rev_r),
        [
            (pA_r, 'A#%d @(%d,%d)' % (i_r, cA_r[0], cA_r[1])),
            (pB_r, 'B#%d forward @(%d,%d)' % (j_r, cB_r[0], cB_r[1])),
            (pR_r, 'A#%d reverse @(%d,%d)' % (rev_r, cR_r[0], cR_r[1])),
        ])
    W = max(row_k.shape[1], row_r.shape[1])

    def padw(im):
        if im.shape[1] == W:
            return im
        out = np.full((im.shape[0], W, 3), 255, dtype=np.uint8)
        out[:, :im.shape[1]] = im
        return out

    grid = np.vstack([padw(row_k), np.full((8, W, 3), 200, dtype=np.uint8), padw(row_r)])
    tex_path = os.path.join(IMGS, 'texture_compare_ab_kept_rejected.png')
    cv2.imwrite(tex_path, grid)
    print('wrote', tex_path)
    # 上面这张组合图的标签会被截断、局部块太小。改用 redraw_texture_compare.py
    # 重新生成同一张图：标签完整，局部块放大 8 倍。记录不变。
    import subprocess, sys
    subprocess.check_call([sys.executable, os.path.join(CODE, 'redraw_texture_compare.py')])
    for name, p in [
        ('texture_kept_A', pA_k), ('texture_kept_B_forward', pB_k), ('texture_kept_A_reverse', pR_k),
        ('texture_rej_A', pA_r), ('texture_rej_B_forward', pB_r), ('texture_rej_A_reverse', pR_r),
    ]:
        cv2.imwrite(os.path.join(IMGS, name + '.png'), p)

    summary = json.load(open(os.path.join(CODE, 'match_summary.json')))
    out_dist = {}
    for pair, cand_file, other in [('A-B', 'candidates_ab.csv', 'B'), ('A-C', 'candidates_ac.csv', 'C')]:
        rows = load_candidates(os.path.join(CODE, cand_file))
        kept_rows = [r for r in rows if r['kept']]
        pts = np.array([[kp['A'][r['idx_a'], 0], kp['A'][r['idx_a'], 1]] for r in kept_rows], dtype=np.float64)
        disp = np.array([
            np.hypot(kp[other][r['idx_b'], 0] - kp['A'][r['idx_a'], 0],
                     kp[other][r['idx_b'], 1] - kp['A'][r['idx_a'], 1])
            for r in kept_rows
        ], dtype=np.float64)
        st = spatial_stats(pts)
        st['displacement_median_px'] = float(np.median(disp))
        st['displacement_p90_px'] = float(np.percentile(disp, 90))
        st['frame_gap'] = summary[pair]['frame_gap']
        st['keep_ratio'] = summary[pair]['keep_ratio']
        out_path = os.path.join(IMGS, 'kept_distribution_%s.png' % pair.lower().replace('-', ''))
        dens = draw_distribution(
            img['A'], pts,
            '%s kept on A (n=%d, gap=%d)' % (pair, len(pts), st['frame_gap']),
            out_path)
        st['figure'] = 'imgs/' + os.path.basename(out_path)
        st['density_figure'] = 'imgs/' + os.path.basename(dens)
        out_dist[pair] = st
        print(pair, 'quadrants TL TR BL BR', st['quadrants_TL_TR_BL_BR'])
        print(pair, 'grid 3x4', st['grid_3x4_row0_to_row2'])

    d = desc['A'][1]
    example = {
        'frame': 'A',
        'idx': 1,
        'u': float(kp['A'][1, 0]),
        'v': float(kp['A'][1, 1]),
        'descriptor_uint8_32': [int(x) for x in d],
        'descriptor_hex': ''.join('%02x' % int(x) for x in d),
    }
    report = {
        'texture_compare': {
            'patch_size': PATCH,
            'figure': 'imgs/texture_compare_ab_kept_rejected.png',
            'kept': {
                'idx_a': i_k, 'idx_b_forward': j_k, 'idx_a_reverse': int(rev_k),
                'hamming': kept['hamming'], 'independent_hamming': ind_k,
                'pixel_a': [float(kp['A'][i_k, 0]), float(kp['A'][i_k, 1])],
                'pixel_b_forward': [float(kp['B'][j_k, 0]), float(kp['B'][j_k, 1])],
                'pixel_a_reverse': [float(kp['A'][rev_k, 0]), float(kp['A'][rev_k, 1])],
                'note': 'reverse returns same A index; A patch and reverse patch are the same location',
            },
            'rejected': {
                'idx_a': i_r, 'idx_b_forward': j_r, 'idx_a_reverse': int(rev_r),
                'hamming': rej['hamming'], 'independent_hamming': ind_r,
                'pixel_a': [float(kp['A'][i_r, 0]), float(kp['A'][i_r, 1])],
                'pixel_b_forward': [float(kp['B'][j_r, 0]), float(kp['B'][j_r, 1])],
                'pixel_a_reverse': [float(kp['A'][rev_r, 0]), float(kp['A'][rev_r, 1])],
                'note': 'reverse returns different A index; three patches show different local textures',
            },
        },
        'spatial_distribution': out_dist,
        'descriptor_example_A1': example,
        'pair_preference': {
            'prefer_first': 'A-B',
            'reason_fields': {
                'A-B_keep_ratio': summary['A-B']['keep_ratio'],
                'A-C_keep_ratio': summary['A-C']['keep_ratio'],
                'A-B_disp_median': summary['A-B']['displacement_median_px'],
                'A-C_disp_median': summary['A-C']['displacement_median_px'],
            },
        },
    }
    out_json = os.path.join(CODE, 'texture_distribution_report.json')
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print('wrote', out_json)

if __name__ == '__main__':
    main()
