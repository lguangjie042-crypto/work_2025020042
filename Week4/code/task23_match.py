#!/usr/bin/env python3
# Week4 任务2/3：自行实现汉明距离、最近邻、双向一致性筛选，比较 A-B 与 A-C。
import os, csv, json
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NPZ = os.path.join(ROOT, 'code', 'orb_features_abc.npz')
IMGS = os.path.join(ROOT, 'imgs')
POPCOUNT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

def hamming_matrix(da, db):
    # da: (Na, 32) uint8, db: (Nb, 32) uint8 -> (Na, Nb) int distances
    x = np.bitwise_xor(da[:, None, :], db[None, :, :])
    return np.unpackbits(x, axis=2).sum(axis=2).astype(np.int32)

def nearest(dist):
    # 每一行的最近邻；np.argmin 在并列时返回最小编号
    return np.argmin(dist, axis=1)

def match(da, db):
    D = hamming_matrix(da, db)
    fwd = nearest(D)            # A 的 i -> B 的 j
    bwd = nearest(D.T)          # B 的 j -> A 的 i'
    rows = []
    for i in range(len(da)):
        j = int(fwd[i])
        back = int(bwd[j])
        rows.append(dict(idx_a=i, idx_b=j, back_idx_a=back, hamming=int(D[i, j]), kept=(back == i)))
    return D, rows

def draw(img_a, img_b, kpa, kpb, rows, kept_only, title):
    h = max(img_a.shape[0], img_b.shape[0]); w = img_a.shape[1]
    canvas = np.zeros((h, w * 2, 3), np.uint8)
    canvas[:img_a.shape[0], :w] = img_a
    canvas[:img_b.shape[0], w:] = img_b
    for r in rows:
        if kept_only and not r['kept']:
            continue
        pa = tuple(np.round(kpa[r['idx_a']]).astype(int))
        pb = tuple(np.round(kpb[r['idx_b']]).astype(int) + np.array([w, 0]))
        if kept_only:
            color = (0, 255, 0)
        else:
            color = (0, 255, 0) if r['kept'] else (0, 0, 255)
        cv2.line(canvas, pa, pb, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, pa, 2, color, -1)
        cv2.circle(canvas, pb, 2, color, -1)
    cv2.putText(canvas, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return canvas

def stats(rows, kpa, kpb):
    cand = len(rows)
    kept = [r for r in rows if r['kept']]
    disp = np.array([np.hypot(kpb[r['idx_b']][0] - kpa[r['idx_a']][0],
                              kpb[r['idx_b']][1] - kpa[r['idx_a']][1]) for r in kept])
    ham = np.array([r['hamming'] for r in kept])
    return {
        'candidates': cand,
        'kept': len(kept),
        'rejected': cand - len(kept),
        'keep_ratio': len(kept) / cand if cand else None,
        'displacement_median_px': float(np.median(disp)) if len(disp) else None,
        'displacement_mean_px': float(np.mean(disp)) if len(disp) else None,
        'displacement_min_px': float(disp.min()) if len(disp) else None,
        'displacement_max_px': float(disp.max()) if len(disp) else None,
        'hamming_median_kept': float(np.median(ham)) if len(ham) else None,
        'kept_a_points_bbox': [float(kpa[[r['idx_a'] for r in kept]][:, 0].min()), float(kpa[[r['idx_a'] for r in kept]][:, 1].min()),
                               float(kpa[[r['idx_a'] for r in kept]][:, 0].max()), float(kpa[[r['idx_a'] for r in kept]][:, 1].max())] if kept else None,
    }

def write_csv(path, rows, kpa, kpb, img_a, img_b):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image_a', 'image_b', 'idx_a', 'idx_b', 'u_a', 'v_a', 'u_b', 'v_b', 'hamming'])
        w.writeheader()
        for r in rows:
            if not r['kept']:
                continue
            w.writerow(dict(image_a=img_a, image_b=img_b, idx_a=r['idx_a'], idx_b=r['idx_b'],
                            u_a='%.4f' % kpa[r['idx_a']][0], v_a='%.4f' % kpa[r['idx_a']][1],
                            u_b='%.4f' % kpb[r['idx_b']][0], v_b='%.4f' % kpb[r['idx_b']][1],
                            hamming=r['hamming']))

def main():
    z = np.load(NPZ)
    kp = {k: z['kp_%s' % k] for k in 'ABC'}
    ds = {k: z['desc_%s' % k] for k in 'ABC'}
    idx = {k: int(z['frame_index_%s' % k]) for k in 'ABC'}
    png = {k: 'code/frames/frame_%04d.png' % idx[k] for k in 'ABC'}
    img = {k: cv2.imread(os.path.join(ROOT, png[k]), cv2.IMREAD_COLOR) for k in 'ABC'}
    summary = {}
    for other, csv_name, tag in (('B', 'match_pairs_ab.csv', 'ab'), ('C', 'match_pairs.csv', 'ac')):
        D, rows = match(ds['A'], ds[other])
        st = stats(rows, kp['A'], kp[other])
        st['frame_gap'] = idx[other] - idx['A']
        summary['A-' + other] = st
        print('A-%s (gap %d): candidates=%d kept=%d rejected=%d keep_ratio=%.4f disp_median=%.3f' %
              (other, st['frame_gap'], st['candidates'], st['kept'], st['rejected'], st['keep_ratio'], st['displacement_median_px']))

        # 保存全部候选（含往返编号和是否保留），便于报告举例
        with open(os.path.join(ROOT, 'code', 'candidates_a%s.csv' % other.lower()), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['idx_a', 'idx_b', 'back_idx_a', 'hamming', 'kept'])
            w.writeheader(); w.writerows(rows)
        write_csv(os.path.join(ROOT, 'code', csv_name), rows, kp['A'], kp[other], png['A'], png[other])

        before = draw(img['A'], img[other], kp['A'], kp[other], rows, False,
                      'A-%s before filter: %d candidates (green kept, red rejected)' % (other, st['candidates']))
        after = draw(img['A'], img[other], kp['A'], kp[other], rows, True,
                     'A-%s after bidirectional check: %d kept' % (other, st['kept']))
        cv2.imwrite(os.path.join(IMGS, 'matches_a%s_before.png' % other.lower()), before)
        cv2.imwrite(os.path.join(IMGS, 'matches_a%s_after.png' % other.lower()), after)
        cv2.imwrite(os.path.join(IMGS, 'matches_a%s_before_after.png' % other.lower()), np.vstack([before, after]))

        # 独立核对：用 popcount 查表重算一条保留记录的距离
        kept = [r for r in rows if r['kept']]
        rej = [r for r in rows if not r['kept']]
        r0 = kept[0]
        d_check = int(POPCOUNT[np.bitwise_xor(ds['A'][r0['idx_a']], ds[other][r0['idx_b']])].sum())
        print('  independent check kept pair idx_a=%d idx_b=%d: matrix=%d popcount_table=%d' %
              (r0['idx_a'], r0['idx_b'], r0['hamming'], d_check))
        for name, r in (('kept', kept[0]), ('rejected', rej[0] if rej else None)):
            if r is None:
                continue
            print('  example %s: A#%d -> %s#%d (hamming %d), %s#%d -> A#%d ; A pixel (%.2f, %.2f), %s pixel (%.2f, %.2f)' %
                  (name, r['idx_a'], other, r['idx_b'], r['hamming'], other, r['idx_b'], r['back_idx_a'],
                   kp['A'][r['idx_a']][0], kp['A'][r['idx_a']][1], other, kp[other][r['idx_b']][0], kp[other][r['idx_b']][1]))

        # 读回 CSV 一行并核对
        with open(os.path.join(ROOT, 'code', csv_name)) as f:
            rd = list(csv.DictReader(f))
        row = rd[0]
        ia, ib = int(row['idx_a']), int(row['idx_b'])
        ok = (abs(float(row['u_a']) - kp['A'][ia][0]) < 1e-3 and abs(float(row['v_a']) - kp['A'][ia][1]) < 1e-3 and
              abs(float(row['u_b']) - kp[other][ib][0]) < 1e-3 and abs(float(row['v_b']) - kp[other][ib][1]) < 1e-3 and
              int(row['hamming']) == int(D[ia, ib]) and row['image_b'] == png[other])
        print('  %s rows=%d; read back first row %s -> consistent=%s' % (csv_name, len(rd), row, ok))

    with open(os.path.join(ROOT, 'code', 'match_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

