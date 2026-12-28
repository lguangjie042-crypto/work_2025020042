#!/usr/bin/env python3
# Week5 任务3：以第一相机为参考系三角化，逐项检查并筛选三维点。
# 用法：python3 code/task3_triangulate.py <输出目录> <视差下限(度)>
import os, sys, csv, json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T2 = os.path.join(ROOT, 'results', 'task2')
GRID_X, GRID_Y = 8, 6
W_EPS = 1e-6            # 齐次分母 |W| 下限（齐次坐标，无量纲）
REPROJ_MAX_PX = 2.0     # 每幅图重投影误差上限，单位：去畸变像素
GROUPS = [('A-B', 'a_b'), ('A-D', 'a_d'), ('A-C', 'a_c')]

def angle_between(v1, v2):
    c = (v1 * v2).sum(axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))

def stats(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    return dict(n=int(len(a)), min=float(a.min()), median=float(np.median(a)), mean=float(a.mean()),
                p90=float(np.percentile(a, 90)), max=float(a.max()))

def grid_count(pts, w=640, h=480):
    cells = set()
    for u, v in pts:
        cells.add((min(max(int(u / w * GRID_X), 0), GRID_X - 1), min(max(int(v / h * GRID_Y), 0), GRID_Y - 1)))
    return len(cells)

def run_group(name, tag, outdir, par_min):
    z = np.load(os.path.join(T2, 'pose_%s.npz' % tag))
    R, t = z['R'], z['t'].ravel()
    K1, K2 = z['K1'], z['K2']
    u1, u2 = z['pts1_undist'], z['pts2_undist']
    o1, o2 = z['pts1_orig'], z['pts2_orig']
    pose_in = z['mask_recoverpose'].astype(bool)
    ess_in = z['mask_essential'].astype(bool)
    rows = z['row']; ia = z['idx_a']; ib = z['idx_b']
    n = len(rows)
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K2 @ np.hstack([R, t.reshape(3, 1)])
    X4 = cv2.triangulatePoints(P1, P2, u1.T, u2.T).T          # (n,4)
    Wv = X4[:, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        X1 = X4[:, :3] / Wv[:, None]
    finite = np.isfinite(X1).all(axis=1)
    X2 = (R @ np.nan_to_num(X1, nan=0.0, posinf=0.0, neginf=0.0).T).T + t
    depth1 = X1[:, 2]
    depth2 = X2[:, 2]
    C2 = -R.T @ t
    ray1 = X1 - 0.0
    ray2 = X1 - C2
    with np.errstate(invalid='ignore'):
        par = angle_between(ray1, ray2)
    def project(X, K):
        with np.errstate(divide='ignore', invalid='ignore'):
            p = (K @ X.T).T
            return p[:, :2] / p[:, 2:3]
    pr1 = project(X1, K1)
    pr2 = project(X2, K2)
    e1 = np.linalg.norm(pr1 - u1, axis=1)
    e2 = np.linalg.norm(pr2 - u2, axis=1)

    c0 = pose_in.copy()
    c1 = c0 & (np.abs(Wv) > W_EPS)
    c2 = c1 & finite
    c3 = c2 & (depth1 > 0) & (depth2 > 0)
    c4 = c3 & (par >= par_min)
    c5 = c4 & (e1 <= REPROJ_MAX_PX) & (e2 <= REPROJ_MAX_PX)
    kept = c5

    reason = []
    for k in range(n):
        if not ess_in[k]:
            reason.append('essential_ransac_outlier')
        elif not pose_in[k]:
            reason.append('recoverpose_cheirality_rejected')
        elif not c1[k]:
            reason.append('homogeneous_denominator_near_zero')
        elif not c2[k]:
            reason.append('non_finite')
        elif not c3[k]:
            reason.append('non_positive_depth')
        elif not c4[k]:
            reason.append('parallax_below_%.2fdeg' % par_min)
        elif not c5[k]:
            reason.append('reprojection_error_above_%.1fpx' % REPROJ_MAX_PX)
        else:
            reason.append('kept')

    out = os.path.join(ROOT, outdir)
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, 'points_%s.csv' % tag)
    with open(fn, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row', 'csv_line', 'idx_a', 'idx_b', 'u1_orig', 'v1_orig', 'u2_orig', 'v2_orig',
                    'u1_undist', 'v1_undist', 'u2_undist', 'v2_undist', 'essential_inlier', 'pose_inlier',
                    'W', 'X', 'Y', 'Z', 'depth_cam1', 'depth_cam2', 'parallax_deg',
                    'proj1_u', 'proj1_v', 'proj2_u', 'proj2_v', 'reproj_err1_px', 'reproj_err2_px', 'kept', 'status'])
        for k in range(n):
            w.writerow([int(rows[k]), int(rows[k]) + 2, int(ia[k]), int(ib[k]),
                        '%.4f' % o1[k, 0], '%.4f' % o1[k, 1], '%.4f' % o2[k, 0], '%.4f' % o2[k, 1],
                        '%.4f' % u1[k, 0], '%.4f' % u1[k, 1], '%.4f' % u2[k, 0], '%.4f' % u2[k, 1],
                        int(ess_in[k]), int(pose_in[k]), '%.6e' % Wv[k],
                        '%.6f' % X1[k, 0], '%.6f' % X1[k, 1], '%.6f' % X1[k, 2],
                        '%.6f' % depth1[k], '%.6f' % depth2[k], '%.4f' % par[k],
                        '%.4f' % pr1[k, 0], '%.4f' % pr1[k, 1], '%.4f' % pr2[k, 0], '%.4f' % pr2[k, 1],
                        '%.4f' % e1[k], '%.4f' % e2[k], int(kept[k]), reason[k]])
    from collections import Counter
    cnt = Counter(reason)
    finite_pose = c2
    res = dict(pair=name, frame_2=int(z['frame_2']), parallax_min_deg=par_min, reproj_max_px=REPROJ_MAX_PX, w_eps=W_EPS,
               matches=n,
               after_essential_ransac=int(ess_in.sum()),
               after_recoverpose=int(c0.sum()),
               after_homogeneous_denominator=int(c1.sum()),
               after_finite=int(c2.sum()),
               after_positive_depth_both=int(c3.sum()),
               after_parallax=int(c4.sum()),
               after_reprojection=int(c5.sum()),
               valid_points=int(kept.sum()),
               status_counts=dict(cnt),
               parallax_deg_finite_pose_inliers=stats(par[finite_pose]),
               parallax_deg_kept=stats(par[kept]),
               reproj_err1_px_positive_depth=stats(e1[c3]),
               reproj_err2_px_positive_depth=stats(e2[c3]),
               reproj_err1_px_kept=stats(e1[kept]),
               reproj_err2_px_kept=stats(e2[kept]),
               depth_cam1_kept_relative=stats(depth1[kept]),
               grid_cells_on_A_pose_inliers=grid_count(o1[c0]),
               grid_cells_on_A_kept=grid_count(o1[kept]),
               grid='%dx%d' % (GRID_X, GRID_Y),
               kept_rows=[int(r) for r in rows[kept]],
               camera2_center_in_cam1=C2.tolist())
    # 分布图：A 图上 pose 内点（灰）与保留点（按深度着色）
    img = cv2.imread(os.path.join(ROOT, 'inputs', 'week4', 'frames', 'frame_0162.png'))
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.scatter(o1[c0 & ~kept, 0], o1[c0 & ~kept, 1], s=8, c='lightgray', label='pose inlier, rejected (%d)' % int((c0 & ~kept).sum()))
    if kept.any():
        sc = ax.scatter(o1[kept, 0], o1[kept, 1], s=12, c=depth1[kept], cmap='viridis', label='kept (%d)' % int(kept.sum()))
        plt.colorbar(sc, ax=ax, fraction=0.046, label='depth in cam1 (relative scale)')
    for gx in range(1, GRID_X):
        ax.axvline(gx * 640 / GRID_X, color='w', lw=0.4, alpha=0.6)
    for gy in range(1, GRID_Y):
        ax.axhline(gy * 480 / GRID_Y, color='w', lw=0.4, alpha=0.6)
    ax.set_xlim(0, 640); ax.set_ylim(480, 0)
    ax.set_title('%s on image A: kept %d, cells %d/48, parallax min %.2f deg' % (name, int(kept.sum()), res['grid_cells_on_A_kept'], par_min))
    ax.legend(loc='lower right', fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'distribution_%s.png' % tag))
    plt.close(fig)
    np.savez(os.path.join(out, 'points_%s.npz' % tag), X1=X1, kept=kept, finite_before_filter=c2, pose_inlier=c0,
             positive_depth=c3, row=rows, idx_a=ia, idx_b=ib, R=R, t=t, C2=C2, depth1=depth1, parallax=par)
    return res

def main():
    outdir = sys.argv[1]
    par_min = float(sys.argv[2])
    print('OpenCV', cv2.__version__, 'numpy', np.__version__)
    print('output dir:', outdir, ' parallax lower bound: %.2f deg; reprojection max: %.1f px per image; |W| > %g' % (par_min, REPROJ_MAX_PX, W_EPS))
    allres = {}
    for name, tag in GROUPS:
        r = run_group(name, tag, outdir, par_min)
        allres[name] = r
        print('[%s] matches %d -> E inliers %d -> pose inliers %d -> |W| ok %d -> finite %d -> positive depth %d -> parallax>=%.2f %d -> reproj<=%.1f %d' %
              (name, r['matches'], r['after_essential_ransac'], r['after_recoverpose'], r['after_homogeneous_denominator'],
               r['after_finite'], r['after_positive_depth_both'], par_min, r['after_parallax'], REPROJ_MAX_PX, r['after_reprojection']))
        print('   status counts:', r['status_counts'])
        print('   parallax finite pose inliers:', r['parallax_deg_finite_pose_inliers'])
        print('   parallax kept:', r['parallax_deg_kept'])
        print('   reproj err img1 positive-depth:', r['reproj_err1_px_positive_depth'])
        print('   reproj err img2 positive-depth:', r['reproj_err2_px_positive_depth'])
        print('   depth cam1 kept (relative):', r['depth_cam1_kept_relative'])
        print('   grid on A: pose inliers %d/48, kept %d/48' % (r['grid_cells_on_A_pose_inliers'], r['grid_cells_on_A_kept']))
    with open(os.path.join(ROOT, outdir, 'triangulation_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(allres, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()
