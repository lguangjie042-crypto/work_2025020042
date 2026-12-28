#!/usr/bin/env python3
# Week5 任务2：逐表核对标定与索引，去畸变后分别估计本质矩阵并恢复相对位姿，保存两阶段掩码。
import os, csv, json, hashlib, platform
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, 'inputs', 'week4')
RES = os.path.join(ROOT, 'results', 'task2')
RANSAC_THRESH_PX = 1.0     # findEssentialMat 阈值，单位：去畸变像素（与传入的像素坐标一致）
RANSAC_PROB = 0.999
SEED = 0

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def frame_meta():
    man = json.load(open(os.path.join(IN, 'frames.json')))
    sup = json.load(open(os.path.join(ROOT, 'code', 'supplement_manifest_d.json')))
    meta = {}
    for lab in 'ABC':
        f = man['frames'][lab]
        meta[f['frame_index']] = dict(label=lab, frame_index=f['frame_index'], stamp_ns=f['stamp_ns'],
            camera_info_stamp_ns=f['camera_info_stamp_ns'], frame_id=f['frame_id'], camera_info_frame_id=f['camera_info_frame_id'],
            width=f['width'], height=f['height'], K=f['K'], D=f['D'], distortion_model=f['distortion_model'],
            image=os.path.join(IN, 'frames', 'frame_%04d.png' % f['frame_index']), image_sha256=f['image_sha256'],
            source='inputs/week4/frames.json')
    d = sup['D']
    meta[d['frame_index']] = dict(label='D', frame_index=d['frame_index'], stamp_ns=d['stamp_ns'],
        camera_info_stamp_ns=d['camera_info_stamp_ns'], frame_id=d['frame_id'], camera_info_frame_id=d['camera_info_frame_id'],
        width=d['width'], height=d['height'], K=d['K'], D=d['D_coeffs'], distortion_model=d['distortion_model'],
        image=os.path.join(ROOT, d['image_path']), image_sha256=d['image_sha256'], source='code/supplement_manifest_d.json')
    return meta

def features():
    z = np.load(os.path.join(IN, 'orb_features_abc.npz'))
    zd = np.load(os.path.join(ROOT, 'code', 'orb_features_d.npz'))
    kp = {162: z['kp_A'], 174: z['kp_B'], 199: z['kp_C'], int(zd['frame_index_D']): zd['kp_D']}
    ds = {162: z['desc_A'], 174: z['desc_B'], 199: z['desc_C'], int(zd['frame_index_D']): zd['desc_D']}
    return kp, ds

GROUPS = [
    ('A-B', 174, os.path.join(IN, 'match_pairs_ab.csv'), 'inputs/week4/match_pairs_ab.csv'),
    ('A-D', None, os.path.join(ROOT, 'code', 'match_pairs_ad.csv'), 'code/match_pairs_ad.csv'),
    ('A-C', 199, os.path.join(IN, 'match_pairs.csv'), 'inputs/week4/match_pairs.csv'),
]

def main():
    os.makedirs(RES, exist_ok=True)
    meta = frame_meta()
    kp, ds = features()
    d_index = [k for k, v in meta.items() if v['label'] == 'D'][0]
    print('OpenCV', cv2.__version__, 'numpy', np.__version__, 'python', platform.python_version())
    print('D frame index:', d_index)
    checks = {}
    summary = {}
    for name, f2, path, rel in GROUPS:
        if f2 is None:
            f2 = d_index
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        probs = []
        rec = {'table': rel, 'rows': len(rows), 'columns': list(rows[0].keys())}
        paths_a = sorted(set(r['image_a'] for r in rows)); paths_b = sorted(set(r['image_b'] for r in rows))
        rec['image_a_paths_in_table'] = paths_a; rec['image_b_paths_in_table'] = paths_b
        def idx_from_path(p):
            base = os.path.basename(p)
            return int(base.replace('frame_', '').replace('.png', ''))
        fa = sorted(set(idx_from_path(p) for p in paths_a)); fb = sorted(set(idx_from_path(p) for p in paths_b))
        rec['frame_index_from_image_a'] = fa; rec['frame_index_from_image_b'] = fb
        if fa != [162]:
            probs.append('image_a 不是 162: %s' % fa)
        if fb != [f2]:
            probs.append('image_b 不是 %d: %s' % (f2, fb))
        rec['idx_b_corresponds_to_frame'] = fb[0] if len(fb) == 1 else fb
        # 路径解析：Week4 表里的 code/frames/... 对应 Week5 的 inputs/week4/frames/；D 表写的是 Week5 内路径
        resolved = {}
        for p in paths_a + paths_b:
            cand = [os.path.join(ROOT, p), os.path.join(IN, 'frames', os.path.basename(p))]
            hit = [c for c in cand if os.path.isfile(c)]
            resolved[p] = os.path.relpath(hit[0], ROOT) if hit else None
            if not hit:
                probs.append('图像路径找不到: %s' % p)
        rec['resolved_paths'] = resolved
        for fi in (162, f2):
            mm = meta[fi]
            img = cv2.imread(mm['image'])
            info = dict(label=mm['label'], frame_index=fi, stamp_ns=mm['stamp_ns'], camera_info_stamp_ns=mm['camera_info_stamp_ns'],
                        stamp_equal=(mm['stamp_ns'] == mm['camera_info_stamp_ns']),
                        frame_id=mm['frame_id'], camera_info_frame_id=mm['camera_info_frame_id'],
                        frame_id_equal=(mm['frame_id'] == mm['camera_info_frame_id']),
                        manifest_size=[mm['width'], mm['height']], image_size=[img.shape[1], img.shape[0]],
                        image_sha256_now=sha256(mm['image']), image_sha256_manifest=mm['image_sha256'],
                        fx=mm['K'][0], fy=mm['K'][4], cx=mm['K'][2], cy=mm['K'][5],
                        distortion_model=mm['distortion_model'], D=mm['D'], source=mm['source'])
            info['sha_equal'] = info['image_sha256_now'] == info['image_sha256_manifest']
            info['size_equal'] = info['manifest_size'] == info['image_size']
            rec['frame_%d' % fi] = info
            for k in ('stamp_equal', 'frame_id_equal', 'sha_equal', 'size_equal'):
                if not info[k]:
                    probs.append('frame %d %s 不一致' % (fi, k))
        ma, mb = meta[162], meta[f2]
        rec['K_equal_between_ends'] = ma['K'] == mb['K']
        rec['D_equal_between_ends'] = ma['D'] == mb['D']
        rec['model_equal_between_ends'] = ma['distortion_model'] == mb['distortion_model']
        rec['size_equal_between_ends'] = [ma['width'], ma['height']] == [mb['width'], mb['height']]
        for k in ('K_equal_between_ends', 'D_equal_between_ends', 'model_equal_between_ends', 'size_equal_between_ends'):
            if not rec[k]:
                probs.append(k)
        # 索引回查
        ia = np.array([int(r['idx_a']) for r in rows]); ib = np.array([int(r['idx_b']) for r in rows])
        rec['idx_a_range'] = [int(ia.min()), int(ia.max())]; rec['idx_a_feature_rows'] = int(len(kp[162]))
        rec['idx_b_range'] = [int(ib.min()), int(ib.max())]; rec['idx_b_feature_rows'] = int(len(kp[f2]))
        if ia.min() < 0 or ia.max() >= len(kp[162]):
            probs.append('idx_a 越界')
        if ib.min() < 0 or ib.max() >= len(kp[f2]):
            probs.append('idx_b 越界')
        rec['idx_a_unique'] = len(set(ia.tolist())) == len(ia)
        rec['idx_b_unique'] = len(set(ib.tolist())) == len(ib)
        tab_a = np.array([[float(r['u_a']), float(r['v_a'])] for r in rows])
        tab_b = np.array([[float(r['u_b']), float(r['v_b'])] for r in rows])
        da_ = np.abs(tab_a - kp[162][ia]).max(); db_ = np.abs(tab_b - kp[f2][ib]).max()
        rec['max_pixel_diff_table_vs_feature_lookup_a'] = float(da_)
        rec['max_pixel_diff_table_vs_feature_lookup_b'] = float(db_)
        if da_ > 1e-3 or db_ > 1e-3:
            probs.append('表内像素与按特征编号回查的像素不一致')
        # 描述子汉明距离复核
        ham = np.array([int(r['hamming']) for r in rows])
        ham2 = np.unpackbits(np.bitwise_xor(ds[162][ia], ds[f2][ib]), axis=1).sum(axis=1)
        rec['hamming_column_matches_descriptors'] = bool(np.all(ham == ham2))
        if not rec['hamming_column_matches_descriptors']:
            probs.append('hamming 列与描述子不一致')
        rec['problems'] = probs
        rec['usable'] = len(probs) == 0
        checks[name] = rec
        print('[%s] table=%s rows=%d image_b=%s -> idx_b 对应帧 %s; idx_a %s/%d idx_b %s/%d; pixel diff %.5f/%.5f; problems=%s' %
              (name, rel, len(rows), paths_b, rec['idx_b_corresponds_to_frame'], rec['idx_a_range'], len(kp[162]),
               rec['idx_b_range'], len(kp[f2]), da_, db_, probs))
        for fi in (162, f2):
            i_ = rec['frame_%d' % fi]
            print('   frame %d(%s): stamp %d camera_info stamp %d equal=%s frame_id %s/%s size %s fx=%.4f fy=%.4f cx=%.4f cy=%.4f model=%s D=%s sha_equal=%s' %
                  (fi, i_['label'], i_['stamp_ns'], i_['camera_info_stamp_ns'], i_['stamp_equal'], i_['frame_id'], i_['camera_info_frame_id'],
                   i_['image_size'], i_['fx'], i_['fy'], i_['cx'], i_['cy'], i_['distortion_model'], i_['D'], i_['sha_equal']))

        if not rec['usable']:
            summary[name] = {'status': 'stopped', 'reason': probs}
            continue

        # ---- 去畸变到同一约定：输出仍为像素坐标（P=K），畸变系数全 0 时结果与输入相同 ----
        K1 = np.array(ma['K'], float).reshape(3, 3); K2 = np.array(mb['K'], float).reshape(3, 3)
        D1 = np.array(ma['D'], float); D2 = np.array(mb['D'], float)
        p1 = kp[162][ia].astype(np.float64); p2 = kp[f2][ib].astype(np.float64)
        u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), K1, D1, P=K1).reshape(-1, 2)
        u2 = cv2.undistortPoints(p2.reshape(-1, 1, 2), K2, D2, P=K2).reshape(-1, 2)
        und_shift = float(max(np.abs(u1 - p1).max(), np.abs(u2 - p2).max()))

        cv2.setRNGSeed(SEED)
        E, maskE = cv2.findEssentialMat(u1, u2, K1, method=cv2.RANSAC, prob=RANSAC_PROB, threshold=RANSAC_THRESH_PX)
        if E is None or E.shape != (3, 3):
            summary[name] = {'status': 'failed', 'stage': 'findEssentialMat', 'reason': 'E is None or shape %s' % (None if E is None else E.shape)}
            print('[%s] findEssentialMat failed' % name)
            continue
        maskE = maskE.ravel().astype(np.uint8)
        mask_in = maskE.copy()
        n_in, R, t, maskP = cv2.recoverPose(E, u1, u2, K1, mask=mask_in.copy())
        maskP = maskP.ravel()
        # recoverPose 返回的 mask 在 E 内点基础上再去掉不满足正深度的点；统一成逐行标记
        pose_inlier = (maskP > 0)
        t = t.ravel()
        RtR = R.T @ R
        orth_err = float(np.abs(RtR - np.eye(3)).max())
        detR = float(np.linalg.det(R))
        tnorm = float(np.linalg.norm(t))
        C2 = -R.T @ t
        # 本质矩阵性质：两个相等奇异值，一个 0
        sv = np.linalg.svd(E, compute_uv=False)
        # 对极约束 Sampson 距离（去畸变像素）
        F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
        x1 = np.hstack([u1, np.ones((len(u1), 1))]); x2 = np.hstack([u2, np.ones((len(u2), 1))])
        l2 = (F @ x1.T).T
        denom = np.hypot(l2[:, 0], l2[:, 1])
        dist2 = np.abs((l2 * x2).sum(axis=1)) / np.where(denom < 1e-12, np.nan, denom)
        l1 = (F.T @ x2.T).T
        den1 = np.hypot(l1[:, 0], l1[:, 1])
        dist1 = np.abs((l1 * x1).sum(axis=1)) / np.where(den1 < 1e-12, np.nan, den1)

        np.savez(os.path.join(RES, 'pose_%s.npz' % name.replace('-', '_').lower()),
                 E=E, F=F, R=R, t=t, K1=K1, K2=K2, mask_essential=maskE, mask_recoverpose=pose_inlier.astype(np.uint8),
                 row=np.arange(len(rows)), idx_a=ia, idx_b=ib, pts1_undist=u1, pts2_undist=u2, pts1_orig=p1, pts2_orig=p2,
                 frame_a=162, frame_2=f2)
        with open(os.path.join(RES, 'inlier_flags_%s.csv' % name.replace('-', '_').lower()), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['row', 'csv_line', 'idx_a', 'idx_b', 'u1_undist', 'v1_undist', 'u2_undist', 'v2_undist',
                        'essential_ransac_inlier', 'recoverpose_inlier', 'epipolar_dist_img2_px', 'epipolar_dist_img1_px'])
            for k in range(len(rows)):
                w.writerow([k, k + 2, int(ia[k]), int(ib[k]), '%.4f' % u1[k, 0], '%.4f' % u1[k, 1], '%.4f' % u2[k, 0], '%.4f' % u2[k, 1],
                            int(maskE[k] > 0), int(pose_inlier[k]), '%.4f' % dist2[k], '%.4f' % dist1[k]])
        s = dict(status='ok', frame_a=162, frame_2=f2, matches=len(rows),
                 undistort_max_shift_px=und_shift,
                 E=E.tolist(), F=F.tolist(), R=R.tolist(), t=t.tolist(),
                 essential_singular_values=sv.tolist(),
                 essential_ransac_inliers=int((maskE > 0).sum()),
                 recoverpose_inliers=int(pose_inlier.sum()), recoverpose_return=int(n_in),
                 removed_by_cheirality=int(((maskE > 0) & ~pose_inlier).sum()),
                 rotation_orthogonality_max_abs_RtR_minus_I=orth_err, det_R=detR, translation_direction_norm=tnorm,
                 camera2_center_in_cam1=C2.tolist(),
                 epipolar_dist_img2_median_all=float(np.nanmedian(dist2)),
                 epipolar_dist_img2_median_pose_inliers=float(np.nanmedian(dist2[pose_inlier])),
                 epipolar_dist_img2_max_pose_inliers=float(np.nanmax(dist2[pose_inlier])),
                 ransac_threshold_px=RANSAC_THRESH_PX, ransac_prob=RANSAC_PROB, seed=SEED)
        summary[name] = s
        print('[%s] undistort max shift %.6f px; E ransac inliers %d/%d; recoverPose inliers %d (removed by cheirality %d)' %
              (name, und_shift, s['essential_ransac_inliers'], len(rows), s['recoverpose_inliers'], s['removed_by_cheirality']))
        print('   E=', np.array2string(E, precision=6, suppress_small=False).replace('\n', ' '))
        print('   E singular values', np.round(sv, 6).tolist())
        print('   R=', np.array2string(R, precision=6).replace('\n', ' '))
        print('   t=', np.round(t, 6).tolist(), ' |t|=%.6f  max|R^T R - I|=%.3e  det(R)=%.9f' % (tnorm, orth_err, detR))
        print('   second camera center in first camera frame (-R^T t)=', np.round(C2, 6).tolist())
        print('   epipolar dist img2: median all %.4f px, median pose-inliers %.4f px, max pose-inliers %.4f px' %
              (s['epipolar_dist_img2_median_all'], s['epipolar_dist_img2_median_pose_inliers'], s['epipolar_dist_img2_max_pose_inliers']))

    with open(os.path.join(RES, 'calibration_check.json'), 'w', encoding='utf-8') as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, 'pose_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print('wrote results/task2/calibration_check.json and pose_summary.json')

if __name__ == '__main__':
    main()
