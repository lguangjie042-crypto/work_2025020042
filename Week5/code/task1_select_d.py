#!/usr/bin/env python3
# Week5 任务1：保留 A(162)/B(174)/C(199)，从同一录包新建 D，复用 A 的原特征，
# 用与 Week4 相同的 ORB 参数和双向互选规则生成 A-D 匹配表，并生成三组候选对照表。
import os, sys, csv, json, hashlib, platform
import numpy as np
import cv2
import rosbag

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = os.path.join(ROOT, 'inputs', 'week4')
BAG = os.path.join(ROOT, 'data', 'project1_camera_loop.bag')
IMG_TOPIC = '/ascamera_hp60c_ln_1/rgb/image0'
INFO_TOPIC = '/ascamera_hp60c_ln_1/rgb/camera_info'
D_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 186
GRID_X, GRID_Y = 8, 6          # A 图 640x480 划分为 8 列 x 6 行，每格 80x80 像素
FRAMES_DIR = os.path.join(ROOT, 'code', 'frames')
RES = os.path.join(ROOT, 'results', 'task1')

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def msg_to_bgr(m):
    if m.encoding != 'bgr8':
        raise RuntimeError('unexpected encoding %s' % m.encoding)
    arr = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)
    return arr[:, :m.width * 3].reshape(m.height, m.width, 3).copy()

def hamming_matrix(da, db):
    x = np.bitwise_xor(da[:, None, :], db[None, :, :])
    return np.unpackbits(x, axis=2).sum(axis=2).astype(np.int32)

def match(da, db):
    Dm = hamming_matrix(da, db)
    fwd = np.argmin(Dm, axis=1)      # 并列时取最小编号
    bwd = np.argmin(Dm.T, axis=1)
    rows = []
    for i in range(len(da)):
        j = int(fwd[i]); back = int(bwd[j])
        rows.append(dict(idx_a=i, idx_b=j, back_idx_a=back, hamming=int(Dm[i, j]), kept=(back == i)))
    return Dm, rows

def grid_cells(pts, w, h):
    cells = set()
    for u, v in pts:
        cx = min(max(int(u / w * GRID_X), 0), GRID_X - 1)
        cy = min(max(int(v / h * GRID_Y), 0), GRID_Y - 1)
        cells.add((cx, cy))
    return cells

def read_table(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    man4 = json.load(open(os.path.join(IN, 'frames.json')))
    digest = sha256(BAG)
    print('bag:', BAG)
    print('sha256:', digest, 'same_as_week4_frames_json:', digest == man4['bag_sha256'])

    # ---- 新建 D：从录包按序号取帧，按 header.stamp 精确配对 camera_info ----
    bag = rosbag.Bag(BAG)
    images, infos = [], {}
    for topic, msg, t in bag.read_messages(topics=[IMG_TOPIC, INFO_TOPIC]):
        if topic == IMG_TOPIC:
            images.append(msg)
        else:
            infos[msg.header.stamp.to_nsec()] = msg
    bag.close()
    print('image0 count:', len(images))
    m = images[D_INDEX]
    stamp = m.header.stamp.to_nsec()
    if stamp not in infos:
        raise RuntimeError('D frame %d has no camera_info with same stamp' % D_INDEX)
    ci = infos[stamp]
    bgr = msg_to_bgr(m)
    png_rel = 'code/frames/frame_%04d.png' % D_INDEX
    png_path = os.path.join(ROOT, png_rel)
    cv2.imwrite(png_path, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    lossless = bool(np.array_equal(cv2.imread(png_path), bgr))

    orb = cv2.ORB_create(nfeatures=1000, WTA_K=2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kps, desc = orb.detectAndCompute(gray, None)
    ptsD = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    npzD = dict(kp_D=ptsD, desc_D=desc,
                size_D=np.array([k.size for k in kps], np.float32),
                angle_D=np.array([k.angle for k in kps], np.float32),
                response_D=np.array([k.response for k in kps], np.float32),
                octave_D=np.array([k.octave for k in kps], np.int32),
                frame_index_D=np.array(D_INDEX))
    np.savez(os.path.join(ROOT, 'code', 'orb_features_d.npz'), **npzD)
    drawn = cv2.drawKeypoints(bgr, kps, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
    for k in kps:
        cv2.circle(drawn, (int(round(k.pt[0])), int(round(k.pt[1]))), 2, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(ROOT, 'imgs', 'frame_%04d_D_keypoints.png' % D_INDEX), drawn)

    z = np.load(os.path.join(IN, 'orb_features_abc.npz'))
    kpA, dA = z['kp_A'], z['desc_A']
    # 复核：用同一参数重新提取 A，确认与 Week4 保存的 A 特征逐字节一致
    imgA = cv2.imread(os.path.join(IN, 'frames', 'frame_0162.png'))
    kA2, dA2 = orb.detectAndCompute(cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY), None)
    ptsA2 = np.array([k.pt for k in kA2], np.float32).reshape(-1, 2)
    print('A re-extraction identical to week4 npz:', bool(np.array_equal(ptsA2, kpA) and np.array_equal(dA2, dA)),
          'count', len(kA2), len(kpA))

    supp = {
        'purpose': 'Week5 任务1 补充清单：只新建 D，A/B/C 沿用 Week4 同一次运行的结果',
        'bag_file': os.path.basename(BAG), 'bag_sha256': digest,
        'image_topic': IMG_TOPIC, 'camera_info_topic': INFO_TOPIC,
        'pairing': 'header.stamp exact match',
        'software': {'python': platform.python_version(), 'opencv': cv2.__version__, 'numpy': np.__version__},
        'orb_params': {'nfeatures': orb.getMaxFeatures(), 'scaleFactor': orb.getScaleFactor(), 'nlevels': orb.getNLevels(),
                       'edgeThreshold': orb.getEdgeThreshold(), 'firstLevel': orb.getFirstLevel(), 'WTA_K': orb.getWTA_K(),
                       'scoreType': orb.getScoreType(), 'patchSize': orb.getPatchSize(), 'fastThreshold': orb.getFastThreshold()},
        'week4_orb_params': man4['orb_params'],
        'matching_rule': 'Hamming via numpy xor+unpackbits; nearest by argmin (tie -> smaller index); keep bidirectional consistency only',
        'reused_week4_inputs': {},
        'D': {
            'frame_index': D_INDEX, 'header_seq': m.header.seq,
            'image_path': png_rel, 'image_sha256': sha256(png_path), 'png_lossless_verified': lossless,
            'keypoints_image_path': 'imgs/frame_%04d_D_keypoints.png' % D_INDEX,
            'stamp_ns': stamp, 'width': m.width, 'height': m.height, 'encoding': m.encoding,
            'frame_id': m.header.frame_id, 'camera_info_frame_id': ci.header.frame_id,
            'camera_info_stamp_ns': ci.header.stamp.to_nsec(),
            'K': list(ci.K), 'D_coeffs': list(ci.D), 'distortion_model': ci.distortion_model,
            'num_keypoints': len(kps), 'descriptor_shape': list(desc.shape), 'descriptor_dtype': str(desc.dtype),
            'features_npz': 'code/orb_features_d.npz',
        },
    }
    for rel in ['frames.json', 'orb_features_abc.npz', 'match_pairs.csv', 'match_pairs_ab.csv',
                'frames/frame_0162.png', 'frames/frame_0174.png', 'frames/frame_0199.png']:
        supp['reused_week4_inputs'][rel] = {'week5_copy': 'inputs/week4/' + rel, 'sha256': sha256(os.path.join(IN, rel))}
    supp['orb_params_equal_week4'] = all(abs(float(supp['orb_params'][k]) - float(man4['orb_params'][k])) < 1e-6 for k in man4['orb_params'])
    print('orb params equal week4:', supp['orb_params_equal_week4'])

    # ---- A-D 匹配 ----
    Dm, rows = match(dA, desc)
    kept = [r for r in rows if r['kept']]
    with open(os.path.join(ROOT, 'code', 'candidates_ad.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['idx_a', 'idx_b', 'back_idx_a', 'hamming', 'kept']); w.writeheader(); w.writerows(rows)
    ad_path = os.path.join(ROOT, 'code', 'match_pairs_ad.csv')
    with open(ad_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image_a', 'image_b', 'idx_a', 'idx_b', 'u_a', 'v_a', 'u_b', 'v_b', 'hamming'])
        w.writeheader()
        for r in kept:
            w.writerow(dict(image_a='inputs/week4/frames/frame_0162.png', image_b=png_rel, idx_a=r['idx_a'], idx_b=r['idx_b'],
                            u_a='%.4f' % kpA[r['idx_a']][0], v_a='%.4f' % kpA[r['idx_a']][1],
                            u_b='%.4f' % ptsD[r['idx_b']][0], v_b='%.4f' % ptsD[r['idx_b']][1], hamming=r['hamming']))
    disp = np.array([np.hypot(*(ptsD[r['idx_b']] - kpA[r['idx_a']])) for r in kept])
    print('A-D frame %d: candidates=%d kept=%d rejected=%d disp_median=%.4f' % (D_INDEX, len(rows), len(kept), len(rows) - len(kept), np.median(disp)))
    supp['A_D_match'] = {'table': 'code/match_pairs_ad.csv', 'candidates_file': 'code/candidates_ad.csv',
                         'candidates': len(rows), 'kept': len(kept), 'displacement_median_px': float(np.median(disp))}

    # 匹配连线图
    imgD = bgr
    h, w_ = imgA.shape[:2]
    canvas = np.zeros((h, w_ * 2, 3), np.uint8); canvas[:, :w_] = imgA; canvas[:, w_:] = imgD
    for r in kept:
        pa = tuple(np.round(kpA[r['idx_a']]).astype(int)); pb = tuple(np.round(ptsD[r['idx_b']]).astype(int) + np.array([w_, 0]))
        cv2.line(canvas, pa, pb, (0, 255, 0), 1, cv2.LINE_AA); cv2.circle(canvas, pa, 2, (0, 255, 0), -1); cv2.circle(canvas, pb, 2, (0, 255, 0), -1)
    cv2.putText(canvas, 'A(162)-D(%d) bidirectional kept: %d' % (D_INDEX, len(kept)), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(ROOT, 'imgs', 'matches_ad_after.png'), canvas)

    with open(os.path.join(ROOT, 'code', 'supplement_manifest_d.json'), 'w', encoding='utf-8') as f:
        json.dump(supp, f, ensure_ascii=False, indent=2)

    # ---- 三组对照表 ----
    groups = [
        ('A-B', 174, os.path.join(IN, 'match_pairs_ab.csv'), z['kp_B'], 'inputs/week4/match_pairs_ab.csv'),
        ('A-D', D_INDEX, ad_path, ptsD, 'code/match_pairs_ad.csv'),
        ('A-C', 199, os.path.join(IN, 'match_pairs.csv'), z['kp_C'], 'inputs/week4/match_pairs.csv'),
    ]
    nfeat = {'A-B': len(z['kp_B']), 'A-D': len(ptsD), 'A-C': len(z['kp_C'])}
    out = []
    grid_imgs = []
    for name, fi, path, kp2, rel in groups:
        tb = read_table(path)
        ia = np.array([int(r['idx_a']) for r in tb]); ib = np.array([int(r['idx_b']) for r in tb])
        pa = kpA[ia]; pb = kp2[ib]
        # 表内像素与特征数组回查是否一致
        tab = np.array([[float(r['u_a']), float(r['v_a'])] for r in tb]); tb2 = np.array([[float(r['u_b']), float(r['v_b'])] for r in tb])
        pix_ok = bool(np.all(np.abs(tab - pa) < 1e-3) and np.all(np.abs(tb2 - pb) < 1e-3))
        d = np.hypot(*(pb - pa).T)
        cells = grid_cells(pa, w_, h)
        out.append(dict(pair=name, frame_a=162, frame_2=fi, features_a=len(kpA), features_2=nfeat[name],
                        mutual_matches=len(tb), displacement_median_px=round(float(np.median(d)), 4),
                        grid_cells_on_A=len(cells), grid='%dx%d' % (GRID_X, GRID_Y), table=rel,
                        table_pixels_match_features=pix_ok,
                        valid_3d_points='', final_choice=''))
        print('%s: frames 162-%d features %d/%d mutual=%d disp_median=%.4f grid_on_A=%d/%d pixels_ok=%s' %
              (name, fi, len(kpA), nfeat[name], len(tb), np.median(d), len(cells), GRID_X * GRID_Y, pix_ok))
        # 网格图
        vis = imgA.copy()
        for gx in range(1, GRID_X):
            cv2.line(vis, (gx * w_ // GRID_X, 0), (gx * w_ // GRID_X, h), (200, 200, 200), 1)
        for gy in range(1, GRID_Y):
            cv2.line(vis, (0, gy * h // GRID_Y), (w_, gy * h // GRID_Y), (200, 200, 200), 1)
        for (cx, cy) in cells:
            cv2.rectangle(vis, (cx * w_ // GRID_X + 2, cy * h // GRID_Y + 2), ((cx + 1) * w_ // GRID_X - 2, (cy + 1) * h // GRID_Y - 2), (0, 200, 255), 1)
        for p in pa:
            cv2.circle(vis, (int(round(p[0])), int(round(p[1]))), 2, (0, 0, 255), -1)
        cv2.putText(vis, '%s matched on A: %d pts, %d/%d cells' % (name, len(pa), len(cells), GRID_X * GRID_Y), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        grid_imgs.append(vis)
    cv2.imwrite(os.path.join(ROOT, 'imgs', 'task1_grid_coverage_A.png'), np.hstack(grid_imgs))
    with open(os.path.join(RES, 'candidates_table.csv'), 'w', newline='') as f:
        wcsv = csv.DictWriter(f, fieldnames=list(out[0].keys())); wcsv.writeheader(); wcsv.writerows(out)
    with open(os.path.join(RES, 'candidates_table.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('wrote results/task1/candidates_table.csv')

if __name__ == '__main__':
    main()
