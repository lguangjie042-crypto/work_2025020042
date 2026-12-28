#!/usr/bin/env python3
# Week5 任务4：把选中图对 A-C 的保留点写成可读回的地图和观测索引。
import os, sys, csv, json, hashlib, shutil
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = os.path.join(ROOT, 'map')
TAG = 'a_c'
SRC = os.path.join(ROOT, 'results', 'task3', 'parallax_before')

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def main():
    os.makedirs(MAP, exist_ok=True)
    os.makedirs(os.path.join(MAP, 'images'), exist_ok=True)
    os.makedirs(os.path.join(MAP, 'features'), exist_ok=True)
    man = json.load(open(os.path.join(ROOT, 'inputs', 'week4', 'frames.json')))
    pose = np.load(os.path.join(ROOT, 'results', 'task2', 'pose_%s.npz' % TAG))
    pts = np.load(os.path.join(ROOT, SRC, 'points_%s.npz' % TAG))
    tab = list(csv.DictReader(open(os.path.join(ROOT, SRC, 'points_%s.csv' % TAG))))
    z = np.load(os.path.join(ROOT, 'inputs', 'week4', 'orb_features_abc.npz'))
    desc = {162: z['desc_A'], 199: z['desc_C']}
    kp = {162: z['kp_A'], 199: z['kp_C']}
    frame2 = int(pose['frame_2'])
    assert frame2 == 199

    # 地图内保存同次提取的描述子副本，读取时不依赖 Week4 目录
    np.savez(os.path.join(MAP, 'features', 'descriptors.npz'),
             frame_162=z['desc_A'], frame_199=z['desc_C'], kp_162=z['kp_A'], kp_199=z['kp_C'])
    for fi, src in ((162, 'inputs/week4/frames/frame_0162.png'), (199, 'inputs/week4/frames/frame_0199.png')):
        shutil.copy2(os.path.join(ROOT, src), os.path.join(MAP, 'images', 'frame_%04d.png' % fi))

    kept = [r for r in tab if r['kept'] == '1']
    ids, xyz, quality = [], [], []
    obs = []   # one record per observation: point_id, frame_index, feature_index, u, v
    for pid, r in enumerate(kept):
        ids.append(pid)
        xyz.append([float(r['X']), float(r['Y']), float(r['Z'])])
        quality.append([float(r['parallax_deg']), float(r['reproj_err1_px']), float(r['reproj_err2_px']),
                        float(r['depth_cam1']), float(r['depth_cam2']), int(r['row'])])
        obs.append([pid, 162, int(r['idx_a']), float(r['u1_orig']), float(r['v1_orig'])])
        obs.append([pid, 199, int(r['idx_b']), float(r['u2_orig']), float(r['v2_orig'])])
    ids = np.array(ids, np.int64); xyz = np.array(xyz, float); quality = np.array(quality, float)
    obs = np.array(obs, float)
    np.savez(os.path.join(MAP, 'map_points.npz'), point_id=ids, xyz=xyz,
             quality=quality,
             quality_columns=np.array(['parallax_deg', 'reproj_err1_px', 'reproj_err2_px', 'depth_cam1', 'depth_cam2', 'source_row']))
    np.savez(os.path.join(MAP, 'observations.npz'),
             point_id=obs[:, 0].astype(np.int64), frame_index=obs[:, 1].astype(np.int64),
             feature_index=obs[:, 2].astype(np.int64), uv=obs[:, 3:5])

    fa, fc = man['frames']['A'], man['frames']['C']
    meta = {
        'map_name': 'week5_initial_sparse_map',
        'selected_pair': 'A-C',
        'keyframes': [
            {'label': 'A', 'frame_index': 162, 'stamp_ns': fa['stamp_ns'], 'image': 'images/frame_0162.png',
             'image_sha256': sha256(os.path.join(MAP, 'images', 'frame_0162.png')),
             'width': fa['width'], 'height': fa['height'], 'frame_id': fa['frame_id'],
             'K': fa['K'], 'D': fa['D'], 'distortion_model': fa['distortion_model'],
             'descriptor_array': 'features/descriptors.npz:frame_162', 'descriptor_rows': int(len(desc[162])),
             'pose_in_reference': 'identity (reference camera)'},
            {'label': 'C', 'frame_index': 199, 'stamp_ns': fc['stamp_ns'], 'image': 'images/frame_0199.png',
             'image_sha256': sha256(os.path.join(MAP, 'images', 'frame_0199.png')),
             'width': fc['width'], 'height': fc['height'], 'frame_id': fc['frame_id'],
             'K': fc['K'], 'D': fc['D'], 'distortion_model': fc['distortion_model'],
             'descriptor_array': 'features/descriptors.npz:frame_199', 'descriptor_rows': int(len(desc[199])),
             'R_cam2_from_cam1': pose['R'].tolist(), 't_cam2_from_cam1': pose['t'].ravel().tolist(),
             'camera_center_in_reference': (-pose['R'].T @ pose['t'].ravel()).tolist()},
        ],
        'reference_frame': 'camera A (frame 162)',
        'pose_direction': 'X_2 = R X_1 + t, X_1 in camera A frame, X_2 in camera C frame; second camera center in camera A frame = -R^T t',
        'scale_convention': 'monocular relative scale: ||t|| = 1, coordinates are not meters',
        'coordinate_convention': 'observations compared in undistorted pixel coordinates; stored uv are original pixels; D is all zero so they coincide',
        'filters': {'essential_ransac_threshold_px': 1.0, 'parallax_min_deg': 1.0, 'reprojection_max_px_per_image': 2.0, 'homogeneous_denominator_min_abs': 1e-6},
        'files': {
            'map_points.npz': 'point_id (N,), xyz (N,3), quality (N,6)',
            'observations.npz': 'one row per observation: point_id, frame_index, feature_index, uv',
            'features/descriptors.npz': 'descriptor rows of the same Week4 extraction, indexed by feature_index',
        },
        'correspondence_rule': [
            'map_points.point_id[i] 对应 xyz[i] 和 quality[i]',
            'observations 中 point_id 等于某地图点编号的行是该点的观测；合格地图点必须恰有 frame 162 和 frame 199 各一条',
            'feature_index 是该帧描述子数组的行号，也是关键点数组的行号',
            '描述子字节 = features/descriptors.npz 中 frame_<frame_index>[feature_index]',
            'source_row 是 match_pairs.csv 的数据行号（从 0 开始），CSV 文件行号 = source_row + 2',
        ],
        'num_points': int(len(ids)),
        'num_observations': int(len(obs)),
        'source_results': 'results/task3/parallax_before/points_a_c.csv',
    }
    with open(os.path.join(MAP, 'map_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('wrote map with %d points and %d observations' % (len(ids), len(obs)))
    print('descriptor rows: frame162 %d, frame199 %d' % (len(desc[162]), len(desc[199])))

if __name__ == '__main__':
    main()
