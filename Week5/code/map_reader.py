#!/usr/bin/env python3
# Week5 任务4：地图读取入口。正常地图和两个异常副本都用这个入口检查。
# 用法：python3 code/map_reader.py <地图目录> [--trace 点号]
import os, sys, json
import numpy as np

class MapError(Exception):
    def __init__(self, point_id, field, message):
        super().__init__(message)
        self.point_id = point_id
        self.field = field
        self.message = message

def load_map(map_dir):
    meta = json.load(open(os.path.join(map_dir, 'map_meta.json')))
    pts = np.load(os.path.join(map_dir, 'map_points.npz'))
    obs = np.load(os.path.join(map_dir, 'observations.npz'))
    feat = np.load(os.path.join(map_dir, 'features', 'descriptors.npz'))
    return meta, pts, obs, feat

def validate_map(map_dir):
    meta, pts, obs, feat = load_map(map_dir)
    ids = pts['point_id']
    errors = []
    # 重复编号
    uniq, counts = np.unique(ids, return_counts=True)
    for u, c in zip(uniq, counts):
        if c > 1:
            errors.append(dict(point_id=int(u), field='map_points.point_id', error='duplicate_id', count=int(c)))
    if len(pts['xyz']) != len(ids):
        errors.append(dict(point_id=None, field='map_points.xyz', error='length_mismatch'))
    frames = [kf['frame_index'] for kf in meta['keyframes']]
    desc_rows = {kf['frame_index']: int(feat['frame_%d' % kf['frame_index']].shape[0]) for kf in meta['keyframes']}
    kp_rows = {kf['frame_index']: int(feat['kp_%d' % kf['frame_index']].shape[0]) for kf in meta['keyframes']}
    idset = set(int(i) for i in ids)
    for j in range(len(obs['point_id'])):
        pid = int(obs['point_id'][j]); fi = int(obs['frame_index'][j]); idx = int(obs['feature_index'][j])
        if pid not in idset:
            errors.append(dict(point_id=pid, field='observations.point_id', error='observation_of_unknown_point'))
        if fi not in desc_rows:
            errors.append(dict(point_id=pid, field='observations.frame_index', error='unknown_frame', value=fi))
            continue
        if idx < 0 or idx >= desc_rows[fi] or idx >= kp_rows[fi]:
            errors.append(dict(point_id=pid, field='observations.feature_index[frame %d]' % fi, error='feature_index_out_of_range',
                               value=idx, descriptor_rows=desc_rows[fi]))
    for pid in ids:
        pid = int(pid)
        m = obs['point_id'] == pid
        have = sorted(int(x) for x in obs['frame_index'][m])
        for fr in frames:
            c = have.count(fr)
            if c == 0:
                errors.append(dict(point_id=pid, field='observations[frame %d]' % fr, error='missing_observation'))
            elif c > 1:
                errors.append(dict(point_id=pid, field='observations[frame %d]' % fr, error='duplicate_observation', count=c))
    return errors

def get_point(map_dir, point_id):
    """按点号取得三维坐标和两端描述子。地图不通过检查时抛出 MapError。"""
    errors = validate_map(map_dir)
    if errors:
        e = errors[0]
        raise MapError(e['point_id'], e['field'], e['error'])
    meta, pts, obs, feat = load_map(map_dir)
    hit = np.where(pts['point_id'] == point_id)[0]
    if len(hit) == 0:
        raise MapError(point_id, 'map_points.point_id', 'point_not_found')
    i = int(hit[0])
    out = {'point_id': int(point_id), 'xyz': pts['xyz'][i].tolist(), 'observations': {}}
    for j in np.where(obs['point_id'] == point_id)[0]:
        fi = int(obs['frame_index'][j]); idx = int(obs['feature_index'][j])
        out['observations'][fi] = {'feature_index': idx, 'uv': obs['uv'][j].tolist(),
                                   'descriptor': feat['frame_%d' % fi][idx].copy()}
    return out

def main():
    map_dir = sys.argv[1]
    errors = validate_map(map_dir)
    if errors:
        print('REJECTED', map_dir)
        for e in errors:
            print('  ', json.dumps(e, ensure_ascii=False))
        # 同一个入口：get_point 也应拒绝
        try:
            get_point(map_dir, int(errors[0]['point_id']) if errors[0]['point_id'] is not None else 0)
            print('  get_point did not raise')
        except MapError as ex:
            print('  get_point raised MapError: point_id=%s field=%s error=%s' % (ex.point_id, ex.field, ex.message))
        sys.exit(2)
    meta, pts, obs, feat = load_map(map_dir)
    print('ACCEPTED', map_dir)
    print('  points', len(pts['point_id']), 'observations', len(obs['point_id']),
          'duplicate ids', 0, 'out-of-range', 0, 'missing observations', 0)
    if '--trace' in sys.argv:
        pid = int(sys.argv[sys.argv.index('--trace') + 1])
        p = get_point(map_dir, pid)
        print('  trace point_id', pid, 'xyz (camera A frame, relative scale)', np.round(p['xyz'], 6).tolist())
        import cv2
        kfs = {kf['frame_index']: kf for kf in meta['keyframes']}
        X1 = np.array(p['xyz'])
        kf2 = meta['keyframes'][1]
        R = np.array(kf2['R_cam2_from_cam1']); t = np.array(kf2['t_cam2_from_cam1'])
        for fi in sorted(p['observations']):
            o = p['observations'][fi]
            kf = kfs[fi]
            K = np.array(kf['K']).reshape(3, 3)
            Xc = X1 if fi == kf2['frame_index'] - (kf2['frame_index'] - meta['keyframes'][0]['frame_index']) and fi == meta['keyframes'][0]['frame_index'] else R @ X1 + t
            if fi == meta['keyframes'][0]['frame_index']:
                Xc = X1
            q = K @ Xc
            uv = q[:2] / q[2]
            d = o['descriptor']
            print('  frame %d stamp_ns %d feature_index %d stored pixel (%.4f, %.4f) descriptor bytes[0:32]=%s' %
                  (fi, kf['stamp_ns'], o['feature_index'], o['uv'][0], o['uv'][1], d.tolist()))
            print('    projected undistorted pixel (%.4f, %.4f), distance to stored pixel %.4f px, depth %.6f' %
                  (uv[0], uv[1], float(np.hypot(uv[0] - o['uv'][0], uv[1] - o['uv'][1])), Xc[2]))
        # 描述子与地图内特征文件逐字节比较
        for fi in sorted(p['observations']):
            o = p['observations'][fi]
            same = bool(np.array_equal(o['descriptor'], feat['frame_%d' % fi][o['feature_index']]))
            print('  descriptor of frame %d equals features row %d: %s' % (fi, o['feature_index'], same))

if __name__ == '__main__':
    main()
