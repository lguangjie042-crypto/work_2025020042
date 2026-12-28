#!/usr/bin/env python3
# Week5 任务4：复制正常地图，分别制造特征索引越界和缺失一端观测，再用同一个读取入口检查。
import os, shutil, subprocess, sys, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAP = os.path.join(ROOT, 'map')
READER = os.path.join(ROOT, 'code', 'map_reader.py')
TESTS = os.path.join(ROOT, 'results', 'task4')

def run(map_dir, extra=()):
    cmd = [sys.executable, READER, map_dir] + list(extra)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, p.stdout

def fresh_copy(name):
    dst = os.path.join(TESTS, name)
    if os.path.exists(dst):
        # 副本可能被设成只读，先恢复写权限再删
        for dp, dn, fn in os.walk(dst):
            os.chmod(dp, 0o755)
            for f in fn:
                os.chmod(os.path.join(dp, f), 0o644)
        shutil.rmtree(dst)
    shutil.copytree(MAP, dst)
    for dp, dn, fn in os.walk(dst):
        os.chmod(dp, 0o755)
        for f in fn:
            os.chmod(os.path.join(dp, f), 0o644)
    return dst

def main():
    os.makedirs(TESTS, exist_ok=True)
    records = []
    # 正常地图：另开进程读回，并回查 point 0
    code, out = run(MAP, ['--trace', '0'])
    print('=== normal map, separate process ===')
    print(out.rstrip())
    print('exit code', code)
    records.append(dict(case='normal_map', map=os.path.relpath(MAP, ROOT), expected='accepted', actual='accepted' if code == 0 else 'rejected', exit_code=code))

    # 副本1：把一个特征索引设为该帧描述子行数
    c1 = fresh_copy('copy_feature_index_out_of_range')
    obs = dict(np.load(os.path.join(c1, 'observations.npz')))
    feat = np.load(os.path.join(c1, 'features', 'descriptors.npz'))
    j = int(np.where(obs['frame_index'] == 199)[0][0])
    pid = int(obs['point_id'][j])
    old = int(obs['feature_index'][j])
    nrows = int(feat['frame_199'].shape[0])
    obs['feature_index'][j] = nrows
    np.savez(os.path.join(c1, 'observations.npz'), **obs)
    print('=== copy 1: point %d frame 199 feature_index %d -> %d (descriptor rows %d) ===' % (pid, old, nrows, nrows))
    code, out = run(c1)
    print(out.rstrip()); print('exit code', code)
    records.append(dict(case='feature_index_out_of_range', map=os.path.relpath(c1, ROOT), point_id=pid,
                        error_field='observations.feature_index[frame 199]', changed_from=old, changed_to=nrows,
                        expected='rejected', actual='rejected' if code != 0 else 'accepted', exit_code=code, output=out))

    # 副本2：删除一个地图点的一端观测（选另一个点，frame 162 那一端）
    c2 = fresh_copy('copy_missing_observation')
    obs = dict(np.load(os.path.join(c2, 'observations.npz')))
    cand = np.where((obs['frame_index'] == 162) & (obs['point_id'] != pid))[0]
    j2 = int(cand[0])
    pid2 = int(obs['point_id'][j2])
    keep = np.ones(len(obs['point_id']), bool); keep[j2] = False
    removed = {k: obs[k][j2].tolist() for k in obs}
    np.savez(os.path.join(c2, 'observations.npz'), **{k: v[keep] for k, v in obs.items()})
    print('=== copy 2: removed observation of point %d on frame 162: %s ===' % (pid2, removed))
    code, out = run(c2)
    print(out.rstrip()); print('exit code', code)
    records.append(dict(case='missing_observation', map=os.path.relpath(c2, ROOT), point_id=pid2,
                        error_field='observations[frame 162]', removed=removed,
                        expected='rejected', actual='rejected' if code != 0 else 'accepted', exit_code=code, output=out))

    # 再确认正常地图仍然通过，且没有被副本修改
    code, out = run(MAP)
    print('=== normal map again ===')
    print(out.rstrip()); print('exit code', code)
    records.append(dict(case='normal_map_after_copies', expected='accepted', actual='accepted' if code == 0 else 'rejected', exit_code=code))
    with open(os.path.join(TESTS, 'error_tests.json'), 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()
