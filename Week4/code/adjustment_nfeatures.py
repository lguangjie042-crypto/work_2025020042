#!/usr/bin/env python3
# Week4 调整复测：临时把 ORB nfeatures 从 1000 改为 500，其余不变，比较提取与匹配结果。
# 只写 experiment 输出目录，不改正式结果。匹配函数直接复用 code/task23_match.py。
import os, sys, json, csv, hashlib, importlib.util
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'experiments', 'adjustment_nfeatures500')
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('t23', os.path.join(ROOT, 'code', 'task23_match.py'))
t23 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t23)

frames = {'A': 162, 'B': 174, 'C': 199}
png = {k: os.path.join(ROOT, 'code', 'frames', 'frame_%04d.png' % v) for k, v in frames.items()}
gray = {k: cv2.cvtColor(cv2.imread(png[k], cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY) for k in frames}

def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()

def extract(nf):
    orb = cv2.ORB_create(nfeatures=nf, WTA_K=2)
    res = {}
    for k in frames:
        kps, d = orb.detectAndCompute(gray[k], None)
        res[k] = (np.array([kp.pt for kp in kps], np.float32).reshape(-1, 2), d, kps,
                  dict(nfeatures=orb.getMaxFeatures(), WTA_K=orb.getWTA_K(), scaleFactor=orb.getScaleFactor(),
                       nlevels=orb.getNLevels(), patchSize=orb.getPatchSize(), fastThreshold=orb.getFastThreshold()))
    return res

def evaluate(res):
    out = {'keypoints': {k: int(len(res[k][0])) for k in frames}, 'orb_params': res['A'][3]}
    for other in 'BC':
        D, rows = t23.match(res['A'][1], res[other][1])
        st = t23.stats(rows, res['A'][0], res[other][0])
        kept = [r for r in rows if r['kept']]
        disp = np.array([np.hypot(*(res[other][0][r['idx_b']] - res['A'][0][r['idx_a']])) for r in kept])
        st['kept_disp_over_30px'] = int((disp > 30).sum())
        st['kept_disp_over_30px_ratio'] = float((disp > 30).mean())
        out['A-' + other] = st
        out['A-' + other]['_rows'] = rows
    return out

def disp_from_csv(name, kpA, kpO, ia_key='idx_a'):
    pass

results = {}
official = np.load(os.path.join(ROOT, 'code', 'orb_features_abc.npz'))
for nf in (1000, 500):
    res = extract(nf)
    ev = evaluate(res)
    if nf == 1000:
        same = all(np.array_equal(res[k][0], official['kp_' + k]) and np.array_equal(res[k][1], official['desc_' + k]) for k in frames)
        ev['reproduces_official_npz_keypoints_and_descriptors'] = bool(same)
    tag = 'nfeatures%d' % nf
    np.savez(os.path.join(OUT, 'features_%s.npz' % tag), **{'kp_' + k: res[k][0] for k in frames}, **{'desc_' + k: res[k][1] for k in frames})
    for other, csvname in (('B', 'match_pairs_ab_%s.csv' % tag), ('C', 'match_pairs_%s.csv' % tag)):
        rows = ev['A-' + other].pop('_rows')
        t23.write_csv(os.path.join(OUT, csvname), rows, res['A'][0], res[other][0],
                      'code/frames/frame_%04d.png' % frames['A'], 'code/frames/frame_%04d.png' % frames[other])
        imgA = cv2.imread(png['A']); imgO = cv2.imread(png[other])
        after = t23.draw(imgA, imgO, res['A'][0], res[other][0], rows, True,
                         'A-%s nfeatures=%d after bidirectional check: %d kept' % (other, nf, ev['A-' + other]['kept']))
        cv2.imwrite(os.path.join(OUT, 'matches_a%s_after_%s.png' % (other.lower(), tag)), after)
    # keypoint figure of A for the adjusted setting
    imgA = cv2.imread(png['A'])
    drawn = imgA.copy()
    for x, y in res['A'][0]:
        cv2.circle(drawn, (int(round(x)), int(round(y))), 2, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, 'frame_0162_A_keypoints_%s.png' % tag), drawn)
    results[tag] = ev

print(json.dumps(results, indent=2, ensure_ascii=False))
with open(os.path.join(OUT, 'adjustment_nfeatures_summary.json'), 'w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print('opencv', cv2.__version__, 'numpy', np.__version__)
