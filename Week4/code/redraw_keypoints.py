#!/usr/bin/env python3
# 只根据已有 PNG + npz 重画关键点图，不改特征。用于「画法调整」复测。
import os, json
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
feat = np.load(os.path.join(ROOT, 'code', 'orb_features_abc.npz'))
manifest_path = os.path.join(ROOT, 'code', 'frames.json')
manifest = json.load(open(manifest_path))

def kps_from_arrays(label):
    pts = feat['kp_%s' % label]
    sizes = feat['size_%s' % label]
    angles = feat['angle_%s' % label]
    responses = feat['response_%s' % label]
    octaves = feat['octave_%s' % label]
    kps = []
    for i in range(len(pts)):
        kps.append(cv2.KeyPoint(
            x=float(pts[i,0]), y=float(pts[i,1]),
            _size=float(sizes[i]), _angle=float(angles[i]),
            _response=float(responses[i]), _octave=int(octaves[i])))
    return kps

# OpenCV 4.2 KeyPoint constructor may use different signature — build manually if needed
def build_kps(label):
    pts = feat['kp_%s' % label]
    sizes = feat['size_%s' % label]
    angles = feat['angle_%s' % label]
    responses = feat['response_%s' % label]
    octaves = feat['octave_%s' % label]
    kps = []
    for i in range(len(pts)):
        kp = cv2.KeyPoint()
        kp.pt = (float(pts[i,0]), float(pts[i,1]))
        kp.size = float(sizes[i])
        kp.angle = float(angles[i])
        kp.response = float(responses[i])
        kp.octave = int(octaves[i])
        kps.append(kp)
    return kps

style = os.environ.get('DRAW_STYLE', 'small')  # 'small' or 'rich'
for label in ('A', 'B', 'C'):
    info = manifest['frames'][label]
    bgr = cv2.imread(os.path.join(ROOT, info['image_path']))
    kps = build_kps(label)
    if style == 'rich':
        drawn = cv2.drawKeypoints(bgr, kps, None, color=(0, 255, 0),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        out = os.path.join(ROOT, 'imgs', 'frame_%04d_%s_keypoints_before_rich.png' % (info['frame_index'], label))
    else:
        drawn = cv2.drawKeypoints(bgr, kps, None, color=(0, 255, 0),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        for kp in kps:
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            cv2.circle(drawn, (x, y), 2, (0, 255, 0), -1, lineType=cv2.LINE_AA)
        out = os.path.join(ROOT, 'imgs', 'frame_%04d_%s_keypoints.png' % (info['frame_index'], label))
    cv2.imwrite(out, drawn)
    print('wrote', out, 'n=', len(kps), 'style=', style)

if style == 'small':
    manifest['keypoint_draw_style'] = 'DEFAULT + filled circle r=2 (not DRAW_RICH_KEYPOINTS)'
    manifest['keypoint_draw_style_before'] = 'DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    print('updated frames.json draw style note')
