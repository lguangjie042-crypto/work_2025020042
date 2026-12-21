#!/usr/bin/env python3
# Week4 任务1：读取 project1_camera_loop.bag 中的 image0 与 camera_info，
# 按 header.stamp 精确配对，保存 A/B/C 三帧无损 PNG，提取 ORB 特征。
import os, sys, json, hashlib, platform
import numpy as np
import cv2
import rosbag

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # ~/week4
BAG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'data', 'project1_camera_loop.bag')
IMG_TOPIC = '/ascamera_hp60c_ln_1/rgb/image0'
INFO_TOPIC = '/ascamera_hp60c_ln_1/rgb/camera_info'
SELECTED = {'A': 162, 'B': 174, 'C': 199}
ORB_PARAMS = dict(nfeatures=1000, WTA_K=2)
FRAMES_DIR = os.path.join(ROOT, 'code', 'frames')
IMGS_DIR = os.path.join(ROOT, 'imgs')

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def msg_to_bgr(m):
    if m.encoding != 'bgr8':
        raise RuntimeError('unexpected encoding %s' % m.encoding)
    arr = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.step)
    return arr[:, :m.width * 3].reshape(m.height, m.width, 3).copy()

def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(IMGS_DIR, exist_ok=True)
    digest = sha256(BAG)
    print('bag:', BAG)
    print('sha256:', digest)

    bag = rosbag.Bag(BAG)
    tinfo = bag.get_type_and_topic_info().topics
    print('topics:')
    for t, ti in sorted(tinfo.items()):
        print('  %s  %s  %d' % (t, ti.msg_type, ti.message_count))

    images = []          # in read order, index from 0
    infos = {}           # stamp_ns -> camera_info
    info_list = []
    for topic, msg, t in bag.read_messages(topics=[IMG_TOPIC, INFO_TOPIC]):
        if topic == IMG_TOPIC:
            images.append(msg)
        elif topic == INFO_TOPIC:
            s = msg.header.stamp.to_nsec()
            if s in infos:
                print('warning: duplicate camera_info stamp', s)
            infos[s] = msg
            info_list.append(s)
    bag.close()
    print('image0 count:', len(images), ' camera_info count:', len(info_list))

    img_stamps = set(m.header.stamp.to_nsec() for m in images)
    unmatched_imgs = [i for i, m in enumerate(images) if m.header.stamp.to_nsec() not in infos]
    unmatched_infos = [s for s in info_list if s not in img_stamps]
    print('images without matching camera_info:', unmatched_imgs)
    print('camera_info without matching image0 (stamp ns):', unmatched_infos)
    if unmatched_infos:
        last_img = max(img_stamps)
        for s in unmatched_infos:
            print('  extra camera_info stamp %d is %s the last image stamp %d' %
                  (s, 'after' if s > last_img else 'before/inside', last_img))
    print('pairing rule: match by header.stamp exactly; extra camera_info messages that match no image are ignored')

    orb = cv2.ORB_create(nfeatures=ORB_PARAMS['nfeatures'], WTA_K=ORB_PARAMS['WTA_K'])
    npz = {}
    manifest = {
        'bag_file': os.path.basename(BAG),
        'bag_sha256': digest,
        'image_topic': IMG_TOPIC,
        'camera_info_topic': INFO_TOPIC,
        'image_count': len(images),
        'camera_info_count': len(info_list),
        'images_without_camera_info': unmatched_imgs,
        'camera_info_without_image_stamps_ns': unmatched_infos,
        'pairing': 'header.stamp exact match',
        'software': {
            'python': platform.python_version(),
            'opencv': cv2.__version__,
            'numpy': np.__version__,
            'ros': 'ROS 1 Noetic (Docker osrf/ros:noetic-desktop-full)',
        },
        'orb_params': {
            'nfeatures': orb.getMaxFeatures(),
            'scaleFactor': orb.getScaleFactor(),
            'nlevels': orb.getNLevels(),
            'edgeThreshold': orb.getEdgeThreshold(),
            'firstLevel': orb.getFirstLevel(),
            'WTA_K': orb.getWTA_K(),
            'scoreType': orb.getScoreType(),
            'patchSize': orb.getPatchSize(),
            'fastThreshold': orb.getFastThreshold(),
        },
        'keypoint_draw_style': 'DEFAULT + filled circle r=2 (not DRAW_RICH_KEYPOINTS)',
        'keypoint_draw_style_before': 'DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS',
        'frames': {},
    }

    for label, idx in SELECTED.items():
        m = images[idx]
        stamp = m.header.stamp.to_nsec()
        if stamp not in infos:
            raise RuntimeError('frame %d (stamp %d) has no camera_info with the same header.stamp' % (idx, stamp))
        ci = infos[stamp]
        bgr = msg_to_bgr(m)
        png_rel = 'code/frames/frame_%04d.png' % idx
        png_path = os.path.join(ROOT, png_rel)
        if not cv2.imwrite(png_path, bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise RuntimeError('failed to write ' + png_path)
        back = cv2.imread(png_path, cv2.IMREAD_COLOR)
        lossless = bool(np.array_equal(back, bgr))

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = orb.detectAndCompute(gray, None)
        pts = np.array([kp.pt for kp in kps], dtype=np.float32).reshape(-1, 2)
        npz['kp_%s' % label] = pts
        npz['desc_%s' % label] = desc
        npz['size_%s' % label] = np.array([kp.size for kp in kps], dtype=np.float32)
        npz['angle_%s' % label] = np.array([kp.angle for kp in kps], dtype=np.float32)
        npz['response_%s' % label] = np.array([kp.response for kp in kps], dtype=np.float32)
        npz['octave_%s' % label] = np.array([kp.octave for kp in kps], dtype=np.int32)
        npz['frame_index_%s' % label] = np.array(idx)

        # 调整：不用 DRAW_RICH_KEYPOINTS。ORB 的 size 会随 octave 放大，
        # 近千个关键点叠在一起看不清单个点。这里改成固定小圆点，只标位置。
        drawn = cv2.drawKeypoints(bgr, kps, None, color=(0, 255, 0),
                                  flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT)
        # 再画半径 2 的实心圆，避免 DEFAULT 在部分版本上几乎看不见
        for kp in kps:
            x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
            cv2.circle(drawn, (x, y), 2, (0, 255, 0), -1, lineType=cv2.LINE_AA)
        kp_rel = 'imgs/frame_%04d_%s_keypoints.png' % (idx, label)
        cv2.imwrite(os.path.join(ROOT, kp_rel), drawn)

        manifest['frames'][label] = {
            'frame_index': idx,
            'header_seq': m.header.seq,
            'image_path': png_rel,
            'image_sha256': sha256(png_path),
            'png_lossless_verified': lossless,
            'keypoints_image_path': kp_rel,
            'stamp_ns': stamp,
            'width': m.width,
            'height': m.height,
            'encoding': m.encoding,
            'frame_id': m.header.frame_id,
            'camera_info_frame_id': ci.header.frame_id,
            'camera_info_stamp_ns': ci.header.stamp.to_nsec(),
            'K': list(ci.K),
            'D': list(ci.D),
            'distortion_model': ci.distortion_model,
            'num_keypoints': len(kps),
            'descriptor_shape': list(desc.shape) if desc is not None else None,
            'descriptor_dtype': str(desc.dtype) if desc is not None else None,
        }
        print('%s frame %d stamp %d seq %d %dx%d %s frame_id=%s keypoints=%d desc=%s png_lossless=%s' %
              (label, idx, stamp, m.header.seq, m.width, m.height, m.encoding, m.header.frame_id,
               len(kps), None if desc is None else desc.shape, lossless))
        if len(kps):
            k = len(kps) // 2
            print('  example keypoint #%d pixel (u=%.2f, v=%.2f) descriptor[0:8]=%s' %
                  (k, pts[k, 0], pts[k, 1], desc[k, :8].tolist()))

    npz_path = os.path.join(ROOT, 'code', 'orb_features_abc.npz')
    np.savez(npz_path, **npz)
    with open(os.path.join(ROOT, 'code', 'frames.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print('wrote', npz_path, 'and frames.json')
    print('orb params:', manifest['orb_params'])

if __name__ == '__main__':
    main()

