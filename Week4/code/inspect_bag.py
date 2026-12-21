#!/usr/bin/env python3
import rosbag, collections
bag = rosbag.Bag('/root/Week4/data/project1_camera_loop.bag')
print(bag.get_type_and_topic_info())
info = bag.get_type_and_topic_info()
for t, ti in info.topics.items():
    print(t, ti.msg_type, ti.message_count, ti.frequency)
enc = collections.Counter(); sizes = collections.Counter(); frames = collections.Counter()
imgs = []; infos = []
for topic, msg, t in bag.read_messages():
    if topic.endswith('/image0'):
        imgs.append(msg)
    elif topic.endswith('/rgb/camera_info'):
        infos.append((topic, msg))
bag.close()
print('images', len(imgs), 'infos', len(infos))
for m in imgs:
    enc[m.encoding]+=1; sizes[(m.width,m.height,m.step)]+=1; frames[m.header.frame_id]+=1
print('img enc', enc, 'sizes', sizes, 'frames', frames)
ci = collections.Counter(); 
for tp, m in infos:
    ci[(tp, m.header.frame_id, m.width, m.height, m.distortion_model, tuple(round(x,6) for x in m.K), tuple(round(x,6) for x in m.D))] += 1
for k,v in ci.items(): print('info', k, v)
istamps = [m.header.stamp.to_nsec() for m in imgs]
cstamps = collections.Counter(m.header.stamp.to_nsec() for _, m in infos)
print('img stamp unique', len(set(istamps)), 'monotonic', all(a<b for a,b in zip(istamps, istamps[1:])))
print('info stamp unique', len(cstamps), 'dups', [k for k,v in cstamps.items() if v>1][:5])
missing = [i for i,s in enumerate(istamps) if s not in cstamps]
extra = sorted(set(cstamps) - set(istamps))
print('images without info', missing)
print('infos without image', extra)
print('first/last img stamp', istamps[0], istamps[-1])
print('img record time first', imgs[0].header.stamp)
for i in (162,174,199):
    m = imgs[i]
    print(i, m.header.seq, m.header.stamp.to_nsec(), m.header.frame_id, m.width, m.height, m.encoding, m.step, m.is_bigendian)
for s in extra:
    for tp, m in infos:
        if m.header.stamp.to_nsec()==s: print('extra info seq', m.header.seq, s)
print('info stamps outside image range', [s for s in extra if s < istamps[0] or s > istamps[-1]])
print('info order first', infos[0][1].header.stamp.to_nsec(), 'last', infos[-1][1].header.stamp.to_nsec())

