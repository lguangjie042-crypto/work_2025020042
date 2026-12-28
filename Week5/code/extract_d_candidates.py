#!/usr/bin/env python3
# 抽取 150-230 帧，做候选 D 的目视比较
import os, rosbag, numpy as np, cv2
BAG='/root/Week5/data/project1_camera_loop.bag'
OUT='/root/Week5/logs/d_candidates'
os.makedirs(OUT, exist_ok=True)
IMG='/ascamera_hp60c_ln_1/rgb/image0'
bag=rosbag.Bag(BAG)
i=0
tiles=[]
stamps=[]
for topic,m,t in bag.read_messages(topics=[IMG]):
    if 150 <= i <= 230:
        arr=np.frombuffer(m.data,dtype=np.uint8).reshape(m.height,m.step)[:, :m.width*3].reshape(m.height,m.width,3).copy()
        cv2.imwrite(os.path.join(OUT,'frame_%04d.png'%i), arr)
        stamps.append((i, m.header.stamp.to_nsec()))
        if i % 4 == 2 or i in (162,174,199):
            s=cv2.resize(arr,(320,240))
            cv2.putText(s,str(i),(8,24),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
            tiles.append(s)
    i+=1
    if i>230: break
bag.close()
for k in range(0,len(tiles),4):
    row=tiles[k:k+4]
    while len(row)<4: row.append(np.zeros_like(tiles[0]))
    pass
rows=[np.hstack(tiles[k:k+4]+[np.zeros_like(tiles[0])]*(4-len(tiles[k:k+4]))) for k in range(0,len(tiles),4)]
cv2.imwrite(os.path.join(OUT,'contact_sheet.png'), np.vstack(rows))
for s in stamps: print(s)
