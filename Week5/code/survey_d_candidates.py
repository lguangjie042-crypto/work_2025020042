#!/usr/bin/env python3
# 候选 D 调查：与 A 做同样的 ORB + 双向互选匹配，统计匹配数、位移中位数、A 图网格覆盖
import os, json
import numpy as np, cv2
ROOT='/root/Week5'
CAND=os.path.join(ROOT,'logs','d_candidates')
z=np.load(os.path.join(ROOT,'inputs/week4/orb_features_abc.npz'))
print('npz keys', z.files)
kpA=z['kp_A']; dA=z['desc_A']
orb=cv2.ORB_create(nfeatures=1000, WTA_K=2)
def hamming_matrix(da, db):
    x=np.bitwise_xor(da[:,None,:], db[None,:,:])
    return np.unpackbits(x,axis=2).sum(axis=2).astype(np.int32)
GX,GY=8,6
def grid(pts,w=640,h=480):
    cells=set()
    for u,v in pts:
        cells.add((min(int(u/w*GX),GX-1), min(int(v/h*GY),GY-1)))
    return len(cells)
rows=[]
for i in list(range(163,200))+[205,210,215,220]:
    if i in (174,199): tag={174:'B',199:'C'}[i]
    else: tag=''
    img=cv2.imread(os.path.join(CAND,'frame_%04d.png'%i))
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    kps,desc=orb.detectAndCompute(g,None)
    pts=np.array([k.pt for k in kps],np.float32)
    D=hamming_matrix(dA,desc)
    fwd=np.argmin(D,axis=1); bwd=np.argmin(D.T,axis=1)
    kept=[(a,int(fwd[a])) for a in range(len(dA)) if bwd[fwd[a]]==a]
    disp=np.array([np.hypot(*(pts[b]-kpA[a])) for a,b in kept])
    du=np.array([pts[b][0]-kpA[a][0] for a,b in kept]); dv=np.array([pts[b][1]-kpA[a][1] for a,b in kept])
    pa=np.array([kpA[a] for a,b in kept])
    # near left wall: u<200 ; far end: 280<u<400 and 200<v<330
    near=disp[pa[:,0]<180]; far=disp[(pa[:,0]>290)&(pa[:,0]<400)&(pa[:,1]>220)&(pa[:,1]<330)]
    rows.append((i,tag,len(kps),len(kept),float(np.median(disp)),grid(pa),float(np.median(near)) if len(near) else -1,len(near),float(np.median(far)) if len(far) else -1,len(far), float(np.median(du)), float(np.median(dv))))
print('frame tag nfeat kept disp_med grid near_med n_near far_med n_far du_med dv_med')
for r in rows:
    print('%d %s %d %d %.2f %d %.2f %d %.2f %d %.2f %.2f'%r)
