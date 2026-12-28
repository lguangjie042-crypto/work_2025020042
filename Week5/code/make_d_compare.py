#!/usr/bin/env python3
# 选 D 依据：比较 A 与 B/D/C 中近处左侧海报/门框边缘 与 远处走廊尽头的位置变化
import os, cv2, numpy as np
ROOT='/root/Week5'
C=os.path.join(ROOT,'logs','d_candidates')
ims=[]
for i,lab in ((162,'A'),(174,'B'),(186,'D'),(199,'C')):
    im=cv2.imread(os.path.join(C,'frame_%04d.png'%i)).copy()
    cv2.putText(im,'%s %d'%(lab,i),(10,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    # 参考竖线，便于看左侧近处结构的横向移动
    for x in range(0,640,80):
        cv2.line(im,(x,0),(x,480),(255,255,0),1)
    ims.append(im)
cv2.imwrite(os.path.join(ROOT,'imgs','task1_d_selection_compare.png'), np.vstack([np.hstack(ims[:2]),np.hstack(ims[2:])]))
