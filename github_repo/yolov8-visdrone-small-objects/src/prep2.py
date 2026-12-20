"""Stream the 6471 training images out of the inner zip, resize to 640 long side, pair with YOLO labels (resumable)."""
import zipfile, cv2, numpy as np, os, time, sys
DST='/home/claude/ds2/train_all'; os.makedirs(DST+'/images',exist_ok=True); os.makedirs(DST+'/labels',exist_ok=True)
zi=zipfile.ZipFile('/home/claude/inner_images.zip'); zl=zipfile.ZipFile('/mnt/user-data/uploads/labels.zip')
names=sorted(n for n in zi.namelist() if n.endswith('.jpg')); t=time.time(); done=0
for n in names:
    b=os.path.basename(n); out=f'{DST}/images/{b}'
    if os.path.exists(out): done+=1; continue
    im=cv2.imdecode(np.frombuffer(zi.read(n),np.uint8),cv2.IMREAD_COLOR); h,w=im.shape[:2]; s=640/max(h,w)
    if s<1: im=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
    cv2.imwrite(out,im,[cv2.IMWRITE_JPEG_QUALITY,95])
    open(f'{DST}/labels/{b[:-4]}.txt','wb').write(zl.read(f'labels/{b[:-4]}.txt')); done+=1
    if time.time()-t>270: break
print('resized',done,'of',len(names))
