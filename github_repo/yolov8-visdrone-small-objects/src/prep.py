import cv2, glob, os, shutil, random, sys, time
random.seed(0)
SRC='/home/claude/data'; DST='/home/claude/ds'
def resize_set(src_dir, dst_dir, names=None):
    os.makedirs(dst_dir+'/images',exist_ok=True); os.makedirs(dst_dir+'/labels',exist_ok=True)
    t=time.time(); n=0
    for p in sorted(glob.glob(src_dir+'/images/*.jpg')):
        b=os.path.basename(p)
        if names is not None and b not in names: continue
        out=f'{dst_dir}/images/{b}'
        if not os.path.exists(out):
            im=cv2.imread(p); h,w=im.shape[:2]; s=640/max(h,w)
            im=cv2.resize(im,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
            cv2.imwrite(out,im,[cv2.IMWRITE_JPEG_QUALITY,95])
        shutil.copy(f"{src_dir}/labels/{b[:-4]}.txt", f"{dst_dir}/labels/{b[:-4]}.txt"); n+=1
        if time.time()-t>270: print('timeout',n); sys.exit(0)
    print('done',dst_dir,n)
val=sorted(os.path.basename(p) for p in glob.glob(SRC+'/VisDrone2019-DET-val/images/*.jpg'))
random.shuffle(val)
tr=set(val[:438]); mon=set(val[438:])
resize_set(SRC+'/VisDrone2019-DET-val',DST+'/train',tr)
resize_set(SRC+'/VisDrone2019-DET-val',DST+'/monitor',mon)
resize_set(SRC+'/VisDrone2019-DET-test-dev',DST+'/test')
