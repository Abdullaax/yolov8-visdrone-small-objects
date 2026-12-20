"""Fine-tune YOLOv8n on the VisDrone training set, one epoch per invocation (resumable).
The sandbox kills any command after 300 s and has one CPU core, so a 6471-image epoch is impossible.
Instead the shuffled training set is cut into 15 disjoint chunks; epoch i trains on chunk i
(15 chunks x 340 = 5100 of the 6471 training images, each seen once; the LR schedule is spread over the 15 chunks).
Run repeatedly until it prints FINISHED."""
import os, csv, glob, shutil, random
import numpy as np
from ultralytics import YOLO
PROJECT='/home/claude/work/runs'; NAME='finetune'; EPOCHS=15; D='/home/claude/ds2'
last=f'{PROJECT}/{NAME}/weights/last.pt'
names=sorted(os.listdir(f'{D}/train_all/images')); random.Random(0).shuffle(names)
CH=340; chunks=np.array_split(np.array(names[:EPOCHS*CH]),EPOCHS)   # 15 x 340 = 5100 of the 6471 images
res=f'{PROJECT}/{NAME}/results.csv'
idx=len(list(csv.DictReader(open(res)))) if os.path.exists(res) else 0
def set_chunk(i):
    for k in ['images','labels']:
        shutil.rmtree(f'{D}/train/{k}',ignore_errors=True); os.makedirs(f'{D}/train/{k}')
    for n in chunks[i]:
        for k,e in [('images','.jpg'),('labels','.txt')]:
            os.symlink(f'{D}/train_all/{k}/{n[:-4]}{e}',f'{D}/train/{k}/{n[:-4]}{e}')
    for c in glob.glob(f'{D}/train/*.cache'): os.remove(c)
set_chunk(idx); print('epoch',idx+1,'uses chunk of',len(chunks[idx]),'images')
class OneEpoch(Exception): pass
def stop_after_epoch(trainer):
    if trainer.epoch+1>=trainer.epochs: return
    raise OneEpoch()
try:
    if os.path.exists(last):
        m=YOLO(last); m.add_callback('on_fit_epoch_end',stop_after_epoch); m.train(resume=True)
    else:
        m=YOLO('yolov8n.pt'); m.add_callback('on_fit_epoch_end',stop_after_epoch)
        m.train(data='/home/claude/work/visdrone2.yaml',epochs=EPOCHS,imgsz=640,batch=8,workers=1,device='cpu',
                optimizer='AdamW',lr0=0.001,lrf=0.1,warmup_epochs=1,close_mosaic=3,seed=0,deterministic=False,
                cache=False,amp=False,plots=False,project=PROJECT,name=NAME,exist_ok=True,patience=100,verbose=False)
except OneEpoch: print('EPOCH DONE')
rows=list(csv.DictReader(open(res)))
print('epochs completed:',len(rows),'last mAP50',rows[-1]['metrics/mAP50(B)'].strip())
if len(rows)>=EPOCHS: print('FINISHED')
