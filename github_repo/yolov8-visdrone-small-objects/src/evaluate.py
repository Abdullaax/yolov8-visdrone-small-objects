"""Identical evaluation for both models from cached test-set predictions."""
import pickle, json, os, numpy as np, torch
from PIL import Image
from ultralytics.utils.metrics import ap_per_class, box_iou
NAMES = ['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
MAPPED = [0, 2, 3, 5, 8, 9]            # classes the COCO baseline can predict
IOUV = np.linspace(0.5, 0.95, 10)
LBL = '/home/claude/ds/test/labels'; IMG = '/home/claude/ds/test/images'
ORIG = '/home/claude/data/VisDrone2019-DET-test-dev/images'

def load_gt(k, shape):
    h, w = shape
    a = np.loadtxt(f'{LBL}/{k[:-4]}.txt', ndmin=2).reshape(-1, 5)
    c = a[:, 0].astype(int)
    xy = np.stack([(a[:,1]-a[:,3]/2)*w, (a[:,2]-a[:,4]/2)*h, (a[:,1]+a[:,3]/2)*w, (a[:,2]+a[:,4]/2)*h], 1)
    return xy.astype(np.float32), c

def match(pb, pc, gb, gc, thrs):
    """correct[npred, len(thrs)] and, per threshold, matched-gt flags (greedy by IoU, class aware)."""
    correct = np.zeros((len(pb), len(thrs)), bool); gm = np.zeros((len(gb), len(thrs)), bool)
    if len(pb) == 0 or len(gb) == 0: return correct, gm
    iou = box_iou(torch.from_numpy(gb), torch.from_numpy(pb)).numpy() * (gc[:, None] == pc[None, :])
    for j, t in enumerate(thrs):
        gi, pi = np.nonzero(iou >= t)
        if len(gi):
            m = np.stack([gi, pi, iou[gi, pi]], 1); m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]; m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), j] = True; gm[m[:, 0].astype(int), j] = True
    return correct, gm

def evaluate(tag):
    P = pickle.load(open(f'preds_{tag}.pkl', 'rb')); per = {}
    for k, (pb, pc, pcl, shp) in P.items():
        gb, gc = load_gt(k, shp)
        ow = Image.open(f'{ORIG}/{k}').size; s = max(shp) / max(ow)
        tp, _ = match(pb, pcl, gb, gc, IOUV)
        hi = pc >= 0.25
        _, gm = match(pb[hi], pcl[hi], gb, gc, [0.5])
        tp25, _ = match(pb[hi], pcl[hi], gb, gc, [0.5])
        side = np.sqrt((gb[:,2]-gb[:,0])*(gb[:,3]-gb[:,1])) / s      # object size in original pixels
        per[k] = dict(tp=tp, conf=pc, pcls=pcl, tcls=gc, gm25=gm[:, 0], side=side,
                      hi_fp=int((~tp25[:, 0]).sum()), hi_n=int(hi.sum()), hi_tp_conf=pc[hi][tp25[:, 0]])
    return per

def agg(per, keys, classes):
    tp, cf, pc, tc = [], [], [], []
    for k in keys:
        d = per[k]; mp = np.isin(d['pcls'], classes); mt = np.isin(d['tcls'], classes)
        tp.append(d['tp'][mp]); cf.append(d['conf'][mp]); pc.append(d['pcls'][mp]); tc.append(d['tcls'][mt])
    tp, cf, pc, tc = map(np.concatenate, (tp, cf, pc, tc))
    r = ap_per_class(tp, cf, pc, tc)
    p, rec, ap, uc = r[2], r[3], r[5], r[6]
    # classes absent from predictions but present in targets get 0 (ap_per_class covers all target classes)
    return dict(P=float(p.mean()), R=float(rec.mean()), mAP50=float(ap[:, 0].mean()), mAP=float(ap.mean()),
                per_class={NAMES[int(c)]: dict(AP50=float(ap[i, 0]), AP=float(ap[i].mean())) for i, c in enumerate(uc)})

def fixed(per, keys, classes):
    gt = det = fp = 0; tpc = []
    for k in keys:
        d = per[k]; mt = np.isin(d['tcls'], classes); gt += mt.sum(); det += d['gm25'][mt].sum()
        fp += d['hi_fp']; tpc.append(d['hi_tp_conf'])
    return dict(gt=int(gt), recall25=float(det / gt), fp_per_img=float(fp / len(keys)))

if __name__ == '__main__':
    out = {}
    for tag in ['baseline', 'finetuned']:
        per = evaluate(tag); keys = sorted(per); o = {}
        o['all10'] = agg(per, keys, list(range(10))); o['mapped6'] = agg(per, keys, MAPPED)
        o['fixed'] = fixed(per, keys, MAPPED)
        # size bins (6 mappable classes), recall at conf>=0.25, IoU 0.5
        bins = {'tiny <16px': (0, 16), 'small 16-32px': (16, 32), 'medium 32-96px': (32, 96), 'large >=96px': (96, 1e9)}
        o['size'] = {}
        for bn, (lo, hi) in bins.items():
            n = d_ = 0
            for k in keys:
                d = per[k]; m = np.isin(d['tcls'], MAPPED) & (d['side'] >= lo) & (d['side'] < hi)
                n += m.sum(); d_ += d['gm25'][m].sum()
            o['size'][bn] = dict(n=int(n), recall25=float(d_ / max(n, 1)))
        # crowd split by number of ground-truth objects
        cnt = {k: len(per[k]['tcls']) for k in keys}; v = np.array(list(cnt.values()))
        lo_t, hi_t = np.percentile(v, [33.3, 66.7]); o['crowd_thresholds'] = [float(lo_t), float(hi_t)]
        groups = {'sparse': [k for k in keys if cnt[k] <= lo_t], 'crowded': [k for k in keys if cnt[k] >= hi_t]}
        o['crowd'] = {g: dict(images=len(ks), mean_gt=float(np.mean([cnt[k] for k in ks])),
                              **agg(per, ks, MAPPED), **fixed(per, ks, MAPPED)) for g, ks in groups.items()}
        for g in o['crowd']: o['crowd'][g].pop('per_class')
        out[tag] = o
    json.dump(out, open('metrics.json', 'w'), indent=1)
    for t in out:
        print(t, 'all10', {k: round(v, 4) for k, v in out[t]['all10'].items() if k != 'per_class'})
        print(t, 'mapped6', {k: round(v, 4) for k, v in out[t]['mapped6'].items() if k != 'per_class'})
        print(t, 'fixed', out[t]['fixed']); print(t, 'size', out[t]['size'])
        print(t, 'crowd', {g: {k: round(v, 3) for k, v in d.items() if k in ('images','mean_gt','mAP50','R','recall25','fp_per_img')} for g, d in out[t]['crowd'].items()})
