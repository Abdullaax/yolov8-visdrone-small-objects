"""Figures: comparison bars, loss curves, size recall, confidence histogram, 5 sample images (GT / baseline / fine-tuned)."""
import json, csv, pickle, os, cv2, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import evaluate as E
M = json.load(open('metrics.json')); NAMES = E.NAMES; O = 'out'
C = {'baseline': '#E07B39', 'finetuned': '#2B6CB0'}
# 1 comparison bars
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, (key, ttl) in zip(ax, [('all10', 'All 10 VisDrone classes'), ('mapped6', '6 classes the COCO model can predict')]):
    labs = ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95']; ks = ['P', 'R', 'mAP50', 'mAP']; x = np.arange(4); w = 0.38
    for i, t in enumerate(['baseline', 'finetuned']):
        v = [M[t][key][k] for k in ks]; b = a.bar(x + (i - .5) * w, v, w, color=C[t], label='Baseline YOLOv8n' if t == 'baseline' else 'Fine-tuned YOLOv8n')
        for r, val in zip(b, v): a.text(r.get_x() + r.get_width() / 2, val + .008, f'{val:.3f}', ha='center', fontsize=7)
    a.set_xticks(x); a.set_xticklabels(labs, fontsize=8); a.set_title(ttl, fontsize=9); a.grid(axis='y', alpha=.3)
ax[0].set_ylabel('Score (test-dev, 1610 images)'); ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{O}/performance_comparison.png', dpi=200); plt.close()
# 2 loss curves
R = list(csv.DictReader(open('runs/finetune/results.csv'))); ep = [int(float(r['epoch'])) for r in R]
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for a, k in zip(ax, ['box_loss', 'cls_loss', 'dfl_loss']):
    a.plot(ep, [float(r[f'train/{k}']) for r in R], 'o-', ms=3, label='train'); a.plot(ep, [float(r[f'val/{k}']) for r in R], 's-', ms=3, label='validation')
    a.set_title(k.replace('_', ' '), fontsize=9); a.set_xlabel('epoch'); a.grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{O}/loss_curves.png', dpi=200); plt.close()
# 3 size recall
bins = list(M['baseline']['size']); fig, a = plt.subplots(figsize=(5.5, 3.2)); x = np.arange(len(bins))
for i, t in enumerate(['baseline', 'finetuned']):
    v = [M[t]['size'][b]['recall25'] for b in bins]; r = a.bar(x + (i - .5) * .38, v, .38, color=C[t], label=t)
    for rr, val in zip(r, v): a.text(rr.get_x() + rr.get_width() / 2, val + .01, f'{val:.2f}', ha='center', fontsize=7)
a.set_xticks(x); a.set_xticklabels([f"{b}\n(n={M['baseline']['size'][b]['n']})" for b in bins], fontsize=7); a.set_ylabel('Recall (conf >= 0.25, IoU 0.5)'); a.legend(fontsize=8); a.grid(axis='y', alpha=.3)
plt.tight_layout(); plt.savefig(f'{O}/recall_by_size.png', dpi=200); plt.close()
# 4 confidence of correct detections
per = {t: E.evaluate(t) for t in ['baseline', 'finetuned']}; keys = sorted(per['baseline'])
fig, a = plt.subplots(figsize=(5.5, 3.2)); stats = {}
for t in per:
    c = np.concatenate([per[t][k]['hi_tp_conf'] for k in keys]); stats[t] = (len(c), float(c.mean()), float(np.median(c)))
    a.hist(c, bins=30, range=(.25, 1), alpha=.6, color=C[t], label=f'{t} (n={len(c)}, mean {c.mean():.2f})')
a.set_xlabel('confidence of correct detections'); a.set_ylabel('count'); a.legend(fontsize=8); plt.tight_layout(); plt.savefig(f'{O}/confidence_hist.png', dpi=200); plt.close()
json.dump(stats, open('conf_stats.json', 'w'))
# 5 sample images
P = {t: pickle.load(open(f'preds_{t}.pkl', 'rb')) for t in per}
cnt = {k: len(per['baseline'][k]['tcls']) for k in keys}; order = sorted(keys, key=lambda k: cnt[k])
pick = [order[int(len(order) * q)] for q in (.10, .30, .50, .70, .90)]
def draw(im, boxes, labels, col):
    im = im.copy()
    for b, l in zip(boxes, labels):
        x1, y1, x2, y2 = map(int, b); cv2.rectangle(im, (x1, y1), (x2, y2), col, 1)
        if l: cv2.putText(im, l, (x1, max(y1 - 1, 8)), cv2.FONT_HERSHEY_SIMPLEX, .28, col, 1, cv2.LINE_AA)
    return im
rows = []; sample = []
for k in pick:
    im = cv2.imread(f'/home/claude/ds/test/images/{k}'); gb, gc = E.load_gt(k, im.shape[:2]); panels = []
    panels.append(draw(im, gb, [None] * len(gb), (0, 200, 0)))
    info = {'image': k, 'gt': len(gb)}
    for t, col in [('baseline', (57, 123, 224)), ('finetuned', (176, 108, 43))]:
        b, c, cl, _ = P[t][k]; m = c >= .25
        tpm, _ = E.match(b[m], cl[m], gb, gc, [.5]); panels.append(draw(im, b[m], [f'{c_:.2f}' for c_ in c[m]], col))
        info[t] = dict(dets=int(m.sum()), correct=int(tpm[:, 0].sum()), mean_conf_correct=float(c[m][tpm[:, 0]].mean()) if tpm.any() else None)
    H = max(p.shape[0] for p in panels); W = 640
    pad = [cv2.copyMakeBorder(p, 0, H - p.shape[0], 0, W - p.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
    for p, t in zip(pad, [f'Ground truth ({len(gb)} objects)', f"Baseline ({info['baseline']['dets']} dets >= 0.25)", f"Fine-tuned ({info['finetuned']['dets']} dets >= 0.25)"]):
        cv2.rectangle(p, (0, 0), (W, 22), (255, 255, 255), -1); cv2.putText(p, t, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    row = cv2.hconcat([cv2.copyMakeBorder(p, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in pad])
    cv2.imwrite(f'{O}/sample_{len(rows) + 1}.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 92]); rows.append(row); sample.append(info)
json.dump(sample, open('sample_info.json', 'w'), indent=1)
for s in sample: print(s)
print(stats)
