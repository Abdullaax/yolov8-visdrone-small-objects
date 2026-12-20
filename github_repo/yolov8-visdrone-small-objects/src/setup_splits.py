"""Build the final folders from the resized images.
ds/train + ds/monitor hold the 548 resized VisDrone val images (written by prep.py; that 438/110 split is only a leftover of an
aborted pilot and is ignored here). All 548 become ds2/val; the 60 names in val_monitor_files.txt become ds2/val_monitor."""
import os, sys
SRC = '/home/claude/ds'; DST = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/ds2'
mon = set(open(os.path.join(os.path.dirname(__file__), 'val_monitor_files.txt')).read().split())
for sub in ['val', 'val_monitor']:
    for k in ['images', 'labels']: os.makedirs(f'{DST}/{sub}/{k}', exist_ok=True)
for part in ['train', 'monitor']:
    for f in os.listdir(f'{SRC}/{part}/images'):
        b = f[:-4]
        for sub in (['val', 'val_monitor'] if b in mon else ['val']):
            for k, e in [('images', '.jpg'), ('labels', '.txt')]:
                dst = f'{DST}/{sub}/{k}/{b}{e}'
                if not os.path.lexists(dst): os.symlink(f'{SRC}/{part}/{k}/{b}{e}', dst)
print({s: len(os.listdir(f'{DST}/{s}/images')) for s in ['val', 'val_monitor']})
