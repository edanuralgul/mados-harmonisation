# -*- coding: utf-8 -*-
"""Wald tipi spektral kalite: gercek 20 m bant 40 m'ye indirilir, yontemle 20 m'ye
geri buyutulur, gercek 20 m bantla RMSE ve SAM hesaplanir. (Pan rehberi: 10 m
bantlarin 20 m'ye indirilmis ortalamasi.) GPU gerekmez.

Kullanim: python utils/wald_eval.py --path ./data/MADOS --out results/wald.csv
"""
import os, sys, glob, time, argparse
import numpy as np
import cv2
import rasterio

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from upsampling import upsample_band, make_pan

def area(a, f):
    h, w = a.shape
    return cv2.resize(a, (w // f, h // f), interpolation=cv2.INTER_AREA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    keep = set(np.genfromtxt(os.path.join(a.path, 'splits', a.split + '_X.txt'), dtype='str'))

    rows = []
    stats = {m: dict(se=0.0, n=0, sam=[], t=0.0) for m in ('nearest', 'bicubic', 'hpf')}
    for tile in sorted(glob.glob(os.path.join(a.path, '*'))):
        for f10 in glob.glob(os.path.join(tile, '10', '*_cl_*')):
            crop = f10.split('_cl_')[-1]
            name = os.path.basename(tile) + '_' + crop.split('.tif')[0]
            if name not in keep:
                continue
            bands = {}
            for res in ('10', '20'):
                for b in glob.glob(os.path.join(tile, res, '*L2R_rhorc*_' + crop)):
                    with rasterio.open(b) as src:
                        bands[b] = (src.read(1).astype('float32'), int(res))
            ten = [v[0] for v in bands.values() if v[1] == 10]
            twenty = [v[0] for v in bands.values() if v[1] == 20]
            if len(ten) != 4 or len(twenty) != 6:
                continue
            pan20 = area(make_pan(ten), 2)                 # 10 m -> 20 m rehber
            truth = np.stack(twenty)                       # (6,120,120)
            valid = ~np.isnan(truth).any(0)
            for m in stats:
                t = time.time()
                rec = np.stack([upsample_band(area(np.nan_to_num(b, nan=np.nanmean(b)), 2), 2, m, pan20) for b in twenty])
                stats[m]['t'] += time.time() - t
                d = (rec - truth)[:, valid]
                stats[m]['se'] += float((d ** 2).sum()); stats[m]['n'] += d.size
                x, y = rec[:, valid], truth[:, valid]
                cos = (x * y).sum(0) / (np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0) + 1e-12)
                stats[m]['sam'].append(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
    with open(a.out, 'w') as f:
        f.write('method,RMSE,SAM_deg,sure_s\n')
        for m, s in stats.items():
            line = '%s,%.6f,%.4f,%.2f' % (m, np.sqrt(s['se'] / max(s['n'], 1)), np.mean(s['sam']), s['t'])
            f.write(line + '\n'); print(line)
    print('Kaydedildi:', a.out)

if __name__ == '__main__':
    main()
