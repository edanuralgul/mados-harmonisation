# -*- coding: utf-8 -*-
"""Secilen esitleme yontemi icin egitim kumesinden bant ortalamasi/std hesaplar.
Kullanim:  UPSAMPLE_METHOD=hpf python utils/compute_norm_stats.py --path ./data/MADOS
Cikti: utils/norm_stats_<yontem>.json  (dataset.py bunu otomatik kullanir)
"""
import os, sys, json, argparse
import numpy as np

os.environ['USE_PAPER_NORM'] = '1'  # hesaplama sirasinda eski dosyadan etkilenmesin
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dataset import MADOS
from upsampling import METHOD

ap = argparse.ArgumentParser()
ap.add_argument('--path', required=True)
a = ap.parse_args()

ds = MADOS(a.path, os.path.join(a.path, 'splits'), 'train')
X = ds.X.astype(np.float64)  # (N, 11, 240, 240)
mean = [float(np.nanmean(X[:, b])) for b in range(X.shape[1])]
std = [float(np.nanstd(X[:, b])) for b in range(X.shape[1])]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'norm_stats_%s.json' % METHOD)
with open(out, 'w') as f:
    json.dump({'method': METHOD, 'n_patches': int(X.shape[0]), 'mean': mean, 'std': std}, f, indent=1)
print('Kaydedildi:', out)
print('mean', np.round(mean, 5))
print('std ', np.round(std, 5))
