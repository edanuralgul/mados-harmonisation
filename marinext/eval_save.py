# -*- coding: utf-8 -*-
"""Bir modeli test kumesinde (TTA acik) degerlendirir ve HER YAMA icin karisiklik
matrisini kaydeder. Sahne bazli bootstrap, sinif bazli IoU ve grafikler bu dosyadan
uretilir.

Kullanim:
  UPSAMPLE_METHOD=hpf python marinext/eval_save.py --path ./data/MADOS \
      --model_file runs/D2_s0/best/model_ema.pth --out results/D2_s0.npz
"""
import os, sys, time, argparse
from os.path import dirname as up
import numpy as np
import torch
from torch.nn import functional as F

sys.path.append(up(os.path.abspath(__file__)))
from marinext_wrapper import MariNext
sys.path.append(os.path.join(up(up(os.path.abspath(__file__))), 'utils'))
from dataset import MADOS
from test_time_aug import TTA
from assets import labels

NC = 15

def scores(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    present = (tp + fp + fn) > 0          # sklearn macro ile ayni: y_true veya y_pred'de olan siniflar
    iou = np.where(present, tp / np.maximum(tp + fp + fn, 1), np.nan)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return dict(mIoU=np.nanmean(iou), macroF1=f1[present].mean(), OA=tp.sum() / cm.sum(),
                iou=iou, prec=prec, rec=rec, f1=f1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', required=True)
    ap.add_argument('--model_file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='test')
    a = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    ds = MADOS(a.path, os.path.join(a.path, 'splits'), a.split)
    load_time = time.time() - t0

    model = MariNext(11, NC).to(dev)
    ck = torch.load(a.model_file, map_location=dev)
    ck = {k.replace('decoder', 'decode_head'): v for k, v in ck.items() if ('proj1' not in k) and ('proj2' not in k)}
    model.load_state_dict(ck); model.eval()

    cms = np.zeros((len(ds), NC, NC), dtype=np.int64)
    times = []
    with torch.no_grad():
        for i in range(len(ds)):
            image, target = ds[i]
            image = torch.from_numpy(image)[None]
            target = torch.from_numpy(target)[None].to(dev)
            if dev.type == 'cuda': torch.cuda.synchronize()
            t = time.time()
            img = TTA(image).to(dev)
            logits = model(img)
            logits = F.upsample(input=logits, size=target.shape[-2:], mode='bilinear')
            pred = TTA(logits.softmax(1).argmax(1), reverse_aggregation=True)
            if dev.type == 'cuda': torch.cuda.synchronize()
            times.append(time.time() - t)
            pred = pred.reshape(-1); tg = target.reshape(-1)
            m = tg != -1
            p = pred[m].cpu().numpy(); g = tg[m].cpu().numpy()
            cms[i] = np.bincount(g * NC + p, minlength=NC * NC).reshape(NC, NC)

    s = scores(cms.sum(0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, names=np.array(ds.names), cms=cms, times=np.array(times),
                        load_time=load_time, method=os.environ.get('UPSAMPLE_METHOD', 'nearest'),
                        model_file=a.model_file,
                        gpu_mem=(torch.cuda.max_memory_allocated() if dev.type == 'cuda' else 0))
    print('mIoU %.2f | macro-F1 %.2f | OA %.2f | yama basina %.1f ms' %
          (100 * s['mIoU'], 100 * s['macroF1'], 100 * s['OA'], 1000 * np.mean(times)))
    for c in range(NC):
        print('  %-26s IoU %5.1f' % (labels[c], 100 * s['iou'][c] if not np.isnan(s['iou'][c]) else float('nan')))
    print('Kaydedildi:', a.out)

if __name__ == '__main__':
    main()
