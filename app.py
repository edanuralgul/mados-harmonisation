# -*- coding: utf-8 -*-
"""
MADOS Çözünürlük Eşitleme Prototipi (Gradio)
Kullanıcı Sentinel-2 bant dosyalarını (MADOS biçiminde, 11 GeoTIFF) yükler,
çözünürlük eşitleme yöntemini seçer ve MariNeXt bölütleme haritasını görür.
En yakın komşu (D0) ile seçilen yöntemin sonucu yan yana gösterilir.

Çalıştırma:  python app.py --models models/  [--share]
models/ klasöründe: D0_nearest.pth, D1_bicubic.pth, D2_hpf.pth (en az D0 ve bir diğeri)
ve utils/norm_stats_<yontem>.json dosyaları beklenir.
"""
import os, re, sys, json, time, argparse
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT, 'marinext'))
sys.path.append(os.path.join(ROOT, 'utils'))

import torch
from torch.nn import functional as F
import rasterio
import gradio as gr
from marinext_wrapper import MariNext
from upsampling import upsample_patch
from test_time_aug import TTA

LABELS = ['Marine Debris', 'Dense Sargassum', 'Sparse Floating Algae', 'Natural Organic Material',
          'Ship', 'Oil Spill', 'Marine Water', 'Sediment-Laden Water', 'Foam', 'Turbid Water',
          'Shallow Water', 'Waves & Wakes', 'Oil Platform', 'Jellyfish', 'Sea snot']
COLORS = np.array([[255, 0, 0], [0, 128, 0], [50, 205, 50], [139, 69, 19], [255, 255, 0],
                   [0, 0, 0], [0, 0, 255], [255, 140, 0], [255, 255, 255], [189, 183, 107],
                   [0, 206, 209], [255, 192, 203], [128, 0, 128], [255, 0, 255], [160, 82, 45]], np.uint8)
WAVELENGTHS = [443, 492, 560, 665, 704, 740, 783, 833, 865, 1614, 2202]  # B1..B12 (MADOS sırası)
METHODS = {'D0 – En yakın komşu': 'nearest', 'D1 – Bikübik': 'bicubic', 'D2 – HPF keskinleştirme': 'hpf'}
FILES = {'nearest': 'D0_nearest.pth', 'bicubic': 'D1_bicubic.pth', 'hpf': 'D2_hpf.pth'}
PAPER_MEAN = np.array([0.0582676, 0.05223386, 0.04381474, 0.0357083, 0.03412902, 0.03680401,
                       0.03999107, 0.03566642, 0.03965081, 0.0267993, 0.01978944], np.float32)
PAPER_STD = np.array([0.03240627, 0.03432253, 0.0354812, 0.0375769, 0.03785412, 0.04992323,
                      0.05884482, 0.05545856, 0.06423746, 0.04211187, 0.03019115], np.float32)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS, STATS = {}, {}


def load_models(model_dir):
    for m, fn in FILES.items():
        p = os.path.join(model_dir, fn)
        if not os.path.exists(p):
            continue
        net = MariNext(11, 15).to(DEV)
        ck = torch.load(p, map_location=DEV)
        ck = {k.replace('decoder', 'decode_head'): v for k, v in ck.items() if ('proj1' not in k) and ('proj2' not in k)}
        net.load_state_dict(ck); net.eval(); MODELS[m] = net
        sf = os.path.join(ROOT, 'utils', 'norm_stats_%s.json' % m)
        st = json.load(open(sf)) if os.path.exists(sf) else None
        STATS[m] = (np.array(st['mean'], np.float32), np.array(st['std'], np.float32)) if st else None
    if 'nearest' not in MODELS:
        raise SystemExit('models/D0_nearest.pth bulunamadı')
    print('Yüklenen modeller:', list(MODELS))


def read_bands(files):
    """Yüklenen dosyalardan dalga boyunu (dosya adındaki sayı) ve diziyi okur, doğrular."""
    warn, bands = [], {}
    for f in files or []:
        path = f if isinstance(f, str) else f.name
        bn = os.path.basename(path)
        m_ = re.search(r'rhorc_(\d{3,4})', bn)
        nums = [int(m_.group(1))] if m_ else [int(x) for x in re.findall(r'(?<!\d)(\d{3,4})(?!\d)', bn)]
        # S2A ve S2B dalga boylari biraz farkli (ör. 2202 / 2186): en yakin banda esle
        wl = next((min(WAVELENGTHS, key=lambda w: abs(w - n)) for n in nums
                   if abs(min(WAVELENGTHS, key=lambda w: abs(w - n)) - n) <= 25), None)
        if wl is None:
            if '_cl_' in os.path.basename(path) or '_conf_' in os.path.basename(path):
                continue  # etiket/güven dosyası, atla
            warn.append('Dalga boyu anlaşılamadı, atlandı: ' + os.path.basename(path)); continue
        with rasterio.open(path) as src:
            bands[wl] = src.read(1).astype(np.float32)
    missing = [w for w in WAVELENGTHS if w not in bands]
    if missing:
        raise gr.Error('Eksik bant(lar): %s nm. 11 bandın hepsi gerekli (dosya adında dalga boyu olmalı, ör. ..._rhorc_492_1.tif).' % missing)
    H = max(b.shape[0] for b in bands.values())
    out = []
    for wl in WAVELENGTHS:
        b = bands[wl]; f = H // b.shape[0]
        if f not in (1, 2, 6) or b.shape[0] * f != H:
            raise gr.Error('%d nm bandının boyutu %s beklenen oranda değil (10/20/60 m → 1/2/6 kat).' % (wl, b.shape))
        out.append((b, 10 * f))
    allv = np.concatenate([b[~np.isnan(b)].ravel() for b, _ in out])
    if allv.size and (np.percentile(allv, 99) > 1.5 or np.percentile(allv, 1) < -0.2):
        warn.append('⚠️ Değer aralığı yansıma (0–1) gibi görünmüyor. Model ACOLITE ile işlenmiş Rayleigh düzeltmeli yansımayla eğitildi; sonuçlar güvenilmez olabilir.')
    expected = {443: 60, 492: 10, 560: 10, 665: 10, 833: 10}
    for wl, r in expected.items():
        if dict(zip(WAVELENGTHS, [x[1] for x in out]))[wl] != r:
            warn.append('⚠️ %d nm bandı beklenen %d m çözünürlükte değil.' % (wl, r))
    return out, warn


def predict(img11, method, use_tta):
    """img11: (11,H,W) ham yansıma. Kayan pencere (240) ile tahmin."""
    if STATS.get(method) is not None:
        mean, std = STATS[method]
    else:  # makaledeki sabit degerler
        mean, std = PAPER_MEAN, PAPER_STD
    x = img11.copy()
    nan = np.isnan(x)
    x[nan] = np.broadcast_to(mean[:, None, None], x.shape)[nan]
    x = (x - mean[:, None, None]) / std[:, None, None]
    _, H, W = x.shape; P = 240; S = 180
    Hp, Wp = max(H, P), max(W, P)
    xp = np.pad(x, ((0, 0), (0, Hp - H), (0, Wp - W)), mode='reflect')
    votes = np.zeros((15, Hp, Wp), np.float32)
    ys = list(range(0, Hp - P + 1, S)) + ([Hp - P] if (Hp - P) % S else [])
    xs = list(range(0, Wp - P + 1, S)) + ([Wp - P] if (Wp - P) % S else [])
    net = MODELS[method]
    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                t = torch.from_numpy(xp[:, y0:y0 + P, x0:x0 + P].copy())[None].to(DEV)
                if use_tta:
                    lg = net(TTA(t)); lg = F.interpolate(lg, size=(P, P), mode='bilinear')
                    pr = TTA(lg.softmax(1).argmax(1), reverse_aggregation=True)[0]
                    votes[:, y0:y0 + P, x0:x0 + P] += np.eye(15, dtype=np.float32)[pr.cpu().numpy()].transpose(2, 0, 1)
                else:
                    lg = F.interpolate(net(t), size=(P, P), mode='bilinear')
                    votes[:, y0:y0 + P, x0:x0 + P] += lg.softmax(1)[0].cpu().numpy()
    return votes.argmax(0)[:H, :W]


def rgb(img11):
    r, g, b = img11[3], img11[2], img11[1]
    st = np.nan_to_num(np.stack([r, g, b], -1))
    lo, hi = np.percentile(st, 2), np.percentile(st, 98)
    return (np.clip((st - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def colorize(pred, base, alpha):
    over = COLORS[pred]
    return (alpha * over + (1 - alpha) * base).astype(np.uint8)


def legend_html(pred_a, pred_b, name_a, name_b):
    n = pred_a.size
    rows = ''
    for c in range(15):
        pa, pb = 100 * (pred_a == c).sum() / n, 100 * (pred_b == c).sum() / n
        if pa < 0.01 and pb < 0.01:
            continue
        col = 'rgb(%d,%d,%d)' % tuple(COLORS[c])
        rows += ('<tr><td><span style="display:inline-block;width:12px;height:12px;background:%s;border:1px solid #888"></span> %s</td>'
                 '<td style="text-align:right">%.2f</td><td style="text-align:right">%.2f</td></tr>' % (col, LABELS[c], pa, pb))
    return ('<table style="font-size:13px"><tr><th>Sınıf</th><th>%s (%%)</th><th>%s (%%)</th></tr>%s</table>' % (name_a, name_b, rows))


def run(files, method_label, use_tta, alpha):
    bands, warn = read_bands(files)
    method = METHODS[method_label]
    if method not in MODELS:
        raise gr.Error('Bu yöntemin modeli yüklenmemiş: ' + FILES[method])
    t0 = time.time(); img_ref = upsample_patch(bands, 'nearest'); p_ref = predict(img_ref, 'nearest', use_tta); t_ref = time.time() - t0
    t0 = time.time(); img_m = upsample_patch(bands, method); p_m = predict(img_m, method, use_tta); t_m = time.time() - t0
    base = rgb(img_ref)
    diff = (p_ref != p_m).mean() * 100
    info = ('**Girdi:** %d×%d piksel (10 m). **Süre:** D0 %.2f s, %s %.2f s. **Haritalar arasında farklı piksel:** %.2f%%' %
            (base.shape[0], base.shape[1], t_ref, method_label.split(' ')[0], t_m, diff))
    if warn:
        info += '\n\n' + '\n\n'.join(warn)
    return (base, colorize(p_ref, base, alpha), colorize(p_m, base, alpha),
            legend_html(p_ref, p_m, 'D0', method_label.split(' ')[0]), info)


def ui():
    with gr.Blocks(title='Deniz Kirliliği Bölütleme – Çözünürlük Eşitleme') as demo:
        gr.Markdown('# Deniz Kirliliği Bölütleme: Çözünürlük Eşitleme Karşılaştırması\n'
                    'Sentinel-2 bantlarınızı (MADOS biçimi, 11 GeoTIFF: 10/20/60 m) yükleyin, yöntemi seçin. '
                    'Sol: en yakın komşu (D0, makaledeki yöntem). Sağ: seçtiğiniz yöntem.')
        with gr.Row():
            with gr.Column(scale=1):
                files = gr.File(label='Bant dosyaları (11 adet .tif)', file_count='multiple', file_types=['.tif', '.tiff'])
                method = gr.Radio(list(METHODS)[1:], value=list(METHODS)[2], label='Karşılaştırılacak yöntem')
                tta = gr.Checkbox(value=True, label='Test zamanı artırımı (8× TTA, daha yavaş ama daha doğru)')
                alpha = gr.Slider(0.2, 1.0, 0.65, step=0.05, label='Harita opaklığı')
                btn = gr.Button('Bölütle', variant='primary')
                info = gr.Markdown()
            with gr.Column(scale=2):
                with gr.Row():
                    im0 = gr.Image(label='RGB kompozit (B4-B3-B2)')
                with gr.Row():
                    im1 = gr.Image(label='D0 – En yakın komşu')
                    im2 = gr.Image(label='Seçilen yöntem')
                tab = gr.HTML()
        btn.click(run, [files, method, tta, alpha], [im0, im1, im2, tab, info])
    return demo


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=os.path.join(ROOT, 'models'))
    ap.add_argument('--share', action='store_true', help='Herkese açık geçici link üret (Kaggle/Colab için)')
    a = ap.parse_args()
    load_models(a.models)
    ui().launch(share=a.share)
