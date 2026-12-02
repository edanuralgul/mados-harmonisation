# -*- coding: utf-8 -*-
"""
upsampling.py - Cozunurluk esitleme yontemleri (D0, D1, D2).

Yontem UPSAMPLE_METHOD ortam degiskeniyle secilir:
    nearest : D0 - en yakin komsu (orijinal MADOS kodu ile ayni)
    bicubic : D1 - bikubik interpolasyon (kontrol)
    hpf     : D2 - HPF tipi keskinlestirme (10 m bantlardan ayrinti aktarimi)
    hpf20   : D5a - HPF sadece 20 m bantlara, 60 m bant en yakin komsu
    hpf60   : D5b - HPF sadece 60 m banda, 20 m bantlar en yakin komsu

HPF: 10 m bantlarin (B2, B3, B4, B8) ortalamasindan sentetik pankromatik (pan)
bant uretilir. Pan bandi hedef bandin cozunurlugune indirilip geri buyutulur;
aradaki fark (yuksek frekansli ayrinti), bikubik buyutulmus banda bir kazanc
katsayisiyla eklenir. Kazanc, dusuk cozunurlukte bant ile pan arasindaki
regresyon egimidir (g = cov(bant, pan) / var(pan)); bant pan ile iliskisizse
(ornegin SWIR'de koyu su) neredeyse hic ayrinti eklenmez.
"""
import os
import numpy as np
import cv2

METHODS = ('nearest', 'bicubic', 'hpf', 'hpf20', 'hpf60')
# hpf20 / hpf60 (D5a / D5b ablation): HPF yalnizca 20 m (veya yalnizca 60 m) bantlara
# uygulanir, diger dusuk cozunurluklu bantlar D0 gibi en yakin komsu ile buyutulur.
METHOD = os.environ.get('UPSAMPLE_METHOD', 'nearest').strip().lower()
if METHOD not in METHODS:
    raise ValueError('UPSAMPLE_METHOD %s olamaz; secenekler: %s' % (METHOD, METHODS))


def _fill_nan(arr):
    """NaN pikselleri bandin ortalamasiyla doldurur; maskeyi de dondurur."""
    arr = arr.astype(np.float32)
    mask = np.isnan(arr)
    if mask.any():
        fill = np.nanmean(arr) if (~mask).any() else 0.0
        arr = np.where(mask, fill, arr).astype(np.float32)
    return arr, mask


def _nearest(arr, f):
    return np.repeat(np.repeat(arr, f, axis=0), f, axis=1)


def _bicubic(arr, out_hw):
    h, w = out_hw
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_CUBIC)


def make_pan(ten_m_bands):
    """10 m bantlardan sentetik pankromatik bant (ortalama)."""
    filled = [_fill_nan(b)[0] for b in ten_m_bands]
    return np.mean(np.stack(filled), axis=0).astype(np.float32)


def upsample_band(arr, factor, method=None, pan=None):
    """Tek bir bandi `factor` kat buyutur. pan: hedef cozunurlukte rehber bant (hpf icin)."""
    method = method or METHOD
    if factor == 1:
        return arr
    h, w = arr.shape
    out_hw = (h * factor, w * factor)

    if method == 'nearest':
        return _nearest(arr, factor)

    filled, mask = _fill_nan(arr)
    lo, hi = float(filled.min()), float(filled.max())
    up = _bicubic(filled, out_hw)

    if method == 'bicubic':
        out = np.clip(up, lo, hi)
    elif method == 'hpf':
        if pan is None:
            raise ValueError('hpf yontemi icin pan bandi gerekli')
        pan_low = cv2.resize(pan, (w, h), interpolation=cv2.INTER_AREA)
        pan_smooth = _bicubic(pan_low, out_hw)
        detail = pan - pan_smooth
        valid = ~mask
        x = pan_low[valid].astype(np.float64)
        y = filled[valid].astype(np.float64)
        var = x.var() if x.size > 1 else 0.0
        g = float(((x - x.mean()) * (y - y.mean())).mean() / var) if var > 1e-12 else 0.0
        g = float(np.clip(g, 0.0, 5.0))
        out = np.maximum(up + g * detail, lo)
    else:
        raise ValueError(method)

    out = out.astype(np.float32)
    if mask.any():  # NaN pikseller orijinal kodla ayni sekilde NaN kalsin
        out[_nearest(mask, factor)] = np.nan
    return out


def upsample_patch(bands, method=None):
    """bands: [(dizi, cozunurluk_m), ...] bant sirasinda. (11, H, W) dizi dondurur."""
    method = method or METHOD
    tens = [a for a, r in bands if r == 10]
    pan = make_pan(tens) if method.startswith('hpf') else None
    if method in ('hpf20', 'hpf60'):
        grp = int(method[3:])
        out = [upsample_band(a, r // 10, 'hpf' if r == grp else 'nearest', pan) for a, r in bands]
    else:
        out = [upsample_band(a, r // 10, method, pan) for a, r in bands]
    return np.stack(out)
