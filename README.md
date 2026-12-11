# Sentinel-2 Çözünürlük Eşitlemenin Deniz Kirliliği Bölütlemesine Etkisi (MADOS / MariNeXt)

Bu depo, Kikaki vd. (2024) tarafından önerilen **MariNeXt** modelini ve **MADOS** veri setini temel alır
([resmî kod](https://github.com/gkakogeorgiou/mados), DOI: 10.1016/j.isprsjprs.2024.02.017).
Model, veri bölünmesi ve eğitim ayarları sabit tutulmuş, **yalnızca 20 m ve 60 m bantların 10 m'ye
taşınma yöntemi** değiştirilmiştir.

| Kod | Yöntem | Açıklama |
|---|---|---|
| D0 | En yakın komşu | Makaledeki yöntem (temel) |
| D1 | Bikübik | Kontrol: yalnızca "yumuşak büyütme" |
| D2 | HPF keskinleştirme | 10 m bantlardan türetilen sentetik pankromatik bandın yüksek frekanslı ayrıntısı, regresyon kazancıyla düşük çözünürlüklü banda eklenir (önerilen yöntem) |
| D6 | D0 modeli + D1/D2 girdisi | Yeniden eğitim yok; yöntem yalnızca testte değiştirilir |
| D5a / D5b | HPF yalnız 20 m / yalnız 60 m | Bant grubu ablasyonu için hazır yapılandırma (`hpf20`, `hpf60`; makaledeki deneylerde çalıştırılmadı) |

## Sonuçlar (MADOS test kümesi, 5 tohum, ortalama ± standart sapma)

| Yöntem | mIoU (%) | Makro-F1 (%) | Genel doğruluk (%) |
|---|---|---|---|
| Makale (yayımlanan MariNeXt) | 64,3 | 76,0 | 89,1 |
| D0 – En yakın komşu (bizim yeniden eğitimimiz) | 55,6 ± 3,3 | 67,6 ± 3,7 | 85,4 |
| D1 – Bikübik | 53,9 ± 5,1 | 65,8 ± 5,3 | 87,4 |
| **D2 – HPF (önerilen)** | **58,0 ± 3,1** | **69,9 ± 2,7** | 87,3 |

D2, beş tohumun dördünde D0'dan iyidir; ancak +2,4 puanlık fark tohum değişkenliğinden küçüktür ve sahne düzeyinde
bootstrap %95 güven aralığı ([−1,7; 4,0]) sıfırı içerir. Ayrıntılı tablolar `results/` klasöründedir
(`tablo_yontemler.csv`, `tablo_bootstrap.csv`, `tablo_sinif_iou.csv`, `wald_test.csv`, `ozet.txt`).

## Resmî koda göre değişiklikler
- `utils/upsampling.py` (yeni): D0/D1/D2 yöntemleri. D0, resmî koddaki `rasterio` en yakın komşu çıktısıyla birebir aynıdır.
- `utils/dataset.py`: Bantlar yerel çözünürlükte okunur, `UPSAMPLE_METHOD` ortam değişkenindeki yöntemle büyütülür; her yöntem için eğitim kümesinden hesaplanan normalizasyon kullanılır.
- `marinext/train.py`: `SEED` ortam değişkeni ile tohum; doğrulama mIoU'suna göre en iyi EMA modeli `best/` klasörüne kaydedilir; `history.csv` (kayıp ve mIoU eğrileri).
- `marinext/eval_save.py` (yeni): Test değerlendirmesi (8× TTA) ve yama bazlı karışıklık matrisleri (sahne bazlı bootstrap için).
- `utils/compute_norm_stats.py`, `utils/wald_eval.py` (yeni): Normalizasyon istatistikleri; Wald protokolüyle RMSE/SAM.
- `app.py` (yeni): Gradio web prototipi.
- `analiz/analyze.py`, `analiz/static_figs.py` (yeni): Tablolar, sahne bazlı bootstrap + Holm testi ve makaledeki tüm grafikler
  (`FIG_LANG=tr` ile Türkçe etiketli sürüm).

## Kurulum
```bash
conda create -n mados python=3.8.15 && conda activate mados
conda install -c conda-forge gdal==3.3.2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113 \
    -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11/index.html
pip install gradio==4.44.1
```
MADOS veri setini [Zenodo](https://doi.org/10.5281/zenodo.10664073)'dan indirip `data/MADOS` altına açın.

## Çalıştırma
```bash
# 1) Normalizasyon istatistikleri (her yöntem için bir kez)
UPSAMPLE_METHOD=hpf python utils/compute_norm_stats.py --path data/MADOS

# 2) Eğitim (ör. D2, tohum 1)
UPSAMPLE_METHOD=hpf SEED=1 python marinext/train.py --path data/MADOS --checkpoint_path runs/D2_hpf_s1

# 3) Test değerlendirmesi
UPSAMPLE_METHOD=hpf python marinext/eval_save.py --path data/MADOS \
    --model_file runs/D2_hpf_s1/best/model_ema.pth --out runs/results/D2_hpf_s1.npz

# Tüm kuyruk (GPU 0'da): bash run_queue.sh 0 data/MADOS runs hpf:0 hpf:1 hpf:2

# 4) Spektral kalite (Wald RMSE/SAM)
python utils/wald_eval.py --path data/MADOS --out runs/results/wald_test.csv
```
Deneylerin tamamı Kaggle'da (2× T4) `mados_deneyler.ipynb` ile çalıştırılmıştır
(oturum A: D1/D2 tohum 0–2, B: D0 tohum 0–2 + D6 + Wald, C: D0/D1/D2 tohum 3–4 + D6).

```bash
# 5) Tablolar ve grafikler (Kaggle çıktıları runs/ altında birleştirildikten sonra)
python analiz/analyze.py --runs runs --out analiz_cikti
FIG_LANG=tr python analiz/analyze.py --runs runs --out analiz_cikti_tr
```

## Web prototipi

**1. Model dosyalarını indirin.** Eğitilmiş üç model (D0, D1, D2; her biri ~17 MB) Google Drive'da:
[MariNeXt_prototip_modelleri.zip](https://drive.google.com/file/d/1a1LJ_UQviQVuNSwyKxeID8QioAdaN3Pn/view?usp=sharing) (47 MB).
Zip'i deponun ana klasöründe açın; dosyalar `models/` klasörüne gelir:

```
models/D0_nearest.pth   # en yakın komşu ile eğitilmiş model
models/D1_bicubic.pth   # bikübik ile eğitilmiş model
models/D2_hpf.pth       # HPF ayrıntı aktarımı ile eğitilmiş model
```

Üç model de tohum 3 eğitiminin en iyi doğrulama mIoU'lu EMA ağırlıklarıdır (demo videosundaki modeller).
Her yöntemin normalizasyon istatistikleri depoda hazırdır: `utils/norm_stats_{nearest,bicubic,hpf}.json`.

**2. Prototipi başlatın** (Kurulum bölümündeki ortam etkinken):

```bash
python app.py --models models            # yerel: http://127.0.0.1:7860
python app.py --models models --share    # Kaggle/Colab: herkese açık geçici link
```

Kaggle'da hazır yol: `mados_deneyler.ipynb` içinde `OTURUM = "DEMO"` seçip çalıştırın.
`--share` bağlantısı oluşmazsa uygulama yine `http://127.0.0.1:7860` adresinde çalışır.
Arayüzde MADOS biçimindeki 11 bant dosyasını (`*_rhorc_<dalga boyu>_<n>.tif`) yükleyin, yöntemi seçin;
D0 ile seçilen yöntemin bölütleme haritaları, sınıf alan yüzdeleri ve girdi uyarıları yan yana gösterilir.
Model ACOLITE ile işlenmiş Rayleigh düzeltmeli yansımayla eğitildiğinden, farklı ürünlerde sonuçlar güvenilmez olabilir.

## Lisans ve atıf
Resmî MADOS kodunun lisansı (LICENSE) geçerlidir. Lütfen temel makaleye atıf yapın:
Kikaki, K., Kakogeorgiou, I., Hoteit, I., Karantzalos, K. (2024). Detecting marine pollutants and sea surface
features with deep learning in Sentinel-2 imagery. *ISPRS J. Photogramm. Remote Sens.*, 210, 39–54.
