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

## Resmî koda göre değişiklikler
- `utils/upsampling.py` (yeni): D0/D1/D2 yöntemleri. D0, resmî koddaki `rasterio` en yakın komşu çıktısıyla birebir aynıdır.
- `utils/dataset.py`: Bantlar yerel çözünürlükte okunur, `UPSAMPLE_METHOD` ortam değişkenindeki yöntemle büyütülür; her yöntem için eğitim kümesinden hesaplanan normalizasyon kullanılır.
- `marinext/train.py`: `SEED` ortam değişkeni ile tohum; doğrulama mIoU'suna göre en iyi EMA modeli `best/` klasörüne kaydedilir; `history.csv` (kayıp ve mIoU eğrileri).
- `marinext/eval_save.py` (yeni): Test değerlendirmesi (8× TTA) ve yama bazlı karışıklık matrisleri (sahne bazlı bootstrap için).
- `utils/compute_norm_stats.py`, `utils/wald_eval.py` (yeni): Normalizasyon istatistikleri; Wald protokolüyle RMSE/SAM.
- `app.py` (yeni): Gradio web prototipi.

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
Deneylerin tamamı Kaggle'da (2× T4) `mados_deneyler.ipynb` ile çalıştırılmıştır.

## Web prototipi
```bash
# models/ klasörüne D0_nearest.pth, D1_bicubic.pth, D2_hpf.pth koyun
python app.py --models models            # yerel: http://127.0.0.1:7860
python app.py --models models --share    # Kaggle/Colab: herkese açık geçici link
```
Arayüzde MADOS biçimindeki 11 bant dosyasını (`*_rhorc_<dalga boyu>_<n>.tif`) yükleyin, yöntemi seçin;
D0 ile seçilen yöntemin bölütleme haritaları, sınıf alan yüzdeleri ve girdi uyarıları yan yana gösterilir.
Model ACOLITE ile işlenmiş Rayleigh düzeltmeli yansımayla eğitildiğinden, farklı ürünlerde sonuçlar güvenilmez olabilir.

## Lisans ve atıf
Resmî MADOS kodunun lisansı (LICENSE) geçerlidir. Lütfen temel makaleye atıf yapın:
Kikaki, K., Kakogeorgiou, I., Hoteit, I., Karantzalos, K. (2024). Detecting marine pollutants and sea surface
features with deep learning in Sentinel-2 imagery. *ISPRS J. Photogramm. Remote Sens.*, 210, 39–54.
