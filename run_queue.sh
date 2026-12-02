#!/bin/bash
# Kullanim: bash run_queue.sh <GPU_NO> <VERI_YOLU> <CIKTI_KLASORU> yontem:tohum [yontem:tohum ...]
# Ornek:    bash run_queue.sh 0 /tmp/data/MADOS /kaggle/working/runs hpf:0 hpf:1 hpf:2
# Her egitimden sonra en iyi (dogrulama mIoU) model test kumesinde degerlendirilir.
GPU=$1; DATA=$2; OUT=$3; shift 3
PY=${PY:-/tmp/env/bin/python}
cd "$(dirname "$0")"
for job in "$@"; do
  M=${job%%:*}; S=${job##*:}
  case $M in nearest) D=D0;; bicubic) D=D1;; hpf) D=D2;; hpf20) D=D5a;; hpf60) D=D5b;; esac
  TAG=${D}_${M}_s${S}
  mkdir -p "$OUT/$TAG"
  if [ -f "$OUT/$TAG/DONE" ]; then echo "[$TAG] zaten bitmis, atlaniyor"; continue; fi
  echo "[$TAG] egitim basladi: $(date)"
  START=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU UPSAMPLE_METHOD=$M SEED=$S $PY marinext/train.py --path "$DATA" \
      --epochs ${EPOCHS:-80} --checkpoint_path "$OUT/$TAG" --tensorboard "$TAG" > "$OUT/$TAG/train_stdout.log" 2>&1
  echo $(( $(date +%s) - START )) > "$OUT/$TAG/train_seconds.txt"
  echo "[$TAG] egitim bitti: $(date) | en iyi epok: $(cat $OUT/$TAG/best/best_epoch.txt 2>/dev/null)"
  CUDA_VISIBLE_DEVICES=$GPU UPSAMPLE_METHOD=$M $PY marinext/eval_save.py --path "$DATA" \
      --model_file "$OUT/$TAG/best/model_ema.pth" --out "$OUT/results/${TAG}.npz" > "$OUT/$TAG/eval.log" 2>&1
  grep -m1 "mIoU" "$OUT/$TAG/eval.log"
  rm -rf "$OUT/$TAG/last"   # yer kazanmak icin; en iyi model 'best' klasorunde kalir
  touch "$OUT/$TAG/DONE"
done
