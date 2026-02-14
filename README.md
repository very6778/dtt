# DTT ANE Distill Bundle

Bu klasor GitHub'a yuklemek ve Colab'da hizli distill calistirmak icin hazirlandi.

## Icerik

- `dttnet_pytorch_repo/`: DTTNet orijinal kodu (`.git` disarida tutuldu)
- `dtt_ane_rewrite/`: ANE core ve distill scriptleri
  - `dtt_ane_core.py`
  - `bandsequence_ane.py`
  - `distill_dtt_core.py`
  - `quick_distill_from_wav.py`
  - `mini_eval_teacher_gap.py`
- `checkpoints/`: teacher checkpoint klasoru (lokalde `vocalsg32_ep4082.ckpt` kopyalandi)
- `student_init/`: baslangic student checkpoint (`student_last.pt`)
- `data/train_mix/`, `data/eval_mix/`: wav dataset klasorleri

## Not

`.gitignore` buyuk binary dosyalari commit disi tutar (`.ckpt`, `.pt`, `.wav`).
GitHub'a kodu atip, checkpoint ve wav dosyalarini Drive/Colab tarafina ayri koyman onerilir.

## Hizli Distill (MPS/Colab GPU)

```bash
PYTHONPATH=.:dttnet_pytorch_repo python dtt_ane_rewrite/quick_distill_from_wav.py \
  --model-name vocals \
  --teacher-ckpt checkpoints/vocalsg32_ep4082.ckpt \
  --wav data/train_mix/sample.wav \
  --device mps \
  --steps 80 \
  --lr 2e-5 \
  --batch-size 1 \
  --clip-grad 1.0 \
  --freeze-bn \
  --start-ckpt student_init/student_last.pt \
  --out-dir runs/quick_distill_vocals_mps80_bnfreeze
```

## Mini Gap Eval

```bash
PYTHONPATH=.:dttnet_pytorch_repo python dtt_ane_rewrite/mini_eval_teacher_gap.py \
  --model-name vocals \
  --teacher-ckpt checkpoints/vocalsg32_ep4082.ckpt \
  --student-ckpt runs/quick_distill_vocals_mps80_bnfreeze/student_last.pt \
  --wav data/eval_mix/sample.wav \
  --chunks 8 \
  --out runs/mini_eval_vocals.json
```
