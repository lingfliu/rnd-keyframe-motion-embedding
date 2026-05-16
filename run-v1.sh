#!/bin/bash

PYTHONPATH=src python src/train.py \
  --run-dir runs/src_train_v2 \
  --epochs 800 \
  --batch-size 32 \
  --lr 1e-3 \
  --seq-len 96 \
  --hidden-dim 576 \
  --layers 2 \
  --num-heads 4 \
  --num-keyframes 8 \
  --dt 1.0 \
  --min-center-distance 4.0 \
  --min-assignment-mass 0.02 \
  --dyn-acc-weight 0.5 \
  --w-rec 1.0 \
  --w-kcount 0.02 \
  --w-mkin 0.05
