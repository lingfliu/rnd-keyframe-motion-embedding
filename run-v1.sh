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
  --w-rec 0.5 \
  --w-smooth 0.1 \
  --w-scale 0.1 \
  --w-dyn 0.2 \
  --w-cov 0.02 \
  --w-div 0.02 \
  --w-ent 0.01 \
  --w-col 0.05 \
  --w-tcov 0.05 \
  --w-end 0.05