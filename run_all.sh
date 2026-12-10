#!/usr/bin/env bash
# Full experiment: 5 models + 1 ablation, then tables/figures.
#   bash run_all.sh                 # default 15 epochs per model
#   EPOCHS=3 bash run_all.sh        # quick dry-run
# Safe to stop (Ctrl+C) and start again: finished runs are skipped,
# an interrupted run continues from its last finished epoch.
set -e
EPOCHS=${EPOCHS:-15}
BS=${BS:-16}

run() {  # run <run_name> <train.py args...>
  name=$1; shift
  if [ -f "runs/$name/test_metrics.json" ]; then
    echo ">>> $name already finished, skipping"
  else
    python train.py "$@" --epochs $EPOCHS --batch_size $BS --resume
  fi
}

run unet_scratch           --model unet_scratch           --lr 1e-3
run unet_resnet34          --model unet_resnet34          --lr 3e-4
run fpn_resnet34           --model fpn_resnet34           --lr 3e-4
run deeplabv3plus_resnet34 --model deeplabv3plus_resnet34 --lr 3e-4
run segformer_b0           --model segformer_b0           --lr 2e-4 ${SEGFORMER_ARGS:-}
run unet_resnet34_noprt    --model unet_resnet34 --no_pretrained --lr 1e-3

python compare.py
