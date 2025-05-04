#! /bin/bash

# Run Prediction Evaluation
# Change the `*_ckpt` path in `scripts/configs/eval.yaml` before running
python scripts/eval.py --config scripts/configs/eval.yaml

# Run Causal Effect Evaluation
# Change the `eval_weight_*` path in `scripts/configs/*vae.yaml` before running
python scripts/eval_vae.py --config scripts/configs/causalvae.yaml
python scripts/eval_vae.py --config scripts/configs/structured_vae.yaml


# Run SCM Evaluation
# Change the `ckpt_path` path in `scripts/configs/scm.yaml` before running
python scripts/eval_scm.py --config scripts/configs/scm.yaml

