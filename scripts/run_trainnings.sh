#!/bin/bash

# Run baseline training
python scripts/train.py --config scripts/configs/baseline.yaml

# Run multiscale training
python scripts/train.py --config scripts/configs/multiscale.yaml

# Run CausalVAE training
python scripts/train_vae.py --config scripts/configs/causalvae.yaml

# Run StructuredCausalVAE training
python scripts/train_vae.py --config scripts/configs/structured_vae.yaml

# Run SCM training
python scripts/train_scm.py --config scripts/configs/scm.yaml

# Run SCM Predictor training
# Change the `world_model_ckpt` path in `scripts/configs/scm_predictor.yaml` before running
# python scripts/train_scm_predictor.py --config scripts/configs/scm_predictor.yaml