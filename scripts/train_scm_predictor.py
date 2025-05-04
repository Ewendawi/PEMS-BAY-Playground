import argparse
import os
import sys
from pathlib import Path
import yaml

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

def get_environment():
    if 'google.colab' in sys.modules:
        return 'colab'
    elif 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
        return 'kaggle'
    else:
        return 'local'

if get_environment() == 'local':
    # Ensure the project root is importable when running this script directly.
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from pemsbay_playground.data_loader import get_dataloaders# noqa: E402
from pemsbay_playground.models.latent_scm_world_model import LatentSCMWorldModel, PredictorNet,  LatentSequencePredictor  # noqa: E402
from pemsbay_playground.visualize import plot_line  # noqa: E402

def _train_predictor(args, predictor, train_loader, val_loader, world_model, device, feature_type, save_root):

    # use the class name
    model_name = type(predictor).__name__

    optimizer = torch.optim.Adam(predictor.parameters(), lr=args.lr)
    criterion = nn.L1Loss()

    best_val = float("inf")
    train_history = []
    val_history = []
    mae_history = []

    for epoch in range(1, args.epochs + 1):
        # ---- train ----
        predictor.train()
        train_loss = 0.0
        n_tr = 0
        for x_seq, y_seq, _time_feat, ts in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x_seq = x_seq.to(device, dtype=torch.float32)  # [B, L, N]
            y = y_seq.to(device, dtype=torch.float32)  # [B, T_out, N]

            # features come from frozen world_model (no grad), but predictor still learns.
            with torch.no_grad():
                x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = world_model(x_seq)

            feats = z_inv if feature_type == "z_inv" else z_t1

            optimizer.zero_grad()
            preds = predictor(feats)  # [B, T_out, N]

            if hasattr(predictor, 'decode_sequence'):
                preds = predictor.decode_sequence(preds, world_model.decoder)

            loss = criterion(preds, y)
            loss.backward()
            loss = loss.mean()
            optimizer.step()

            B = y.size(0)
            train_loss += loss.item() * B
            n_tr += B

        train_loss /= max(1, n_tr)
        train_history.append(train_loss)

        # ---- val ----
        predictor.eval()
        val_loss = 0.0
        val_mae = 0.0
        n_va = 0
        with torch.no_grad():
            for x_seq, y_seq, _time_feat, _ in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                x_seq = x_seq.to(device, dtype=torch.float32)  # [B, L, N]
                y = y_seq.to(device, dtype=torch.float32)  # [B, T_out, N]

                # features come from frozen world_model (no grad), but predictor still learns.
                with torch.no_grad():
                    x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = world_model(x_seq)

                feats = z_inv if feature_type == "z_inv" else z_t1

                preds = predictor(feats)
                if hasattr(predictor, 'decode_sequence'):
                    preds = predictor.decode_sequence(preds, world_model.decoder)
                loss = criterion(preds, y)

                unnormalized_preds = val_loader.dataset.unnormalize(preds)
                unnormalized_y = val_loader.dataset.unnormalize(y)
                batch_mae = torch.mean(torch.abs(unnormalized_preds - unnormalized_y))
                B = y.size(0)
                val_loss += loss.item() * B
                val_mae += batch_mae.item() * B
                n_va += B
        val_loss /= max(1, n_va)
        val_mae /= max(1, n_va)
        val_history.append(val_loss)
        mae_history.append(val_mae)

        print(f"Epoch {epoch:03d} | train L1 {train_loss:.4f} | val L1 {val_loss:.4f} | val MAE {val_mae:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            save_path = save_root / f"{model_name}_{feature_type}_epoch{epoch:03d}_val{val_loss:.4f}_mae{val_mae:.4f}.pth"
            torch.save({"predictor": predictor.state_dict(), "feature_type": feature_type}, save_path)
            print(f"  -> saved best predictor to {save_path}")

    plot_line(
        train_history,
        title=f"{feature_type} Train L1 Loss",
        ylabel="L1 Loss",
        save_path=str(save_root / f"{model_name}_{feature_type}_train_loss.png"),
    )
    plot_line(
        val_history,
        title=f"{feature_type} Val L1 Loss",
        ylabel="L1 Loss",
        save_path=str(save_root / f"{model_name}_{feature_type}_val_loss.png"),
    )

    plot_line(
        mae_history,
        title=f"{feature_type} Val MAE",
        ylabel="MAE",
        save_path=str(save_root / f"{model_name}_{feature_type}_val_mae.png"),
    )

def train_predictor(args, feature_type: str = "z_t1"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and torch.mps.is_available():
        device = torch.device("mps")
    print(f"Using device: {device}")

    save_root = Path(args.world_model_ckpt).resolve().parent
    args.save_dir = str(save_root)
    os.makedirs(save_root, exist_ok=True)
    print(f"Saving all artifacts to {save_root}")

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size,
        h5_path=f"{args.data_path}/{args.h5_path}",
        t_in=args.t_in,
        t_out=args.t_out,
        with_time_feats=True,
        with_env=False,
        with_test=False,
        time_step=args.time_step,
    )

    num_nodes = train_loader.dataset.num_nodes
    print(f"num_nodes = {num_nodes}, T_out = {args.t_out}")

    # ----- Load trained world model -----
    ckpt = torch.load(args.world_model_ckpt, map_location=device, weights_only=False)
    world_model = LatentSCMWorldModel(
        num_nodes=num_nodes,
        L=args.t_in,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        num_env=args.num_env,
        damping=args.damping,
    ).to(device)
    world_model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    world_model.eval()

    # determine feature dim
    with torch.no_grad():
        x_sample, y_sample, _, _ = next(iter(train_loader))
        x_sample = x_sample.to(device, dtype=torch.float32)
        _, _, z_t, z_t1, z_env, z_inv = world_model(x_sample)
        if feature_type == "z_inv":
            in_dim = z_inv.size(1)
        else:
            in_dim = z_t1.size(1)
    print(f"Feature type = {feature_type}, in_dim = {in_dim}")

    predictor = PredictorNet(in_dim, num_nodes, args.t_out, hidden_dim=args.pred_hidden).to(device)
    _train_predictor(
        args,
        predictor,
        train_loader,
        val_loader,
        world_model,
        device,
        feature_type,
        save_root,
    )

    latentSequencePredictor = LatentSequencePredictor(in_dim, args.t_out, hidden_dim=args.pred_hidden).to(device)
    _train_predictor(
        args,
        latentSequencePredictor,
        train_loader,
        val_loader,
        world_model,
        device,
        feature_type,
        save_root,
    )
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SCM predictor.")
    parser.add_argument("--config", type=str, required=False, default="scripts/configs/scm_predictor.yaml", help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config

    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    args = argparse.Namespace(**config)

    train_predictor(args, feature_type=args.feature_type)
