# scripts/train.py
from pathlib import Path
import sys
import os
from datetime import datetime

import yaml
import torch
import torch.nn as nn
import pickle
import numpy as np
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

from pemsbay_playground.data_loader import get_dataloaders, load_region_assignments  # noqa: E402
from pemsbay_playground.utils_metrics import mae_torch, rmse_torch, mape_torch  # noqa: E402
from pemsbay_playground.models.stgcn_baseline import STGCNBaseline  # noqa: E402
from pemsbay_playground.models.mstgnn import MSTGNN  # noqa: E402
from pemsbay_playground.visualize import plot_line, plot_pred_vs_true  # noqa: E402

def load_adj_hat(data_path="data"):
    _data_path = Path(data_path) / "raw"
    with open(_data_path / "adj_mx_bay.pkl", "rb") as f:
        adj_mx = pickle.load(f, encoding="latin1")
    _, _, A = adj_mx
    A = A.astype(np.float32)
    # 简单 symmetric normalize
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.power(D, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    D_mat = np.diag(D_inv_sqrt)
    A_hat = D_mat @ A @ D_mat
    A_hat = torch.from_numpy(A_hat)
    return A_hat

def update_save_path(args, model_type):
    time_stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # attach model parameters to checkpoint dir
    save_path = Path(f"{args['checkpoint_dir']}/{model_type}_{time_stamp}")
    save_path.mkdir(parents=True, exist_ok=True)

    # save args
    args_file = save_path / "args.txt"
    with open(args_file, "w") as f:
        for k, v in sorted(args.items()):
            f.write(f"{k}: {v}\n")
    
    return save_path

def train(config_path, data_path="data"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    h5_path = f"{data_path}/{cfg['h5_path']}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        if torch.mps.is_available():
            device = torch.device("mps")
    print("Using device:", device)
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=cfg["batch_size"],
        h5_path=h5_path,
        t_in=cfg["t_in"],
        t_out=cfg["t_out"],
        time_step=cfg["time_step"],
    )

    A_hat = load_adj_hat(data_path=data_path).to(device)

    if cfg["model"] == "baseline":
        model = STGCNBaseline(cfg["t_out"], cfg["hidden_dim"])
    else:
        model = MSTGNN(t_out=cfg["t_out"], 
                       hidden_dim=cfg["hidden_dim"], 
                       region_assign=load_region_assignments(data_path=data_path))
    epochs = cfg["epochs"]

    model = model.to(device)
    lr = cfg["lr"]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.3, patience=5 
    )
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer, T_max=epochs
    # )
    loss_fn = nn.L1Loss()

    best_val = 1e9
    save_path = update_save_path(cfg, cfg["model"])
    best_ckpt_path = None

    train_loss_list = []
    val_mae_list = []
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X, Y, _ in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            X = X.to(device)  # [B, T_in, N, 1]
            Y = Y.to(device)
            optimizer.zero_grad()
            Y_pred = model(X, A_hat)
            loss = loss_fn(Y_pred, Y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X.size(0)
        train_loss /= len(train_loader.dataset)
        train_loss_list.append(train_loss)

        # val
        model.eval()
        val_mae = 0
        with torch.no_grad():
            for X, Y, _ in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                X = X.to(device)
                Y = Y.to(device)
                Y_pred = model(X, A_hat)
                unnormalized_Y_pred = val_loader.dataset.unnormalize(Y_pred)
                unnormalized_Y = val_loader.dataset.unnormalize(Y)
                val_mae += mae_torch(unnormalized_Y_pred, unnormalized_Y).item() * X.size(0)
        val_mae /= len(val_loader.dataset)
        val_mae_list.append(val_mae)
        print(f"[Epoch {epoch}] train_loss={train_loss:.4f}, val_MAE={val_mae:.4f}")

        scheduler.step(val_mae)

        if val_mae < best_val:
            best_val = val_mae
            ckpt_name = f"{cfg['model']}_e{epoch}_mae{val_mae:.4f}.pt"
            file_path = save_path / ckpt_name
            torch.save(model.state_dict(), file_path)
            print("  -> saved best model to", file_path)
            best_ckpt_path = file_path

    fig_dir = save_path
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    # plot training curves
    plot_line(
        train_loss_list,
        title="Training Loss",
        ylabel="L1 Loss",
        save_path=Path(fig_dir) / "train_loss.png"
    )
    plot_line(
        val_mae_list,
        title="Validation MAE",
        ylabel="MAE",
        save_path=Path(fig_dir) / "val_mae.png"
    )

    # test
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    model.eval()
    test_mae = 0
    test_rmse = 0
    test_mape = 0
    with torch.no_grad():
        for X, Y, _ in test_loader:
            X = X.to(device)
            Y = Y.to(device)
            Y_pred = model(X, A_hat)
            Y_pred = test_loader.dataset.unnormalize(Y_pred)
            Y = test_loader.dataset.unnormalize(Y)
            test_mae += mae_torch(Y_pred, Y).item() * X.size(0)
            test_rmse += rmse_torch(Y_pred, Y).item() * X.size(0)
            test_mape += mape_torch(Y_pred, Y).item() * X.size(0)
    n = len(test_loader.dataset)
    print(f"Test MAE={test_mae/n:.4f}, RMSE={test_rmse/n:.4f}, MAPE={test_mape/n:.4f}")

    # plot prediction vs true for a sample node
    plot_pred_vs_true(Y_pred[0], Y[0], node_id=10, save_path=Path(fig_dir) / "pred_node10.png")


if __name__ == "__main__":

    env = get_environment()

    if env == 'local':
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, 
                            required=False, 
                            default="scripts/configs/baseline.yaml",
                            help="Path to config YAML file")
        args = parser.parse_args()
        config_path = args.config

        # config_path = "scripts/configs/baseline.yaml"  # for quick test
        # config_path = "scripts/configs/multiscale.yaml"  # for quick test

        train(config_path)

