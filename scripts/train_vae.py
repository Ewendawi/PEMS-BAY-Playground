"""Unified training script for CausalVAE and StructuredCausalVAE on PEMS-BAY."""
import argparse
from pathlib import Path
import os
import sys
from datetime import datetime
import yaml

import torch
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

from pemsbay_playground.data_loader import get_dataloaders 
from pemsbay_playground.graph_utils import (
    load_adj_from_pickle,
    normalized_adj,
    load_graph_degree,
    load_graph_for_gnn,
)
from pemsbay_playground.models.causal_vae import CausalVAE
from pemsbay_playground.models.structured_causal_vae import StructuredCausalVAE
from pemsbay_playground.visualize import plot_line, plot_pred_vs_true


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu" and torch.mps.is_available():
    device = torch.device("mps")
print(f"Using device: {device}")

def update_checkpoint_dir(args, model_type, enc_type):
    time_stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # attach model parameters to checkpoint dir
    checkpoint_dir = Path(args.checkpoint_dir) / f"{model_type}_vae_{enc_type}_{time_stamp}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # save args
    args_file = checkpoint_dir / "args.txt"
    with open(args_file, "w") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}: {v}\n")
    
    return checkpoint_dir

def plot_training_curves(fig_dir, train_loss_list, val_loss_list, val_mae_list, Y_pred=None, Y=None):
    # plot training curves
    plot_line(
        train_loss_list,
        title="Training Loss",
        ylabel="Loss",
        save_path=Path(fig_dir) / "train_loss.png"
    )

    plot_line(
        val_loss_list,
        title="Validation Loss",
        ylabel="Loss",
        save_path=Path(fig_dir) / "val_loss.png"
    )

    plot_line(
        val_mae_list,
        title="Validation MAE",
        ylabel="MAE",
        save_path=Path(fig_dir) / "val_mae.png"
    )

    # plot_pred_vs_true(Y_pred[0], Y[0], node_id=10, save_path=Path(fig_dir) / "pred_node10.png")

def train_causal(args, T_in, T_out, train_loader, val_loader, A_norm, enc_type):
    enc = enc_type 
    checkpoint_dir = update_checkpoint_dir(args, "causal", enc)
    model = CausalVAE(
        num_nodes=train_loader.dataset.num_nodes,
        L=T_in,
        T_out=T_out,
        latent_dim_total=args.latent_dim,
        hidden_dim=args.hidden_dim,
        encoder_type=enc,
        A_norm=A_norm,
    ).to(device)

    beta = args.beta
    lambda_dem = args.lambda_dem

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")

    # Quick forward sanity check
    x_test = torch.randn(4, T_in, model.num_nodes).to(device)
    hours = torch.randint(0, 24, (4, T_out), device=device)
    dows = torch.randint(0, 7, (4, T_out), device=device)
    t_test = torch.stack([hours, dows], dim=-1).float()
    y_hat, mu, logvar = model(x_test, t_test)
    print(f"[causal-{enc}] init forward ok, y_hat.mean={y_hat.mean():.4f}, mu.mean={mu.mean():.4f}, logvar.mean={logvar.mean():.4f}")

    tr_tot_list = []
    va_tot_list = []
    va_mae_list = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_tot = tr_rec = tr_kl = tr_d = 0.0
        for x_seq, y_t, time_feat,_ in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x_seq = x_seq.to(device, dtype=torch.float32)
            y_t = y_t.to(device, dtype=torch.float32)
            time_feat = time_feat.to(device, dtype=torch.float32)

            optimizer.zero_grad()
            y_hat, mu, logvar = model(x_seq, time_feat)
            loss, recon_loss, kl, d_loss = model.loss_function(
                y_hat, y_t, mu, logvar, time_feat, beta=beta, lambda_dem=lambda_dem
            )
            loss.backward()
            optimizer.step()

            B = x_seq.size(0)
            tr_tot += loss.item() * B
            tr_rec += recon_loss.item() * B
            tr_kl += kl.item() * B
            tr_d += d_loss.item() * B

        N_tr = len(train_loader.dataset)
        print(
            f"Epoch {epoch} [causal-{enc}] Train {tr_tot/N_tr:.4f} "
            f"(rec {tr_rec/N_tr:.4f}, kl {tr_kl/N_tr:.4f}, d {tr_d/N_tr:.4f})"
        )
        tr_tot_list.append(tr_tot / N_tr)

        model.eval()
        va_tot = va_rec = va_kl = va_d = va_mae = 0.0
        with torch.no_grad():
            for x_seq, y_t, time_feat, _ in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                x_seq = x_seq.to(device, dtype=torch.float32)
                y_t = y_t.to(device, dtype=torch.float32)
                time_feat = time_feat.to(device, dtype=torch.float32)

                y_hat, mu, logvar = model(x_seq, time_feat)
                loss, recon_loss, kl, d_loss = model.loss_function(
                    y_hat, y_t, mu, logvar, time_feat, beta=1e-3, lambda_dem=0.1
                )
                unnormalized_y_hat = val_loader.dataset.unnormalize(y_hat)
                unnormalized_y_t = val_loader.dataset.unnormalize(y_t)
                batch_mae = torch.mean(torch.abs(unnormalized_y_hat - unnormalized_y_t))

                B = x_seq.size(0)
                va_tot += loss.item() * B
                va_rec += recon_loss.item() * B
                va_kl += kl.item() * B
                va_d += d_loss.item() * B
                va_mae += batch_mae.item() * B


        N_va = len(val_loader.dataset)
        val_total = va_tot / N_va
        print(
            f"Epoch {epoch} [causal-{enc}]   Val {val_total:.4f} "
            f"(rec {va_rec/N_va:.4f}, kl {va_kl/N_va:.4f}, d {va_d/N_va:.4f}, mae {va_mae/N_va:.4f})"
        )   
        va_tot_list.append(val_total)
        va_mae_list.append(va_mae / N_va)

        if val_total < best_val:
            best_val = val_total
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_name = f"causal_vae_{enc}_e{epoch}_l{val_total:.4f}_mae{va_mae/N_va:.4f}.pt"
            file_path = checkpoint_dir / ckpt_name
            torch.save(model.state_dict(), file_path)
            print(f"-> saved best model [{enc}]: {file_path}")


    plot_training_curves(
        fig_dir=checkpoint_dir,
        train_loss_list=tr_tot_list,
        val_loss_list=va_tot_list,
        val_mae_list=va_mae_list,
    )
    

def train_structured(args, T_in, T_out, train_loader, val_loader, degree_vec, edge_index, node_feat, enc_type):

    checkpoint_dir = update_checkpoint_dir(args, "structured", enc_type)

    model = StructuredCausalVAE(
        train_loader.dataset.num_nodes,
        T_in,
        T_out=T_out,
        latent_dim_d=args.latent_dim_d,
        latent_dim_s=args.latent_dim_s,
        latent_dim_n=args.latent_dim_n,
        hidden_dim_dec=args.hidden_dim,
        edge_index=edge_index if enc_type == "gnn" else None,
        node_feat=node_feat if enc_type == "gnn" else None,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")

    # Quick forward sanity check
    x_test = torch.randn(4, T_in, train_loader.dataset.num_nodes).to(device)
    hours = torch.randint(0, 24, (4, T_out), device=device)
    dows = torch.randint(0, 7, (4, T_out), device=device)
    t_test = torch.stack([hours, dows], dim=-1).float()
    y_hat, _, _ = model(x_test, t_test, degree_vec)
    print(f"[structured-{enc_type}] init forward ok, y_hat.mean={y_hat.mean():.4f}")

    tr_tot_list = []
    va_tot_list = []
    va_mae_list = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_tot = tr_rec = tr_kl_d = tr_kl_s = tr_kl_n = tr_d = tr_static = 0.0
        for x_seq, y_t, time_feat,_ in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x_seq = x_seq.to(device).float()
            y_t = y_t.to(device).float()
            time_feat = time_feat.to(device).float()

            optimizer.zero_grad()
            y_hat, mus_logvars, zs = model(x_seq, time_feat, degree_vec)
            loss, recon_loss, kl_d, kl_s, kl_n, demand_loss, static_loss = model.loss_function(
                y_hat, y_t, time_feat, mus_logvars, zs
            )
            loss.backward()
            optimizer.step()

            B = x_seq.size(0)
            tr_tot += loss.item() * B
            tr_rec += recon_loss.item() * B
            tr_kl_d += kl_d.item() * B
            tr_kl_s += kl_s.item() * B
            tr_kl_n += kl_n.item() * B
            tr_d += demand_loss.item() * B
            tr_static += static_loss.item() * B

        N_tr = len(train_loader.dataset)
        print(
            f"Epoch {epoch} [structured-{enc_type}] Train {tr_tot/N_tr:.4f} "
            f"(rec {tr_rec/N_tr:.4f}, kl_d {tr_kl_d/N_tr:.4f}, kl_s {tr_kl_s/N_tr:.4f}, "
            f"kl_n {tr_kl_n/N_tr:.4f}, demand {tr_d/N_tr:.4f}, static {tr_static/N_tr:.4f})"
        )
        tr_tot_list.append(tr_tot / N_tr)

        model.eval()
        va_tot = va_rec = va_kl_d = va_kl_s = va_kl_n = va_d = va_static = va_mae = 0.0
        with torch.no_grad():
            for x_seq, y_t, time_feat, _ in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                x_seq = x_seq.to(device).float()
                y_t = y_t.to(device).float()
                time_feat = time_feat.to(device).float()

                y_hat, mus_logvars, zs = model(x_seq, time_feat, degree_vec)
                loss, recon_loss, kl_d, kl_s, kl_n, demand_loss, static_loss = model.loss_function(
                    y_hat, y_t, time_feat, mus_logvars, zs
                )
                
                unnormalized_y_hat = val_loader.dataset.unnormalize(y_hat)
                unnormalized_y_t = val_loader.dataset.unnormalize(y_t)
                batch_mae = torch.mean(torch.abs(unnormalized_y_hat - unnormalized_y_t))

                B = x_seq.size(0)
                va_tot += loss.item() * B
                va_rec += recon_loss.item() * B
                va_kl_d += kl_d.item() * B
                va_kl_s += kl_s.item() * B
                va_kl_n += kl_n.item() * B
                va_d += demand_loss.item() * B
                va_static += static_loss.item() * B
                va_mae += batch_mae.item() * B

        N_va = len(val_loader.dataset)
        val_total = va_tot / N_va
        print(
            f"Epoch {epoch} [structured-{enc_type}]   Val {val_total:.4f} "
            f"(rec {va_rec/N_va:.4f}, kl_d {va_kl_d/N_va:.4f}, kl_s {va_kl_s/N_va:.4f}, "
            f"kl_n {va_kl_n/N_va:.4f}, demand {va_d/N_va:.4f}, static {va_static/N_va:.4f}, mae {va_mae/N_va:.4f})"
        )
        va_tot_list.append(val_total)
        va_mae_list.append(va_mae / N_va)

        if val_total < best_val:
            best_val = val_total
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_name = f"structured_causal_vae_{enc_type}_e{epoch}_l{val_total:.4f}_mae{va_mae/N_va:.4f}.pt"
            file_path = checkpoint_dir / ckpt_name
            torch.save(model.state_dict(), file_path)
            print(f"-> saved best model [structured]: {file_path}")

    plot_training_curves(
        fig_dir=checkpoint_dir,
        train_loss_list=tr_tot_list,
        val_loss_list=va_tot_list,
        val_mae_list=va_mae_list,
        # Y_pred=y_hat.cpu(),
        # Y=y_t.cpu(),
    )   


def main(config):
    args = argparse.Namespace(**config)

    adj_path = f"{args.data_path}/raw/adj_mx_bay.pkl"
    T_in = args.t_in
    T_out = args.t_out

    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size,
        h5_path=f"{args.data_path}/{args.h5_path}",
        t_in=T_in,
        t_out=T_out,
        with_time_feats=True,
        with_env=False,
        with_test=False,
        time_step=args.time_step,
    )

    print(
        f"Num nodes: {train_loader.dataset.num_nodes}, "
        f"train samples: {len(train_loader.dataset)}, val samples: {len(val_loader.dataset)}"
    )

    if args.model == "causalvae":
        A = load_adj_from_pickle(str(adj_path))
        A_norm = torch.from_numpy(normalized_adj(A))

        enc_types = []
        if args.enc_type == "both":
            enc_types = ["adj", "gnn"]
        else:
            enc_types = [args.enc_type]
        for enc_type in enc_types:
            train_causal(args, T_in, T_out, train_loader, val_loader, A_norm, enc_type=enc_type)
    elif args.model == "structured_vae":
        degree_vec_np = load_graph_degree(str(adj_path))
        degree_vec = torch.from_numpy(degree_vec_np).float().to(device)
        edge_index = node_feat = None
        
        enc_types = []
        if args.enc_type == "both":
            enc_types = ["adj", "gnn"]
        else:
            enc_types = [args.enc_type]

        for enc_type in enc_types:
            if enc_type == "gnn":
                edge_index, node_feat = load_graph_for_gnn(str(adj_path))
                edge_index = edge_index.to(device)
                node_feat = node_feat.to(device)
            else:
                edge_index = node_feat = None
            train_structured(args, T_in, T_out, train_loader, val_loader, degree_vec, edge_index, node_feat, enc_type=enc_type)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CausalVAE and StructuredCausalVAE.")
    parser.add_argument("--config", type=str, 
                        required=False, 
                        default="scripts/configs/causalvae.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config

    # config_path = "scripts/configs/causalvae.yaml"  # for quick test
    # config_path = "scripts/configs/structured_vae.yaml"  # for quick test
    
    with open(config_path) as f:
        config = yaml.safe_load(f)

    main(config)
