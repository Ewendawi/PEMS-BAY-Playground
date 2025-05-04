"""Unified evaluation script for CausalVAE and StructuredCausalVAE on PEMS-BAY."""
import argparse
import os
import sys
from pathlib import Path

import math

import matplotlib
import yaml

matplotlib.use("Agg")  # Headless-friendly
import matplotlib.pyplot as plt
import numpy as np
import torch


def get_environment():
    if "google.colab" in sys.modules:
        return "colab"
    elif "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    else:
        return "local"


if get_environment() == "local":
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from pemsbay_playground.data_loader import get_data_loader# noqa: E402
from pemsbay_playground.graph_utils import (  # noqa: E402
    load_adj_from_pickle,
    load_graph_degree,
    load_graph_for_gnn,
    normalized_adj,
)
from pemsbay_playground.models.causal_vae import CausalVAE  # noqa: E402
from pemsbay_playground.models.structured_causal_vae import StructuredCausalVAE  # noqa: E402


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def summarize_error(abs_error):
    """Print global and per-node MAE statistics from absolute error tensor.

    Expected effect:
    - Gives a quick scalar summary of reconstruction/forecast quality.
    - Helps compare models or checkpoints by overall and per-node MAE.
    """
    # abs_error shape: (num_samples, T_out, N)
    num_nodes = abs_error.shape[-1]
    abs_2d = abs_error.reshape(-1, num_nodes)
    mae_per_node = abs_2d.mean(axis=0)
    mae_global = abs_2d.mean()
    print("Global MAE (standardized units):", mae_global)
    print(
        "Node MAE stats: min={:.4f}, mean={:.4f}, max={:.4f}".format(
            mae_per_node.min(), mae_per_node.mean(), mae_per_node.max()
        )
    )
    return mae_global, mae_per_node


def plot_latent_hist(z_d, z_s, z_n, prefix, save_dir, title_prefix=None):
    """Plot histograms of demand / structure / noise latent variables.

    Meaning:
    - z_d: demand-related latent factors.
    - z_s: structure-related latent factors.
    - z_n: noise-related latent factors.

    Expected result:
    Three histograms saved to disk, showing marginal distributions of each latent subspace. These are mainly for sanity checking that latents are used (not collapsed to a single value) and roughly follow the intended prior (often Gaussian-like around 0).

    - z_d is expected to be relatively wide or multi-modal, since it carries
        demand patterns (e.g., rush hours)。
    - z_s should be smoother and reflect slower structural variations; 
    - z_n should stay near zero with moderate variance, acting as an unstructured noise absorber. 
    
    Large deviations from these heuristics can hint at latent collapse or leakage between the demand/structure/noise subspaces.
    """
    plt.figure(figsize=(12, 3))
    plt.subplot(131)
    plt.hist(z_d.flatten(), bins=30)
    plt.title(f"{title_prefix} z_demand" if title_prefix else "z_demand")
    plt.subplot(132)
    plt.hist(z_s.flatten(), bins=30)
    plt.title(f"{title_prefix} z_structure" if title_prefix else "z_structure")
    plt.subplot(133)
    plt.hist(z_n.flatten(), bins=30)
    plt.title(f"{title_prefix} z_noise" if title_prefix else "z_noise")
    outfile = save_dir / f"{prefix}_latent_hist.png"
    plt.savefig(outfile)
    plt.close()
    print(f"Saved {outfile}")



def plot_correlation(z, hours, prefix, name, save_dir, title_prefix=""):
    """Plot Pearson correlation between each latent dim and hour-of-day.

    Meaning:
    - Measures how sensitive each latent dimension is to the time-of-day
      feature (hours).

    Expected result:
    - A 1D curve where x-axis is latent dimension index and y-axis is
      correlation with hour-of-day.
    - Large |corr| indicates that this latent dimension is strongly encoding
      daily temporal patterns (e.g., rush hours). For structure latents, high
      correlation may indicate time leakage into structural factors.
    """
    if hours.std() < 1e-8:
        print("Skip correlation plot: hour variance is zero.")
        return
    corr = np.corrcoef(z.T, hours)[-1, :-1]
    plt.figure()
    plt.plot(corr)
    plt.xlabel("latent dimension index")
    plt.ylabel("Pearson correlation with hour_of_day")
    plt.axhline(0, color="black")
    plt.title(f"{title_prefix} Correlation({name}_dim_i, hour_of_day)")
    outfile = save_dir / f"{prefix}_corr_{name}_hour.png"
    plt.savefig(outfile)
    plt.close()
    print(f"Saved {outfile} (max |corr|={np.abs(corr).max():.4f})")


def plot_scatter(hours, values, prefix, name, save_dir, title_prefix=""):
    """Scatter plots for every latent dimension vs hour-of-day in one figure."""
    num_dims = values.shape[1]
    cols = min(4, num_dims)
    rows = math.ceil(num_dims / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)

    for dim in range(num_dims):
        r, c = divmod(dim, cols)
        ax = axes[r][c]
        ax.scatter(hours, values[:, dim], s=2, alpha=0.3)
        ax.set_xlabel("hour of day")
        ax.set_ylabel(f"{name}[{dim}]")
        ax.set_title(f"dim {dim}")
    # Hide unused axes to keep figure clean.
    for dim in range(num_dims, rows * cols):
        r, c = divmod(dim, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"{title_prefix} Scatter: {name} vs hour_of_day", fontsize=16)

    plt.tight_layout()
    outfile = save_dir / f"{prefix}_scatter_{name}.png"
    fig.savefig(outfile)
    plt.close(fig)
    print(f"Saved {outfile}")


def plot_structure_sample(z_s, prefix, save_dir, max_samples=512, title_prefix=""):
    """
    Plot every structure latent dimension across samples in one figure.
    
    Meaning:
    - Shows the relative magnitudes of different structure latent dimensions
      for a single sample.

    Expected result:
    - A 1D curve across structure-latent dimensions. Distinct peaks or
      patterns indicate which structural factors are most active for that
      sample and whether the structure latents are non-trivial.
    
    """

    if z_s.ndim == 1:  # Edge case: only one sample provided.
        z_s = z_s[None, :]

    num_samples = z_s.shape[0]
    num_dims = z_s.shape[1]
    data = z_s[: max_samples or num_samples]
    sample_idx = np.arange(data.shape[0])

    cols = min(4, num_dims)
    rows = math.ceil(num_dims / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)

    for dim in range(num_dims):
        r, c = divmod(dim, cols)
        ax = axes[r][c]
        ax.plot(sample_idx, data[:, dim])
        ax.set_xlabel("sample index")
        ax.set_ylabel(f"z_structure[{dim}]")
        ax.set_title(f"Structure latent dim {dim}")

    for dim in range(num_dims, rows * cols):
        r, c = divmod(dim, cols)
        axes[r][c].axis("off")

    fig.suptitle(f"{title_prefix} Structure Latent Sample", y=1.02)

    plt.tight_layout()
    outfile = save_dir / f"{prefix}_z_structure_sample.png"
    fig.savefig(outfile)
    plt.close(fig)
    print(f"Saved {outfile}")


def plot_node_structure_embedding(model, prefix, save_dir, run_tsne=False, title_prefix=""):
    """Visualize node-wise structure embeddings learned by the GNN encoder.

    Meaning:
    - Uses the encoder's GCN layers to produce a structure embedding H2 for
      each node, then summarizes it in two ways:
      1) mean_activation heatmap (per-node average embedding magnitude).
      2) optional t-SNE scatter plot of node embeddings in 2D.

    Expected result:
    - Heatmap: highlights which nodes have stronger structural activations
      and whether certain regions of the graph share similar intensities.
    - t-SNE (if enabled): shows clustering of nodes in embedding space;
      clusters may correspond to functional or geographical regions.
    """

    if isinstance(model, CausalVAE):
        enc = getattr(model, "encoder", None)
        if enc is None or not hasattr(enc, "node_struct_feat") or not hasattr(enc, "gcn1"):
            return

        with torch.no_grad():
            X0 = enc.node_struct_feat
            H1 = enc.gcn1(X0, enc.A_norm)
            H2 = enc.gcn2(H1, enc.A_norm)

        H_np = H2.cpu().numpy()
        mean_activation = H2.mean(dim=1).cpu().numpy()
    elif isinstance(model, StructuredCausalVAE):
        from torch.nn import functional as F
        enc = getattr(model, "enc_s", None)
        if enc is None: 
            return

        with torch.no_grad():
            x = enc.node_feat                       # (N, F)
            edge_index = enc.edge_index
            h = F.relu(enc.gcn1(x, edge_index))
            h = F.relu(enc.gcn2(h, edge_index))

        H_np = h.cpu().numpy()
        mean_activation = h.mean(dim=1).cpu().numpy()

    plt.figure(figsize=(8, 2))
    plt.imshow(mean_activation[None, :], aspect="auto", cmap="viridis")
    plt.colorbar(label="mean activation")
    plt.yticks([])
    plt.xlabel("Node index")
    plt.title(f"{title_prefix} Node-wise structure embedding intensity")
    outfile = save_dir / f"{prefix}_structure_heatmap.png"
    plt.savefig(outfile)
    plt.close()
    print(f"Saved {outfile}")

    if run_tsne:
        try:
            from sklearn.manifold import TSNE  # type: ignore[import]

            perplexity = min(30, max(2, H_np.shape[0] - 1))
            coords = TSNE(n_components=2, perplexity=perplexity).fit_transform(H_np)
            plt.figure(figsize=(6, 6))
            plt.scatter(coords[:, 0], coords[:, 1], s=20, alpha=0.7)
            plt.title(f"{title_prefix} Node Structure Embedding (t-SNE)")
            outfile = save_dir / f"{prefix}_structure_tsne.png"
            plt.savefig(outfile)
            plt.close()
            print(f"Saved {outfile}")
        except Exception as exc:  
            print(f"Skipping t-SNE for structure embeddings: {exc}")


def evaluate_causal(args, ckpt_path: str, enc_type: str):
    """Evaluate CausalVAE on PEMS-BAY and visualize its latent structure.

    Workflow and expected outputs:
    - Loads the CausalVAE with either adjacency-based or GNN-based encoder.
    - Computes prediction absolute errors and prints MAE statistics.
    - Collects reparameterized latent z and splits into (z_d, z_s, z_n).
    - Saves figures that:
        * show distributions of each latent group (histograms),
        * quantify correlation of latents with hour-of-day,
        * show example relationships between hour-of-day and selected
          latent dimensions (scatter),
        * visualize one structure latent sample, and optionally
        * visualize node structure embeddings if using the GNN encoder.
    This is mainly for interpretability and sanity-checking of the learned
    causal latent representation.
    """
    loader = get_data_loader(
        h5_path=f"{args.data_path}/{args.h5_path}",
        split=args.eval_data_split,
        batch_size=args.batch_size,
        T_in=args.t_in,
        T_out=args.t_out,
        time_step=args.time_step,
    )
    adj_path = f"{args.data_path}/raw/adj_mx_bay.pkl"
    A = load_adj_from_pickle(str(adj_path))
    A_norm = torch.from_numpy(normalized_adj(A)).to(device)

    model = CausalVAE(
        num_nodes=loader.dataset.num_nodes,
        L=args.t_in,
        T_out=args.t_out,
        latent_dim_total=args.latent_dim,
        hidden_dim=args.hidden_dim,
        encoder_type=enc_type,
        A_norm=A_norm,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    abs_error = []
    z_ds, z_ss, z_ns, hours = [], [], [], []

    with torch.no_grad():
        for i, (x_seq, y_true, time_feat, _) in enumerate(loader):
            x_seq = x_seq.to(device, dtype=torch.float32)
            y_true = y_true.to(device, dtype=torch.float32)
            time_feat = time_feat.to(device, dtype=torch.float32)

            y_hat, mu, logvar = model(x_seq, time_feat)
            
            unnormalized_y_hat = loader.dataset.unnormalize(y_hat)
            unnormalized_y_true = loader.dataset.unnormalize(y_true)
            err = torch.abs(unnormalized_y_hat - unnormalized_y_true)
            abs_error.append(err.cpu().numpy())

            z = model.reparameterize(mu, logvar)
            z_d, z_s, z_n = model.split_latent(z)
            z_ds.append(z_d.cpu().numpy())
            z_ss.append(z_s.cpu().numpy())
            z_ns.append(z_n.cpu().numpy())
            hours.append(time_feat[:, 0, 0].cpu().numpy())

    abs_error = np.concatenate(abs_error, axis=0)
    z_d = np.concatenate(z_ds, axis=0)
    z_s = np.concatenate(z_ss, axis=0)
    z_n = np.concatenate(z_ns, axis=0)
    hours_arr = np.concatenate(hours, axis=0)

    summarize_error(abs_error)

    weight_path = Path(ckpt_path) 
    save_dir = weight_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"causal_{enc_type}"
    plot_latent_hist(z_d, z_s, z_n, prefix, save_dir, title_prefix="CausalVAE")
    plot_correlation(z_d, hours_arr, prefix, "z_demand", save_dir, title_prefix="CausalVAE")
    plot_correlation(z_s, hours_arr, prefix, "z_structure", save_dir, title_prefix="CausalVAE")
    plot_scatter(hours_arr, z_d, prefix, "z_demand", save_dir, title_prefix="CausalVAE")
    plot_scatter(hours_arr, z_s, prefix, "z_structure", save_dir, title_prefix="CausalVAE")
    plot_structure_sample(z_s, prefix, save_dir, title_prefix="CausalVAE")

    if enc_type == "gnn":
        plot_node_structure_embedding(model, prefix, save_dir, args.eval_tsne, title_prefix="CausalVAE")


def evaluate_structured(args, ckpt_path: str, enc_type: str):
    """Evaluate StructuredCausalVAE on PEMS-BAY and visualize its latents.

    Workflow and expected outputs:
    - Builds StructuredCausalVAE with degree-based prior and optional GNN
      structure encoder (edge_index + node_feat).
    - Runs inference on the chosen split and computes absolute prediction
      errors, then prints global and per-node MAE.
    - Collects decomposed latents (z_d, z_s, z_n) returned by the model.
    - Saves plots analogous to CausalVAE evaluation:
        * latent histograms for demand/structure/noise latents,
        * correlations of z_d and z_s with hour-of-day,
        * scatter plots for a chosen latent dimension vs hour-of-day,
        * a 1D sample of structure latent to inspect activation pattern.
    These diagnostics help verify that the structured model is using each
    latent block as intended (demand vs structure vs noise) and how strongly
    they relate to temporal patterns.
    """
    loader = get_data_loader(
        h5_path=f"{args.data_path}/{args.h5_path}",
        split=args.eval_data_split,
        batch_size=args.batch_size,
        T_in=args.t_in,
        T_out=args.t_out,
        time_step=args.time_step,
    )
    adj_path = Path(args.data_path) / "raw" / "adj_mx_bay.pkl"

    degree_vec_np = load_graph_degree(str(adj_path))
    degree_vec = torch.from_numpy(degree_vec_np).float().to(device)

    edge_index = node_feat = None
    if enc_type == "gnn":
        edge_index, node_feat = load_graph_for_gnn(str(adj_path))
        edge_index = edge_index.to(device)
        node_feat = node_feat.to(device)

    model = StructuredCausalVAE(
        loader.dataset.num_nodes,
        args.t_in,
        T_out=args.t_out,
        latent_dim_d=args.latent_dim_d,
        latent_dim_s=args.latent_dim_s,
        latent_dim_n=args.latent_dim_n,
        hidden_dim_dec=args.hidden_dim,
        edge_index=edge_index if enc_type == "gnn" else None,
        node_feat=node_feat if enc_type == "gnn" else None,
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    abs_error = []
    z_ds, z_ss, z_ns, hours = [], [], [], []

    with torch.no_grad():
        for i, (x_seq, y_true, time_feat, _) in enumerate(loader):
            x_seq = x_seq.to(device, dtype=torch.float32)
            y_true = y_true.to(device, dtype=torch.float32)
            time_feat = time_feat.to(device, dtype=torch.float32)

            y_hat, _, (z_d, z_s, z_n) = model(x_seq, time_feat, degree_vec)

            unnormalized_y_hat = loader.dataset.unnormalize(y_hat)
            unnormalized_y_true = loader.dataset.unnormalize(y_true)
            err = torch.abs(unnormalized_y_hat - unnormalized_y_true)
            abs_error.append(err.cpu().numpy())

            z_ds.append(z_d.cpu().numpy())
            z_ss.append(z_s.cpu().numpy())
            z_ns.append(z_n.cpu().numpy())
            hours.append(time_feat[:, 0, 0].cpu().numpy())

    abs_error = np.concatenate(abs_error, axis=0)
    z_d = np.concatenate(z_ds, axis=0)
    z_s = np.concatenate(z_ss, axis=0)
    z_n = np.concatenate(z_ns, axis=0)
    hours_arr = np.concatenate(hours, axis=0)

    summarize_error(abs_error)

    weight_path = Path(ckpt_path)
    save_dir = weight_path.parent
    save_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"structured_{'gnn' if enc_type == 'gnn' else 'adj'}"
    plot_latent_hist(z_d, z_s, z_n, prefix, save_dir, title_prefix="StructuredCausalVAE")
    plot_correlation(z_d, hours_arr, prefix, "z_demand", save_dir, title_prefix="StructuredCausalVAE")
    plot_correlation(z_s, hours_arr, prefix, "z_structure", save_dir, title_prefix="StructuredCausalVAE")
    plot_scatter(hours_arr, z_d, prefix, "z_demand", save_dir, title_prefix="StructuredCausalVAE")
    plot_scatter(hours_arr, z_s, prefix, "z_structure", save_dir, title_prefix="StructuredCausalVAE")
    plot_structure_sample(z_s, prefix, save_dir, title_prefix="StructuredCausalVAE")

    if enc_type == "gnn":
        use_tsne = args.eval_tsne
        use_tsne = True
        plot_node_structure_embedding(model, prefix, save_dir, use_tsne, title_prefix="StructuredCausalVAE")

def main():
    parser = argparse.ArgumentParser(description="Evaluate VAE models with config file.")
    parser.add_argument("--config", type=str, 
                        required=False, 
                        default="scripts/configs/causalvae.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config
    config_path = "scripts/configs/structured_vae.yaml"  # for testing

    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    args = argparse.Namespace(**config)

    if args.model == "causalvae":
        evaluate_causal(args, args.eval_weight_adj, "adj")
        evaluate_causal(args, args.eval_weight_gnn, "gnn")
    else:
        evaluate_structured(args, args.eval_weight_adj, "adj")
        evaluate_structured(args, args.eval_weight_gnn, "gnn")


if __name__ == "__main__":
    main()
