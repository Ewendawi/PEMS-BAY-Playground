import os
import sys
from pathlib import Path
import argparse
import yaml

import matplotlib.pyplot as plt
import numpy as np
import torch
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

from pemsbay_playground.data_loader import get_data_loader # noqa: E402
from pemsbay_playground.models.latent_scm_world_model import LatentSCMWorldModel, run_rollout  # noqa: E402


def counterfactual_step(model, z_env, z_inv, delta_env):
    """
    perform one counterfactual step given intervention on z_env
        z_env_cf = z_env + delta_env
        z_cf = concat(z_env_cf, z_inv)
        z1_cf = SCM(z_cf)
        x1_cf = decoder(z1_cf)
    """
    with torch.no_grad():
        z_env_cf = z_env + delta_env  # (1, d_env)
        z_cf = torch.cat([z_env_cf, z_inv], dim=-1)  # (1, d)

        z1_cf = model.scm(z_cf)
        x1_cf = model.decoder(z1_cf)

    return z_cf, z1_cf, x1_cf


def do_counterfactual(
        model,
        x_seq_raw,
        min_val, max_val,
        delta=+1.0,      # env factor +1 means "stronger peak demand"
        node_id=0,        # visualize a specific sensor
        device='cpu',
        plot_path=None,
    ):
    """
    Inputs:
        x_seq_raw: (L, N) , raw speeds (mph)
        delta: additive intervention vector on z_env (scalar or length d_env vector)
        plot_path: Optional path to save the comparison bar chart.
    Outputs:
    
        - original prediction x1_true
        - counterfactual prediction x1_cf
    """

    eps = 1e-6
    x_seq_norm = (x_seq_raw - min_val) / (max_val - min_val + eps)
    x_seq = torch.tensor(x_seq_norm, dtype=torch.float32, device=device).unsqueeze(0)  # (1,L,N)

    with torch.no_grad():
        x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = model(x_seq)

    delta_vec = torch.zeros_like(z_env)
    if isinstance(delta, (float, int)):
        delta_vec += delta
    else:
        delta_vec[:] = torch.tensor(delta, dtype=z_env.dtype, device=device)  # 自定义 vector

    z_cf, z1_cf, x1_cf_norm = counterfactual_step(model, z_env, z_inv, delta_vec)

    x1_true = x_hat_t1.squeeze(0).cpu().numpy() * (max_val - min_val + eps) + min_val
    x1_cf = x1_cf_norm.squeeze(0).cpu().numpy() * (max_val - min_val + eps) + min_val

    if plot_path is not None:
        plot_counterfactual_bar(
            x1_true,
            x1_cf,
            node_id=node_id,
            delta=delta,
            save_path=plot_path,
        )

    return x1_true, x1_cf



def plot_counterfactual_bar(x_true, x_cf, node_id, delta, save_path):
    """Compare factual and counterfactual next-step predictions."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([0, 1], [x_true[node_id], x_cf[node_id]],
           tick_label=["True next-step", "Counterfactual"],
           color=["gray", "red"])
    ax.set_title(f"Counterfactual impact on sensor {node_id} (Δ={delta})")
    ax.set_ylabel("speed (mph)")
    fig.tight_layout()
    # Save the artifact next to the checkpoint for later inspection.
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_with_hour(corr_env, corr_inv, save_path):
    """Plot how latent dimensions correlate with hour-of-day."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].stem(corr_env)
    axes[0].axhline(0, color='black', linewidth=0.5)
    axes[0].set_title("corr(z_env_dim, hour)")
    axes[1].stem(corr_inv)
    axes[1].axhline(0, color='black', linewidth=0.5)
    axes[1].set_title("corr(z_inv_dim, hour)")
    fig.tight_layout()
    # Export the figure so correlation drift can be compared over runs.
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_adjacency_matrix(A, d_env, save_path):
    """Visualize the full latent SCM adjacency matrix.

    A is ordered as z = [z_env (0..d_env-1), z_inv (d_env..d-1)].
    We draw guide lines to separate env/inv so the four
    blocks env→env, inv→env, env→inv, inv→inv are visible.
    """
    d = A.shape[0]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(A, cmap="bwr", aspect="equal")
    fig.colorbar(im)

    # Draw separation lines between env and inv indices.
    if 0 < d_env < d:
        ax.axvline(d_env - 0.5, color="black", linewidth=1.0)
        ax.axhline(d_env - 0.5, color="black", linewidth=1.0)

    ax.set_title("Latent SCM adjacency A (blocks: env→env, inv→env; env→inv, inv→inv)")
    ax.set_xlabel("j (parent index)")
    ax.set_ylabel("i (child index)")
    fig.tight_layout()
    # Persist the adjacency heatmap for structural audits.
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_thresholded_adjacency(A, d_env, threshold, save_path):
    """Highlight only edges whose absolute value exceeds the threshold.

    Also draw env/inv separation lines so the four blocks are clear.
    """
    mask = np.abs(A) > threshold
    A_thr = A * mask
    d = A.shape[0]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(A_thr, cmap="bwr", aspect="equal")
    fig.colorbar(im)

    if 0 < d_env < d:
        ax.axvline(d_env - 0.5, color="black", linewidth=1.0)
        ax.axhline(d_env - 0.5, color="black", linewidth=1.0)

    ax.set_title(f"Thresholded A (|A_ij|>{threshold}); blocks: env→env, inv→env; env→inv, inv→inv")
    ax.set_xlabel("j (parent index)")
    ax.set_ylabel("i (child index)")
    fig.tight_layout()
    # Capture the sparse view to make causal inspection easier.
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rollout_series_multi_nodes(x_true, x_pred, node_ids, save_path):
    """Plot rollout trajectories for multiple sensors, each in its own subplot.

    x_true, x_pred: (H, N) arrays in raw units.
    node_ids: iterable of node indices to visualize.
    """
    H = x_true.shape[0]
    steps = np.arange(H)
    num_nodes = len(node_ids)
    fig, axes = plt.subplots(num_nodes, 1, figsize=(8, 2.5 * num_nodes), sharex=True)
    if num_nodes == 1:
        axes = [axes]
    for ax, nid in zip(axes, node_ids):
        ax.plot(steps, x_true[:, nid], label="True", linestyle="-", marker="o", alpha=0.7, markersize=2)
        ax.plot(steps, x_pred[:, nid], label="Pred", linestyle="--", marker="x", alpha=0.7, markersize=2)
        ax.set_ylabel("speed (mph)")
        ax.set_title(f"Rollout at node {nid}")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("step into future")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rollout_mae(mae_mean, mae_std=None, save_path=None):
    """Show how MAE evolves with the rollout horizon.

    If mae_std is provided, also plot an error band (mean ± std).
    """
    steps = np.arange(len(mae_mean))
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(steps, mae_mean, marker='o', label="mean MAE", markersize=2)
    if mae_std is not None:
        ax.fill_between(steps,
                        mae_mean - mae_std,
                        mae_mean + mae_std,
                        color='blue',
                        alpha=0.2,
                        label="±1 std")
    ax.set_xlabel("step into future")
    ax.set_ylabel("MAE over nodes (mph)")
    ax.set_title("Rollout error vs horizon")
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        # Keeping this curve lets us monitor long-horizon drift.
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def run_counterfactual_test(val_dataset, model, min_val, max_val, output_dir, device):
    # -------------------------------
    # Counterfactual experiments on a few validation samples
    # -------------------------------
    # Pick a few validation samples (by index in val_dataset)
    cf_indices = [0, 100, 500]  # you can adjust
    # Node to visualize and a few intervention strengths on z_env
    cf_node_id = 0
    cf_deltas = [-1.0, +1.0]

    for idx in cf_indices:
        x_seq, x_t, x_t1, env, hour = val_dataset[idx]
        x_seq_raw = x_seq.numpy()  # (L, N) in mph (already de-normalized in dataset)

        for delta in cf_deltas:
            # factual vs counterfactual next-step
            plot_name = f"counterfactual_idx{idx}_node{cf_node_id}_delta{delta:+.1f}.png"
            plot_path = output_dir / plot_name
            x1_true, x1_cf = do_counterfactual(
                model,
                x_seq_raw,
                min_val=min_val,
                max_val=max_val,
                delta=delta,
                node_id=cf_node_id,
                device=device,
                plot_path=plot_path,
            )
            print(f"[CF] idx={idx}, node={cf_node_id}, Δ={delta:+.1f}, "
                  f"true={x1_true[cf_node_id]:.3f}, cf={x1_cf[cf_node_id]:.3f}, "
                  f"saved={plot_path}")

def run_rollout_test(val_loader, model, output_dir, t_in, device):
    # Rollout settings: longer horizon and multiple random starting points.
    H = args.eval_settings["rollout_horizon"]
    L = t_in
    num_rollouts = args.eval_settings["rollout_num"]

    series_true_all, series_pred_all = run_rollout(
        val_loader,
        model,
        rollout_horizon=H,
        rollout_num=num_rollouts,
        t_in=L,
        device=device,
    )

    rng_nodes = np.random.default_rng(seed=0)
    index = rng_nodes.choice(len(series_true_all), size=1, replace=False)

    # Example single-node trajectory from the first rollout.
    x_future_true_raw0 = series_true_all[index[0]]
    x_future_pred_raw0 = series_pred_all[index[0]]

    # Randomly pick a few nodes and plot them in separate subplots (single start).
    N_nodes = x_future_true_raw0.shape[1]
    num_example_nodes = min(2, N_nodes)
    node_ids = sorted(rng_nodes.choice(N_nodes, size=num_example_nodes, replace=False).tolist())
    plot_rollout_series_multi_nodes(
        x_future_true_raw0,
        x_future_pred_raw0,
        node_ids=node_ids,
        save_path=output_dir / "rollout_multi_nodes_one_start.png",
    )

    diff = torch.abs(series_pred_all - series_true_all)  # (num_rollouts, H, N)
    mae_std = torch.std(torch.mean(diff, dim=2), dim=0).cpu().numpy()  # (H,)
    mae_mean = torch.mean(diff, dim=(0, 2)).cpu().numpy()  # (H,)

    plot_rollout_mae(
        mae_mean,
        mae_std=mae_std,
        save_path=output_dir / "rollout_mae_multi_nodes_one_start.png",
    )

    print("Rollout MAE (mean ± std) over %d rollouts:" % num_rollouts)


def evaluate_scm(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = args.eval_settings["ckpt_path"]

    if ckpt_path is None:
        raise ValueError("ckpt_path must be provided to evaluate_scm.")

    L = args.t_in
    latent_dim = args.latent_dim

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    output_dir = Path(ckpt_path).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    val_loader = get_data_loader(
        batch_size=args.batch_size,
        time_step=args.time_step,
        h5_path=f"{args.data_path}/{args.h5_path}",
        T_in=L,
        T_out=2,
        split="test",
        with_time_feats=False,
        with_env=True,
    )

    num_nodes = val_loader.dataset.num_nodes

    model = LatentSCMWorldModel(
        num_nodes=num_nodes,
        L=L,
        latent_dim=latent_dim,
        hidden_dim=args.hidden_dim,
        num_env=args.num_env,
        damping=args.damping,
    ).to(device)
    model.load_state_dict(ckpt)
    model.eval()

    z_env_list = []
    z_inv_list = []
    hours_list = []

    with torch.no_grad():
        for x_seq, x_t, x_t1, env, hour in tqdm(val_loader, desc="Extracting latents from val set"):
            x_seq = x_seq.to(device, dtype=torch.float32)  # (B,L,N)

            x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = model(x_seq)

            z_env_list.append(z_env.cpu().numpy())
            z_inv_list.append(z_inv.cpu().numpy())
            hours_list.append(hour.numpy())

    z_env_arr = np.concatenate(z_env_list, axis=0)  # (N, d_env)
    z_inv_arr = np.concatenate(z_inv_list, axis=0)  # (N, d_inv)
    hours_arr = np.concatenate(hours_list, axis=0)  # (N,)
    print("z_env_arr:", z_env_arr.shape, "z_inv_arr:", z_inv_arr.shape)

    def corr_with_hour(z_arr, hours):
        """Compute correlation between each latent dimension and hour-of-day."""
        d = z_arr.shape[1]
        corrs = []
        h = hours.astype(np.float32)
        h = (h - h.mean()) / (h.std() + 1e-6)
        for j in range(d):
            z = z_arr[:, j]
            z = (z - z.mean()) / (z.std() + 1e-6)
            c = (z * h).mean()
            corrs.append(c)
        return np.array(corrs)

    corr_env = corr_with_hour(z_env_arr, hours_arr)
    corr_inv = corr_with_hour(z_inv_arr, hours_arr)

    plot_correlation_with_hour(
        corr_env,
        corr_inv,
        save_path=output_dir / "latent_hour_correlation.png",
    )

    print("z_env corr abs max:", np.abs(corr_env).max())
    print("z_inv corr abs max:", np.abs(corr_inv).max())

    # Total latent dimension d = d_env + d_inv
    d_env = z_env_arr.shape[1]

    A = model.scm.A.detach().cpu().numpy()  # (d, d)
    plot_adjacency_matrix(A, d_env=d_env, save_path=output_dir / "latent_scm_adjacency.png")

    print("A stats: min=%.4f max=%.4f mean=%.4f" % (A.min(), A.max(), A.mean()))

    threshold = args.eval_settings["plot_adjacency_threshold"]
    plot_thresholded_adjacency(
        A,
        d_env=d_env,
        threshold=threshold,
        save_path=output_dir / "latent_scm_adjacency_thresholded.png",
    )

    run_rollout_test(val_loader, model, output_dir, t_in=L, device=device) 


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train scm.")
    parser.add_argument("--config", type=str, 
                        required=False, 
                        default="scripts/configs/scm.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config

    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    args = argparse.Namespace(**config)

    evaluate_scm(args)