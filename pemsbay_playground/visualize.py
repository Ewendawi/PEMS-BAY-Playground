import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_line(values, title, ylabel, save_path=None):
    plt.figure(figsize=(6,4))
    plt.plot(values, label=ylabel)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close()


def plot_pred_vs_true(Y_pred, Y_true, node_id, save_path=None):
    # Y_pred, Y_true: [T_out, N]
    y_p = Y_pred[:, node_id].detach().cpu().numpy()
    y_t = Y_true[:, node_id].detach().cpu().numpy()

    plt.figure(figsize=(6,4))
    plt.plot(y_t, label="True")
    plt.plot(y_p, label="Pred")
    plt.xlabel("Future Time")
    plt.ylabel("Speed / Flow")
    plt.title(f"Prediction vs True @ Node {node_id}")
    plt.legend()
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close()


def plot_robust_curve(y_list, labels, missing_rates, save_path=None, y_label="MAE"):
    if len(y_list) != len(labels):
        raise ValueError("Length of y_list and labels must match.")

    plt.figure(figsize=(6,4))
    for y, label in zip(y_list, labels):
        plt.plot(missing_rates, y, '-o', label=label)
    plt.xlabel("Missing Rate")
    plt.ylabel(y_label)
    plt.title("Robustness under Missing Sensors")
    plt.grid(alpha=0.3)
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close()


def plot_series_multi_nodes(x_true, x_pred, node_ids, save_path, title_prefix="", xlabel="Time Step", time_stamp=None):
    """Plot rollout trajectories for multiple sensors, each in its own subplot.

    x_true, x_pred: (B, H, N) or (H, N) arrays in raw units.
    node_ids: iterable of node indices to visualize.
    """

    rng_nodes = np.random.default_rng(seed=0)
    if x_true.ndim == 3:
        index = rng_nodes.choice(len(x_true), size=1, replace=False)
        x_true_sample = x_true[index[0]]
        x_pred_sample = x_pred[index[0]]
    else:
        x_true_sample = x_true
        x_pred_sample = x_pred

    if node_ids is None or len(node_ids) == 0:
        # Randomly pick a few nodes and plot them in separate subplots (single start).
        N_nodes = x_true_sample.shape[1]
        num_example_nodes = min(2, N_nodes)
        node_ids = sorted(rng_nodes.choice(N_nodes, size=num_example_nodes, replace=False).tolist())

    if time_stamp is not None:
        steps = pd.to_datetime(time_stamp)
    else:
        H = x_true_sample.shape[0]
        steps = np.arange(H)

    num_nodes = len(node_ids)

    cols = 1
    rows = num_nodes 
    if num_nodes > 3:
        cols = 2
        rows = (num_nodes + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(8, 2.5 * rows), sharex=True)
    if num_nodes == 1:
        axes = [axes]
    if rows > 1 and cols > 1:
        axes = axes.flatten()
    for ax, nid in zip(axes, node_ids):
        ax.plot(steps, x_true_sample[:, nid], label="True", linestyle="-", marker="o", alpha=0.7, markersize=2)
        ax.plot(steps, x_pred_sample[:, nid], label="Pred", linestyle="--", marker="x", alpha=0.7, markersize=2)
        ax.set_ylabel("speed (mph)", fontsize=8)
        ax.set_title(f"Node {nid}", fontsize=8)
        ax.legend(fontsize=7)
        ax.tick_params(axis='both', which='major', labelsize=6)
    axes[-1].set_xlabel(xlabel, fontsize=7)
    if title_prefix:
        fig.suptitle(title_prefix, fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)