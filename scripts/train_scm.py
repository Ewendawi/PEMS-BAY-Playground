# train_world_model.py
import os
import sys
from dataclasses import dataclass, field, replace, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from datetime import datetime
import argparse

import torch
import yaml  # type: ignore[import]
from tqdm import tqdm
from torch.utils.data import DataLoader


def get_environment():
    if 'google.colab' in sys.modules:
        return 'colab'
    elif 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
        return 'kaggle'
    else:
        return 'local'

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _ensure_project_on_path() -> None:
    """Ensure the project root is importable when running locally."""

    if get_environment() == 'local' and str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

_ensure_project_on_path()

from pemsbay_playground.data_loader import get_dataloaders # noqa: E402
from pemsbay_playground.models.latent_scm_world_model import LatentSCMWorldModel, world_model_loss  # noqa: E402
from pemsbay_playground.visualize import plot_line # noqa: E402


@dataclass
class TrainSCMConfig:
    data_path: Union[str, Path] = "data/"
    h5_path: Union[str, Path] = "processed/pems-bay_ffill_15min.h5" 
    time_step: int = 15
    epochs: int = 20
    checkpoint_dir: Optional[Union[str, Path]] = "checkpoints"
    save_name: str = "latent_scm_world_model.pt"
    t_in: int = 12
    t_out: int = 2
    batch_size: int = 32
    latent_dim: int = 16
    hidden_dim: int = 256
    num_env: int = 4
    damping: float = 0.1
    learning_rate: float = 1e-4
    grad_clip: Optional[float] = 5.0
    clamp_range: Optional[Tuple[float, float]] = (-0.1, 0.1)
    device: Optional[Any] = None
    model_kwargs: Dict[str, Any] = field(default_factory=dict)
    optimizer_kwargs: Dict[str, Any] = field(default_factory=dict)
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "lambda_rec": 1.0,
            "lambda_pred": 1.0,
            "lambda_dag": 1e-4,
            "lambda_env_pos": 1.0,
            "lambda_env_neg": 1.0,
            "lambda_corr_inv": 1.0,
        }
    )
    num_workers: int = 0
    pin_memory: bool = False
    eval_settings: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _ensure_known_keys(data: Dict[str, Any]) -> None:
    """Guard against typos when loading configuration mappings."""

    known = {f.name for f in fields(TrainSCMConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown TrainSCMConfig key(s): {sorted(unknown)}")


def _load_mapping_from_path(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return payload


def load_train_scm_config(
    config: Optional[Union[str, Path, Dict[str, Any], TrainSCMConfig]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> TrainSCMConfig:
    """Return a TrainSCMConfig from an object, mapping, or YAML path."""

    if config is None:
        base = TrainSCMConfig()
    elif isinstance(config, TrainSCMConfig):
        base = config
    elif isinstance(config, (str, Path)):
        data = _load_mapping_from_path(config)
        _ensure_known_keys(data)
        base = TrainSCMConfig(**data)
    elif isinstance(config, dict):
        _ensure_known_keys(config)
        base = TrainSCMConfig(**config)
    else:
        raise TypeError("config must be a TrainSCMConfig, dict, or path-like")

    if overrides:
        _ensure_known_keys(overrides)
        base = replace(base, **overrides)

    return base


def _resolve_device(device: Optional[Any] = None) -> torch.device:
    """Return a torch.device based on user preference or hardware availability."""

    if device is None:
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if (
            resolved.type == "cpu"
            and hasattr(torch, "mps")
            and torch.mps.is_available()
        ):
            resolved = torch.device("mps")
        return resolved

    if isinstance(device, torch.device):
        return device

    return torch.device(device)

def update_checkpoint_dir(cfg, model_type):
    time_stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    # attach model parameters to checkpoint dir
    checkpoint_path = Path(cfg.checkpoint_dir)
    checkpoint_dir = checkpoint_path / f"{model_type}_{time_stamp}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # save args
    args_file = checkpoint_dir / "args.txt"
    config_dict = cfg.to_dict()
    with open(args_file, "w") as f:
        for k, v in sorted(config_dict.items()):
            f.write(f"{k}: {v}\n")
    
    return checkpoint_dir


def _get_loaders(cfg):
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=cfg.batch_size,
        h5_path=f"{cfg.data_path}/{cfg.h5_path}",
        t_in=cfg.t_in,
        t_out=cfg.t_out,
        with_time_feats=False,
        with_env=True,
        with_test=False,
        time_step=cfg.time_step,
    )
    return train_loader, val_loader


def train_scm(
    config: Optional[Union[str, Path, Dict[str, Any], TrainSCMConfig]] = None,
    overrides: Optional[Dict[str, Any]] = None,
):
    """Train the latent SCM world model using a configuration mapping or file.

    Args:
        config: ``TrainSCMConfig`` instance, dict, or path to a YAML file.
        overrides: Optional key/value pairs that override the resolved config.
    """

    cfg = load_train_scm_config(config, overrides)

    checkpoint_dir = update_checkpoint_dir(cfg, "latent_scm_world_model")

    device = _resolve_device(cfg.device)
    print("Using device:", device)

    train_loader, val_loader = _get_loaders(cfg)

    num_nodes = train_loader.dataset.num_nodes
    print("num_nodes =", num_nodes)

    model_config: Dict[str, Any] = {
        "num_nodes": num_nodes,
        "L": cfg.t_in,
        "latent_dim": cfg.latent_dim,
        "hidden_dim": cfg.hidden_dim,
        "num_env": cfg.num_env,
        "damping": cfg.damping,
    }
    if cfg.model_kwargs:
        model_config.update(cfg.model_kwargs)

    model = LatentSCMWorldModel(**model_config).to(device)

    optimizer_config: Dict[str, Any] = {"lr": cfg.learning_rate}
    if cfg.optimizer_kwargs:
        optimizer_config.update(cfg.optimizer_kwargs)
    optimizer = torch.optim.Adam(model.parameters(), **optimizer_config)

    loss_config: Dict[str, float] = dict(cfg.loss_weights)

    tr_tot_list = []
    va_tot_list = []    
    best_val_loss = float("inf")


    for epoch in range(1, cfg.epochs + 1):
        # -------- Train --------
        model.train()
        tr_tot = tr_rec = tr_pred = tr_dag = tr_ep = tr_en = tr_corr = 0.0

        for x_seq, x_t, x_t1, env, hour in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            x_seq = x_seq.to(device)
            x_t = x_t.to(device)
            x_t1 = x_t1.to(device)
            env = env.to(device)
            hour = hour.to(device)   

            optimizer.zero_grad()

            loss, rec_l, pred_l, dag_l, env_pos_l, env_neg_l, corr_pen = model.compute_loss(x_seq, x_t, x_t1, env, hour, loss_config)

            loss.backward()
            # gradient clipping for stability
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            optimizer.step()

            if cfg.clamp_range is not None:
                with torch.no_grad():
                    model.scm.A.clamp_(*cfg.clamp_range)

            B = x_seq.size(0)
            tr_tot += loss.item() * B
            tr_rec += rec_l.item() * B
            tr_pred += pred_l.item() * B
            tr_dag += dag_l.item() * B
            tr_ep += env_pos_l.item() * B
            tr_en += env_neg_l.item() * B
            tr_corr += corr_pen.item() * B

        N_tr = len(train_loader.dataset)
        print(
            f"Epoch {epoch:03d} | "
            f"Train total {tr_tot/N_tr:.4f} "
            f"(rec {tr_rec/N_tr:.4f}, pred {tr_pred/N_tr:.4f}, "
            f"dag {tr_dag/N_tr:.6f}, env_pos {tr_ep/N_tr:.4f}, env_neg {tr_en/N_tr:.4f},"
            f"corr_inv {tr_corr/N_tr:.4f})"
        )
        tr_tot_list.append(tr_tot/N_tr)

        # -------- Val --------
        model.eval()
        va_tot = va_rec = va_pred = 0.0
        with torch.no_grad():
            for x_seq, x_t, x_t1, env, hour in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                x_seq = x_seq.to(device)
                x_t = x_t.to(device)
                x_t1 = x_t1.to(device)
                env = env.to(device)
                hour = hour.to(device) 

                x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = model(x_seq)
                dag_pen = model.dag_loss()
                env_logits_pos = model.env_pos(z_env)
                env_logits_neg = model.env_neg(z_inv)

                loss, rec_l, pred_l, dag_l, env_pos_l, env_neg_l, corr_pen_val = world_model_loss(
                    x_hat_t, x_hat_t1,
                    x_t, x_t1,
                    env_logits_pos, env_logits_neg, env,
                    z_inv, hour,
                    dag_penalty=dag_pen,
                    **loss_config,
                )

                B = x_seq.size(0)
                va_tot += loss.item() * B
                va_rec += rec_l.item() * B
                va_pred += pred_l.item() * B

        N_va = len(val_loader.dataset)
        val_total = va_tot / N_va
        print(
            f"            Val total {val_total:.4f} "
            f"(rec {va_rec/N_va:.4f}, pred {va_pred/N_va:.4f})"
        )
        va_tot_list.append(val_total)

        # save best model
        if val_total < best_val_loss:
            best_val_loss = val_total
            ckpt_name = f"{cfg.save_name}_e{epoch}_l{val_total:.4f}.pt"
            file_path = checkpoint_dir / ckpt_name
            torch.save(model.state_dict(), file_path)
            print(f"Model saved as {file_path}")

    # plot training curves
    plot_line(
        tr_tot_list,
        title="Training Loss",
        ylabel="Loss",
        save_path=checkpoint_dir / "train_loss.png"
    )

    plot_line(
        va_tot_list,
        title="Validation Loss",
        ylabel="Loss",
        save_path=checkpoint_dir / "val_loss.png"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train scm.")
    parser.add_argument("--config", type=str, 
                        required=False, 
                        default="scripts/configs/scm.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config
    
    train_scm(config=config_path)