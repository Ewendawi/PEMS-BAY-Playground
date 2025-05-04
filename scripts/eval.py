"""Compare MAE across STGCN baseline, MSTGNN, CausalVAE, and StructuredCausalVAE."""
import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path
import yaml

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def get_environment():
    if "google.colab" in sys.modules:
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    return "local"


def ensure_project_root():
    if get_environment() != "local":
        return
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


ensure_project_root()

from pemsbay_playground.data_loader import load_region_assignments, get_data_loader  # noqa: E402
from pemsbay_playground.graph_utils import (  # noqa: E402
    load_adj_from_pickle,
    load_graph_degree,
    load_graph_for_gnn,
    normalized_adj,
)
from pemsbay_playground.models.causal_vae import CausalVAE  # noqa: E402
from pemsbay_playground.models.structured_causal_vae import StructuredCausalVAE  # noqa: E402
from pemsbay_playground.models.stgcn_baseline import STGCNBaseline  # noqa: E402
from pemsbay_playground.models.mstgnn import MSTGNN  # noqa: E402
from pemsbay_playground.models.latent_scm_world_model import LatentSCMWorldModel, PredictorNet, LatentSequencePredictor, run_rollout  # noqa: E402
from pemsbay_playground.visualize import plot_robust_curve, plot_series_multi_nodes  # noqa: E402
from pemsbay_playground.utils_metrics import mae_torch, rmse_torch, mape_torch  # noqa: E402


def build_adj_hat(adj_matrix: np.ndarray) -> torch.Tensor:
    deg = np.sum(adj_matrix, axis=1)
    deg_inv_sqrt = np.power(deg, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    d_mat = np.diag(deg_inv_sqrt)
    a_hat = d_mat @ adj_matrix @ d_mat
    return torch.from_numpy(a_hat.astype(np.float32))


def corrupt_random_nodes(x: torch.Tensor, missing_rate: float) -> torch.Tensor:
    """Randomly zero out a fraction of nodes across all timesteps."""
    if missing_rate is None or missing_rate <= 0:
        return x

    if x.dim() == 4:
        B, T, N, _ = x.shape
        mask = torch.ones_like(x)
        for b in range(B):
            num_missing = max(1, int(N * missing_rate))
            missing_nodes = torch.randperm(N, device=x.device)[:num_missing]
            mask[b, :, missing_nodes, :] = 0.0
    elif x.dim() == 3:  # (B, T, N)
        B, T, N = x.shape
        mask = torch.ones_like(x)
        for b in range(B):
            num_missing = max(1, int(N * missing_rate))
            missing_nodes = torch.randperm(N, device=x.device)[:num_missing]
            mask[b, :, missing_nodes] = 0.0
    elif x.dim() == 2:  # (T, N)
        T, N = x.shape
        mask = torch.ones_like(x)
        num_missing = max(1, int(N * missing_rate))
        missing_nodes = torch.randperm(N, device=x.device)[:num_missing]
        mask[:, missing_nodes] = 0.0
    else:
        return x

    return x * mask


def make_loader(args):
    loader = get_data_loader(
        h5_path=f"{args.data_path}/{args.h5_path}",
        split=args.split,
        batch_size=args.batch_size,
        T_in=args.t_in,
        T_out=args.t_out,
        with_time_feats=True,
        with_env=False,
        time_step=args.time_step,
    )

    day_idx = np.random.randint(0, len(loader.dataset))
    time_stamp = loader.dataset.get_time_stamp(day_idx)

    day_loader = get_data_loader(
        h5_path=loader.dataset.h5_path,
        split=None,
        batch_size=loader.batch_size,
        T_in=loader.dataset.T_in,
        T_out=loader.dataset.T_out,
        with_time_feats=True,
        with_env=False,
        time_step=loader.dataset.time_step,
        shuffle=False,
        day_stamp = time_stamp,
        num_days=3,
    )

    return loader.dataset, loader, day_loader

def load_config_yaml(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    args = argparse.Namespace(**config)
    return args

def evaluate_for_day(loader, eval_fn, day_loader, use_time_feat=False, device='cpu'):
    if eval_fn is None:
        return None, None, None

    if eval_fn is not None:
        x_seq_list = []
        y_seq_list = []
        time_stamp_list = []
        with torch.no_grad():
            for x_seq, y_seq, tf, ts in day_loader:
                x_seq = x_seq.to(device)
                tf = tf.to(device)
                if not use_time_feat:
                    preds = eval_fn(x_seq)
                else:
                    preds = eval_fn(x_seq, tf)
                preds = preds.detach().cpu()
                preds = loader.dataset.unnormalize(preds)
                y_seq = loader.dataset.unnormalize(y_seq)
                x_seq_list.append(preds)
                y_seq_list.append(y_seq)
                time_stamp_list.append(ts)
        preds_day = torch.cat(x_seq_list, dim=0).to()
        y_day = torch.cat(y_seq_list, dim=0)
        time_stamp_list = np.concatenate(time_stamp_list, axis=0)
        return preds_day, y_day, time_stamp_list

def evaluate_stgcn(model, loader, A_hat, device, day_loader, missing_rate=0.0, ):
    model.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, _time_feat, time_stamps in tqdm(loader, desc="Evaluating STGCN"):
            X = corrupt_random_nodes(x_seq.to(device, dtype=torch.float32), missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            preds = model(X, A_hat)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)


    def _eval_fn(x):
        return model(x.to(device, dtype=torch.float32), A_hat)

    pred_day, y_day, time_stamps = evaluate_for_day(loader, _eval_fn, day_loader, device=device)
    
    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)


def evaluate_mstgnn(model, loader, A_hat, device, day_loader    , missing_rate=0.0):
    model.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, _time_feat, _ in tqdm(loader, desc="Evaluating MSTGNN"):
            X = corrupt_random_nodes(x_seq.to(device, dtype=torch.float32), missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            preds = model(X, A_hat)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)

    def _eval_fn(x):
        return model(x.to(device, dtype=torch.float32), A_hat)

    pred_day, y_day, time_stamps = evaluate_for_day(loader, _eval_fn, day_loader=day_loader, device=device)
    
    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)


def evaluate_causal(model, loader, device, day_loader, missing_rate=0.0):
    model.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, time_feat, ts in tqdm(loader, desc="Evaluating Causal"):
            X = x_seq.to(device, dtype=torch.float32)
            X = corrupt_random_nodes(X, missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            T_feat = time_feat.to(device, dtype=torch.float32)
            preds, _, _ = model(X, T_feat)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)

    def _eval_fn(x, ts):
        return model(x.to(device, dtype=torch.float32), ts)[0]

    pred_day, y_day, time_stamps = evaluate_for_day(loader, 
                                                    eval_fn=_eval_fn,
                                                    use_time_feat=True,
                                                    day_loader=day_loader,
                                                    device=device)

    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)


def evaluate_structured(model, loader, degree_vec, device, day_loader, missing_rate=0.0):
    model.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, time_feat, _ in tqdm(loader, desc="Evaluating Structured"):
            X = x_seq.to(device, dtype=torch.float32)
            X = corrupt_random_nodes(X, missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            T_feat = time_feat.to(device, dtype=torch.float32)
            preds, _, _ = model(X, T_feat, degree_vec)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)

    def _eval_fn(x, T_feat):
        x = x.to(device, dtype=torch.float32)
        T_feat = T_feat.to(device, dtype=torch.float32)
        return model(x, T_feat, degree_vec)[0]

    pred_day, y_day, time_stamps = evaluate_for_day(loader, _eval_fn, day_loader=day_loader, device=device, use_time_feat=True)
    
    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)

def evaluate_scm(world_model, loader, device, day_loader, missing_rate=0.0):
    world_model.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, _time_feat, _ in tqdm(loader, desc="Evaluating SCM"):
            X = x_seq.to(device, dtype=torch.float32)
            X = corrupt_random_nodes(X, missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            _, _, _, z_t1, _, _ = world_model(X)
            preds = world_model.decoder(z_t1).unsqueeze(1)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)

    def _eval_fn(x):
        x = x.to(device, dtype=torch.float32)
        _, _, _, z_t1, _, _ = world_model(x)
        preds = world_model.decoder(z_t1).unsqueeze(1)
        return preds

    pred_day, y_day, time_stamps = evaluate_for_day(loader, _eval_fn, day_loader=day_loader, device=device)
    
    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)

def evaluate_predictor(world_model, predictor, loader, device, feature_type="z_t1", day_loader=None, missing_rate=0.0):
    world_model.eval()
    predictor.eval()
    total_abs = 0.0
    total_count = 0
    Y_list = []
    Y_pred_list = []
    with torch.no_grad():
        for x_seq, y_seq, _time_feat, _ in tqdm(loader, desc="Evaluating Predictor"):
            X = x_seq.to(device, dtype=torch.float32)
            X = corrupt_random_nodes(X, missing_rate)
            Y = y_seq.to(device, dtype=torch.float32)
            _, _, _, z_t1, _, z_inv = world_model(X)
            feats = z_inv if feature_type == "z_inv" else z_t1
            preds = predictor(feats)
            if hasattr(predictor, 'decode_sequence'):
                preds = predictor.decode_sequence(preds, world_model.decoder)
            unnormalized_preds = loader.dataset.unnormalize(preds)
            unnormalized_Y = loader.dataset.unnormalize(Y)
            diff = torch.abs(unnormalized_preds - unnormalized_Y)
            total_abs += diff.sum().item()
            total_count += diff.numel()
            Y_list.append(unnormalized_Y.cpu())
            Y_pred_list.append(unnormalized_preds.cpu())
    Y_all = torch.cat(Y_list, dim=0)
    Y_pred_all = torch.cat(Y_pred_list, dim=0)

    def _eval_fn(x):
        X = x.to(device, dtype=torch.float32)
        _, _, _, z_t1, _, z_inv = world_model(X)
        feats = z_inv if feature_type == "z_inv" else z_t1
        preds = predictor(feats)
        if hasattr(predictor, 'decode_sequence'):
            preds = predictor.decode_sequence(preds, world_model.decoder)
        return preds

    pred_day, y_day, time_stamps = evaluate_for_day(loader, _eval_fn, day_loader=day_loader, device=device)
    return Y_all, Y_pred_all, (pred_day, y_day, time_stamps)


def eval_mae(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    print(f"Using device: {device}")

    if args.results_dir is not None:
        results_dir_path = Path(args.results_dir)
        results_dir_path.mkdir(parents=True, exist_ok=True)

    dataset, loader, day_loader = make_loader(args)
    print(f"Evaluating on split={args.split}, samples={len(dataset)}, num_nodes={dataset.num_nodes}")

    adj_path = f"{args.data_path}/raw/adj_mx_bay.pkl"
    A = load_adj_from_pickle(str(adj_path))
    A_norm = torch.from_numpy(normalized_adj(A)).to(device)
    A_hat = build_adj_hat(A).to(device)

    degree_vec_np = load_graph_degree(str(adj_path))
    degree_vec = torch.from_numpy(degree_vec_np).float().to(device)
    

    model_eval_funcs = {}
    baseline_model = None
    mstgnn_model = None
    predictor_model = None
    predictor_feature = None
    world_model = None

    # STGCN baseline
    if args.baseline_ckpt and args.baseline_config :
        config_args = load_config_yaml(args.baseline_config)
        baseline = STGCNBaseline(t_out=config_args.t_out, hidden_dim=config_args.hidden_dim)
        baseline.load_state_dict(torch.load(args.baseline_ckpt, map_location=device))
        baseline = baseline.to(device)
        baseline_model = baseline
        model_eval_funcs["STGCNBaseline"] = partial(
            evaluate_stgcn, baseline_model, loader, A_hat, device, day_loader 
        )
        
    # MSTGNN
    if args.mstgnn_ckpt and args.mstgnn_config :
        config_args = load_config_yaml(args.mstgnn_config)
        mstgnn = MSTGNN(t_out=config_args.t_out, 
                        hidden_dim=config_args.hidden_dim, 
                        region_assign=load_region_assignments())
        mstgnn.load_state_dict(torch.load(args.mstgnn_ckpt, map_location=device))
        mstgnn = mstgnn.to(device)
        mstgnn_model = mstgnn
        model_eval_funcs["MSTGNN"] = partial(
            evaluate_mstgnn, mstgnn_model, loader, A_hat, device, day_loader 
        )

    # CausalVAE
    causal_tuples = []
    if args.causal_adj_ckpt and args.causal_adj_config :
        causal_tuples.append(("adj", args.causal_adj_ckpt, args.causal_adj_config))
    if args.causal_gnn_ckpt and args.causal_gnn_config :
        causal_tuples.append(("gnn", args.causal_gnn_ckpt, args.causal_gnn_config))
    for encoder_type, ckpt_path, config_path in causal_tuples:
        config_args = load_config_yaml(config_path)
        causal = CausalVAE(
            num_nodes=dataset.num_nodes,
            L=config_args.t_in,
            T_out=config_args.t_out,
            latent_dim_total=config_args.latent_dim,
            hidden_dim=config_args.hidden_dim,
            encoder_type=encoder_type,
            A_norm=A_norm,
        ).to(device)
        causal.load_state_dict(torch.load(ckpt_path, map_location=device))
        model_eval_funcs[f"CausalVAE({encoder_type})"] = partial(
            evaluate_causal, causal, loader, device, day_loader 
        )

    # StructuredCausalVAE
    structured_tuples = []
    if args.structured_adj_ckpt and args.structured_adj_config :
        structured_tuples.append(("adj", args.structured_adj_ckpt, args.structured_adj_config))
    if args.structured_gnn_ckpt and args.structured_gnn_config :
        structured_tuples.append(("gnn", args.structured_gnn_ckpt, args.structured_gnn_config))
    for encoder_type, ckpt_path, config_path in structured_tuples:
        config_args = load_config_yaml(config_path)
        edge_index = node_feat = None
        if encoder_type == "gnn":
            edge_index, node_feat = load_graph_for_gnn(str(adj_path))
            edge_index = edge_index.to(device)
            node_feat = node_feat.to(device)
        structured = StructuredCausalVAE(
            dataset.num_nodes,
            config_args.t_in,
            T_out=args.t_out,
            latent_dim_d=config_args.latent_dim_d,
            latent_dim_s=config_args.latent_dim_s,
            latent_dim_n=config_args.latent_dim_n,
            hidden_dim_dec=config_args.hidden_dim,
            edge_index=edge_index,
            node_feat=node_feat,
        ).to(device)
        structured.load_state_dict(torch.load(ckpt_path, map_location=device))
        model_eval_funcs[f"StructuredCausalVAE({encoder_type})"] = partial(
            evaluate_structured, structured, loader, degree_vec, device, day_loader 
        )

    if args.predictor_ckpt and args.predictor_config:
        config_args = load_config_yaml(args.predictor_config) 
        world_model = LatentSCMWorldModel(
            num_nodes=dataset.num_nodes,
            L=config_args.t_in,
            latent_dim=config_args.latent_dim,
            hidden_dim=config_args.hidden_dim,
            num_env=config_args.num_env,
            damping=config_args.damping,
        ).to(device)
        world_ckpt = torch.load(config_args.world_model_ckpt, map_location=device, weights_only=False)
        world_state = world_ckpt["model"] if isinstance(world_ckpt, dict) and "model" in world_ckpt else world_ckpt
        world_model.load_state_dict(world_state)
        world_model.eval()

        predictor_ckpt = torch.load(args.predictor_ckpt, map_location=device)
        predictor_state = predictor_ckpt.get("predictor", predictor_ckpt)
        predictor_feature = predictor_ckpt.get("feature_type", "z_t1")
        in_dim = predictor_state["mlp.0.weight"].shape[1]
        hidden_dim = predictor_state["mlp.0.weight"].shape[0]
        predictor_model = PredictorNet(in_dim, dataset.num_nodes, config_args.t_out, hidden_dim=hidden_dim).to(device)
        predictor_model.load_state_dict(predictor_state)
        model_eval_funcs[f"Predictor({predictor_feature})"] = partial(
            evaluate_predictor,
            world_model,
            predictor_model,
            loader,
            device,
            predictor_feature,
            day_loader
        )

    if args.latent_predictor_ckpt and args.latent_predictor_config :
        config_args = load_config_yaml(args.latent_predictor_config) 
        world_model = LatentSCMWorldModel(
            num_nodes=dataset.num_nodes,
            L=config_args.t_in,
            latent_dim=config_args.latent_dim,
            hidden_dim=config_args.hidden_dim,
            num_env=config_args.num_env,
            damping=config_args.damping,
        ).to(device)
        world_ckpt = torch.load(config_args.world_model_ckpt, map_location=device, weights_only=False)
        world_state = world_ckpt["model"] if isinstance(world_ckpt, dict) and "model" in world_ckpt else world_ckpt
        world_model.load_state_dict(world_state)
        world_model.eval()

        predictor_ckpt = torch.load(args.latent_predictor_ckpt, map_location=device)
        predictor_state = predictor_ckpt.get("predictor", predictor_ckpt)
        predictor_feature = predictor_ckpt.get("feature_type", "z_t1")
        in_dim = predictor_state["fc_in.weight"].shape[1]
        hidden_dim = predictor_state["fc_in.weight"].shape[0]
        predictor_model = LatentSequencePredictor(in_dim, config_args.t_out, hidden_dim=hidden_dim).to(device)
        predictor_model.load_state_dict(predictor_state)
        model_eval_funcs[f"Latent Predictor({predictor_feature})"] = partial(
            evaluate_predictor,
            world_model,
            predictor_model,
            loader,
            device,
            predictor_feature,
            day_loader
        )

    if args.world_model_ckpt and args.scm_config :
        scm_config_args = load_config_yaml(args.scm_config) 

        world_model = LatentSCMWorldModel(
            num_nodes=dataset.num_nodes,
            L=scm_config_args.t_in,
            latent_dim=scm_config_args.latent_dim,
            hidden_dim=scm_config_args.hidden_dim,
            num_env=scm_config_args.num_env,
            damping=scm_config_args.damping,
        ).to(device)
        world_ckpt = torch.load(args.world_model_ckpt, map_location=device, weights_only=False)
        world_state = world_ckpt["model"] if isinstance(world_ckpt, dict) and "model" in world_ckpt else world_ckpt
        world_model.load_state_dict(world_state)
        world_model.eval()

        model_eval_funcs["SCM"] = partial(
            evaluate_scm,
            world_model,
            loader,
            device,
            day_loader
        )

    if not model_eval_funcs:
        print("No models ready for evaluation.")
        return

    missing_rates_input = args.robust_missing_rates
    if not missing_rates_input:
        missing_rates = [0.0]
    else:
        missing_rates = sorted({float(rate) for rate in missing_rates_input})
        if not any(abs(rate) < 1e-9 for rate in missing_rates):
            missing_rates = [0.0] + missing_rates


    results_by_rate = []
    for rate in missing_rates:
        rate_results = {}
        for name, eval_fn in model_eval_funcs.items():
            Y, Y_pred, day_res = eval_fn(rate)
            mae = mae_torch(Y_pred, Y).item()
            rmse = rmse_torch(Y_pred, Y).item()
            mape = mape_torch(Y_pred.mean(dim=-1), Y.mean(dim=-1)).item()
            rate_results[name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
            print(f"missing_rate={rate:.2f}, model={name}, MAE={mae:.4f}, RMSE={rmse:.4f}, MAPE={mape:.4f}")

            # plot_series_multi_nodes(
            #     Y.numpy(),
            #     Y_pred.numpy(),
            #     node_ids=None,
            #     save_path=f"{args.results_dir}/{name}_{rate:.2f}_pred_vs_true.png",
            #     title_prefix=f"{name} Prediction (rate={rate:.2f})", 
            # )

            if day_res is not None:
                pred_day, y_day, time_stamps = day_res
                pred_day = pred_day.squeeze(1)
                y_day = y_day.squeeze(1)
                time_stamps = time_stamps.reshape(-1)

                rng_nodes = np.random.default_rng(seed=0)
                N_nodes = pred_day.shape[1]
                num_example_nodes = min(4, N_nodes)
                node_ids = sorted(rng_nodes.choice(N_nodes, size=num_example_nodes, replace=False).tolist())

                plot_series_multi_nodes(
                    x_pred= pred_day.numpy(),
                    x_true= y_day.numpy(),
                    node_ids=node_ids,
                    save_path=f"{args.results_dir}/{name}_{rate:.2f}_day_pred_vs_true.png",
                    title_prefix=f"{name} Daily Prediction (rate={rate:.2f})",
                    time_stamp=time_stamps,
                )

        results_by_rate.append({"missing_rate": rate, "metrics": rate_results})

    print("\nMAE across missing rates:")
    for entry in results_by_rate:
        rate = entry["missing_rate"]
        print(f"  missing_rate={rate:.2f}")
        for name, metrics in entry["metrics"].items():
            print(f"    {name:>28s}: {metrics['MAE']:.4f}")

    if len(missing_rates) > 1 :
        labels = []
        mae_lists = []
        for entry in results_by_rate:
            for model_name, metrics in entry["metrics"].items():
                if model_name not in labels:
                    labels.append(model_name)
                    mae_lists.append([])
        for entry in results_by_rate:
            for model_name, metrics in entry["metrics"].items():
                idx = labels.index(model_name)
                mae_lists[idx].append(metrics["MAE"])

        delta_mae_lists = []
        for idx, model_name in enumerate(labels):
            clean_mae = mae_lists[idx][0]
            delta_mae = [((mae - clean_mae) / clean_mae) * 100 if clean_mae else float("nan") for mae in mae_lists[idx]]
            delta_mae_lists.append(delta_mae)

        print("\nDelta MAE across missing rates:")
        for idx, model_name in enumerate(labels):
            print(f"  {model_name}:")
            for rate, delta in zip(missing_rates, delta_mae_lists[idx]):
                print(f"    missing_rate={rate:.2f}, Delta MAE={delta:.2f}%")

        robust_plot_dir = args.results_dir

        plot_robust_curve(
            y_list=mae_lists,
            labels=labels,
            missing_rates=missing_rates,
            save_path=f"{robust_plot_dir}/robustness_mae_curve.png",
        )
        plot_robust_curve(
            y_list=delta_mae_lists,
            labels=labels,
            missing_rates=missing_rates,
            save_path=f"{robust_plot_dir}/robustness_delta_curve.png",
            y_label="MAE Increase (%)",
        )
        

    if args.results_dir is not None:
        results_dir_path = Path(args.results_dir)
        results_dir_path.mkdir(parents=True, exist_ok=True)

        payload = {"mae_by_missing_rate": results_by_rate}
        with (results_dir_path / "mae_results.json").open("w") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Saved MAE results to {results_dir_path / 'mae_results.json'}")


def resolve_ckpt_paths(cpkt_dir, args):
    results_dir = cpkt_dir
    ckpt_files = {}
    for file in os.listdir(results_dir):
        if file.endswith(".pth") or file.endswith(".pt"):
            if "baseline" in file.lower():
                ckpt_files["baseline_ckpt"] = os.path.join(results_dir, file)
            elif "multiscale" in file.lower():
                ckpt_files["mstgnn_ckpt"] = os.path.join(results_dir, file)
            elif "structured_causal_vae_adj" in file.lower():
                ckpt_files["structured_adj_ckpt"] = os.path.join(results_dir, file)
            elif "structured_causal_vae_gnn" in file.lower():
                ckpt_files["structured_gnn_ckpt"] = os.path.join(results_dir, file)
            elif "causal_vae_adj" in file.lower():
                ckpt_files["causal_adj_ckpt"] = os.path.join(results_dir, file)
            elif "causal_vae_gnn" in file.lower():
                ckpt_files["causal_gnn_ckpt"] = os.path.join(results_dir, file)
            elif "latentsequencepredictor" in file.lower():
                ckpt_files["latent_predictor_ckpt"] = os.path.join(results_dir, file)
            elif "predictor" in file.lower():
                ckpt_files["predictor_ckpt"] = os.path.join(results_dir, file)
            elif "world_model" in file.lower():
                ckpt_files["world_model_ckpt"] = os.path.join(results_dir, file)
    print("Found checkpoint files:")
    for key, value in ckpt_files.items():
        print(f"{key}: {value}")

    for key, value in ckpt_files.items():
        setattr(args, key, value)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate models with config file.")
    parser.add_argument("--config", type=str, 
                        required=False, 
                        default="scripts/configs/eval.yaml",
                        help="Path to config YAML file")
    args = parser.parse_args()
    config_path = args.config

    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    args = argparse.Namespace(**config)

    # args = parse_args()

    # test_args(args)

    if args.cpkt_dir:
        resolve_ckpt_paths(args.cpkt_dir, args)

    eval_mae(args)