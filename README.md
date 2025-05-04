# PEMS-BAY Playground

Small playground for spatio-temporal forecasting and causal representation learning on the PEMS-BAY traffic dataset. It provides a clean data loader, several forecasting baselines, and a set of causal VAE / SCM models built around PEMS-BAY.

## Features
- Unified `PemsBayDataset` with offline (pre-windowed) and online (on-the-fly) modes, time-of-day and day-of-week features, and optional environment labels.
- Region-aware graph utilities (spectral clustering of the sensor graph) for multi-scale models.
- Baseline STGCN and MSTGNN implementations for multi-step traffic forecasting.
- CausalVAE and StructuredCausalVAE models that disentangle demand, structure, and noise.
- Latent SCM "world model" and predictors for causal analysis and rollouts.
- Reusable training / evaluation scripts with YAML configs.

## Research Questions
- How to represent spatio-temporal data with GNNs?
- How much do causal / disentangled latents help PEMS-BAY forecasting compared to standard GNN baselines?
- How robust are different models to missing sensors or missing time steps?
- How well do learned latent SCMs align with interpretable traffic patterns (e.g., rush hours, bottlenecks)?

## Project Structure

```text
pemsbay_playground/
│
├── pemsbay_playground/
│   ├── data_loader.py           # dataset + dataloader utilities (offline/online, env labels, normalization)
│   ├── graph_utils.py           # adjacency loading / normalization, graph features for GNNs
│   ├── models/
│   │   ├── stgcn_baseline.py    # ST-GCN baseline forecaster
│   │   ├── mstgnn.py            # multi-scale temporal GNN
│   │   ├── causal_vae.py        # CausalVAE: demand/structure/noise latents
│   │   ├── structured_causal_vae.py # StructuredCausalVAE with GNN encoder
│   │   └── latent_scm_world_model.py # latent SCM world model + predictors
│   ├── visualize.py             # plotting helpers (training curves, prediction vs ground truth)
│   └── utils_metrics.py         # MAE / RMSE / MAPE metrics
│
├── scripts/
│   ├── configs/                # training / evaluation configs (YAML)
│   │   ├── baseline.yaml       # STGCN baseline settings
│   │   ├── multiscale.yaml     # MSTGNN settings
│   │   ├── causalvae.yaml      # CausalVAE settings (enc_type, beta, etc.)
│   │   ├── structured_vae.yaml # StructuredCausalVAE settings
│   │   ├── scm.yaml            # latent SCM world model config
│   │   ├── scm_predictor.yaml  # SCM predictor training config
│   │   └── eval.yaml           # joint eval / robustness settings
│   ├── train.py                 # train STGCN baseline / MSTGNN (configs: baseline.yaml, multiscale.yaml)
│   ├── train_vae.py             # train CausalVAE / StructuredCausalVAE (causalvae.yaml, structured_vae.yaml)
│   ├── train_scm.py             # train latent SCM world model (scm.yaml)
│   ├── train_scm_predictor.py   # train predictor on frozen SCM latents (scm_predictor.yaml)
│   ├── eval.py                  # evaluation / robustness over multiple models (eval.yaml)
│   ├── eval_vae.py              # VAE-specific eval
│   ├── eval_scm.py              # SCM-specific eval
│   ├── run_trainnings.sh        # convenience training script
│   └── run_eval.sh              # convenience eval script
│
├── data/
│   ├── raw/
│   │   ├── pems-bay.h5          # raw traffic time series (HDF5, time × sensors)
│   │   └── adj_mx_bay.pkl       # precomputed sensor adjacency
│   └── processed/               # cached sliding-window npz files, region assignments, etc.
│
├── checkpoints/                 # model checkpoints (written by training scripts)
└── results/                     # evaluation artifacts, figures, and saved metrics
```

## DataSet, Processing, and Tasks
- **Dataset**  
  - PEMS-BAY traffic speed data on a fixed highway sensor graph.  
  - In this repo, raw files are expected at:
    - `data/raw/pems-bay.h5`
    - `data/raw/adj_mx_bay.pkl`
  - The `pems-bay.h5` file contains 5‑minute average traffic speeds (mph) collected from 325 loop detector sensors on San Francisco Bay Area freeways, over roughly six months in 2017 (Jan–May).  
  - The `adj_mx_bay.pkl` file stores a precomputed sensor adjacency matrix based on road network distances; this defines the fixed graph used by all GNN models in the repo.  

- **Pre-processing**  
    - The raw 5‑minute speed series in `data/raw/pems-bay.h5` are first projected onto a regular 5‑minute time grid. Missing timestamps are made explicit as NaN rows.
  - Short gaps are then forward-filled: we apply a limited forward-fill that only propagates values across gaps of up to 20 minutes (4 consecutive 5‑minute steps). Longer gaps remain missing and define separate contiguous "trunks" of valid data.
  - Each contiguous trunk of forward‑filled 5‑minute data is resampled to 15‑minute resolution using mean aggregation, and written to `data/processed/pems-bay_ffill_15min.h5`. This 15‑minute series is the default input for the dataset and models in this repo.
  - On top of the resampled data, the dataset perform global min–max normalization by default. It also stores:
    - a chronological train/validation/test split (70%/10%/20%) following common practice in the PEMS‑BAY literature,
    - time features (hour‑of‑day, day‑of‑week),
    - optional environment IDs (e.g., 4 time‑of‑day bins),
    - statistics required to unnormalize predictions at evaluation time.
  - Region assignments for graph coarsening are stored in `data/processed/region_assignments_{K}.npy` and are built via spectral clustering of the adjacency matrix in `data/raw/adj_mx_bay.pkl`.

- **Core tasks**
  - **Multi-step forecasting** – given `t_in` past steps at all sensors, predict the next `t_out` steps. Here we focus on `t_in = 8` (2 hours) and `t_out = 1` (15 minutes).
  - **Robustness to missing data** – evaluate sensitivity to missing sensors/values (see `scripts/eval.py` and `robust_missing_rates` in `configs/eval.yaml`).
  - **Causal / representation learning** – learn latent variables and SCMs that capture demand patterns and environment effects (CausalVAE, StructuredCausalVAE, latent SCM world model).


## Results 

### t_out prediction
(1-step forecasting, test split, missing_rate = 0.0)

| Model                      | MAE   | RMSE  | MAPE  |
|----------------------------|-------|-------|-------|
| STGCNBaseline              | 3.203 | 5.930 | 0.0180 |
| MSTGNN                     | 3.023 | 5.596 | 0.0118 |
| CausalVAE (adj encoder)   | 2.309 | 4.830 | 0.0095 |
| CausalVAE (GNN encoder)   | 2.300 | 4.857 | 0.0111 |
| StructuredCausalVAE (adj) | 2.383 | 4.943 | 0.0087 |
| StructuredCausalVAE (GNN) | 2.409 | 5.051 | 0.0112 |
| Predictor(z_t1)           | 2.337 | 4.905 | 0.0123 |
| Latent Predictor(z_t1)    | 2.401 | 4.967 | 0.0112 |
| LatentSCM                 | 2.671 | 5.372 | 0.0151 |

**Node-wise prediction plots**

<img src="results/figs/pred_vs_true/MSTGNN_0.00_day_pred_vs_true.png" alt="MSTGNN Prediction vs True" width="45%"> <img src="results/figs/pred_vs_true/Latent Predictor(z_t1)_0.00_day_pred_vs_true.png" alt="Latent Predictor(z_t1) Prediction vs True" width="45%">


### Robustness to Missing Data

To probe robustness, we use a simple test-time corruption protocol. For each test sample and each target `missing_rate ∈ {0.0, 0.1, 0.2, 0.4, 0.6}`, we randomly select that fraction of `(sensor, time)` entries in the input window and replace their values with zeros, while keeping the sensor graph fixed. Models are not retrained; we only evaluate them under increasingly corrupted inputs. The left figure reports the absolute MAE as a function of `missing_rate`, and the right figure shows the relative change in MAE (ΔMAE) compared to the clean setting.


In summary, the curves show that:
- **STGCNBaseline** and **MSTGNN** degrade roughly linearly with `missing_rate`: MSTGNN achieves lower MAE when there is no missing data, but becomes noticeably more brittle at high corruption levels.
- **CausalVAE** and **StructuredCausalVAE** exhibit a slower growth in MAE, suggesting that their compressed latent representations can partially compensate for missing sensor readings.
- **LatentSCM** has one of the flattest robustness curves, indicating that the latent world model remains highly resilient to missing sensors even when more than half of the inputs are corrupted.
- **Predictor(z_t1)** (PredictorNet on top of SCM latents) sits between the GNN baselines and the latent models: it substantially improves over STGCN/MSTGNN at high missing rates, but its MAE grows faster than the latent-world-model family, indicating that a direct node-space regressor still “feels” missing inputs more strongly.
- **Latent Predictor(z_t1)** (LatentSequencePredictor on top of SCM latents) closely tracks the LatentSCM rollout: it is slightly worse at low-to-medium corruption but catches up or even slightly overtakes it at the highest missing rates. This suggests that most of the robustness comes from the SCM latents themselves, while the choice of latent-to-sequence readout mainly controls short-horizon accuracy.


<img src="results/robustness_mae_curve.png" alt="Robustness MAE Curve" width="45%"> <img src="results/robustness_delta_curve.png" alt="Robustness Delta MAE Curve" width="45%">


### Causality Analysis

**CausalVAE Vs StructuredCausalVAE**

- `z_demand` correlation with hour-of-day: While both CausalVAE and StructuredCausalVAE enforce strong correlations between z_demand and the hour-of-day, their latent organizations differ fundamentally. CausalVAE collapses almost all demand latents into redundant linear encodings of time, leading to severe representational degeneracy.
In contrast, StructuredCausalVAE produces diversified, non-linear and partially phase-shifted demand responses across latent dimensions, indicating a genuinely structured multi-basis representation of daily demand cycles rather than simple time replication.

<img src="results/figs/causal_adj_scatter_z_demand.png" alt="CausalVAE Adjacency Scatter Plot" width="45%"> <img src="results/figs/structured_adj_scatter_z_demand.png" alt="StructuredCausalVAE Adjacency Scatter Plot" width="45%">
 
- `z_structure` correlation with hour-of-day: No clear correlation observed in either model.
    
<img src="results/figs/causal_adj_scatter_z_structure.png" alt="CausalVAE Adjacency Scatter Plot" width="45%"> 

<img src="results/figs/structured_adj_scatter_z_structure.png" alt="StructuredCausalVAE Adjacency Scatter Plot" width="45%">


**Latent SCM Analysis**

- The learned latent SCM adjacency matrix is characterized by uniformly small weights across all four interaction blocks (env→env, inv→env, env→inv, inv→inv), indicating that the transition dynamics have effectively collapsed to a near-identity mapping. This suggests that the current SCM configuration fails to induce sufficiently strong causal interactions between latent factors.


<img src="results/figs/latent_scm_adjacency.png" alt="Latent SCM Adjacency Matrix" width="45%"> 

- This is reflected in the rollout behavior: while ground-truth node trajectories exhibit pronounced oscillations and local variability, SCM rollouts degenerate into smooth monotonic decay curves dominated only by global time conditioning. The model lacks the capacity to reproduce short-term fluctuations or structural temporal patterns.

<img src="results/figs/rollout_multi_nodes_one_start.png" alt="Latent SCM Rollout Comparison" width="45%">


## Model Zoo

Below are the main model families, with a tiny schematic of each architecture and their design intent.

### STGCNBaseline

**Architecture (2-layer ST-GCN)**

```text
Input: X ∈ ℝ^{B × T_in × N}          (speed at N sensors over T_in steps)
       A_hat ∈ ℝ^{N × N}             (normalized adjacency with self-loops)

   ┌──────────────────────────────────────────────────────────────┐
   │                    Spatial–Temporal Block 1                  │
   │                                                              │
   │  X → add channel dim → [B, T_in, N, 1]                       │
   │    ── GraphConv(1 → H) using A_hat                           │
   │    ── ReLU + Dropout                                         │
   │    ── TemporalConv(H → H, causal Conv2d + LayerNorm)         │
   └──────────────────────────────────────────────────────────────┘
                             ↓  [B, T₁, N, H]

   ┌──────────────────────────────────────────────────────────────┐
   │                    Spatial–Temporal Block 2                  │
   │                                                              │
   │  ── GraphConv(H → H) using A_hat                             │
   │  ── ReLU + Dropout                                           │
   │  ── TemporalConv(H → H, causal Conv2d + LayerNorm)           │
   └──────────────────────────────────────────────────────────────┘
                             ↓  [B, T₂, N, H]

   Sequence-to-sequence head:
     - Take last t_out time steps: H_dec = H[:, -t_out:, :, :]     [B, T_out, N, H]
     - Linear projection per node/time: proj(H_dec) → [B, T_out, N, 1]
     - Squeeze channel → Y ∈ ℝ^{B × T_out × N}
```

**Design intent**

STGCNBaseline is a deliberately small spatio‑temporal GCN used as a reference model for PEMS‑BAY. The goals are:

- **Minimal**: use only first‑order graph convolutions with a fixed, pre‑normalized adjacency `A_hat` from `adj_mx_bay.pkl`, plus shallow temporal convolutions. This keeps the model easy to understand and quick to train.
- **Clean separation of space vs. time**: each block first mixes information across the sensor graph (spatial GraphConv), then aggregates along the time axis (causal TemporalConv).
- **Seq2seq baseline**: treat forecasting as sequence‑to‑sequence prediction, where the model directly outputs `t_out` future steps instead of rolling one step at a time.
- **Baseline for comparisons**: provide a stable point of comparison for multi‑scale (MSTGNN) and causal/latent models. If a fancier model cannot beat this ST‑GCN, something is probably wrong with the setup.


**Submodules**

1. **`GraphConv`**
   - **Role**: Performs first-order message passing on the fixed sensor graph using a pre-normalized adjacency `A_hat` from `graph_utils.load_adj_mx`. At each time step it mixes information across neighbouring nodes only.
   - **Inputs / outputs**: Takes tensors of shape `[B, T, N, C_in]` and returns `[B, T, N, C_out]`, where `B` is batch size, `T` is the number of input time steps, and `N` is the number of sensors. The same graph convolution is applied independently to every time step.
   - **Design intent**: Keep the spatial part as simple and transparent as possible: a single linear layer after adjacency smoothing, no learned graph structure, no multi-hop diffusion. This makes it a stable reference when comparing to more expressive GNNs.

2. **`TemporalConv`**
   - **Role**: Applies a causal 1D convolution along the time axis for each node independently, implemented as a `Conv2d` with kernel size `(kernel_size, 1)` plus `LayerNorm`. It aggregates short-term temporal patterns while preventing information leakage from the future.
   - **Inputs / outputs**: Expects `[B, T, N, C_in]` and returns `[B, T, N, C_out]`. Internally it permutes to `[B, C_in, T, N]`, pads on the left in time for causality, runs the convolution, trims the extra steps, and then normalizes across channels.
   - **Design intent**: Provide a lightweight temporal filter that is easy to tune (kernel size, channels) and numerically stable via `LayerNorm`, without introducing recurrence or attention. It is deliberately short-range so that forecasting difficulty is non-trivial.
   

### MSTGNN 

**Architecture (multi-scale node + region paths)**

```text
Input: X ∈ ℝ^{B × T_in × N}              (speed at N sensors over T_in steps)
       A_hat ∈ ℝ^{N × N}                 (node-level adjacency)
       region_assign ∈ {0,…,R−1}^N       (node → region mapping)
       A_region_hat ∈ ℝ^{R × R} (optional, region-level adjacency)

   ┌──────────────────────────────────────────────────────────────────┐
   │                         Local (node) path                        │
   │                                                                  │
   │  X → add channel dim → [B, T_in, N, 1]                           │
   │    ── GraphConv(1 → H) with A_hat                                │
   │    ── ReLU + Dropout                                             │
   │    ── TemporalConv(H → H, causal Conv2d + LayerNorm)             │
   │    ── GraphConv(H → H) with A_hat                                │
   │    ── ReLU + Dropout                                             │
   │    ── TemporalConv(H → H, causal Conv2d + LayerNorm)             │
   └──────────────────────────────────────────────────────────────────┘
                             ↓  H_local ∈ ℝ^{B × T_loc × N × H}

   ┌──────────────────────────────────────────────────────────────────┐
   │                      Region (coarse) path                        │
   │                                                                  │
   │  H_local                                                         │
   │    ── RegionAttentionPool(H_local, region_assign)                │
   │           → H_region ∈ ℝ^{B × T_loc × R × H}                     │
   │    ── GraphConv(H → H) with A_region_hat (or I_R if None)        │
   │    ── ReLU + Dropout                                             │
   │    ── TemporalConv(H → H, causal Conv2d + LayerNorm)             │
   └──────────────────────────────────────────────────────────────────┘
                             ↓  H_region ∈ ℝ^{B × T_loc × R × H}

   ┌──────────────────────────────────────────────────────────────────┐
   │                       Fusion + prediction                        │
   │                                                                  │
   │  For each node n:                                                │
   │    - look up its region r = region_assign[n]                     │
   │    - take region feature H_region[:, :, r, :]                    │
   │    - concatenate with local feature H_local[:, :, n, :]          │
   │  → H_cat ∈ ℝ^{B × T_loc × N × 2H}                                │
   │    ── Linear fuse(2H → H) + ReLU → H_fused                       │
   │    ── Take last t_out steps: H_dec = H_fused[:, -t_out:, :, :]   │
   │    ── proj(H_dec) → [B, T_out, N, 1]                             │
   │    ── squeeze channel → Y ∈ ℝ^{B × T_out × N}                    │
   └──────────────────────────────────────────────────────────────────┘
```

**Design intent**
MSTGNN is a multi-scale extension of `STGCNBaseline` that explicitly models both **sensor-level** and **region-level** dynamics. Compared to the baseline, it introduces a second, coarser graph path and a learnable pooling/unpooling mechanism:

- **Multi-scale representation**
  - *Baseline*: operates only on the fixed sensor graph; all reasoning is at node level.
  - *MSTGNN*: adds a region graph on top of the sensor graph. Node features are pooled into region features (via `RegionAttentionPool`), processed on a coarser graph, and then mapped back to each node.
  - **Expectation**: the region path should capture slower, mesoscale traffic patterns (e.g., corridor-level congestion) that are hard to learn from local GCNs alone.

- **Learned region pooling vs. fixed averaging**
  - *Baseline*: no pooling; all sensors are treated independently except for adjacency-based message passing.
  - *MSTGNN*: uses attention-based pooling conditioned on the current hidden state to decide how strongly each node contributes to its region representation.
  - **Expectation**: the attention mechanism can emphasize key sensors (bottlenecks, ramps) within a region, making region features more informative than simple averages.

- **Region graph dynamics**
  - *Baseline*: only a single-scale adjacency `A_hat` is used.
  - *MSTGNN*: optionally uses a region-level adjacency `A_region_hat` (e.g., built from coarsened sensor graph or geographic proximity). If not provided, it defaults to an identity matrix, effectively letting the model decide if it needs cross-region interactions.
  - **Expectation**: region-level GraphConv + TemporalConv should help propagate congestion signals across larger areas while remaining lightweight.

- **Feature fusion and robustness**
  - *Baseline*: directly projects node hidden states to predictions.
  - *MSTGNN*: concatenates node-level and region-level per-node features and learns a fusion via a linear layer plus ReLU.
  - **Expectation**: combining fine-grained and coarse-grained information should improve forecasting accuracy and robustness, especially under missing data (e.g., a failed sensor can fall back on its region context).

- **Complexity vs. interpretability**
  - MSTGNN reuses the same `GraphConv` and `TemporalConv` blocks as the baseline, so most hyperparameters (hidden size, kernel size, dropout) behave similarly.
  - The main extra knobs are the number of regions, the region assignment file, and the optional region adjacency. These hyperparameters are easy to document and ablate, making MSTGNN a controlled step up from `STGCNBaseline` rather than an entirely new model family.

In short, `STGCNBaseline` provides a **single-scale** reference, while MSTGNN adds a **coarse region scale** and learnable pooling to test whether explicit multi-scale structure leads to better forecasting and robustness on PEMS-BAY.



### CausalVAE

**Architecture (demand / structure / noise VAE)**

```text
Input:
  X_hist ∈ ℝ^{B × L × N}          (historical speeds at N sensors over L steps)
  A_norm ∈ ℝ^{N × N}              (normalized adjacency from `graph_utils.load_adj_mx`)
  time_feat_enc ∈ ℝ^{B × 2}       (hour-of-day, day-of-week for demand context)
  time_feat_dec ∈ ℝ^{B × T_out × 2} (hour-of-day, day-of-week for each forecast step)

Encoder: factorized latents (demand / structure / noise)

   ┌───────────────────────────────────────────────────────────────┐
   │                         Demand branch                         │
   │                                                               │
   │  X_hist                                                       │
   │    ── mean over time → μ_spatial ∈ ℝ^{B × N}                  │
   │    ── concat with time_feat_enc → [μ_spatial, t_enc]          │
   │    ── MLP (fc_d1, fc_d2) → h_d ∈ ℝ^{B × H_d}                  │
   │    ── linear heads → (μ_d, logσ²_d) ∈ ℝ^{B × D_d}             │
   └───────────────────────────────────────────────────────────────┘

   ┌───────────────────────────────────────────────────────────────┐
   │                      Structure branch (Adj / GNN)             │
   │                                                               │
   │  A_norm                                                       │
   │    ── node_struct_feat:                                       │
   │         degree = A_norm 1, two-hop degree = A_norm² 1         │
   │    ── per-node normalization                                  │
   │    ── encoder choice:                                         │
   │         • Adj encoder: MLP over node_struct_feat              │
   │         • GNN encoder: SimpleGCNLayer × 2 over node_struct_feat│
   │    ── pool over nodes (mean) → g_struct ∈ ℝ^{1 × H_s}         │
   │    ── tile to batch size → ℝ^{B × H_s}                        │
   │    ── linear heads → (μ_s, logσ²_s) ∈ ℝ^{B × D_s}             │
   └───────────────────────────────────────────────────────────────┘

   ┌───────────────────────────────────────────────────────────────┐
   │                         Noise branch                          │
   │                                                               │
   │  X_hist ∈ ℝ^{B × L × N}                                       │
   │    ── flatten (time × nodes) → ℝ^{B × (L·N)}                  │
   │    ── MLP (fc_n1, fc_n2) → h_n ∈ ℝ^{B × H_n}                  │
   │    ── linear heads → (μ_n, logσ²_n) ∈ ℝ^{B × D_n}             │
   └───────────────────────────────────────────────────────────────┘

   Concatenate branch posteriors
      μ = [μ_d, μ_s, μ_n] ∈ ℝ^{B × D}   (D = D_d + D_s + D_n)
      logσ² = [logσ²_d, logσ²_s, logσ²_n]

   Reparameterization
      ε ∼ 𝓝(0, I)
      z = μ + ε ⊙ σ,   σ = exp(0.5 · logσ²)

   Split latent
      z_demand    = z[:, :D_d]
      z_structure = z[:, D_d : D_d + D_s]
      z_noise     = z[:, D_d + D_s :]

Decoder: time-conditioned MLP forecaster

   For each forecast step τ = 1,…,T_out:

      ┌───────────────────────────────────────────────────────────┐
      │                       Decoder step τ                      │
      │                                                           │
      │  concat [z, time_feat_dec[:, τ]] ∈ ℝ^{B × (D + 2)}        │
      │    ── MLP (fc1, fc2) → h_τ ∈ ℝ^{B × H_dec}                │
      │    ── linear fc_out → ŷ_τ ∈ ℝ^{B × N}                     │
      └───────────────────────────────────────────────────────────┘

   Stack over τ
      Ŷ ∈ ℝ^{B × T_out × N}

Losses
  • Reconstruction: L1(Ŷ, Y) over all forecast steps and sensors.
  • KL divergence: KL(q(z|X_hist, time) || 𝓝(0, I)).
  • Demand alignment: correlation penalty between z_demand and hour-of-day
    (encourages z_demand dimensions to track daily demand cycles).
```

**Design intent**
CausalVAE sits in between the pure GNN forecasters (STGCNBaseline, MSTGNN) and the latent SCM world model. It is the first model in the repo that explicitly factorizes the latent space while still keeping the decoder simple.

- **From node space to latent space**  
  - *Baselines (STGCN / MSTGNN)* operate directly in node space: they take sensor speeds and output future sensor speeds, with all structure implicitly encoded in hidden states.  
  - *CausalVAE* compresses the full spatio‑temporal window into a low‑dimensional latent `z = [z_demand, z_structure, z_noise]` and predicts in this latent space.  
  - **Expectation**: this bottleneck encourages the model to discard idiosyncratic noise and focus on reusable patterns (daily demand cycles, persistent structural effects), which should help robustness and transfer.

- **Explicit factorization of demand / structure / noise**  
  - *Baselines* mix temporal demand, graph structure, and short‑term fluctuations in a single representation.  
  - *CausalVAE* assigns these roles to separate branches:  
    - `z_demand` from global spatial averages + time features,  
    - `z_structure` from adjacency‑derived features (degree, 2‑hop degree) with either an MLP or a tiny GCN,  
    - `z_noise` from the flattened spatio‑temporal window.  
  - **Expectation**: this separation should make it easier to analyse what the model has learned (e.g., how much of rush‑hour behaviour lives in `z_demand` vs. `z_noise`), and to design structured regularizers.

- **Weak supervision on demand latents**  
  - *Baselines* are trained only with forecasting losses; any “rush‑hour” structure has to emerge implicitly.  
  - *CausalVAE* adds a soft alignment term between `z_demand` and the hour‑of‑day feature, implemented as a correlation penalty.  
  - **Expectation**: this should push the demand latent to track daily cycles, making it more stable across random seeds and easier to interpret, without hard‑coding any specific functional form.

- **Structure without heavy GNN machinery (two encoder variants)**  
  - Both CausalVAE variants start from the same cheap structural descriptors: degree and 2‑hop degree computed from `A_norm`, normalized per feature.  
  - *Adjacency encoder (`enc_type = "adj"`)*: feeds per‑node structural features through an MLP and then mean‑pools over nodes. There is **no message passing** here; structure only enters as node features.  
  - *GNN encoder (`enc_type = "gnn"`)*: runs two SimpleGCNLayer steps on the same structural features before pooling, which adds one‑hop smoothing and a small amount of propagation over the graph.  
  - **Expectation**: the adj encoder is a low‑cost baseline to test whether “structure as features” is enough, while the GNN encoder tests whether explicit message passing over structural features buys extra forecasting accuracy or robustness (especially under missing nodes) compared to both the adj variant and MSTGNN’s heavier multi‑scale GNN stack.

In short, CausalVAE keeps the decoder simple and GNN‑free while investing modelling capacity in a structured encoder and weakly supervised demand latent. The goal is not only to match or beat STGCN/MSTGNN on MAE, but to obtain a compact, interpretable latent space that can support interventions, counterfactuals, and downstream SCM experiments.



### StructuredCausalVAE 

**Architecture (explicit static + dynamic channels)**

```text
Inputs:
  X_hist    ∈ ℝ^{B × L × N}        (recent history at N sensors over L steps)
  time_feat ∈ ℝ^{B × T_out × 2}    (hour-of-day, day-of-week for each forecast step)
  G         = (A, node_feat / degree_vec)  (fixed sensor graph)

Encoders: three latent channels

  ┌───────────────────────────────────────────────────────────────┐
  │                       Demand encoder (z_d)                    │
  │                                                               │
  │  Global stats over X_hist:                                    │
  │     mean_speed = mean_{t,n} X_hist                            │
  │     std_speed  = std_{t,n}  X_hist                            │
  │     → global_stats ∈ ℝ^{B × 2}                                │
  │  Time context:                                                │
  │     t_enc = time_feat[:, 0, :] ∈ ℝ^{B × 2}                    │
  │  Concatenate: [t_enc, global_stats] ∈ ℝ^{B × 4}               │
  │    ── MLP (fc1, fc2)                                          │
  │    ── linear heads → (μ_d, logσ²_d) ∈ ℝ^{B × D_d}             │
  └───────────────────────────────────────────────────────────────┘

  ┌───────────────────────────────────────────────────────────────┐
  │                    Structure encoder (z_s)                    │
  │                                                               │
  │  Option A: GNN structure encoder (when edge_index, node_feat) │
  │    node_feat ∈ ℝ^{N × F}                                      │
  │      ── GCNConv(F → H_s), ReLU                                │
  │      ── GCNConv(H_s → H_s), ReLU                              │
  │      ── global_mean_pool over nodes → g_struct ∈ ℝ^{1 × H_s}  │
  │      ── linear heads → (μ_s, logσ²_s) ∈ ℝ^{1 × D_s}           │
  │      ── tile to batch size B                                  │
  │                                                               │
  │  Option B: Degree-only encoder (no edge_index)                │
  │    degree_vec ∈ ℝ^{N}                                         │
  │      ── MLP (fc1, fc2)                                        │
  │      ── linear heads → (μ_s, logσ²_s) ∈ ℝ^{1 × D_s}           │
  │      ── tile to batch size B                                  │
  └───────────────────────────────────────────────────────────────┘

  ┌───────────────────────────────────────────────────────────────┐
  │                       Noise encoder (z_n)                     │
  │                                                               │
  │  X_hist ∈ ℝ^{B × L × N}                                       │
  │    ── flatten over time & nodes → ℝ^{B × (L·N)}               │
  │    ── MLP (fc1, fc2)                                          │
  │    ── linear heads → (μ_n, logσ²_n) ∈ ℝ^{B × D_n}             │
  └───────────────────────────────────────────────────────────────┘

  Reparameterization:
    z_d ~ 𝓝(μ_d, diag(σ²_d)),   z_s ~ 𝓝(μ_s, diag(σ²_s)),   z_n ~ 𝓝(μ_n, diag(σ²_n))

Decoder: static + dynamic channels

  ┌───────────────────────────────────────────────────────────────┐
  │                        StructuredDecoder                      │
  │                                                               │
  │  Static structure channel (time-invariant)                    │
  │    z_s ∈ ℝ^{B × D_s}                                          │
  │      ── MLP_s (dec_s1, dec_s2) → h_s ∈ ℝ^{B × H}              │
  │      ── expand in time → H_s ∈ ℝ^{B × T_out × H}              │
  │                                                               │
  │  Dynamic channel (time-varying)                               │
  │    For τ = 1,…,T_out:                                         │
  │      concat [z_d, z_n, time_feat[:, τ]] ∈ ℝ^{B × (D_d+D_n+2)} │
  │        ── MLP_dn (dec_dn1, dec_dn2)                           │
  │        → h_dn,τ ∈ ℝ^{B × H}                                   │
  │    Stack over τ → H_dn ∈ ℝ^{B × T_out × H}                    │
  │                                                               │
  │  Fusion + node projection                                     │
  │    H = H_s + H_dn ∈ ℝ^{B × T_out × H}                         │
  │      ── fc_out → Ŷ ∈ ℝ^{B × T_out × N}                       │
  └───────────────────────────────────────────────────────────────┘
```

**Design intent**

StructuredCausalVAE is best read as a “hard‑factorized” version of CausalVAE. The two models share the same three-way story (demand / structure / noise), but StructuredCausalVAE removes as many degrees of freedom as possible so that each latent is forced into a specific role.

- **Encoder-side separation (no shared views of the data)**
  - *CausalVAE*: all three branches see the historical window in slightly different ways, and their outputs are concatenated into a single `z` that the decoder can reinterpret.
  - *StructuredCausalVAE* makes the inputs to each latent very specific:
    - `z_d` only gets **global statistics + first-step time features** (mean & std over all sensors and times, plus hour/day). It never sees per-node details.
    - `z_s` only gets **static graph information**:
      - via a GNN over `node_feat` and `edge_index`, or
      - via an MLP over a global degree vector.
      In both cases, the result is a *single* graph embedding that is then broadcast to the batch.
    - `z_n` only gets the **flattened local spatio‑temporal window** `X_hist`.
  - As a result, demand, structure, and noise latents cannot “peek” at the same information; the split is enforced already at the encoder inputs.

- **Decoder-side separation (static vs dynamic channels)**
  - *CausalVAE*: the decoder only sees the concatenated `z = [z_d, z_s, z_n]` and treats all dimensions symmetrically; nothing stops the model from reusing “structure dimensions” for demand, or vice versa.
  - *StructuredCausalVAE* wires the decoder so that:
    - Only `z_s` flows through the **static channel**, which is expanded in time and reused at every forecast step.
    - Only `z_d` and `z_n` flow through the **dynamic channel**, which is additionally conditioned on per-step time features.
    - The two channels are **added** before projecting to node-level outputs; there is no recombined fully-connected latent.
  - This means that, during generation, the model must express time‑invariant effects via `z_s` and time‑varying corrections via `z_d`/`z_n`. The decoder architecture itself prevents a symmetric treatment of all latent dimensions.

- **Loss-side separation (who is responsible for what)**
  - *CausalVAE*: uses a global KL term plus a correlation-style demand regularizer on `z_demand`, but the decoder can still ignore that separation.
  - *StructuredCausalVAE* attaches **separate** losses to each latent:
    - `z_d` gets its own KL weight `beta_d` and a **demand supervision** term: the batch-mean of `z_d` is regressed towards a normalized hour-of-day scalar.
    - `z_s` gets its own KL weight `beta_s` and a **static regularizer**: the batch-wise variance of `z_s` is penalized so that it stays nearly constant across samples.
    - `z_n` gets its own KL weight `beta_n` and no extra supervision, so it is free to soak up residual variation the other two cannot explain.
  - Combined with the decoder wiring, this makes it hard for the model to “hide” demand information inside `z_s` or offload static structure into `z_n` without paying a penalty.

- **Behavioural difference vs. CausalVAE**
  - In practice, CausalVAE and StructuredCausalVAE can reach similar MAE, but:
    - In CausalVAE, latent dimensions are more entangled; zeroing out `z_demand` or `z_structure` often changes both daily patterns and topology-related behaviour.
    - In StructuredCausalVAE, interventions are more targeted:
      - zeroing `z_d` mainly flattens demand cycles while preserving typical spatial patterns,
      - zeroing `z_s` mainly destroys persistent topology effects while leaving short-term noise,
      - perturbing `z_n` primarily affects local fluctuations.
  - The core motivation is not just a small accuracy gain over CausalVAE, but a latent space where “demand vs structure vs noise” is enforced by architecture and losses, rather than merely suggested by variable names.

### LatentSCMWorldModel (`pemsbay_playground.models.latent_scm_world_model.LatentSCMWorldModel`)

**Architecture (latent world model with SCM + env heads)**

```text
Inputs:
  X_hist  ∈ ℝ^{B × L × N}        (recent history at N sensors over L steps)
  env_id  ∈ {0,…,E−1}^B          (coarse environment labels, e.g. time-of-day bins)
  hour    ∈ ℝ^{B}                (continuous hour-of-day feature)

Encoder (window → latent)

   ┌───────────────────────────────────────────────────────────────┐
   │                         Encoder                               │
   │                                                               │
   │  X_hist ∈ ℝ^{B × L × N}                                       │
   │    ── flatten over (L, N) → ℝ^{B × (L·N)}                     │
   │    ── MLP (fc1, fc2, ReLU)                                    │
   │    ── linear fc_out → z_t ∈ ℝ^{B × D}                         │
   │    ── LayerNorm over D                                        │
   └───────────────────────────────────────────────────────────────┘

Latent split (environment-dependent vs. invariant)

   z_t ∈ ℝ^{B × D}
      ├─ first d_env dims  → z_env ∈ ℝ^{B × d_env}   (env-dependent)
      └─ last  d_inv dims  → z_inv ∈ ℝ^{B × d_inv}   (env-invariant)

Latent SCM transition (one-step dynamics)

   ┌───────────────────────────────────────────────────────────────┐
   │                           LatentSCM                           │
   │                                                               │
   │  Parameters: A ∈ ℝ^{D × D}                                    │
   │  Update:                                                      │
   │     h      = z_t Aᵀ                                           │
   │     Δz     = damping · tanh(h)                                │
   │     z_{t+1} = z_t + Δz                                        │
   │                                                               │
   │  Optional regularizer: dag_loss(A) = ‖A‖²_F (size penalty)    │
   └───────────────────────────────────────────────────────────────┘

Decoder (latent → node space)

   ┌───────────────────────────────────────────────────────────────┐
   │                           Decoder                             │
   │                                                               │
   │  For z ∈ {z_t, z_{t+1}}:                                      │
   │    ── MLP (fc1, fc2, ReLU)                                    │
   │    ── linear fc_out → x̂ ∈ ℝ^{B × N}                          │
   │    ── sigmoid output (assumes [0,1] normalization)            │
   └───────────────────────────────────────────────────────────────┘

Environment heads (env-dependent vs. invariant)

   ┌───────────────────────────────────────────────────────────────┐
   │                     EnvPositiveHead (z_env)                   │
   │                                                               │
   │  z_env ∈ ℝ^{B × d_env}                                        │
   │    ── MLP (32 hidden) → logits_pos ∈ ℝ^{B × E}                │
   │    ── cross-entropy with env_id (standard classification)     │
   └───────────────────────────────────────────────────────────────┘

   ┌───────────────────────────────────────────────────────────────┐
   │                     EnvNegativeHead (z_inv)                   │
   │                                                               │
   │  z_inv ∈ ℝ^{B × d_inv}                                        │
   │    ── Gradient Reversal (λ_grl)                               │
   │    ── MLP (32 hidden) → logits_neg ∈ ℝ^{B × E}                │
   │    ── cross-entropy with env_id (adversarial objective)       │
   └───────────────────────────────────────────────────────────────┘

Hour-of-day invariance penalty

   corr_penalty_zinv_hour(z_inv, hour):
     • standardize hour over the batch
     • standardize each dim of z_inv
     • compute mean absolute Pearson correlation per dim
     • average over dims → scalar correlation penalty

Training objective (per batch)

   Given ground-truth x_t, x_{t+1}, env_id, hour and SCM regularizer dag_pen = dag_loss(A):

     L_rec   = L1(x̂_t,   x_t)
     L_pred  = L1(x̂_{t+1}, x_{t+1})
     L_env+  = CE(logits_pos, env_id)
     L_env−  = CE(logits_neg, env_id)
     L_corr  = corr_penalty_zinv_hour(z_inv, hour)
     L_dag   = dag_pen

   Total loss:
     L_total = λ_rec · L_rec
             + λ_pred · L_pred
             + λ_env_pos · L_env+
             + λ_env_neg · L_env−
             + λ_corr_inv · L_corr
             + λ_dag · L_dag

Rollout

   • Encode a single window X_hist → z_t, z_{t+1}.
   • Start from z_{t+1} and iteratively apply the SCM:
       z_{t+k+1} = z_{t+k} + damping · tanh(z_{t+k} Aᵀ)
   • Decode each z_{t+k} back to node space to obtain a length-H forecast.
```

**Design intent (causal representation view)**

LatentSCMWorldModel is meant to behave more like a **causal representation module** than just another forecaster. The goal is to learn latent variables and dynamics that are stable across environments and admit intervention-style reasoning, while still being simple enough to analyse.

From a causal representation learning perspective:

- **Environments as sources of variation**  
  The `env_id` and `hour` features define a family of environments (e.g. different time-of-day regimes). Training encourages a split
  
  - `z_env`: captures environment-specific factors that *should* vary with `env_id` (rush-hour vs night-time, weekend vs weekday).  
  - `z_inv`: captures factors that are *invariant* across environments and weakly correlated with `hour`.
  
  The adversarial head on `z_inv` + the correlation penalty with `hour` implement a standard invariance objective from causal representation learning: keep the core latent dynamics as insensitive as possible to environment changes, while isolating environment-dependent information in a separate subspace.

- **Latent SCM as a structured dynamics prior**  
  The interaction matrix `A` acts as a learned **causal graph in latent space**: entry `A[i, j]` measures how much latent `j` influences latent `i` during one transition step. The residual form
  
  \[ z_{t+1} = z_t + \text{damping} \cdot \tanh(z_t A^⊤) \]
  
  encodes the assumption of **independent mechanisms** with small, smooth updates. Rather than learning arbitrary recurrent dynamics, the model is forced to express temporal evolution through this shared SCM, which makes it easier to inspect and regularize.

- **Interventions and counterfactual rollouts**  
  Once trained, the model supports simple intervention-style experiments:
  
  - modify selected coordinates of `z_env` while keeping `z_inv` and `A` fixed to study how environment shifts affect trajectories;  
  - modify entries of `A` (zeroing edges, amplifying others) and re-run rollouts to probe which latent-to-latent influences are functionally important;  
  - perturb only `z_inv` to approximate interventions on environment-invariant causal factors.  
  
  These experiments approximate the usual "change one mechanism, keep the rest fixed" paradigm from SCM-based causal reasoning, but carried out in latent space rather than on individual sensors.

- **Relation to the VAE-based causal models**  
  - *CausalVAE / StructuredCausalVAE* focus on **factorizing the representation at a single time** (demand / structure / noise) and using structured decoders for forecasting. Their main objective is to disentangle *what* is being represented.  
  - *LatentSCMWorldModel* focuses on **how representations evolve over time** under a simple SCM and how to separate environment-specific from environment-invariant dynamics. Its main objective is to disentangle *mechanisms* and *contexts* in a way that supports invariance tests and interventions.  
  
  In practice, the VAE models provide rich, factorized latents for a one-shot mapping from history to future, while the world model provides a minimal, SCM-style latent dynamics layer that can be rolled, perturbed, and compared across environments.

- **What we expect to see empirically**  
  - single-step metrics (MAE/RMSE) comparable to the VAE-based models;  
  - **flatter error curves over horizon** when repeatedly applying the SCM, thanks to the residual dynamics and size-penalized `A`;  
  - clearer separation between environment effects (`z_env`) and stable mechanisms (`z_inv` and `A`), visible through invariance checks (correlations with `env_id` / `hour`) and intervention-style rollouts.

Overall, LatentSCMWorldModel serves as a small but explicit testbed for causal representation learning on PEMS-BAY: it combines environment-conditioned supervision, invariance objectives, and a simple SCM over latents into a single model that is easy to train, probe, and visualise.
```

### LatentSequencePredictor / PredictorNet

**Architecture (predictors on top of SCM latents)**

```text
Inputs:
  z_features ∈ ℝ^{B × D_z}          (latent features from LatentSCMWorldModel)
  decoder    : z → x̂ ∈ ℝ^{B × N}    (shared SCM decoder for node space)
  T_out      ∈ ℕ                     (forecast horizon)

1) LatentSequencePredictor (latent → latent → decoder)

   ┌───────────────────────────────────────────────────────────┐
   │                LatentSequencePredictor                    │
   │                                                           │
   │  Input: z_start = z_{t+1} ∈ ℝ^{B × D_z}                   │
   │    ── fc_in (D_z → H) + ReLU                              │
   │    ── fc_h  (H → H)    + ReLU                             │
   │    ── fc_out(H → D_z · T_out)                             │
   │         → seq_latent_flat ∈ ℝ^{B × (T_out·D_z)}           │
   │    ── reshape → seq_latent ∈ ℝ^{B × T_out × D_z}          │
   └───────────────────────────────────────────────────────────┘
                           ↓
   ┌───────────────────────────────────────────────────────────┐
   │                      decode_sequence                      │
   │                                                           │
   │  For each τ = 1,…,T_out:                                  │
   │    z_{t+τ} = seq_latent[:, τ, :]                          │
   │      ── decoder(z_{t+τ}) → x̂_{t+τ} ∈ ℝ^{B × N}           │
   │                                                           │
   │  Stack over τ → X̂_seq ∈ ℝ^{B × T_out × N}                │
   └───────────────────────────────────────────────────────────┘

   Behaviour:
     • All future latents [z_{t+1}, …, z_{t+T_out}] are predicted
       in one shot from z_{t+1}, without repeatedly applying the SCM.
     • The SCM decoder is reused, so node-level predictions stay
       compatible with the latent world model.

2) PredictorNet (latent → node-space sequence)

   ┌───────────────────────────────────────────────────────────┐
   │                         PredictorNet                      │
   │                                                           │
   │  Input: z_feat ∈ ℝ^{B × D_in}                             │
   │         (e.g. concat of z_t, z_{t+1}, z_env, z_inv, hour) │
   │    ── MLP:                                                │
   │         Linear(D_in → H) + ReLU                           │
   │         Linear(H → H)    + ReLU                           │
   │         Linear(H → N · T_out)                             │
   │         → out_flat ∈ ℝ^{B × (N·T_out)}                    │
   │    ── reshape → X̂_seq ∈ ℝ^{B × T_out × N}                │
   └───────────────────────────────────────────────────────────┘

   Behaviour:
     • Bypasses latent rollouts entirely: directly maps latent
       features to future node values.
     • Flexible choice of inputs via `in_dim` (configured in
       `scripts/configs/scm_predictor.yaml`).
```

**Design intent (why two predictors on top of the SCM)**

LatentSequencePredictor and PredictorNet are lightweight probes sitting on top of `LatentSCMWorldModel`. They are designed to answer a simple question:

> Once we have a latent SCM and decoder, how much forecasting power is already contained in the latents themselves, and how does that compare to a direct node-space regressor?

From this perspective, the two predictors make different trade-offs:

- **LatentSequencePredictor: keeps the SCM generative story**
  - Operates purely in latent space and **always decodes through the SCM decoder**.
  - Learns a one-shot approximation to the multi-step SCM dynamics:
    instead of applying
    
    \[ z_{t+k+1} = z_{t+k} + \text{damping} \cdot \tanh(z_{t+k} A^⊤) \]
    
    repeatedly, it approximates the mapping
    
    \[ z_{t+1} \mapsto [z_{t+1}, …, z_{t+T_out}] \]
    
    with a small MLP.
  - **Expected behaviour**:
    - Better short-horizon accuracy when the true dynamics are more
      complex than the simple residual SCM can express.
    - Forecasts remain "SCM-compatible" because the same decoder is
      used as in the world model, which simplifies comparisons to pure
      SCM rollouts.
    - Useful for checking whether the learned latent representation is
      linearly/semi-linearly predictive of its own future.

- **PredictorNet: treats SCM latents as features for a standard regressor**
  - Ignores the SCM transition and decoder structure, and simply feeds
    latent features (and optional context like `hour` or `env_id`)
    into an MLP that **directly regresses future node values**.
  - `in_dim` can be configured to use different feature sets, e.g.:
    - only `z_{t+1}`,
    - concatenation `[z_t, z_{t+1}]`,
    - invariant subspace `z_inv` only,
    - `(z_inv, z_env, hour)` for environment-aware prediction.
  - **Expected behaviour**:
    - Provides an upper bound on how predictive the SCM latents are
      for node-space forecasting, without being constrained by the SCM
      transition or decoder.
    - Acts as a sanity check: if PredictorNet performs much better than
      both LatentSCM rollouts and LatentSequencePredictor, the SCM
      transition/decoder might be under-powered relative to the latents.

**Comparison to SCM rollouts and VAE forecasters**

- Compared to **pure SCM rollouts** (repeatedly applying `LatentSCM` + decoder):
  - LatentSequencePredictor is a **learned surrogate for the SCM
    dynamics** over a fixed horizon, which can absorb systematic
    modelling errors of the simple residual update.
  - PredictorNet drops the SCM transition entirely and uses the latents
    as informative features for a generic sequence regressor.
  - Together, they let you disentangle three failure modes:
    1. latents are not informative enough,
    2. the SCM transition is too simple,
    3. the decoder is the bottleneck.

- Compared to **CausalVAE / StructuredCausalVAE**:
  - The VAE models learn a one-shot mapping from history to future in
    latent space, with structured priors (demand / structure / noise).
  - The SCM world model plus predictors factor the problem into:
    - learning stable, environment-aware latents and a simple SCM,
    - then testing different readouts (SCM rollout, latent sequence
      predictor, direct node-space predictor).
  - **Expectation**: if the SCM latents really capture stable dynamics,
    then small predictor heads on top of them should reach competitive
    or better accuracy than VAE decoders of similar size, and remain
    easier to analyse and ablate (different feature subsets, horizon,
    or corruption protocols).


## Getting Started

### 1. Environment setup
- Create and activate a Python ≥3.9 environment.
- Install the package in editable mode (recommended for local work):

  ```bash
  pip install -e .
  ```

  This will also install runtime dependencies declared in `pyproject.toml`.

### 2. Data
- Ensure the PEMS-BAY data files are in place:

  ```text
  data/
    raw/
      pems-bay.h5
      adj_mx_bay.pkl
  ```

- If you change `t_in` / `t_out`, the offline cache will be rebuilt automatically in `data/processed/`.

### 3. Train forecasting baselines
- STGCN baseline:

  ```bash
  python scripts/train.py --config scripts/configs/baseline.yaml
  ```

- MSTGNN:

  ```bash
  python scripts/train.py --config scripts/configs/multiscale.yaml
  ```

### 4. Train causal VAE models
- CausalVAE (adj/GNN encoders selected via `enc_type` in the YAML):

  ```bash
  python scripts/train_vae.py --config scripts/configs/causalvae.yaml
  ```

- StructuredCausalVAE:

  ```bash
  python scripts/train_vae.py --config scripts/configs/structured_vae.yaml
  ```

Checkpoints and training curves are written under `checkpoints/` (with timestamped subdirectories).

### 5. Train SCM world model and predictors
- Latent SCM world model:

  ```bash
  python scripts/train_scm.py --config scripts/configs/scm.yaml
  ```

- Predictor on top of a trained world model (uses `world_model_ckpt` from the YAML):

  ```bash
  python scripts/train_scm_predictor.py --config scripts/configs/scm_predictor.yaml
  ```

### 6. Evaluation and robustness
- Run the bundled evaluation script (forecasters, VAEs, SCM-based models), configuring checkpoints in `scripts/configs/eval.yaml`:

  ```bash
  python scripts/eval.py --config scripts/configs/eval.yaml
  ```
