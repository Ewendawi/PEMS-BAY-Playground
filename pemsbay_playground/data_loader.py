# src/data_loader.py
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
from sklearn.cluster import KMeans
from scipy.sparse.linalg import eigsh


def load_adj(adj_path):
    with open(adj_path, "rb") as f:
        adj_mx = pickle.load(f, encoding="latin1")
    _, _, A = adj_mx
    return A  # [N, N]

def spectral_embedding(A, dim=16):
    # Simple normalized Laplacian
    N = A.shape[0]
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    # Add a small regularization to avoid singularity
    vals, vecs = eigsh(L + 1e-5 * np.eye(N), k=dim, which='SM')
    return vecs

def build_regions(data_path, K=20):
    save_path = Path(data_path) / "processed" / f"region_assignments_{K}.npy"
    if save_path.exists():
        print(f"[INFO] Region assignments file {save_path} already exists. Skipping region building.")
        return

    adj_path = Path(data_path) / "raw" / "adj_mx_bay.pkl"
    A = load_adj(adj_path)
    H = spectral_embedding(A, dim=16)  # [N, 16]
    kmeans = KMeans(n_clusters=K, random_state=42).fit(H)
    region_assign = kmeans.labels_  # [N]

    np.save(save_path, region_assign)
    print("Saved region assignments to", save_path)


def load_region_assignments(data_path="data", K=20):
    region_assign_path = Path(data_path) / "processed" / f"region_assignments_{K}.npy"
    if not region_assign_path.exists():
        print(f"[INFO] Region assignments file {region_assign_path} not found. Building regions...")
        build_regions(data_path, K=K)
    region_assign = np.load(region_assign_path)
    return region_assign  # [N]


def forward_fill_short_gaps_and_save(
    data_path="data",
    in_filename="pems-bay.h5",
    out_filename="pems-bay_ffill_5min.h5",
    freq="5min",
    max_gap_minutes=20,
    resample_freq=None,
    resample_out_filename=None,
    resample_agg="mean",
):
    """Forward-fill only short gaps in the raw data and save.
    """

    data_root = Path(data_path)
    in_path = data_root / "raw" / in_filename
    if not in_path.exists():
        raise FileNotFoundError(f"Input HDF5 file not found: {in_path}")

    df = pd.read_hdf(in_path)
    df = df.sort_index()

    # Enforce regular grid so that missing timestamps become explicit NaN rows
    df_full = df.asfreq(freq)

    # Compute how many steps correspond to max_gap_minutes
    base_minutes = int(pd.Timedelta(freq).total_seconds() // 60)
    if base_minutes <= 0:
        raise ValueError(f"Invalid base frequency: {freq}")
    limit_steps = max_gap_minutes // base_minutes
    if limit_steps <= 0:
        limit_steps = 1

    # Forward-fill short gaps only (up to limit_steps consecutively)
    df_ffill = df_full.ffill(limit=limit_steps)

    # remove nan rows that were not filled (long gaps)
    df_ffill = df_ffill.dropna(how='all')

    out_path = data_root / "processed" / out_filename
    df_ffill.to_hdf(out_path, key="data", mode="w")
    print(f"[INFO] Saved forward-filled 5-min data (short gaps only) to {out_path}")

    # Optionally, trunk-wise resample and save
    if resample_freq is None:
        return out_path

    trunks = load_trunks(df=df_ffill, freq=freq, min_trunk_len=1)
    resampled_trunks = []
    for trunk in trunks:
        trunk_resampled = trunk.resample(resample_freq).agg(resample_agg)
        resampled_trunks.append(trunk_resampled)
    df_resampled = pd.concat(resampled_trunks)
    if resample_out_filename is None:
        resample_out_filename = f"pems-bay_ffill_resampled_{resample_freq}.h5"
    resample_out_path = data_root / "processed" / resample_out_filename
    df_resampled.to_hdf(resample_out_path, key="data", mode="w")
    print(f"[INFO] Saved trunk-wise resampled data to {resample_out_path}")

    return (out_path, resample_out_path)


def load_trunks(
    data_path="data",
    in_filename="pems-bay_ffill_5min.h5",
    df=None,
    freq="5min",
    min_trunk_len=1,
):
    """Load a time series HDF5 file and split it into contiguous trunks.
    """

    if df is None:
        data_root = Path(data_path)
        in_path = data_root / "raw" / in_filename
        if not in_path.exists():
            raise FileNotFoundError(f"Input HDF5 file not found: {in_path}")
        df = pd.read_hdf(in_path)
        df = df.sort_index()

    # Enforce a regular grid; if the file is already at this freq, this is a no-op.
    df_full = df.asfreq(freq)

    # A row is considered a valid observation if not all entries are NaN.
    valid_mask = ~df_full.isna().all(axis=1)

    trunks = []
    start_idx = None

    for i, is_valid in enumerate(valid_mask):
        if is_valid:
            if start_idx is None:
                start_idx = i
        else:
            if start_idx is not None:
                if i - start_idx >= min_trunk_len:
                    trunks.append(df_full.iloc[start_idx:i])
                start_idx = None

    # Handle tail segment
    if start_idx is not None and len(df_full) - start_idx >= min_trunk_len:
        trunks.append(df_full.iloc[start_idx:])

    return trunks


class PemsBayDatasetIn(Dataset):
    """
    Unified dataset for PEMS-BAY supporting:
    Usage:
        # baseline
        Dataset(with_time_feats=False)

        # temporal models
        Dataset(with_time_feats=True)

        # causal / IRM models
        Dataset(with_time_feats=False, with_env=True)
    """

    def __init__(
        self,
        split="train",            # train / val / test
        h5_path="data/raw/pems-bay.h5",
        time_step=5,
        T_in=12,
        T_out=12,
        train_ratio=0.7,
        val_ratio=0.1,
        with_time_feats=True,
        with_env=False,
        normalization_method="min-max",  # "z-score" | "min-max" | None
        day_stamp = None,
        num_days = 1,
    ):
        self.split = split
        self.with_time_feats = with_time_feats
        self.with_env = with_env
        self.normalization_method = normalization_method

        self.T_in = T_in
        self.T_out = T_out
        self.h5_path = Path(h5_path)
        self.time_step = time_step
        self.data = None  
        self.day_stamp = day_stamp
        self.num_days = num_days

        self._load_online(
            h5_path=self.h5_path,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )

    def normalize(self, data):
        return self._normalize(
            data,
            mean=self.mean,
            std=self.std,
            min=self.min,
            max=self.max,
            method=self.normalization_method,
        )

    def _normalize(self, data, mean, std, min, max, method="z-score"):
        data_norm = data 
        if method == "z-score":
            data_norm = (data - mean) / (std + 1e-6)
        elif method == "min-max":
            data_norm = (data - min) / (max - min + 1e-6)
        return data_norm

    def unnormalize(self, data_norm):
        data = data_norm
        if self.normalization_method == "z-score":
            std = torch.tensor(self.std).to(data_norm.device)
            mean = torch.tensor(self.mean).to(data_norm.device)
            data = data_norm * (std + 1e-6) + mean
        elif self.normalization_method == "min-max":
            max = torch.tensor(self.max).to(data_norm.device)
            min = torch.tensor(self.min).to(data_norm.device)
            data = data_norm * (max - min + 1e-6) + min
        return data

    def _load_online(self, h5_path, train_ratio, val_ratio):
        if h5_path is None:
            raise ValueError("h5_path must be provided for online mode")

        df = pd.read_hdf(h5_path)      # (T, N)
        df = df.sort_index()

        if self.day_stamp is not None:
            day_start = pd.to_datetime(self.day_stamp)
            day_end = day_start + pd.Timedelta(days=self.num_days)
            df = df[(df.index >= day_start) & (df.index < day_end)]

        # 1) Find contiguous trunks (in terms of row indices of df)
        trunks = load_trunks(df=df, freq=f"{self.time_step}min")   # list of DataFrames, contiguous in time
        trunk_lens = [len(trunk) for trunk in trunks]

        trunk_ranges = []
        offset = 0
        for L in trunk_lens:
            start_idx = offset
            end_idx = offset + L
            trunk_ranges.append((start_idx, end_idx))  # [start, end)
            offset = end_idx

        # 2) Load data and normalize globally
        data = df.values.astype(np.float32)

        self.mean = data.mean()
        self.std = data.std() + 1e-6
        self.min = data.min()
        self.max = data.max()
        self.data = self._normalize(
            data, self.mean, self.std, self.min, self.max,
            method=self.normalization_method,
        )

        self.timestamps = df.index
        self.num_nodes = self.data.shape[1]

        # ---- time semantic
        self.hour = self.timestamps.hour.values
        self.dow = self.timestamps.weekday.values
        self.env_full = self.hour // 6

        # 3) Build valid window start indices that stay inside a single trunk
        window_len = self.T_in + self.T_out 
        window_len = window_len + 1 if self.with_env else window_len
        valid_starts = []

        for start_trunk, end_trunk in trunk_ranges:
            # Last valid start such that [s, s + window_len) ⊆ [start_trunk, end_trunk)
            last_start = end_trunk - window_len
            if last_start < start_trunk:
                # trunk too short for a full window; skip it
                continue

            trunk_starts = np.arange(start_trunk, last_start + 1)
            valid_starts.append(trunk_starts)

        if not valid_starts:
            raise RuntimeError(
                f"No valid windows can be formed for T_in={self.T_in}, "
                f"T_out={self.T_out} with the current trunk structure."
            )

        valid_starts = np.concatenate(valid_starts)
        valid_starts = np.sort(valid_starts)  # chronological

        # 4) Causal split on *windows*, not on raw timesteps
        S = len(valid_starts)
        n_train = int(train_ratio * S)
        n_val = int(val_ratio * S)

        if self.split == "train":
            self.indices = valid_starts[:n_train]
            train_end_raw = valid_starts[n_train] + window_len
            self.trunk_ranges = [
                (s, e) for (s, e) in trunk_ranges if s < train_end_raw
            ]
        elif self.split == "val":
            self.indices = valid_starts[n_train:n_train + n_val]

            train_end_raw = valid_starts[n_train] + window_len
            val_end_raw = valid_starts[n_train + n_val] + window_len
            self.trunk_ranges = [
                (s, e) for (s, e) in trunk_ranges if s >= train_end_raw and e <= val_end_raw
            ]
        elif self.split == "test":
            self.indices = valid_starts[n_train + n_val:]

            val_end_raw = valid_starts[n_train + n_val] + window_len
            self.trunk_ranges = [
                (s, e) for (s, e) in trunk_ranges if e > val_end_raw 
            ]
        else:
            self.indices = valid_starts
            self.trunk_ranges = trunk_ranges

        self.trunk_ranges_all = trunk_ranges
        self.S = len(self.indices)

    def __len__(self):
        return self.S

    def get_start_index(self):
        return self.indices[0]

    def get_time_stamp(self, idx, normalized=True):
        # Raw start index in the global time axis
        start = self.indices[idx]
        ts = self.timestamps[start]

        if normalized:
            ts = ts.normalize()

        return ts
        
    def __getitem__(self, i):
        start = self.indices[i]
        h_end = start + self.T_in
        f_end = h_end + self.T_out

        x = self.data[start:h_end]            # [T_in, N]
        y = self.data[h_end:f_end]            # [T_out, N]
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).float()

        y_time_stamps = self.timestamps[h_end:f_end]

        # convert to unix time 
        y_unix_time_stamps = y_time_stamps.astype(np.int64).to_numpy()

        if self.with_time_feats:
            tf = np.stack(
                [
                    self.hour[h_end:f_end],
                    self.dow[h_end:f_end]
                ],
                axis=-1
            )
            tf = torch.from_numpy(tf).float()
            return x, y, tf, y_unix_time_stamps 
        elif self.with_env:
            x_t = self.data[h_end]            # current step
            x_t1 = self.data[h_end + 1]               # next step
            x_t = torch.from_numpy(x_t).float()
            x_t1 = torch.from_numpy(x_t1).float()
            e = torch.tensor(self.env_full[h_end]).long()
            hour = torch.tensor(self.timestamps[h_end].hour).float()
            return x, x_t, x_t1, e, hour
        else:
            return x, y, y_unix_time_stamps


def get_data_loader(
    batch_size=32,
    shuffle=True,
    mode="offline",
    **dataset_kwargs
):
    ds = PemsBayDatasetIn(**dataset_kwargs)

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )

def get_dataloaders(batch_size=32, h5_path="data", t_in=12, t_out=12, with_time_feats=False, with_env=False, with_test=True, mode="offline", time_step=5):
    config = {
        "mode": mode,
        "h5_path": h5_path,
        "T_in": t_in,
        "batch_size": batch_size,
        "T_out": t_out,
        "with_time_feats": with_time_feats,
        "with_env": with_env,
        "normalization_method": "min-max",  # "z-score" | "min-max" | None
        "time_step": time_step,
    }
    
    train_loader = get_data_loader(**config, split="train", shuffle=True)
    val_loader = get_data_loader(**config, split="val", shuffle=False)
    test_loader = None
    if with_test:
        test_loader = get_data_loader(**config, split="test", shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # forward_fill_short_gaps_and_save(
    #     data_path="data",
    #     in_filename="pems-bay.h5",
    #     out_filename="pems-bay_ffill_5min.h5",
    #     freq="5min",
    #     max_gap_minutes=20,
    #     resample_freq="15min",
    #     resample_out_filename="pems-bay_ffill_15min.h5",
    #     resample_agg="mean",
    # )

    p =PemsBayDatasetIn(
        h5_path="data/processed/pems-bay_ffill_15min.h5",
        time_step=15,
        day_stamp=1496013300000000000 ,
        num_days=3,
    ) 

    print(f"Dataset size: {len(p)}")
