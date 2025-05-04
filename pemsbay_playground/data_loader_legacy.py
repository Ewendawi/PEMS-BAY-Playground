# src/data_loader.py
from pathlib import Path
from collections.abc import Iterable, Iterator
from typing import TypeVar, Generic, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data._utils.collate import default_collate
import pickle
from sklearn.cluster import KMeans
from scipy.sparse.linalg import eigsh


# deprecated, kept for reference
class OriPemsBayDataset(Dataset):
    def __init__(self, split="train", data_path="data"):
        _data_path = Path(data_path) / "processed"
        data = np.load(_data_path / "pemsbay_data.npz")
        self.X = data["X"]  # [S, T_in, N, F]
        self.Y = data["Y"]
        idx = data[f"idx_{split}"]
        self.X = self.X[idx]
        self.Y = self.Y[idx]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).float()  # [T_in, N, F]
        y = torch.from_numpy(self.Y[i]).float()  # [T_out, N, F]
        return x, y

# deprecated, kept for reference
class PemsBayWindowDataset(Dataset):
    def __init__(self, h5_path, L=12, T_out=12, train_ratio=0.7, val_ratio=0.1, split="train"):
        self.L = L
        self.T_out = T_out
        self.split = split

        df = pd.read_hdf(h5_path)  # shape: (num_samples, 325, 1)
        num_samples, num_nodes = df.shape
        data = df.values.reshape(num_samples, num_nodes).astype(np.float32)  # (T, N)

        timestamps = pd.date_range("2017-01-01", periods=num_samples, freq="5min")
        self.timestamps = timestamps
        self.num_nodes = num_nodes

        self.data_mean = data.mean()
        self.data_std = data.std() + 1e-6
        data_norm = (data - self.data_mean) / self.data_std
        self.data = data_norm

        hour = timestamps.hour.values.astype(np.int64)
        dow = timestamps.weekday.values.astype(np.int64)
        self.time_feats = np.stack([hour, dow], axis=-1)  # (T, 2)

        max_start = num_samples - (L + T_out) + 1
        if max_start <= 0:
            raise ValueError("Sequence length (L + T_out) larger than available samples")

        indices = np.arange(max_start)

        n_train = int(max_start * train_ratio)
        n_val = int(max_start * val_ratio)

        if split == "train":
            self.indices = indices[:n_train]
        elif split == "val":
            self.indices = indices[n_train:n_train + n_val]
        elif split == "test":
            self.indices = indices[n_train + n_val:]
        else:
            raise ValueError("split must be train/val/test")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        hist_end = start + self.L
        fut_end = hist_end + self.T_out

        x_seq = self.data[start:hist_end]  # (L, N)
        y_seq = self.data[hist_end:fut_end]  # (T_out, N)
        time_feat_seq = self.time_feats[hist_end:fut_end]  # (T_out, 2)

        x_seq = torch.from_numpy(x_seq)
        y_seq = torch.from_numpy(y_seq)
        time_feat_seq = torch.from_numpy(time_feat_seq).float()

        return x_seq, y_seq, time_feat_seq

# deprecated, kept for reference
class PemsBaySCMDataset(Dataset):
    def __init__(self, h5_path, L=12, split="train"):
        self.L = L

        df = pd.read_hdf(h5_path)  # (T, N)
        df = df.sort_index()       

        self.data = df.values.astype(np.float32)
        self.min = self.data.min()
        self.max = self.data.max()
        self.data = (self.data - self.min) / (self.max - self.min + 1e-6)

        self.timestamps = df.index                   # DatetimeIndex
        self.num_nodes = self.data.shape[1]

        hours = self.timestamps.hour  # 0~23

        # could be extended to more complex env features
        self.env = hours // 6  # 0-3

        T = len(self.data)
        max_start = T - (L + 1)  # need L steps history + current + next

        all_idx = np.arange(max_start)

        if split == "train":
            self.indices = all_idx[: int(0.7 * len(all_idx))]
        elif split == "val":
            self.indices = all_idx[int(0.7 * len(all_idx)): int(0.85 * len(all_idx))]
        else:
            self.indices = all_idx[int(0.85 * len(all_idx)):]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        end = start + self.L  # end is the last index of history

        x_seq = self.data[start : end]       # (L, N)
        x_t   = self.data[end]               # current step
        x_t1  = self.data[end + 1]           # next step
        e     = self.env[end]                # env（hour）
        hour  = self.timestamps[end].hour   # 0..23


        return (
            torch.from_numpy(x_seq).float(),
            torch.from_numpy(x_t).float(),
            torch.from_numpy(x_t1).float(),
            torch.tensor(e).long(),
            torch.tensor(hour).float(),
        )


class PemsBayDataset(Dataset):
    """
    Unified dataset for PEMS-BAY supporting:

    - Offline mode: load pre-windowed npz (fast training / baseline)
    - Online mode : load raw h5 and generate sliding windows on-the-fly
                     with temporal features
    Usage:
        # baseline
        Dataset(mode="offline", with_time_feats=False)

        # temporal models
        Dataset(mode="offline", with_time_feats=True)

        # causal / IRM models
        Dataset(mode="online", with_time_feats=False, with_env=True)
    """

    def __init__(
        self,
        mode="offline",           # "offline" | "online"
        split="train",            # train / val / test
        data_path="data",
        T_in=12,
        T_out=12,
        train_ratio=0.7,
        val_ratio=0.1,
        with_time_feats=True,
        with_env=False,
        normalization_method="min-max",  # "z-score" | "min-max" | None
    ):
        self.mode = mode
        self.split = split
        self.with_time_feats = with_time_feats
        self.with_env = with_env
        self.normalization_method = normalization_method

        self.T_in = T_in
        self.T_out = T_out
        self.h5_path = Path(data_path) / "raw" / "pems-bay.h5"
        self.data = None  

        if mode == "offline":
            self._load_offline(Path(data_path))
        elif mode == "online":
            self._load_online(
                h5_path=self.h5_path,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
            )
        else:
            raise ValueError("mode must be 'offline' or 'online'")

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

    def _build_offline_cache(self, data_root: Path, out_path: Path):
        if not self.with_time_feats and self.with_env:
            print("[WARN] Building env_ids requires time features; forcing time feature generation.")

        # need raw h5 to build cache
        if not self.h5_path.exists():
            raise RuntimeError(f"Offline cache missing and no pems-bay.h5 in {data_root / 'raw'}.")

        print("[INFO] Building offline cache...")

        # load raw data
        df = pd.read_hdf(self.h5_path)
        df = df.sort_index()
        data = df.values.astype(np.float32)  # (T, N)

        # normalization
        mean = data.mean()
        std = data.std() + 1e-6
        min = data.min()
        max = data.max()
        data_norm = self._normalize(data, mean, std, min, max, method=self.normalization_method)

        # timestamps
        timestamps = df.index
        hour = timestamps.hour.values
        dow = timestamps.weekday.values
        env_full = hour // 6

        # sliding windows
        T = data_norm.shape[0]
        samples_X = []
        samples_X_t = []
        samples_X_t1 = []
        samples_Y = []
        time_feats = []
        env_ids = []
        hour_samples = []

        for t in range(T - self.T_in - self.T_out + 1):
            x = data_norm[t : t + self.T_in]
            x_t = data_norm[t + self.T_in]
            x_t1 = data_norm[t + self.T_in + 1]
            y = data_norm[t + self.T_in : t + self.T_in + self.T_out]

            samples_X.append(x)
            samples_X_t.append(x_t)
            samples_X_t1.append(x_t1)
            samples_Y.append(y)

            tf = np.stack(
                [
                    hour[t + self.T_in : t + self.T_in + self.T_out],
                    dow[t + self.T_in : t + self.T_in + self.T_out],
                ],
                axis=-1,
            )
            time_feats.append(tf)
            env_ids.append(env_full[t + self.T_in])
            hour_samples.append(hour[t + self.T_in])

        X_all = np.stack(samples_X)
        Y_all = np.stack(samples_Y)
        X_t_all = np.stack(samples_X_t)
        X_t1_all = np.stack(samples_X_t1)
        time_feats = np.stack(time_feats)
        env_ids = np.array(env_ids)
        hour_samples = np.array(hour_samples)

        # split indices (time-ordered)
        S = X_all.shape[0]
        n_train = int(0.7 * S)
        n_val = int(0.1 * S)

        idx_all = np.arange(S)
        idx_train = idx_all[:n_train]
        idx_val = idx_all[n_train : n_train + n_val]
        idx_test = idx_all[n_train + n_val :]

        np.savez_compressed(
            out_path,
            X=X_all,
            Y=Y_all,
            X_t=X_t_all,
            X_t1=X_t1_all,
            time_feats=time_feats,
            hour=hour_samples,
            env_ids=env_ids,
            mean=mean,
            std=std,
            min=min,
            max=max,
            idx_train=idx_train,
            idx_val=idx_val,
            idx_test=idx_test,
        )
        print("[INFO] Offline cache built successfully.")

    def _load_offline(self, data_root: Path):
        proc_dir = data_root / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        out_path = proc_dir / f"pemsbay_data_{self.T_in}_{self.T_out}_{self.normalization_method}.npz"

        if not out_path.exists():
            self._build_offline_cache(data_root, out_path)
            

        data = np.load(out_path)

        X_all = data["X"]        # [S, T_in, N]
        Y_all = data["Y"]        # [S, T_out, N]
        X_t_all = data["X_t"]    # [S, N]
        X_t1_all = data["X_t1"]  # [S, N]

        idx = data[f"idx_{self.split}"]
        self.indices = idx

        self.X = X_all[idx]
        self.Y = Y_all[idx]
        self.X_t = X_t_all[idx]
        self.X_t1 = X_t1_all[idx]
        self.min = data["min"]
        self.max = data["max"]
        self.mean = data["mean"]
        self.std = data["std"]
        self.S = self.X.shape[0]
        self.num_nodes = self.X.shape[2]

        if self.with_time_feats:
            self.time_feats = data["time_feats"][idx]

        if self.with_env:
            self.hour = data["hour"][idx]
            self.env_ids = data["env_ids"][idx]


    def _load_online(self, h5_path, train_ratio, val_ratio):
        if h5_path is None:
            raise ValueError("h5_path must be provided for online mode")

        df = pd.read_hdf(h5_path)      # (T, N)
        df = df.sort_index()

        data = df.values.astype(np.float32)

        # global normalization 
        self.mean = data.mean()
        self.std = data.std() + 1e-6
        self.min = data.min()
        self.max = data.max()
        self.data = self._normalize(data, self.mean, self.std, self.min, self.max, method=self.normalization_method)

        self.timestamps = df.index
        self.num_nodes = self.data.shape[1]

        # ---- time semantic
        self.hour = self.timestamps.hour.values
        self.dow = self.timestamps.weekday.values
        self.env_full = self.hour // 6

        # ---- split on time-axis (causal correct)
        T = len(self.data)
        max_start = T - (self.T_in + self.T_out) + 1

        indices = np.arange(max_start)

        n_train = int(train_ratio * max_start)
        n_val = int(val_ratio * max_start)

        if self.split == "train":
            self.indices = indices[:n_train]
        elif self.split == "val":
            self.indices = indices[n_train:n_train + n_val]
        elif self.split == "test":
            self.indices = indices[n_train + n_val:]
        else:
            raise ValueError("split must be train/val/test")

        self.S = len(self.indices)

    def __len__(self):
        return self.S

    def get_start_index(self):
        return self.indices[0]

    def get_items(self, t, l):
        if self.data is None:
            df = pd.read_hdf(self.h5_path)      # (T, N)
            df = df.sort_index()
            data = df.values.astype(np.float32)
            self.data = self._normalize(data, self.mean, self.std, self.min, self.max, method=self.normalization_method)

        start = t
        h_end = start + l
        x = self.data[start:h_end]  # (h, N)
        x = torch.from_numpy(x).float()
        return x

    def __getitem__(self, i):
        if self.mode == "offline":
            x = torch.from_numpy(self.X[i]).float()
            y = torch.from_numpy(self.Y[i]).float()

            if self.with_time_feats:
                tf = torch.from_numpy(self.time_feats[i]).float()
                return (x, y, tf)
            elif self.with_env:
                x_t = torch.from_numpy(self.X_t[i]).float()
                x_t1 = torch.from_numpy(self.X_t1[i]).float()
                e = torch.tensor(self.env_ids[i]).long()
                hour = torch.tensor(self.hour[i]).float()
                return (x, x_t, x_t1, e, hour)
            else:
                return (x, y)
        else:
            start = self.indices[i]
            h_end = start + self.T_in
            f_end = h_end + self.T_out

            x = self.data[start:h_end]            # [T_in, N]
            x_t = self.data[h_end]            # current step
            x_t1 = self.data[h_end + 1]               # next step
            y = self.data[h_end:f_end]            # [T_out, N]

            x = torch.from_numpy(x).float()
            x_t = torch.from_numpy(x_t).float()
            x_t1 = torch.from_numpy(x_t1).float()
            y = torch.from_numpy(y).float()

            if self.with_time_feats:
                tf = np.stack(
                    [
                        self.hour[h_end:f_end],
                        self.dow[h_end:f_end]
                    ],
                    axis=-1
                )
                tf = torch.from_numpy(tf).float()
                return x, y, tf
            elif self.with_env:
                e = torch.tensor(self.env_full[h_end]).long()
                hour = torch.tensor(self.timestamps[h_end].hour).float()
                return x, x_t, x_t1, e, hour
            else:
                return x, y