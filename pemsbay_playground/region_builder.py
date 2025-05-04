# src/region_builder.py
import pickle
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from scipy.sparse.linalg import eigsh

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

def load_adj(adj_path):
    with open(adj_path, "rb") as f:
        adj_mx = pickle.load(f, encoding="latin1")
    _, _, A = adj_mx
    return A  # [N, N]

def spectral_embedding(A, dim=16):
    # 简单 normalized Laplacian
    N = A.shape[0]
    D = np.diag(np.sum(A, axis=1))
    L = D - A
    # add 1e-5*I to L to avoid numerical issues
    vals, vecs = eigsh(L + 1e-5 * np.eye(N), k=dim, which='SM')
    return vecs

def build_regions(K=20):
    adj_path = RAW_DIR / "adj_mx_bay.pkl"
    A = load_adj(adj_path)
    H = spectral_embedding(A, dim=16)  # [N, 16]
    kmeans = KMeans(n_clusters=K, random_state=42).fit(H)
    region_assign = kmeans.labels_  # [N]
    out_path = PROC_DIR / "region_assignments.npy"
    np.save(out_path, region_assign)
    print("Saved region assignments to", out_path)

if __name__ == "__main__":
    build_regions(K=20)
