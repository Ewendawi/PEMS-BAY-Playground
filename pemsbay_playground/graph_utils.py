# src/graph_utils.py
import pickle
import numpy as np
import torch
from torch_geometric.utils import dense_to_sparse

def load_adj_from_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        adj_mx = pickle.load(f, encoding='latin1')
    if len(adj_mx) == 3:
        _, _, A = adj_mx
    else:
        A = adj_mx
    A = np.array(A)
    return A  # (N, N)

def normalized_adj(A):
    # A_norm = D^{-1/2} A D^{-1/2}
    A = A + np.eye(A.shape[0])  # add self-loops
    D = np.sum(A, axis=1)
    D_inv_sqrt = np.power(D, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.0
    D_inv_sqrt = np.diag(D_inv_sqrt)
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    return A_norm.astype(np.float32)


def load_graph_degree(adj_pkl_path):
    with open(adj_pkl_path, "rb") as f:
        sensor_ids, sensor_id_to_ind, adj_mx = pickle.load(f, encoding="latin1")
    A = adj_mx  # (N, N)
    degree = A.sum(axis=1)   # degree of each node
    degree = degree.astype(np.float32)

    degree = degree / (degree.max() + 1e-6)
    return degree  # shape: (N,)



def load_graph_for_gnn(adj_pkl_path):
    with open(adj_pkl_path, "rb") as f:
        sensor_ids, id_map, adj = pickle.load(f, encoding="latin1")

    # adj is an NxN adjacency matrix
    A = torch.tensor(adj, dtype=torch.float32)

    # 1. edge_index
    edge_index = dense_to_sparse(A)[0]  # (2,E)

    # 2. node feature (simplest: degree + identity)
    degree = A.sum(dim=1, keepdim=True)         # (N,1)
    identity = torch.eye(A.shape[0])            # (N,N)
    node_feat = torch.cat([degree, identity], dim=1)  # (N, 1+N)

    return edge_index, node_feat