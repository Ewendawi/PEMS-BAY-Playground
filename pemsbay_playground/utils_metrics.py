# src/utils_metrics.py
import torch

def mae_torch(y_pred, y_true):
    return torch.mean(torch.abs(y_pred - y_true))

def rmse_torch(y_pred, y_true):
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))

def mape_torch(y_pred, y_true, eps=1e-5):
    return torch.mean(torch.abs((y_pred - y_true) / (y_true + eps)))
