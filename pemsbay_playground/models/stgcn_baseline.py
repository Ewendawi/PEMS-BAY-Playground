# src/models/stgcn_baseline.py
"""Spatio-temporal GCN baseline model on graphs.

This module provides three building blocks:

1. :class:`GraphConv`  
   A simple first-order graph convolution layer operating on
   sequences of node features.

2. :class:`TemporalConv`  
   A 1D temporal convolution (implemented as 2D convolution) that
   performs causal convolutions along the time dimension.

3. :class:`STGCNBaseline`  
   A small two-layer ST-GCN model combining spatial and temporal
   convolutions, used as a baseline forecaster for datasets such as
   PEMS-BAY.

The overall data convention in this file is:

* Time series input: X with shape [B, T, N]  
  - B: batch size  
  - T: number of time steps  
  - N: number of nodes (e.g., sensors)

* After adding a feature dimension (channel): [B, T, N, C] where
  C is the feature dimension per node (usually 1 for raw speed).
"""

import torch
import torch.nn as nn


class GraphConv(nn.Module):
    """Simple graph convolution on sequences of node features.

    The layer applies a linear transformation to the graph-smoothed
    node features. Smoothing is done by multiplying with a normalized
    adjacency matrix A_hat:

        H = A_{hat} * W

    where A_hat is typically pre-normalized (e.g., with
    self-loops and symmetric normalization).

    Parameters
    ----------
    in_channels : int
        Input feature dimension per node.
    out_channels : int
        Output feature dimension per node.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.theta = nn.Linear(in_channels, out_channels)

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor of shape [B, T, N, C_in] where
            - B is batch size
            - T is number of time steps
            - N is number of nodes
            - C_in is input channel dimension.
        A_hat : torch.Tensor
            Normalized adjacency matrix of shape [N, N].

        Returns
        -------
        torch.Tensor
            Output tensor of shape [B, T, N, C_out].
        """
        B, T, N, C_in = X.shape

        # Merge batch and time dimensions so we can treat each time step
        # independently while applying the same graph convolution:
        # [B, T, N, C_in] -> [B*T, N, C_in]
        X_reshaped = X.reshape(B * T, N, C_in)

        # Graph smoothing: multiply adjacency with node features.
        #   A_hat:  [N, N]
        #   X_resh: [BT, N, C_in]
        #   Result: [BT, N, C_in]
        # The einsum expression "ij,bjc->bic" means:
        #   i,j indices on A_hat, b,j,c on X_resh -> b,i,c on output.

        # \text{AX}[b, i, c] = \sum_{j} A\_hat[i, j] \cdot X\_reshaped[b, j, c]
        # equals to:
        # AX = torch.zeros_like(X_reshaped)
        # for i in range(N):
        #     for j in range(N):
        #         AX[:, i, :] += A_hat[i, j] * X_reshaped[:, j, :]

        AX = torch.einsum("ij,bjc->bic", A_hat, X_reshaped)

        # [BT, N, C_in] -> [BT, N, C_out]
        out = self.theta(AX)

        # [BT, N, C_out] -> [B, T, N, C_out]
        out = out.reshape(B, T, N, -1)
        return out


class TemporalConv(nn.Module):
    """Causal temporal convolution applied to each node independently.

    The temporal convolution is implemented as a 2D convolution where
    the kernel spans the time dimension but not the node dimension.

    Parameters
    ----------
    in_channels : int
        Number of input channels per node.
    out_channels : int
        Number of output channels per node.
    kernel_size : int, optional
        Temporal kernel size. A padding of kernel_size - 1 is used
        so that the convolution is *causal* (no leakage from the future).
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        # For causal convolution, we pad (kernel_size - 1) on the left
        # of the time dimension, then drop the extra time steps later.
        padding = kernel_size - 1

        # We treat the input as [B, C_in, T, N] and apply a 2D conv with
        # kernel size (kernel_size, 1). This means:
        #   * Convolution along time (T) with window size = kernel_size
        #   * No convolution across different nodes (spatial dim N)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
        )

        # LayerNorm over the channel dimension for each (B, T, N) position.
        # Input to LayerNorm will have shape [B, T', N, out_channels] and it
        # normalizes over the last dimension (channels).
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X : torch.Tensor
            Input tensor with shape [B, T, N, C].

        Returns
        -------
        torch.Tensor
            Output tensor with shape [B, T', N, C_out] where
            T' = T if padding and trimming are configured for
            strict causality.
        """
        # X is [B, T, N, C]. Conv2d expects [B, C, T, N]
        X = X.permute(0, 3, 1, 2)  # [B, C, T, N]

        Y = self.conv(X)  # [B, C_out, T + padding, N]

        # Causal trimming: remove the extra time steps at the end that
        # were introduced by left padding. self.conv.padding[0] is
        # the amount of padding along the time dimension.
        Y = Y[:, :, :-self.conv.padding[0], :]  # [B, C_out, T, N]

        # Bring back to [B, T, N, C_out] for consistency with GraphConv.
        Y = Y.permute(0, 2, 3, 1)

        # Apply LayerNorm over the last dimension (channels).
        Y = self.norm(Y)
        return Y


class STGCNBaseline(nn.Module):
    """Two-layer spatio-temporal GCN baseline model.

    The architecture is:

    * Spatial graph convolution over each time step
    * Temporal convolution over the resulting sequence
    * Repeat (second spatial + temporal block)
    * Linear projection to a single scalar per node and time step
    * Sequence-to-sequence decoding using the last t_out steps

    Parameters
    ----------
    t_out : int, optional
        Number of future time steps to predict (decoder horizon).
    hidden_dim : int, optional
        Hidden feature dimension for all intermediate layers.
    """

    def __init__(self, t_out: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()

        # First spatial-temporal block
        self.gc1 = GraphConv(1, hidden_dim)
        self.tc1 = TemporalConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)

        # Second spatial-temporal block
        self.gc2 = GraphConv(hidden_dim, hidden_dim)
        self.tc2 = TemporalConv(hidden_dim, hidden_dim)

        # Final linear projection from hidden_dim to 1 output channel
        # (e.g., speed or flow per node).
        self.proj = nn.Linear(hidden_dim, 1)

        # Number of output time steps for seq2seq prediction
        self.t_out = t_out

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X : torch.Tensor
            Input time series with shape [B, T_in, N].
        A_hat : torch.Tensor
            Normalized adjacency matrix for the node graph, with shape
            [N, N].

        Returns
        -------
        torch.Tensor
            Predicted future values with shape [B, T_out, N].
        """
        # X: [B, T_in, N]
        # Add a feature dimension so it becomes [B, T_in, N, 1].
        X = X.unsqueeze(-1)

        # ------------------------------------------------------------------
        # First spatial-temporal block
        # ------------------------------------------------------------------
        # Graph convolution over each time step.
        H = self.gc1(X, A_hat)  # [B, T_in, N, hidden_dim]

        # Non-linearity and dropout for regularization.
        H = self.dropout(torch.relu(H))

        # Temporal convolution aggregates information along the time axis.
        H = self.tc1(H)  # [B, T1, N, hidden_dim]

        # ------------------------------------------------------------------
        # Second spatial-temporal block
        # ------------------------------------------------------------------
        H = self.gc2(H, A_hat)  # [B, T1, N, hidden_dim]
        H = self.dropout(torch.relu(H))
        H = self.tc2(H)  # [B, T2, N, hidden_dim]

        # ------------------------------------------------------------------
        # Sequence-to-sequence decoder
        # ------------------------------------------------------------------
        # Use the last t_out time steps as the prediction horizon.
        # If T2 > t_out, this selects the most recent window.
        H_dec = H[:, -self.t_out :]  # [B, T_out, N, hidden_dim]

        # Project hidden states to a single scalar per node and time step.
        Y = self.proj(H_dec)  # [B, T_out, N, 1]

        # Remove the trailing channel dimension.
        Y = Y.squeeze(-1)  # [B, T_out, N]
        return Y
