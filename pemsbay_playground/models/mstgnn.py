# src/models/mstgnn.py
"""Multi-Scale Temporal Graph Neural Network (MSTGNN).

This module implements a simple two-path architecture:

1. **Local path** operating on the original sensor graph (node-level):
   - GraphConv -> ReLU + Dropout -> TemporalConv
   - GraphConv -> ReLU + Dropout -> TemporalConv

2. **Region path** operating on a coarser region graph:
   - Node-level features are pooled into region-level features via
     :class:`RegionAttentionPool`.
   - Then the same type of GraphConv + TemporalConv stack is applied
     on the region graph.

Finally, the node-level hidden states and their corresponding region-level
hidden states are concatenated and fused, and a linear projection predicts
future traffic for each node.
"""

import torch
import torch.nn as nn

from .stgcn_baseline import GraphConv, TemporalConv


class RegionAttentionPool(nn.Module):
    """Attention-based pooling from nodes to regions.

    Parameters
    ----------
    in_dim : int
        Input feature dimension per node (C in [B, T, N, C]).
    hidden_dim : int
        Hidden dimension used inside the attention MLP.

    Notes
    -----
    * The module assumes that each node is assigned to exactly one region.
    * Region assignments are provided as an integer vector of length N,
      with values in [0, R-1] where R is the number of regions.
    * For every (batch, time) pair, it computes a weighted sum of node
      features per region using learned attention scores.
    """

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, hidden_dim)
        self.att = nn.Linear(hidden_dim, 1)

    def forward(self, H: torch.Tensor, region_assign: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        H : torch.Tensor
            Node-level hidden features with shape [B, T, N, C]:
            - B: batch size
            - T: number of time steps
            - N: number of nodes
            - C: feature dimension
        region_assign : torch.Tensor
            Tensor of shape [N] with integer region indices in
            [0, R-1] for each node.

        Returns
        -------
        torch.Tensor
            Region-level features of shape [B, T, R, C] where R is
            the number of regions.
        """
        B, T, N, C = H.shape

        # Compute number of regions from region assignment vector
        R = int(region_assign.max().item()) + 1

        device = H.device
        region_assign = region_assign.to(device)

        # ------------------------------------------------------------------
        # Step 1: Project features and compute attention scores per node
        # ------------------------------------------------------------------
        # Flatten batch and time to simplify pooling logic:
        # [B, T, N, C] -> [B*T, N, C]
        HT = H.reshape(B * T, N, C)

        # Apply a tanh-activated fully connected layer per node
        # Shape: [B*T, N, C] -> [B*T, N, hidden_dim]
        H_proj = torch.tanh(self.fc(HT))

        # Turn hidden features into scalar scores per node
        # Shape: [B*T, N, hidden_dim] -> [B*T, N]
        scores = self.att(H_proj).squeeze(-1)

        # ------------------------------------------------------------------
        # Step 2: Build region masks (one-hot encoding per node)
        # ------------------------------------------------------------------
        # region_onehot[n, r] = 1 if node n belongs to region r, else 0
        region_onehot = torch.zeros(N, R, device=device)
        region_onehot[torch.arange(N), region_assign] = 1  # [N, R]

        # ------------------------------------------------------------------
        # Step 3: Region-wise softmax + weighted sum
        # ------------------------------------------------------------------
        region_feats = []
        for r in range(R):
            # mask for nodes belonging to region r: shape [N]
            mask = region_onehot[:, r].unsqueeze(0)  # [1, N]

            # Broadcast the mask over the BT dimension: [BT, N]
            mask_bt = mask.repeat(B * T, 1)

            # For nodes not in region r, assign a very negative score so that
            # after softmax their contribution is ~0.
            scores_r = scores.masked_fill(mask_bt == 0, -1e9)

            # Softmax over nodes, but effectively only over region r's nodes
            # Shape: [BT, N]
            alpha = torch.softmax(scores_r, dim=-1)

            # Weighted sum of node features within this region:
            #   alpha: [BT, N]
            #   HT:    [BT, N, C]
            # Result: [BT, C]
            h_region = torch.einsum("bn, bnc -> bc", alpha, HT)

            # Keep a region dimension so that we can concatenate all regions
            region_feats.append(h_region.unsqueeze(1))  # [BT, 1, C]

        # Concatenate all regions along the region dimension: [BT, R, C]
        H_region = torch.cat(region_feats, dim=1)

        # Reshape back to [B, T, R, C]
        H_region = H_region.reshape(B, T, R, C)
        return H_region


class MSTGNN(nn.Module):
    """A simple Multi-Scale Spatio-Temporal GNN.

    The model has two parallel computation paths:

    1. **Local path** on the original sensor graph (N nodes).
    2. **Region path** on a coarser region graph (R regions) obtained by
       attention-based pooling.

    The resulting node-level and region-level features are fused and used
    in a sequence-to-sequence manner to predict the next t_out time
    steps for each node.

    Parameters
    ----------
    region_assign : numpy.ndarray or array-like
        Integer array of shape [N] that assigns each node to a region
        index in [0, R-1].
    t_out : int, optional
        Number of future time steps to predict (decoder length).
    hidden_dim : int, optional
        Hidden dimension for all GraphConv/TemporalConv layers and
        intermediate representations.
    """

    def __init__(self, region_assign, t_out: int = 12, hidden_dim: int = 64) -> None:
        super().__init__()
        self.t_out = t_out

        # ------------------------------------------------------------------
        # Local (node-level) path
        # ------------------------------------------------------------------
        # First spatial graph convolution from 1D input to hidden_dim
        self.gc1 = GraphConv(1, hidden_dim)
        # Temporal convolution keeps hidden_dim
        self.tc1 = TemporalConv(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(0.1)

        # Second spatial + temporal blocks
        self.gc2 = GraphConv(hidden_dim, hidden_dim)
        self.tc2 = TemporalConv(hidden_dim, hidden_dim)

        # ------------------------------------------------------------------
        # Region-level pooling and region GNN path
        # ------------------------------------------------------------------
        # Store region assignments as a non-trainable buffer. This keeps it
        # on the same device as the model and inside state_dict.
        self.register_buffer("region_assign", torch.from_numpy(region_assign).long())

        # Pool node-level features into region-level features
        self.region_pool = RegionAttentionPool(hidden_dim, hidden_dim)

        # GraphConv + TemporalConv applied on the region graph
        self.region_gc = GraphConv(hidden_dim, hidden_dim)
        self.region_tc = TemporalConv(hidden_dim, hidden_dim)

        # ------------------------------------------------------------------
        # Fusion and output head
        # ------------------------------------------------------------------
        # We will concatenate local and region-per-node features (2 * hidden_dim)
        # and then project back to hidden_dim.
        self.fuse = nn.Linear(hidden_dim * 2, hidden_dim)

        # Final linear layer maps hidden_dim -> 1 (single-step prediction
        # per time step and node, e.g., traffic speed or flow).
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        X: torch.Tensor,
        A_hat: torch.Tensor,
        A_region_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X : torch.Tensor
            Input time series of shape [B, T_in, N] where
            - B: batch size
            - T_in: number of historical time steps
            - N: number of nodes (sensors).
        A_hat : torch.Tensor
            Normalized adjacency matrix for the node-level graph with
            shape [N, N].
        A_region_hat : torch.Tensor or None, optional
            Normalized adjacency matrix for the region-level graph with
            shape [R, R]. If None, a fully disconnected region
            graph is replaced by the identity matrix (self-loops only).

        Returns
        -------
        torch.Tensor
            Predicted future values of shape [B, T_out, N] where
            T_out equals self.t_out.
        """

        # ------------------------------------------------------------------
        # Step 1: Prepare input for GraphConv (expects last dim as features)
        # ------------------------------------------------------------------
        # X: [B, T_in, N] -> [B, T_in, N, 1]
        X = X.unsqueeze(-1)

        # ------------------------------------------------------------------
        # Step 2: Local (node-level) path
        # ------------------------------------------------------------------
        # Graph convolution on each time step: [B, T_in, N, 1] -> [B, T_in, N, hidden_dim]
        H = self.gc1(X, A_hat)
        # Non-linearity + dropout
        H = self.dropout(torch.relu(H))
        # Temporal convolution across time steps
        H = self.tc1(H)

        # Second GraphConv + non-linearity + dropout + TemporalConv
        H = self.gc2(H, A_hat)
        H = self.dropout(torch.relu(H))
        H = self.tc2(H)  # [B, T_local, N, hidden_dim]

        # ------------------------------------------------------------------
        # Step 3: Region-level path
        # ------------------------------------------------------------------
        # Pool node-level features into region-level ones.
        # H_region: [B, T_local, R, hidden_dim]
        H_region = self.region_pool(H, self.region_assign)

        # If no region adjacency is given, use an identity matrix, i.e.
        # regions only have self-loops (no cross-region interactions).
        if A_region_hat is None:
            A_region_hat = torch.eye(H_region.shape[2], device=H.device)

        # Apply GraphConv + ReLU + Dropout on the region graph
        H_region = self.region_gc(H_region, A_region_hat)
        H_region = self.dropout(torch.relu(H_region))

        # Temporal convolution on region-level features
        H_region = self.region_tc(H_region)  # [B, T_local, R, hidden_dim]

        # ------------------------------------------------------------------
        # Step 4: Map region features back to each node
        # ------------------------------------------------------------------
        B, T_local, N, C = H.shape

        # Make sure region_assign is on the same device as H
        region_assign = self.region_assign.to(H.device)  # [N]

        # H_region has shape [B, T_local, R, C]. We select, for each node,
        # the corresponding region feature according to region_assign.
        # This is essentially a gather operation:
        #   H_region_per_node[b, t, n, :] = H_region[b, t, region_assign[n], :]
        H_region_per_node = H_region[:, :, region_assign, :]  # [B, T_local, N, C]

        # ------------------------------------------------------------------
        # Step 5: Fuse local and region-level representations
        # ------------------------------------------------------------------
        # Concatenate along the feature dimension: [B, T_local, N, 2C]
        H_cat = torch.cat([H, H_region_per_node], dim=-1)

        # Fuse using a linear layer + ReLU: [B, T_local, N, C]
        H_fused = torch.relu(self.fuse(H_cat))

        # ------------------------------------------------------------------
        # Step 6: Sequence-to-sequence decoding and final projection
        # ------------------------------------------------------------------
        # Use the last t_out time steps as the decoder target steps.
        # If T_local > t_out, this effectively takes a sliding window
        # over the most recent time steps.
        H_dec = H_fused[:, -self.t_out :]  # [B, T_out, N, C]

        # Predict one scalar per node and time step
        Y = self.proj(H_dec)  # [B, T_out, N, 1]

        # Remove the last singleton feature dimension
        Y = Y.squeeze(-1)  # [B, T_out, N]
        return Y