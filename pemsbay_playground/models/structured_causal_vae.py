# structured_causal_vae.py
"""Structured Causal VAE for traffic demand & structure disentanglement.

This module implements a factorized VAE with **three latent channels**:

* z_d : demand-related latent (global demand / temporal factors)
* z_s : structure-related latent (graph topology, static factors)
* z_n : noise / residual latent (local fluctuations in recent history)

The main idea is:

1. Use global statistics + time-of-day to encode **demand**.
2. Use the graph structure (or a degree vector) to encode **static structure**.
3. Use a short historical window of the full spatio-temporal signal to encode
   **noise / local variations**.
4. Decode future trajectories using a **static channel** (from z_s) and a
   **dynamic channel** (from z_d, z_n, time features), then combine them.

Loss terms include:

* Reconstruction loss (L1)
* KL terms for each latent (with different betas)
* Supervision on z_d to correlate it with hour-of-day
* Regularizer on z_s to encourage batch-wise invariance ("static" behavior)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool


class StructureEncoderGNN(nn.Module):
    """GNN-based encoder for static graph structure.

    This encoder treats the underlying traffic graph as fixed and
    produces a single graph-level embedding, which is shared across
    all samples in a batch.

    Parameters
    ----------
    num_nodes : int
        Number of nodes in the graph.
    edge_index : torch.Tensor
        Edge list in COO format with shape [2, E] used by
        :class:`~torch_geometric.nn.GCNConv`.
    node_feat : torch.Tensor
        Initial node features of shape [N, F].
    latent_dim : int, optional
        Dimension of the structure latent z_s.
    hidden_dim : int, optional
        Hidden dimension inside the GCN layers.
    """

    def __init__(
        self,
        num_nodes: int,
        edge_index: torch.Tensor,
        node_feat: torch.Tensor | None,
        latent_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes

        # Store graph structure & node features for later use
        self.edge_index = edge_index  # (2, E)
        self.node_feat = node_feat    # (N, F)

        in_dim = node_feat.shape[1]

        # Two-layer GCN encoder
        self.gcn1 = GCNConv(in_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)

        # Graph-level projection to mean/logvar of z_s
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, batch_size: int):
        """Encode the *fixed* graph into a batch of structure latents.

        Because the graph is static, the output z_s is the same for
        all samples in the batch.

        Parameters
        ----------
        batch_size : int
            Number of samples in the current mini-batch.

        Returns
        -------
        mu_s : torch.Tensor
            Mean of structure latent, shape [B, latent_dim].
        logvar_s : torch.Tensor
            Log-variance of structure latent, shape [B, latent_dim].
        """
        # Node features and edge index are fixed for this encoder
        x = self.node_feat                       # (N, F)
        edge_index = self.edge_index

        h = F.relu(self.gcn1(x, edge_index))
        h = F.relu(self.gcn2(h, edge_index))

        # Graph-level pooling → shape (1, hidden_dim)
        # Since we have a single static graph, we create a dummy
        # "batch vector" assigning all nodes to the same graph.
        batch_vec = torch.zeros(self.num_nodes, dtype=torch.long, device=x.device)
        graph_emb = global_mean_pool(h, batch_vec)  # (1, hidden_dim)

        # Project pooled embedding to mean and log-variance
        mu_s = self.fc_mu(graph_emb)       # (1, latent_dim)
        logvar_s = self.fc_logvar(graph_emb)

        # Expand to match the current batch size: every sample sees the
        # same structural prior.
        mu_s = mu_s.expand(batch_size, -1)
        logvar_s = logvar_s.expand(batch_size, -1)
        return mu_s, logvar_s


class DemandEncoder(nn.Module):
    """Encoder for global demand-related latent z_d.

    This encoder takes a combination of:

    * time_feat : short time-related features (e.g., hour, weekday)
    * global_stats : global statistics of recent speeds (mean & std)

    and maps them into a demand latent distribution.

    Parameters
    ----------
    input_dim : int, optional
        Total input feature dimension after concatenation of
        time_feat and global_stats. Default is 4
        (assuming 2 + 2).
    latent_dim : int, optional
        Dimension of demand latent z_d.
    hidden_dim : int, optional
        Hidden size of the MLP.
    """

    def __init__(
        self,
        input_dim: int = 4,
        latent_dim: int = 16,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self,
        time_feat: torch.Tensor,
        global_stats: torch.Tensor,
    ):
        """Forward pass.

        Parameters
        ----------
        time_feat : torch.Tensor
            Shape [B, 2] (e.g., hour-of-day, weekday/weekend).
        global_stats : torch.Tensor
            Shape [B, 2], typically (mean_speed, std_speed).

        Returns
        -------
        mu : torch.Tensor
            Mean of demand latent, shape [B, latent_dim].
        logvar : torch.Tensor
            Log-variance of demand latent, shape [B, latent_dim].
        """
        # Concatenate temporal context and global statistics
        h = torch.cat([time_feat, global_stats], dim=-1)  # [B, input_dim]
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class StructureEncoder(nn.Module):
    """MLP-based encoder for structure latent z_s using node degrees.

    This is a fallback structure encoder when no GNN / edge_index is
    provided. It uses a global degree vector (one per node) as a proxy
    for the topology and produces a **single graph embedding** shared
    across the batch.

    Parameters
    ----------
    num_nodes : int
        Number of nodes; also the dimension of the degree vector.
    latent_dim : int, optional
        Dimension of structure latent z_s.
    hidden_dim : int, optional
        Hidden size of the MLP.
    """

    def __init__(
        self,
        num_nodes: int,
        latent_dim: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(num_nodes, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, degree_vec, batch_size: int):
        """Forward pass.

        Parameters
        ----------
        degree_vec : array-like or torch.Tensor
            Degree vector of shape [N].
        batch_size : int
            Number of samples in the current batch.

        Returns
        -------
        mu : torch.Tensor
            Mean of structure latent, shape [B, latent_dim].
        logvar : torch.Tensor
            Log-variance of structure latent, shape [B, latent_dim].
        """
        # Ensure we have a tensor of shape [1, N]
        if isinstance(degree_vec, torch.Tensor):
            h = degree_vec.unsqueeze(0)  # (1, N)
        else:
            h = torch.from_numpy(degree_vec).float().unsqueeze(0)

        # Two-layer MLP to get a graph-level embedding
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)      # (1, latent_dim)
        logvar = self.fc_logvar(h)

        # Broadcast the same structure latent to the whole batch
        mu = mu.expand(batch_size, -1)
        logvar = logvar.expand(batch_size, -1)
        return mu, logvar


class NoiseEncoder(nn.Module):
    """Encoder for noise / residual latent z_n.

    This encoder looks at the **local spatio-temporal history** in a
    short window and compresses it into a single latent vector.

    Parameters
    ----------
    num_nodes : int
        Number of nodes in the graph.
    L : int
        Length of the historical window used as input.
    latent_dim : int, optional
        Dimension of the noise latent z_n.
    hidden_dim : int, optional
        Hidden size of the MLP.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        latent_dim: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        # Flatten [L, N] into a single vector
        input_dim = num_nodes * L
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x_seq: torch.Tensor):
        """Forward pass.

        Parameters
        ----------
        x_seq : torch.Tensor
            Historical window with shape [B, L, N].

        Returns
        -------
        mu : torch.Tensor
            Mean of noise latent, shape [B, latent_dim].
        logvar : torch.Tensor
            Log-variance of noise latent, shape [B, latent_dim].
        """
        B, L, N = x_seq.shape

        # Flatten spatio-temporal grid: [B, L, N] -> [B, L*N]
        x_flat = x_seq.reshape(B, L * N)

        # Two-layer MLP
        h = F.relu(self.fc1(x_flat))
        h = F.relu(self.fc2(h))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class StructuredDecoder(nn.Module):
    """Decoder that combines static and dynamic channels.

    Two paths are used:

    * **Static path**: depends only on z_s and is shared across time.
    * **Dynamic path**: depends on z_d, z_n and per-time-step
      time_feat. This path can adapt the output over time.

    The two paths are added and then projected to node-level outputs.

    Parameters
    ----------
    num_nodes : int
        Number of nodes to predict for (output dimension).
    latent_dim_d : int
        Dimension of demand latent z_d.
    latent_dim_s : int
        Dimension of structure latent z_s.
    latent_dim_n : int
        Dimension of noise latent z_n.
    hidden_dim : int, optional
        Shared hidden dimension for static/dynamic paths.
    """

    def __init__(
        self,
        num_nodes: int,
        latent_dim_d: int,
        latent_dim_s: int,
        latent_dim_n: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.latent_dim_d = latent_dim_d
        self.latent_dim_s = latent_dim_s
        self.latent_dim_n = latent_dim_n

        # Static structure channel: f_s(z_s)
        self.dec_s1 = nn.Linear(latent_dim_s, hidden_dim)
        self.dec_s2 = nn.Linear(hidden_dim, hidden_dim)

        # Dynamic channel: f_dn(z_d, z_n, time_feat)
        # time_feat is assumed to have 2 dimensions (e.g., hour+weekday)
        input_dn = latent_dim_d + latent_dim_n + 2
        self.dec_dn1 = nn.Linear(input_dn, hidden_dim)
        self.dec_dn2 = nn.Linear(hidden_dim, hidden_dim)

        # Final projection to per-node outputs
        self.fc_out = nn.Linear(hidden_dim, num_nodes)

    def forward(
        self,
        z_d: torch.Tensor,
        z_s: torch.Tensor,
        z_n: torch.Tensor,
        time_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Decode future sequence.

        Parameters
        ----------
        z_d : torch.Tensor
            Demand latent, shape [B, latent_dim_d].
        z_s : torch.Tensor
            Structure latent, shape [B, latent_dim_s].
        z_n : torch.Tensor
            Noise latent, shape [B, latent_dim_n].
        time_feat : torch.Tensor
            Time features for each future step, shape [B, T_out, 2].

        Returns
        -------
        y_hat : torch.Tensor
            Reconstructed / predicted trajectories of shape
            [B, T_out, num_nodes].
        """
        B, T_out, _ = time_feat.shape

        # --------------------------------------------------------------
        # Static channel: same contribution for all time steps
        # --------------------------------------------------------------
        h_s = F.relu(self.dec_s1(z_s))           # [B, hidden_dim]
        h_s = F.relu(self.dec_s2(h_s))           # [B, hidden_dim]
        # Broadcast across time: [B, 1, H] -> [B, T_out, H]
        h_s = h_s.unsqueeze(1).repeat(1, T_out, 1)

        # --------------------------------------------------------------
        # Dynamic channel: depends on (z_d, z_n, time_feat) at each step
        # --------------------------------------------------------------
        # Repeat latents for each time step
        z_d_seq = z_d.unsqueeze(1).repeat(1, T_out, 1)  # [B, T_out, latent_d]
        z_n_seq = z_n.unsqueeze(1).repeat(1, T_out, 1)  # [B, T_out, latent_n]

        # Concatenate along feature dimension per time step
        h_dn_in = torch.cat([z_d_seq, z_n_seq, time_feat], dim=-1)
        # Merge batch and time for MLP
        h_dn = h_dn_in.view(B * T_out, -1)
        h_dn = F.relu(self.dec_dn1(h_dn))
        h_dn = F.relu(self.dec_dn2(h_dn))
        # Restore [B, T_out, H]
        h_dn = h_dn.view(B, T_out, -1)

        # --------------------------------------------------------------
        # Fusion and projection
        # --------------------------------------------------------------
        h = h_s + h_dn                        # [B, T_out, H]
        h = h.view(B * T_out, -1)             # [B*T_out, H]
        y_hat = self.fc_out(h)                # [B*T_out, num_nodes]
        y_hat = y_hat.view(B, T_out, -1)      # [B, T_out, num_nodes]
        return y_hat


class StructuredCausalVAE(nn.Module):
    """Main Structured Causal VAE module.

    This class wires together all encoders and the decoder. It supports
    two modes for structure encoding:

    * GNN-based structure encoder (:class:`StructureEncoderGNN`) when
      edge_index and node_feat are provided.
    * Degree-vector-based encoder (:class:`StructureEncoder`) otherwise.

    Parameters
    ----------
    num_nodes       : int, Number of nodes in the graph.
    L               : int, Length of historical window for the noise encoder.
    T_out           : int, optional, Number of time steps to predict.
    latent_dim_d    : int, optional Dimension of demand latent z_d.
    latent_dim_s    : int, optional Dimension of structure latent z_s.
    latent_dim_n    : int, optional Dimension of noise latent z_n.
    hidden_dim_dec  : int, optional Hidden dimension in the decoder.
    edge_index      : torch.Tensor, optional Edge index for GNN-based structure encoder.
    node_feat       : torch.Tensor, optional Node features for GNN-based structure encoder.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        T_out: int = 12,
        latent_dim_d: int = 16,
        latent_dim_s: int = 4,
        latent_dim_n: int = 16,
        hidden_dim_dec: int = 256,
        edge_index: torch.Tensor | None = None,
        node_feat: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.L = L
        self.T_out = T_out
        self.latent_dim_d = latent_dim_d
        self.latent_dim_s = latent_dim_s
        self.latent_dim_n = latent_dim_n

        # Demand encoder: uses time-of-day + global stats
        self.enc_d = DemandEncoder(
            input_dim=4,
            latent_dim=latent_dim_d,
            hidden_dim=64,
        )

        # Noise encoder: uses short historical window x_seq
        self.enc_n = NoiseEncoder(
            num_nodes=num_nodes,
            L=L,
            latent_dim=latent_dim_n,
            hidden_dim=128,
        )

        # Structure encoder: either GNN-based or MLP-over-degree
        if edge_index is not None:
            self.enc_s = StructureEncoderGNN(
                num_nodes,
                edge_index,
                node_feat,
                latent_dim=latent_dim_s,
                hidden_dim=64,
            )
            self.use_gnn = True
        else:
            self.enc_s = StructureEncoder(
                num_nodes=num_nodes,
                latent_dim=latent_dim_s,
                hidden_dim=64,
            )
            self.use_gnn = False

        # Shared decoder
        self.decoder = StructuredDecoder(
            num_nodes,
            latent_dim_d,
            latent_dim_s,
            latent_dim_n,
            hidden_dim_dec,
        )

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: sample z ~ N(mu, sigma^2).

        logvar is clamped for numerical stability.
        """
        logvar = torch.clamp(logvar, -10, 10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        x_seq: torch.Tensor,
        time_feat: torch.Tensor,
        degree_vec,
    ):
        """Forward pass through the full VAE.

        Parameters
        ----------
        x_seq : torch.Tensor
            Historical input sequence, shape [B, L, N].
        time_feat : torch.Tensor
            Future time features, shape [B, T_out, 2].
        degree_vec : array-like or torch.Tensor
            Degree vector used by the MLP structure encoder when
            use_gnn is False. Ignored when GNN encoder is active.

        Returns
        -------
        y_hat : torch.Tensor
            Reconstruction / prediction of shape [B, T_out, N].
        mus_logvars : tuple
            All means and logvars:
            (mu_d, logvar_d, mu_s, logvar_s, mu_n, logvar_n).
        zs : tuple
            Sampled latents: (z_d, z_s, z_n).
        """
        B, L, N = x_seq.shape

        # --------------------------------------------------------------
        # 1) Global statistics → demand latent z_d
        # --------------------------------------------------------------
        # Compute mean and std over both time and nodes for each sample
        mean_speed = x_seq.mean(dim=[1, 2], keepdim=False)  # [B]
        std_speed = x_seq.std(dim=[1, 2], keepdim=False)    # [B]
        global_stats = torch.stack([mean_speed, std_speed], dim=-1)  # [B, 2]

        # Use only the first predicted time step's features as demand context
        time_feat_first = time_feat[:, 0, :]  # [B, 2]
        mu_d, logvar_d = self.enc_d(time_feat_first, global_stats)
        z_d = self.reparameterize(mu_d, logvar_d)

        # --------------------------------------------------------------
        # 2) Graph structure → structure latent z_s
        # --------------------------------------------------------------
        if self.use_gnn:
            # GNN encoder does not need degree_vec and internally shares
            # the same latent across the batch.
            mu_s, logvar_s = self.enc_s(B)
        else:
            # Degree-vector-based encoder
            mu_s, logvar_s = self.enc_s(degree_vec, B)
        z_s = self.reparameterize(mu_s, logvar_s)

        # --------------------------------------------------------------
        # 3) Local sequences → noise latent z_n
        # --------------------------------------------------------------
        mu_n, logvar_n = self.enc_n(x_seq)
        z_n = self.reparameterize(mu_n, logvar_n)

        # --------------------------------------------------------------
        # 4) Decode
        # --------------------------------------------------------------
        y_hat = self.decoder(z_d, z_s, z_n, time_feat)

        mus_logvars = (mu_d, logvar_d, mu_s, logvar_s, mu_n, logvar_n)
        zs = (z_d, z_s, z_n)
        return y_hat, mus_logvars, zs

    def split_latent(self, z_d: torch.Tensor, z_s: torch.Tensor, z_n: torch.Tensor):
        """Helper for external code that wants the three latents separately."""
        return z_d, z_s, z_n

    def loss_function(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        time_feat: torch.Tensor,
        mus_logvars,
        zs,
        beta_d: float = 1e-4,
        beta_s: float = 5e-4,
        beta_n: float = 1e-4,
        lambda_demand: float = 1e-2,
        lambda_static: float = 1e-2,
    ):
        """Compute total loss and its components.

        Loss components:

        * Reconstruction loss (L1)
        * KL divergence for each latent (weighted by betas)
        * Demand supervision: encourages z_d to correlate with
          hour-of-day
        * Static regularization: encourages z_s to be **batch-wise
          constant**, i.e. small variance across samples.

        Parameters
        ----------
        y_hat (torch.Tensor)        : Reconstruction / prediction, shape [B, T_out, N].
        y_true (torch.Tensor)       : Ground truth target, shape [B, T_out, N].
        time_feat (torch.Tensor)    : Time features used for the prediction window, shape [B, T_out, 2].
        mus_logvars (tuple)         : Tuple of all means and logvars returned by forward.
        zs (tuple)                  : Sampled latents (z_d, z_s, z_n).
        beta_d, beta_s, beta_n (float): Weights for KL divergence of each latent.
        lambda_demand (float)       : Weight for demand supervision term.
        lambda_static (float)       : Weight for static regularization term on z_s.

        Returns
        -------
        total : torch.Tensor
            Total loss scalar.
        recon_loss : torch.Tensor
            Reconstruction part.
        kl_d : torch.Tensor
            KL divergence for demand latent.
        kl_s : torch.Tensor
            KL divergence for structure latent.
        kl_n : torch.Tensor
            KL divergence for noise latent.
        demand_loss : torch.Tensor
            Supervision loss for demand latent.
        static_loss : torch.Tensor
            Static regularization loss for structure latent.
        """

        def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
            # Numerical stability: clamp logvar before exponentiation
            logvar = torch.clamp(logvar, -10, 10)
            return -0.5 * torch.mean(1 + logvar - mu.pow(2) - torch.exp(logvar))

        mu_d, logvar_d, mu_s, logvar_s, mu_n, logvar_n = mus_logvars
        z_d, z_s, z_n = zs

        # --------------------------------------------------------------
        # Reconstruction loss (L1 over all time and nodes)
        # --------------------------------------------------------------
        recon_loss = F.l1_loss(y_hat, y_true)

        # --------------------------------------------------------------
        # KL terms for each latent
        # --------------------------------------------------------------
        kl_d = kl_divergence(mu_d, logvar_d)
        kl_s = kl_divergence(mu_s, logvar_s)
        kl_n = kl_divergence(mu_n, logvar_n)

        kl = beta_d * kl_d + beta_s * kl_s + beta_n * kl_n

        # --------------------------------------------------------------
        # Demand supervision
        # --------------------------------------------------------------
        # Use the first time step in the prediction window to supervise z_d.
        hour = time_feat[:, 0, 0]      # (B,) assumed to be in [0, 23]
        hour_norm = hour / 23.0        # normalize to [0, 1]

        # Aggregate z_d to a scalar per sample; here we simply average
        # over the latent dimensions.
        z_d_mean = z_d.mean(dim=1)  # (B,)
        demand_loss = F.mse_loss(z_d_mean, hour_norm)

        # --------------------------------------------------------------
        # Static structure regularization
        # --------------------------------------------------------------
        # Idea: if the batch spans multiple time steps / conditions,
        # a "static" latent should not fluctuate too much.
        # We therefore penalize batch-wise variance of z_s.
        z_s_var = z_s.var(dim=0).mean()  # scalar
        static_loss = z_s_var

        # --------------------------------------------------------------
        # Total loss
        # --------------------------------------------------------------
        total = (
            recon_loss
            + kl
            + lambda_demand * demand_loss
            + lambda_static * static_loss
        )

        return total, recon_loss, kl_d, kl_s, kl_n, demand_loss, static_loss
