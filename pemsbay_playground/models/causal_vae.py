# causal_vae.py
"""Causal VAE with disentangled demand / structure / noise latents.

This module implements a relatively light-weight variational autoencoder
for multi-step traffic forecasting, where the latent space is explicitly
split into three semantic parts:

* z_demand   : global demand / temporal context
* z_structure: static graph structure information
* z_noise    : local short-term fluctuations

There are two encoder backends:

* :class:`CausalEncoderAdj` uses simple adjacency-derived features
  (degree, 2-hop degree) and MLPs.
* :class:`CausalEncoderGNN` uses a tiny GCN over the same structural
  features for the structure latent.

The decoder :class:`CausalDecoder` sees a *single* latent vector z
(concatenation of the three parts) and per-time-step time features, and
predicts a future sequence of node values.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGCNLayer(nn.Module):
    """Single GCN layer on a fixed graph.

    The layer performs the usual first-order GCN update

        H = \sigma(\hat{A} X W)

    where A_norm is a pre-normalized adjacency matrix.

    Parameters
    ----------
    in_dim : Input feature dimension per node.
    out_dim : Output feature dimension per node.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(in_dim, out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, X: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        X : Node features of shape [N, F_in].
        A_norm : Normalized adjacency matrix of shape [N, N].

        Returns
        -------
        Updated node features of shape [N, F_out] with ReLU non-linearity applied.
        """
        # Linear transform at node level: X W
        support = X @ self.weight  # [N, out_dim]

        # Graph propagation: A_norm (X W)
        out = A_norm @ support     # [N, out_dim]
        return F.relu(out)


class CausalEncoderGNN(nn.Module):
    """Causal encoder using a GCN for structure.

    This encoder factorizes the latent space into three parts:

    * **Demand branch**: global spatial mean + time features
    * **Structure branch**: static graph features processed by GCN
    * **Noise branch**: flattened spatio-temporal window

    All branches produce their own mean / log-variance and the results
    are concatenated into a single Gaussian q(z|x).

    Parameters
    ----------
    num_nodes       : Number of nodes in the graph.
    L               : Length of the historical window x_seq.
    A_norm          : Normalized adjacency matrix of shape [N, N] (buffer).
    latent_dim_demand : Dimension of demand latent.
    latent_dim_structure : Dimension of structure latent.
    latent_dim_noise : Dimension of noise latent.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        A_norm: torch.Tensor,
        latent_dim_demand: int = 16,
        latent_dim_structure: int = 16,
        latent_dim_noise: int = 16,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.L = L

        # Store A_norm as a non-trainable buffer so it follows device
        self.register_buffer("A_norm", A_norm)

        self.latent_dim_demand = latent_dim_demand
        self.latent_dim_structure = latent_dim_structure
        self.latent_dim_noise = latent_dim_noise
        self.latent_dim_total = (
            latent_dim_demand + latent_dim_structure + latent_dim_noise
        )

        # --------------------------------------------------------------
        # Demand branch: global spatial mean + time features
        # Input: [B, N] (global mean over time) concatenated with
        #        [B, 2] time features → [B, N+2]
        # --------------------------------------------------------------
        self.fc_d1 = nn.Linear(num_nodes + 2, 64)
        self.fc_d2 = nn.Linear(64, 64)
        self.fc_d_mu = nn.Linear(64, latent_dim_demand)
        self.fc_d_logvar = nn.Linear(64, latent_dim_demand)

        # --------------------------------------------------------------
        # Structure branch + GCN
        # Pre-compute simple structural descriptors from A:
        #   - degree: 1-hop
        #   - two_hop degree: (A^2 1)
        # Then normalize per-feature.
        # --------------------------------------------------------------
        with torch.no_grad():
            A = self.A_norm
            deg = A.sum(dim=1, keepdim=True)              # [N, 1]
            two_hop = (A @ A).sum(dim=1, keepdim=True)    # [N, 1]
            struct_feat = torch.cat([deg, two_hop], dim=-1)  # [N, 2]
            struct_feat = (struct_feat - struct_feat.mean(0)) / (
                struct_feat.std(0) + 1e-6
            )
        # Node-structural features are static; store as buffer
        self.register_buffer("node_struct_feat", struct_feat)  # [N, 2]

        self.gcn1 = SimpleGCNLayer(2, 32)
        self.gcn2 = SimpleGCNLayer(32, 32)
        self.fc_s_mu = nn.Linear(32, latent_dim_structure)
        self.fc_s_logvar = nn.Linear(32, latent_dim_structure)

        # --------------------------------------------------------------
        # Noise branch: flattened spatio-temporal window
        # Input: [B, L, N] → [B, L*N]
        # --------------------------------------------------------------
        self.fc_n1 = nn.Linear(num_nodes * L, 128)
        self.fc_n2 = nn.Linear(128, 128)
        self.fc_n_mu = nn.Linear(128, latent_dim_noise)
        self.fc_n_logvar = nn.Linear(128, latent_dim_noise)

    def forward(
        self,
        x_seq: torch.Tensor,
        time_feat: torch.Tensor,
    ):
        """Encode into concatenated mean / logvar.

        Parameters
        ----------
        x_seq : Historical sequence of shape [B, L, N].
        time_feat : Time features of shape [B, 2] (e.g. hour, weekday), typically taken from the first predicted time step.

        Returns
        -------
        mu : Mean of concatenated latent, shape [B, latent_dim_total].
        logvar : Log-variance of concatenated latent, same shape.
        """
        B, L, N = x_seq.shape

        # -------------------- Demand branch ---------------------------
        # Global spatial mean over time: [B, L, N] → [B, N]
        global_mean = x_seq.mean(dim=1)  # [B, N]
        d_input = torch.cat([global_mean, time_feat], dim=-1)  # [B, N+2]
        d = F.relu(self.fc_d1(d_input))
        d = F.relu(self.fc_d2(d))
        d_mu = self.fc_d_mu(d)
        d_logvar = torch.clamp(self.fc_d_logvar(d), -10, 10)

        # -------------------- Structure branch (GCN) ------------------
        X0 = self.node_struct_feat               # [N, 2]
        H1 = self.gcn1(X0, self.A_norm)         # [N, 32]
        H2 = self.gcn2(H1, self.A_norm)         # [N, 32]
        # Graph-level pooling by simple mean over nodes
        g_emb = H2.mean(dim=0, keepdim=True)    # [1, 32]
        g_emb = g_emb.repeat(B, 1)              # [B, 32]

        s_mu = self.fc_s_mu(g_emb)
        s_logvar = torch.clamp(self.fc_s_logvar(g_emb), -10, 10)

        # -------------------- Noise branch ----------------------------
        # Flatten spatio-temporal window
        n_input = x_seq.reshape(B, -1)          # [B, L*N]
        n = F.relu(self.fc_n1(n_input))
        n = F.relu(self.fc_n2(n))
        n_mu = self.fc_n_mu(n)
        n_logvar = torch.clamp(self.fc_n_logvar(n), -10, 10)

        # Concatenate all three branches
        mu = torch.cat([d_mu, s_mu, n_mu], dim=-1)
        logvar = torch.cat([d_logvar, s_logvar, n_logvar], dim=-1)
        return mu, logvar


class CausalEncoderAdj(nn.Module):
    """Causal encoder using adjacency-derived features only.

    Compared to `CausalEncoderGNN`, this encoder replaces the GCN
    structure branch by an MLP that consumes node-level structural
    features (degree, 2-hop degree) and then pools them.

    Parameters
    ----------
    num_nodes       : Number of nodes.
    L               : Length of historical window x_seq.
    A_norm          : Normalized adjacency matrix (buffer), shape [N, N].
    latent_dim_demand : Dimension of demand latent.
    latent_dim_structure : Dimension of structure latent.
    latent_dim_noise : Dimension of noise latent.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        A_norm: torch.Tensor,
        latent_dim_demand: int = 16,
        latent_dim_structure: int = 16,
        latent_dim_noise: int = 16,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.L = L

        # Store adjacency as buffer (moved with the model to the device)
        self.register_buffer("A_norm", A_norm)

        self.latent_dim_demand = latent_dim_demand
        self.latent_dim_structure = latent_dim_structure
        self.latent_dim_noise = latent_dim_noise
        self.latent_dim_total = (
            latent_dim_demand + latent_dim_structure + latent_dim_noise
        )

        # -------------------- Demand branch ---------------------------
        self.fc_d1 = nn.Linear(num_nodes + 2, 64)
        self.fc_d2 = nn.Linear(64, 64)
        self.fc_d_mu = nn.Linear(64, latent_dim_demand)
        self.fc_d_logvar = nn.Linear(64, latent_dim_demand)

        # -------------------- Structure branch (Adj features) ---------
        # Same structural descriptors as the GNN version, but we only
        # feed them through an MLP instead of a GCN.
        with torch.no_grad():
            A = self.A_norm
            deg = A.sum(dim=1, keepdim=True)            # [N, 1]
            two_hop = (A @ A).sum(dim=1, keepdim=True)  # [N, 1]
            struct_feat = torch.cat([deg, two_hop], dim=-1)  # [N, 2]
            struct_feat = (struct_feat - struct_feat.mean(0)) / (
                struct_feat.std(0) + 1e-6
            )
        self.register_buffer("node_struct_feat", struct_feat)  # [N, 2]

        self.fc_s1 = nn.Linear(2, 64)
        self.fc_s2 = nn.Linear(64, 64)
        self.fc_s_mu = nn.Linear(64, latent_dim_structure)
        self.fc_s_logvar = nn.Linear(64, latent_dim_structure)

        # -------------------- Noise branch ----------------------------
        self.fc_n1 = nn.Linear(num_nodes * L, 128)
        self.fc_n2 = nn.Linear(128, 128)
        self.fc_n_mu = nn.Linear(128, latent_dim_noise)
        self.fc_n_logvar = nn.Linear(128, latent_dim_noise)

    def forward(
        self,
        x_seq: torch.Tensor,
        time_feat: torch.Tensor,
    ):
        """Encode into concatenated mean / logvar.

        Parameters
        ----------
        x_seq : Historical sequence, shape [B, L, N].
        time_feat : Time features, shape [B, 2].

        Returns
        -------
        mu : Mean of concatenated latent, shape [B, latent_dim_total].
        logvar : Log-variance, same shape.
        """
        B, L, N = x_seq.shape

        # -------------------- Demand branch ---------------------------
        global_mean = x_seq.mean(dim=1)  # [B, N]
        d_input = torch.cat([global_mean, time_feat], dim=-1)  # [B, N+2]
        d = F.relu(self.fc_d1(d_input))
        d = F.relu(self.fc_d2(d))
        d_mu = self.fc_d_mu(d)
        d_logvar = torch.clamp(self.fc_d_logvar(d), -10, 10)

        # -------------------- Structure branch ------------------------
        # node_struct_feat: [N, 2]
        node_feat = self.node_struct_feat
        s = F.relu(self.fc_s1(node_feat))       # [N, 64]
        s = F.relu(self.fc_s2(s))               # [N, 64]
        s_mean = s.mean(dim=0, keepdim=True)    # [1, 64]
        s_mean = s_mean.repeat(B, 1)            # [B, 64]
        s_mu = self.fc_s_mu(s_mean)             # [B, latent_dim_structure]
        s_logvar = torch.clamp(self.fc_s_logvar(s_mean), -10, 10)

        # -------------------- Noise branch ----------------------------
        n_input = x_seq.reshape(B, -1)          # [B, L*N]
        n = F.relu(self.fc_n1(n_input))
        n = F.relu(self.fc_n2(n))
        n_mu = self.fc_n_mu(n)
        n_logvar = torch.clamp(self.fc_n_logvar(n), -10, 10)

        mu = torch.cat([d_mu, s_mu, n_mu], dim=-1)
        logvar = torch.cat([d_logvar, s_logvar, n_logvar], dim=-1)
        return mu, logvar


class CausalDecoder(nn.Module):
    """Simple MLP decoder conditioned on time features.

    The decoder takes a single latent vector z (concatenation of the
    three semantic parts) and expands it in time by concatenating it
    with per-step time features time_feat[t].

    For each future step t we form
        [z, \text{time_feat}[t]] \mapsto h_t \mapsto y_t

    using a two-layer MLP shared across time.

    Parameters
    ----------
    num_nodes : Number of nodes to predict (output dimension N).
    latent_dim : Dimension of the concatenated latent vector.
    hidden_dim : Hidden size of the decoder MLP.
    """

    def __init__(
        self,
        num_nodes: int,
        latent_dim: int = 48,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.latent_dim = latent_dim

        # Per-step input: latent z + 2D time features
        input_dim = latent_dim + 2
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_nodes)

    def forward(
        self,
        z: torch.Tensor,
        time_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latent into future sequence.

        Parameters
        ----------
        z : Latent code of shape [B, latent_dim].
        time_feat : Time features for each prediction step, shape [B, T_out, 2].

        Returns
        -------
        Predicted sequence, shape [B, T_out, N].
        """
        B, T_out, _ = time_feat.shape

        # Repeat z across the time dimension: [B, 1, D] → [B, T_out, D]
        z_expanded = z.unsqueeze(1).repeat(1, T_out, 1)

        # Concatenate with time features at each step
        decoder_input = torch.cat([z_expanded, time_feat], dim=-1)  # [B, T_out, D+2]
        decoder_input = decoder_input.reshape(B * T_out, -1)        # [B*T_out, D+2]

        h = F.relu(self.fc1(decoder_input))
        h = F.relu(self.fc2(h))
        y_hat = self.fc_out(h)                                     # [B*T_out, N]
        y_hat = y_hat.view(B, T_out, self.num_nodes)
        return y_hat


class CausalVAE(nn.Module):
    """Causal VAE wrapper combining encoder and decoder.

    Parameters
    ----------
    num_nodes (int)         : Number of nodes in the graph.
    L (int)                 : Length of historical window.
    T_out (int)             : Prediction horizon (number of future steps).
    latent_dim_total (int)  : Total latent dimension (will be split into three parts).
    hidden_dim (int, optional) : Hidden dimension of the decoder.
    encoder_type ({"adj", "gnn"}) : Which encoder variant to use.
    A_norm (torch.Tensor) : Normalized adjacency matrix required by both encoders.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        T_out: int = 12,
        latent_dim_total: int = 48,
        hidden_dim: int = 256,
        encoder_type: str = "adj",
        A_norm: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.L = L
        self.T_out = T_out
        self.latent_dim_total = latent_dim_total

        # Split the total latent dimension into three parts.
        # The current implementation uses an (approximately) even split.
        self.latent_dim_demand = self.latent_dim_total // 3
        self.latent_dim_structure = self.latent_dim_total // 3
        self.latent_dim_noise = (
            self.latent_dim_total
            - self.latent_dim_demand
            - self.latent_dim_structure
        )

        # NOTE: The encoders currently use their own default latent
        # sizes (16/16/16) unless manually changed. This wrapper only
        # knows how to *split* the resulting z into 3 segments; it does
        # not enforce that the segment sizes match the encoder settings.
        # The caller should ensure consistency if they change dims.
        if encoder_type == "adj":
            self.encoder = CausalEncoderAdj(num_nodes, L, A_norm)
        elif encoder_type == "gnn":
            self.encoder = CausalEncoderGNN(num_nodes, L, A_norm)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        self.decoder = CausalDecoder(num_nodes, self.latent_dim_total, hidden_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Apply reparameterization trick to obtain a sample z.

        Parameters
        ----------
        mu : torch.Tensor
            Mean of the approximate posterior, shape [B, D].
        logvar : torch.Tensor
            Log-variance, same shape.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        x_seq: torch.Tensor,
        time_feat: torch.Tensor,
    ):
        """Forward pass through encoder, reparam, and decoder.

        Parameters
        ----------
        x_seq : torch.Tensor, Historical inputs, shape [B, L, N].
        time_feat : torch.Tensor, Time features for the **prediction** window, shape [B, T_out, 2].

        Returns
        -------
        y_hat : torch.Tensor, Predicted sequence, shape [B, T_out, N].
        mu : torch.Tensor, Posterior mean, shape [B, latent_dim_total].
        logvar : torch.Tensor, Posterior log-variance, same shape.
        """
        # Encoder only needs a single time feature per sample; here we
        # use the first predicted time step as the demand context.
        time_feat_first = time_feat[:, 0, :]  # [B, 2]

        mu, logvar = self.encoder(x_seq, time_feat_first)
        z = self.reparameterize(mu, logvar)
        y_hat = self.decoder(z, time_feat)
        return y_hat, mu, logvar

    def split_latent(self, z: torch.Tensor):
        """Split latent z into (demand, structure, noise) parts.

        The sizes are determined by latent_dim_demand,
        latent_dim_structure and latent_dim_noise.
        """
        d = self.latent_dim_demand
        s = self.latent_dim_structure

        z_demand = z[:, :d]
        z_structure = z[:, d : d + s]
        z_noise = z[:, d + s :]
        return z_demand, z_structure, z_noise

    def loss_function(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        time_feat: torch.Tensor,
        beta: float = 1e-3,
        lambda_dem: float = 0.1,
    ):
        """Compute VAE loss with demand supervision.

        Components:

        * Reconstruction loss (L1 / MAE over full sequence)
        * KL divergence for the whole latent
        * Demand regularization: encourages the demand latent z_demand
          to correlate with the hour-of-day encoded in time_feat.

        Parameters
        ----------
        y_hat : torch.Tensor
            Model prediction, shape [B, T_out, N].
        y_true : torch.Tensor
            Ground truth, same shape as y_hat.
        mu, logvar : torch.Tensor
            Posterior parameters of shape [B, latent_dim_total].
        time_feat : torch.Tensor
            Time features used for the prediction window,
            shape [B, T_out, 2].
        beta : float, optional
            Weight for the KL term.
        lambda_dem : float, optional
            Weight for the demand correlation term.

        Returns
        -------
        total_loss : torch.Tensor
            Total scalar loss.
        recon_loss : torch.Tensor
            Reconstruction loss.
        kl : torch.Tensor
            KL divergence term.
        d_loss : torch.Tensor
            Demand regularization term (for logging).
        """
        # Sample z again for the purpose of splitting into semantic
        # parts. This introduces additional sampling noise but keeps
        # the logic simple.
        z = self.reparameterize(mu, logvar)
        z_demand, z_structure, z_noise = self.split_latent(z)

        # -------------------- Demand regularization -------------------
        # Use the first step's hour feature as the supervisory signal.
        hour = time_feat[:, 0, 0]  # [B]

        # Normalize hour to zero mean / unit variance, avoid zero std.
        hour_std = hour.std() + 1e-6
        hour_norm = (hour - hour.mean()) / hour_std

        # Normalize z_demand per dimension, then compute correlation
        zd_mean = z_demand.mean(0)
        zd_std = z_demand.std(0) + 1e-6
        zd_norm = (z_demand - zd_mean) / zd_std

        # Correlation between each latent dim and normalized hour,
        # then average across batch & dims.
        corr = (zd_norm * hour_norm.unsqueeze(1)).mean()
        d_loss = -lambda_dem * corr

        # -------------------- Reconstruction & KL ---------------------
        logvar = torch.clamp(logvar, -10, 10)

        # MAE over the whole multi-step sequence
        recon_loss = nn.L1Loss()(y_hat, y_true)

        # Standard Gaussian KL: 0.5 * mean(1 + logvar - mu^2 - exp(logvar))
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        total_loss = recon_loss + beta * kl + d_loss
        return total_loss, recon_loss, kl, d_loss
