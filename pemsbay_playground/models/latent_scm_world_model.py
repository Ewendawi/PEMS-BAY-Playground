# latent_scm_world_model.py
#
# This module implements a simple latent "world model" for traffic data
# (e.g., PEMS-BAY). It consists of:
#   * An encoder that maps a window of past observations X_{t-L+1:t} to
#     a latent state z_t.
#   * A latent SCM (structural causal model) that describes the
#     transition z_{t+1} = z_t + f(z_t; A).
#   * A decoder that maps latent states back to node-level traffic
#     observations.
#   * Environment heads that encourage a decomposition of the latent
#     representation into environment-dependent and environment-invariant
#     parts.
#   * Rollout utilities that simulate multi-step predictions in the
#     original data space.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd


def corr_penalty_zinv_hour(z_inv, hour):
    """Compute a correlation penalty between z_inv and the hour-of-day.

    The goal of this penalty is to encourage the *environment-invariant*
    latent subspace (z_inv) to be statistically independent from the
    hour-of-day feature. In other words, we want z_inv to *not* carry
    obvious time-of-day information, which should instead be captured by
    the environment-dependent part.

    Parameters
    ----------
    z_inv : torch.Tensor
        Tensor of shape (B, d_inv) where B is the batch size and d_inv
        is the dimensionality of the invariant latent subspace.
    hour : torch.Tensor
        Tensor of shape (B,) containing the hour-of-day for each
        example, typically in the range 0..23, but treated as a
        continuous value here.

    Returns
    -------
    torch.Tensor
        A scalar tensor representing the *average absolute correlation*
        across all dimensions of z_inv with respect to the
        standardized hour feature. High value means strong correlation,
        so this is usually added to the loss with a positive weight to
        discourage it.
    """
    B, d = z_inv.shape

    # Standardize hour across the batch: zero mean, unit variance.
    # Shape: (B, 1)
    h = hour.view(B, 1)
    h = (h - h.mean()) / (h.std() + 1e-6)

    # Standardize each dimension of z_inv across the batch.
    # Shape: (B, d)
    z = (z_inv - z_inv.mean(dim=0, keepdim=True)) / (
        z_inv.std(dim=0, keepdim=True) + 1e-6
    )

    # Approximate correlation for each dimension as mean(z_i * h).
    # Because both z_i and h are standardized, this is essentially
    # Pearson correlation.
    # Shape: (d,)
    corr = (z * h).mean(dim=0)

    # Average absolute correlation over dimensions.
    penalty = corr.abs().mean()
    return penalty


# -------------------------
# Gradient Reversal (GRL)
# -------------------------
class GradReverse(torch.autograd.Function):
    """Implementation of a gradient reversal layer.

    Forward pass: y = x (identity).
    Backward pass: dL/dx = -lambda * dL/dy.

    This is commonly used in domain-adversarial training. The network is
    encouraged to *confuse* an adversarial head that tries to predict
    some attribute (e.g., environment index) from a representation. By
    flipping the gradient sign, we push the representation to be
    invariant to that attribute.
    """

    @staticmethod
    def forward(ctx, x, lambda_grl):
        # Save the scaling factor for use in the backward pass.
        ctx.lambda_grl = lambda_grl
        # Forward is just identity.
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # Multiply gradient by -lambda to reverse it.
        return -ctx.lambda_grl * grad_output, None


def grad_reverse(x, lambda_grl: float = 1.0):
    """Convenience wrapper around :class:`GradReverse`.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor.
    lambda_grl : float, optional
        Scaling factor for the reversed gradient, by default 1.0.

    Returns
    -------
    torch.Tensor
        Output tensor identical to x in the forward pass, but with
        negated gradients during backpropagation.
    """
    return GradReverse.apply(x, lambda_grl)


# -------------------------
# Encoder: X_{t-L+1:t} -> z_t
# -------------------------
class Encoder(nn.Module):
    """Encode a sequence of past node observations into a latent state.

    The encoder is a simple MLP that flattens the input window of
    node-level features and maps it into a latent vector z_t.

    Parameters
    ----------
    num_nodes : int
        Number of nodes in the traffic graph.
    L : int
        Length of the input temporal window (number of time steps).
    latent_dim : int, optional
        Dimensionality of the latent state z_t, by default 16.
    hidden_dim : int, optional
        Dimensionality of the hidden layers, by default 256.
    """

    def __init__(self, num_nodes, L, latent_dim: int = 16, hidden_dim: int = 256):
        super().__init__()
        # Total input dimension after flattening: L time steps * N nodes.
        input_dim = num_nodes * L

        # Two-layer MLP followed by a linear projection to latent space.
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, latent_dim)

        # Layer norm to stabilize latent statistics.
        self.ln = nn.LayerNorm(latent_dim)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x_seq : torch.Tensor
            Input tensor of shape (B, L, N), where B is batch size,
            L is the temporal window length, and N is the number of
            nodes.

        Returns
        -------
        torch.Tensor
            Latent representation z_t of shape (B, latent_dim).
        """
        B, L, N = x_seq.shape

        # Flatten temporal and node dimensions into a single feature
        # vector per example: (B, L*N).
        x_flat = x_seq.reshape(B, L * N)

        # MLP with ReLU activations.
        h = F.relu(self.fc1(x_flat))
        h = F.relu(self.fc2(h))

        # Project to latent space.
        z = self.fc_out(h)

        # Normalize latent features to have stable distribution.
        z = self.ln(z)
        return z


# -------------------------
# Latent SCM
# z_{t+1} = z_t + damping * tanh(z_t A^T)
# -------------------------
class LatentSCM(nn.Module):
    """Simple latent structural causal model.

    This module defines a parameter matrix A that encodes pairwise
    interactions between latent dimensions. The transition is:

        z_{t+1} = z_t + damping * tanh(z_t A^T)

    * A[i, j] can be interpreted as how strongly latent j influences
      latent i.
    * damping controls the magnitude of the update relative to the
      previous state, helping to avoid exploding dynamics.

    Parameters
    ----------
    latent_dim : int
        Dimensionality of the latent vector.
    damping : float, optional
        Scaling factor for the SCM update, by default 0.1.
    """

    def __init__(self, latent_dim: int, damping: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.damping = damping

        # A is the adjacency / structural matrix in latent space.
        # Shape: (latent_dim, latent_dim).
        self.A = nn.Parameter(torch.zeros(latent_dim, latent_dim))

        # Small-gain Xavier initialization to keep early updates small.
        nn.init.xavier_uniform_(self.A, gain=0.01)

    def forward(self, z_t: torch.Tensor) -> torch.Tensor:
        """Apply one SCM transition step.

        Parameters
        ----------
        z_t : torch.Tensor
            Current latent state of shape (B, latent_dim).

        Returns
        -------
        torch.Tensor
            Next latent state z_{t+1} of shape (B, latent_dim).
        """
        # Compute interaction term z_t A^T and apply tanh to keep it
        # bounded, then scale by damping and add as a residual update.
        z_next = z_t + self.damping * torch.tanh(z_t @ self.A.t())
        return z_next

    def notears_dag_loss(self) -> torch.Tensor:
        """Compute NO-TEARS DAG constraint on A (unused in final model).

        This is a differentiable acyclicity constraint used in the
        NO-TEARS approach for learning DAGs. It is kept here for
        reference but not actively used in the main training loop.
        """
        A_sq = self.A * self.A
        d = A_sq.size(0)
        expm = torch.matrix_exp(A_sq)
        h = torch.trace(expm) - d
        return h * h

    def dag_loss(self) -> torch.Tensor:
        """Simple size regularization on A.

        In the current setup, we do *not* enforce acyclicity; instead, we
        simply penalize the squared Frobenius norm of A. This keeps
        interactions small and stabilizes training.
        """
        return (self.A * self.A).sum()


# -------------------------
# Decoder: z -> X_hat
# -------------------------
class Decoder(nn.Module):
    """Decode latent vectors back to node-level observations.

    Parameters
    ----------
    num_nodes : int
        Number of graph nodes (output dimensionality).
    latent_dim : int, optional
        Dimensionality of the latent representation, by default 16.
    hidden_dim : int, optional
        Hidden-layer dimensionality, by default 256.
    """

    def __init__(self, num_nodes: int, latent_dim: int = 16, hidden_dim: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_nodes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        z : torch.Tensor
            Latent tensor of shape (B, latent_dim).

        Returns
        -------
        torch.Tensor
            Reconstructed node-level observations of shape (B, num_nodes)
            in the [0, 1] range, assuming inputs were normalized to that
            range.
        """
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))

        # Sigmoid to match normalized inputs in [0, 1]. If you change the
        # data scaling, you may want to adapt this output activation.
        x_hat = torch.sigmoid(self.fc_out(h))
        return x_hat


# -------------------------
# Env heads
# -------------------------
class EnvPositiveHead(nn.Module):
    """Environment *predictor* head on the environment-dependent latent.

    This head receives z_env (the environment-dependent subspace) and
    is trained to predict the environment label. This encourages
    z_env to encode environment-specific information.

    Parameters
    ----------
    z_dim_env : int
        Dimensionality of the environment-dependent latent vector.
    num_env : int, optional
        Number of distinct environments / domains, by default 4.
    """

    def __init__(self, z_dim_env: int, num_env: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(z_dim_env, 32)
        self.fc2 = nn.Linear(32, num_env)

    def forward(self, z_env: torch.Tensor) -> torch.Tensor:
        """Predict environment logits from the environment-dependent subspace.

        Parameters
        ----------
        z_env : torch.Tensor
            Latent tensor of shape (B, z_dim_env).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, num_env) for environment classification.
        """
        h = F.relu(self.fc1(z_env))
        return self.fc2(h)


class EnvNegativeHead(nn.Module):
    """Adversarial environment head on the invariant latent.

    This head operates on the environment-*invariant* latent subspace
    z_inv using a gradient reversal layer. It is trained to predict
    the environment, but because of the reversed gradients, the encoder
    is forced to *remove* environment-specific information from
    z_inv.

    Parameters
    ----------
    z_dim_inv : int
        Dimensionality of the invariant latent vector.
    num_env : int, optional
        Number of distinct environments, by default 4.
    lambda_grl : float, optional
        Strength of gradient reversal, by default 1.0.
    """

    def __init__(self, z_dim_inv: int, num_env: int = 4, lambda_grl: float = 1.0):
        super().__init__()
        self.lambda_grl = lambda_grl
        self.fc1 = nn.Linear(z_dim_inv, 32)
        self.fc2 = nn.Linear(32, num_env)

    def forward(self, z_inv: torch.Tensor) -> torch.Tensor:
        """Predict environment logits with gradient reversal.

        Parameters
        ----------
        z_inv : torch.Tensor
            Invariant latent tensor of shape (B, z_dim_inv).

        Returns
        -------
        torch.Tensor
            Logits of shape (B, num_env) for environment classification
            (used adversarially).
        """
        # Apply gradient reversal so that backprop encourages z_inv to be
        # uninformative about the environment.
        z_adv = grad_reverse(z_inv, self.lambda_grl)
        h = F.relu(self.fc1(z_adv))
        return self.fc2(h)


# -------------------------
# Full World Model
# -------------------------
class LatentSCMWorldModel(nn.Module):
    """Full latent world model combining encoder, SCM, decoder and env heads.

    The overall pipeline is:

        X_{t-L+1:t} --Encoder--> z_t --SCM--> z_{t+1}
        z_t, z_{t+1} --Decoder--> X_hat_t, X_hat_{t+1}
        z_t --split--> (z_env, z_inv) --env heads--> env logits

    Parameters
    ----------
    num_nodes : int
        Number of nodes in the traffic graph.
    L : int
        Input window length (number of past time steps).
    latent_dim : int, optional
        Total latent dimensionality, by default 16.
    hidden_dim : int, optional
        Hidden dimensionality in encoder/decoder, by default 256.
    num_env : int, optional
        Number of different environments, by default 4.
    damping : float, optional
        Damping factor for the SCM transition, by default 0.1.
    """

    def __init__(
        self,
        num_nodes: int,
        L: int,
        latent_dim: int = 16,
        hidden_dim: int = 256,
        num_env: int = 4,
        damping: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Core components.
        self.encoder = Encoder(num_nodes, L, latent_dim, hidden_dim)
        self.scm = LatentSCM(latent_dim, damping=damping)
        self.decoder = Decoder(num_nodes, latent_dim, hidden_dim)

        # Split latent into environment-dependent and invariant parts.
        # For odd dimensions, z_env gets floor(d/2), z_inv gets the rest.
        self.d_env = latent_dim // 2
        self.d_inv = latent_dim - self.d_env

        # Heads for environment prediction.
        self.env_pos = EnvPositiveHead(self.d_env, num_env=num_env)
        self.env_neg = EnvNegativeHead(self.d_inv, num_env=num_env, lambda_grl=1.0)

    def split_latent(self, z: torch.Tensor):
        """Split latent vector into environment and invariant parts.

        Parameters
        ----------
        z : torch.Tensor
            Latent tensor of shape (B, latent_dim).

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            z_env of shape (B, d_env) and z_inv of shape (B, d_inv).
        """
        z_env = z[:, :self.d_env]
        z_inv = z[:, self.d_env:]
        return z_env, z_inv

    def forward(self, x_seq: torch.Tensor):
        """Forward pass through the world model.

        Parameters
        ----------
        x_seq : torch.Tensor
            Input sequence of shape (B, L, N), where L is the temporal
            window length and N is the number of nodes.

        Returns
        -------
        tuple
            A tuple containing:

            * x_hat_t  : reconstruction of the last input frame (B, N)
            * x_hat_t1 : one-step-ahead prediction (B, N)
            * z_t      : latent at time t           (B, latent_dim)
            * z_t1     : latent at time t+1         (B, latent_dim)
            * z_env    : env-dependent subspace     (B, d_env)
            * z_inv    : env-invariant subspace     (B, d_inv)
        """
        # Encode window into latent state z_t.
        z_t = self.encoder(x_seq)

        # Reconstruct the current frame from z_t.
        x_hat_t = self.decoder(z_t)

        # Apply SCM to get z_{t+1} and decode it.
        z_t1 = self.scm(z_t)
        x_hat_t1 = self.decoder(z_t1)

        # Split z_t into env and invariant parts for environment-related
        # regularization.
        z_env, z_inv = self.split_latent(z_t)

        return x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv

    def dag_loss(self) -> torch.Tensor:
        """Expose SCM regularization term.

        This is a thin wrapper that delegates to :meth:`LatentSCM.dag_loss`.
        """
        return self.scm.dag_loss()

    def compute_loss(self, 
                    x_seq: torch.Tensor, 
                    x_t: torch.Tensor,
                    x_t1: torch.Tensor,
                    env: torch.Tensor, 
                    hour: torch.Tensor, 
                    loss_config: dict) -> tuple:
        x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = self(x_seq)

        env_logits_pos = self.env_pos(z_env)
        env_logits_neg = self.env_neg(z_inv)
        dag_pen = self.dag_loss()

        loss, rec_l, pred_l, dag_l, env_pos_l, env_neg_l, corr_pen = world_model_loss(
            x_hat_t, x_hat_t1,
            x_t, x_t1,
            env_logits_pos, env_logits_neg, env,
            z_inv, hour,
            dag_penalty=dag_pen,
            **loss_config,
        )
        return loss, rec_l, pred_l, dag_l, env_pos_l, env_neg_l, corr_pen


# -------------------------
# Loss
# -------------------------

def world_model_loss(
    x_hat_t,
    x_hat_t1,
    x_t_true,
    x_t1_true,
    env_logits_pos,
    env_logits_neg,
    env_true,
    z_inv,
    hour,
    dag_penalty,
    lambda_rec: float = 1.0,
    lambda_pred: float = 1.0,
    lambda_dag: float = 1e-4,
    lambda_env_pos: float = 1.0,
    lambda_env_neg: float = 1.0,
    lambda_corr_inv: float = 1.0,
):
    """Compute the total loss for the latent SCM world model.

    The loss combines several terms:

    * Reconstruction loss for current frame (L1).
    * Prediction loss for next frame (L1).
    * Regularization on the SCM matrix A.
    * Environment prediction loss on z_env (positive head).
    * Adversarial environment prediction loss on z_inv (negative head).
    * Correlation penalty between z_inv and hour-of-day.

    Parameters
    ----------
    x_hat_t         : Reconstructed current frame, shape (B, N).
    x_hat_t1        : One-step-ahead prediction, shape (B, N).
    x_t_true        : Ground-truth current frame, shape (B, N).
    x_t1_true       : Ground-truth next frame, shape (B, N).
    env_logits_pos  : Logits from the positive environment head, shape (B, num_env).
    env_logits_neg  : Logits from the adversarial environment head, shape (B, num_env).
    env_true        : Integer environment labels, shape (B,).
    z_inv           : Invariant latent representation, shape (B, d_inv).
    hour            : Hour-of-day feature, shape (B,).
    dag_penalty     : SCM regularization term, typically model.dag_loss().
    lambda_rec      : Weight for reconstruction loss, by default 1.0.
    lambda_pred     : Weight for prediction loss, by default 1.0.
    lambda_dag      : Weight for SCM regularization, by default 1e-4.
    lambda_env_pos  : Weight for positive environment head loss, by default 1.0.
    lambda_env_neg  : Weight for negative (adversarial) environment head loss, by default 1.0.
    lambda_corr_inv : Weight for correlation penalty between z_inv and hour, by default 1.0.

    Returns
    -------
    (total, rec_loss, pred_loss, dag_penalty, env_loss_pos, env_loss_neg, corr_pen) where each entry is a scalar tensor.
    """
    import torch.nn.functional as F

    # L1 reconstruction error for the current frame.
    rec_loss = F.l1_loss(x_hat_t, x_t_true)

    # L1 prediction error for the next frame.
    pred_loss = F.l1_loss(x_hat_t1, x_t1_true)

    # Environment classification losses.
    env_loss_pos = F.cross_entropy(env_logits_pos, env_true)
    env_loss_neg = F.cross_entropy(env_logits_neg, env_true)

    # Penalty for correlation between invariant latent and hour-of-day.
    corr_pen = corr_penalty_zinv_hour(z_inv, hour)

    # Weighted sum of all terms.
    total = (
        lambda_rec * rec_loss
        + lambda_pred * pred_loss
        + lambda_dag * dag_penalty
        + lambda_env_pos * env_loss_pos
        + lambda_env_neg * env_loss_neg
        + lambda_corr_inv * corr_pen
    )

    return total, rec_loss, pred_loss, dag_penalty, env_loss_pos, env_loss_neg, corr_pen


class LatentSequencePredictor(nn.Module):
    """Predict a sequence of future latent states from a single latent.

    This is a simple MLP-based sequence generator:

        z_t1 --MLP--> [z_{t+1}, ..., z_{t+T_out}]

    It does *not* use an explicit recurrent structure; instead, it
    jointly predicts all future latent vectors from the starting latent
    state.

    Parameters
    ----------
    z_dim : int
        Dimensionality of a single latent vector.
    t_out : int
        Number of future time steps to predict.
    hidden_dim : int, optional
        Hidden dimensionality in the MLP, by default 128.
    """

    def __init__(self, z_dim: int, t_out: int, hidden_dim: int = 128):
        super().__init__()
        self.t_out = t_out
        self.z_dim = z_dim
        self.fc_in = nn.Linear(z_dim, hidden_dim)
        self.fc_h = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, z_dim * t_out)

    def forward(self, z_t1: torch.Tensor) -> torch.Tensor:
        """Predict a sequence of future latent vectors.

        Parameters
        ----------
        z_t1 : torch.Tensor
            Initial latent vector (e.g., z_{t+1}), shape (B, z_dim).

        Returns
        -------
        torch.Tensor
            Predicted latent sequence of shape (B, T_out, z_dim).
        """
        # Basic two-layer MLP.
        h = F.relu(self.fc_in(z_t1))
        h = F.relu(self.fc_h(h))

        # Project to a flattened sequence and reshape.
        seq_latent = self.fc_out(h)  # (B, z_dim * T_out)
        seq_latent = seq_latent.view(-1, self.t_out, self.z_dim)  # (B, T_out, z_dim)
        return seq_latent

    def decode_sequence(self, seq_latent: torch.Tensor, decoder: nn.Module) -> torch.Tensor:
        """Decode a latent sequence into node-level predictions.

        Parameters
        ----------
        seq_latent : torch.Tensor
            Latent sequence of shape (B, T_out, z_dim).
        decoder : nn.Module
            Decoder module that maps (B, z_dim) to (B, N).

        Returns
        -------
        torch.Tensor
            Reconstructed sequence of shape (B, T_out, N).
        """
        B, T_out, z_dim = seq_latent.shape

        # Flatten time into batch dimension for decoding.
        seq_latent_flat = seq_latent.view(B * T_out, z_dim)

        # Decode each latent vector.
        seq_recon_flat = decoder(seq_latent_flat)  # (B*T_out, N)
        N = seq_recon_flat.size(1)

        # Restore sequence shape.
        seq_recon = seq_recon_flat.view(B, T_out, N)
        return seq_recon


class PredictorNet(nn.Module):
    """Generic MLP predictor from latent features to future node values.

    This model takes an input vector (e.g., a concatenation of several
    latent states) of dimension in_dim and predicts a sequence of
    length t_out for all nodes.

    Parameters
    ----------
    in_dim : int
        Dimensionality of the input features.
    num_nodes : int
        Number of nodes in the graph.
    t_out : int
        Number of forecasted time steps.
    hidden_dim : int, optional
        Hidden dimensionality, by default 128.
    """

    def __init__(self, in_dim: int, num_nodes: int, t_out: int, hidden_dim: int = 128):
        super().__init__()
        self.num_nodes = num_nodes
        self.t_out = t_out

        # Simple three-layer MLP for regression.
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_nodes * t_out),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict future node values from latent features.

        Parameters
        ----------
        z : torch.Tensor
            Input features of shape (B, in_dim).

        Returns
        -------
        torch.Tensor
            Predicted future sequence of shape (B, T_out, num_nodes).
        """
        B = z.size(0)
        out = self.mlp(z)  # (B, num_nodes * T_out)

        # Reshape to (B, T_out, N).
        out = out.view(B, self.t_out, self.num_nodes)
        return out


def rollout_world_model(model: LatentSCMWorldModel, x_seq_init: torch.Tensor, H: int = 12) -> torch.Tensor:
    """Roll the world model forward for H steps.

    The rollout is performed purely in latent space using the SCM, then
    decoded back into the data space at each step.

    Parameters
    ----------
    model : LatentSCMWorldModel
        Trained world-model instance.
    x_seq_init : torch.Tensor
        Initial input sequence of shape (L, N) (single example). This is
        treated as a batch of size 1 inside the function.
    H : int, optional
        Rollout horizon (number of steps into the future), by default 12.

    Returns
    -------
    torch.Tensor
        Predicted future sequence of shape (H, N) in the normalized data
        space.
    """
    model.eval()
    with torch.no_grad():
        # Add batch dimension: (1, L, N).
        x_seq = x_seq_init.unsqueeze(0)

        # One forward pass yields z_t and z_{t+1}.
        x_hat_t, x_hat_t1, z_t, z_t1, z_env, z_inv = model(x_seq)

        # Start rollout from z_{t+1}.
        zs = [z_t1]
        xs = [x_hat_t1]

        z_curr = z_t1
        for _ in range(1, H):
            # Repeatedly apply SCM and decode.
            z_next = model.scm(z_curr)
            x_next = model.decoder(z_next)
            zs.append(z_next)
            xs.append(x_next)
            z_curr = z_next

        # Stack predictions along time dimension: (1, H, N).
        x_roll = torch.stack(xs, dim=1)
        return x_roll.squeeze(0)  # (H, N)


def _run_rollout(
    val_loader,
    model: LatentSCMWorldModel,
    rollout_horizon: int,
    rollout_num: int,
    t_in: int,
    device,
    corrupt_fn=None,
):
    H = rollout_horizon
    L = t_in
    num_rollouts = rollout_num

    T_total = len(val_loader.dataset)
    # Last valid index such that we still have H future steps available.
    max_start = T_total - H 
    rng = np.random.default_rng(seed=0)
    start_indices = rng.integers(low=0, high=max_start, size=num_rollouts)

    series_true_all = []
    series_pred_all = []

    for t in start_indices:
        # Retrieve input window (L, N) and send to device.
        x_seq_init, _, _, _, _= val_loader.dataset[t]
        
        x_t_list = []
        for i in range(H):
            idx = t + i 
            x, x_t, x_t1, e, hour = val_loader.dataset[idx]
            x_t_list.append(x_t.unsqueeze(0))
        x_future_true = torch.cat(x_t_list, dim=0)  # (H, N)

        if corrupt_fn is not None:
            x_seq_init = corrupt_fn(x_seq_init)

        # Rollout in normalized space.
        x_future_pred_norm = rollout_world_model(model, x_seq_init, H=H)

        # Denormalize via dataset.
        x_future_true_raw = val_loader.dataset.unnormalize(x_future_true)
        x_future_pred_raw = val_loader.dataset.unnormalize(x_future_pred_norm)

        series_true_all.append(x_future_true_raw.cpu())
        series_pred_all.append(x_future_pred_raw.cpu())

    series_true_all = torch.stack(series_true_all, dim=0)  # (num_rollouts, H, N)
    series_pred_all = torch.stack(series_pred_all, dim=0)  # (num_rollouts, H, N)
    return series_true_all, series_pred_all


def run_rollout(
    val_loader,
    model: LatentSCMWorldModel,
    rollout_horizon: int,
    rollout_num: int,
    t_in: int,
    device,
    corrupt_fn=None,
):
    return _run_rollout(
        val_loader,
        model,
        rollout_horizon,
        rollout_num,
        t_in,
        device=device,
        corrupt_fn=corrupt_fn,
    )