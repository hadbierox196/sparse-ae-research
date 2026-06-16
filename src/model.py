"""
model.py — Sparse Autoencoder for natural image patches.

Architecture: Linear(256 → 512) + ReLU, tied weights.
Decoder weight = encoder.weight.T (no separate parameter).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """
    Sparse autoencoder with tied weights.

    Parameters
    ----------
    input_dim : int
        Dimensionality of input patches (default: 256 for 16×16).
    hidden_dim : int
        Number of dictionary atoms / hidden units (default: 512).
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder_bias = nn.Parameter(torch.zeros(input_dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return post-ReLU hidden activations."""
        return F.relu(self.encoder(x))

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """Decode using tied weights (decoder = encoder.weight.T)."""
        return F.linear(h, self.encoder.weight.T) + self.decoder_bias

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Returns
        -------
        x_hat : torch.Tensor
            Reconstruction of input.
        h : torch.Tensor
            Hidden (sparse) activations.
        """
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h

    def sparse_loss(
        self, x: torch.Tensor, lam: float = 0.01
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute reconstruction + L1 sparsity loss.

        Parameters
        ----------
        x : torch.Tensor
            Input batch, shape (N, input_dim).
        lam : float
            L1 sparsity penalty weight.

        Returns
        -------
        total_loss, mse_loss, l1_loss : torch.Tensor
        """
        x_hat, h = self(x)
        mse = F.mse_loss(x_hat, x)
        l1 = h.mean()                    # mean of absolute post-ReLU activations
        total = mse + lam * l1
        return total, mse, l1

    @torch.no_grad()
    def dead_unit_count(self, loader, device: str = "cpu") -> int:
        """
        Count encoder units that never fire on any batch in loader.

        Parameters
        ----------
        loader : DataLoader
            Provides input batches.
        device : str
            Device to run inference on.

        Returns
        -------
        int : Number of dead units (never activate > 0).
        """
        fired = torch.zeros(self.hidden_dim, dtype=torch.bool, device=device)
        self.eval()
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            batch = batch.to(device)
            h = self.encode(batch)
            fired |= (h > 0).any(dim=0)
        return int((~fired).sum().item())

    def dictionary(self) -> torch.Tensor:
        """Return encoder weight matrix, shape (hidden_dim, input_dim)."""
        return self.encoder.weight.detach().cpu()
