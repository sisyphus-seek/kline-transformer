"""Transformer model for K-line price prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Initialize positional encoding.

        Args:
            d_model: Dimension of model
            max_len: Maximum sequence length
            dropout: Dropout rate
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor with positional encoding added
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class KLineTransformer(nn.Module):
    """K-Line Transformer for price prediction."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        num_classes: int = 3,
        max_seq_length: int = 6000,
    ):
        """
        Initialize K-Line Transformer.

        Args:
            vocab_size: Size of token vocabulary
            d_model: Hidden dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            num_classes: Number of output classes
            max_seq_length: Maximum sequence length
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_encoder_layers = num_encoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.num_classes = num_classes
        self.max_seq_length = max_seq_length

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=18)  # PAD token

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length, dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # (batch, seq, feature) format
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        # Initialize embedding weights
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

        # Initialize classifier weights
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def create_padding_mask(
        self,
        src: torch.Tensor,
        pad_token_id: int = 18,
    ) -> torch.Tensor:
        """
        Create padding mask for Transformer.

        Args:
            src: Input tensor of shape (batch_size, seq_len)
            pad_token_id: Padding token ID

        Returns:
            Padding mask of shape (batch_size, seq_len)
        """
        return src == pad_token_id

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            src: Input tensor of shape (batch_size, seq_len)
            src_mask: Optional source mask
            src_key_padding_mask: Optional padding mask

        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Token embedding
        x = self.token_embedding(src)  # (batch_size, seq_len, d_model)

        # Scale embedding
        x = x * math.sqrt(self.d_model)

        # Positional encoding
        x = self.pos_encoding(x)

        # Create padding mask if not provided
        if src_key_padding_mask is None:
            src_key_padding_mask = self.create_padding_mask(src)

        # Transformer encoder
        x = self.transformer_encoder(
            x,
            src_mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
        )  # (batch_size, seq_len, d_model)

        # Global average pooling over sequence
        # Use padding mask to exclude padding tokens from average
        mask = ~src_key_padding_mask.unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (batch_size, d_model)

        # Classification
        logits = self.classifier(x)  # (batch_size, num_classes)

        return logits

    def predict(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class probabilities.

        Args:
            src: Input tensor
            src_mask: Optional source mask
            src_key_padding_mask: Optional padding mask

        Returns:
            Tuple of (predictions, probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(src, src_mask, src_key_padding_mask)
            probs = F.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
        return preds, probs

    def get_embedding(self, src: torch.Tensor) -> torch.Tensor:
        """
        Get sequence embeddings (before classification).

        Args:
            src: Input tensor

        Returns:
            Sequence embeddings
        """
        x = self.token_embedding(src)
        x = x * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        src_key_padding_mask = self.create_padding_mask(src)
        x = self.transformer_encoder(x, src_key_padding_mask=src_key_padding_mask)

        return x

    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_model_size_mb(self) -> float:
        """Get model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        return (param_size + buffer_size) / 1024 / 1024
