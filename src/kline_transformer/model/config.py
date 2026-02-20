"""Model configuration."""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class ModelConfig:
    """Configuration for K-Line Transformer model."""

    # Model architecture
    vocab_size: int = 22  # Size of token vocabulary
    d_model: int = 128  # Hidden dimension
    nhead: int = 4  # Number of attention heads
    num_encoder_layers: int = 3  # Number of encoder layers
    dim_feedforward: int = 512  # Dimension of feedforward network
    dropout: float = 0.1  # Dropout rate

    # Sequence
    max_seq_length: int = 6000  # 500 K-lines × 12 tokens
    kline_window_size: int = 500  # Number of K-lines in input window

    # Output
    num_classes: int = 3  # 涨/平/跌

    # Training
    batch_size: int = 8  # Batch size
    learning_rate: float = 1e-4  # Learning rate
    num_epochs: int = 50  # Number of epochs
    warmup_steps: int = 1000  # Warmup steps for learning rate scheduler
    weight_decay: float = 0.01  # Weight decay
    gradient_clip: float = 1.0  # Gradient clipping

    # Data
    train_test_split: float = 0.8  # Train/test split ratio
    val_split: float = 0.1  # Validation split ratio

    # Device
    device: str = "cuda"  # Device to use (cuda/cpu)

    # Logging
    log_interval: int = 10  # Log every N steps
    save_interval: int = 5  # Save model every N epochs

    # Paths
    model_dir: str = "models"
    log_dir: str = "logs"
    data_dir: str = "data"

    # Random seed
    seed: int = 42

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Ensure vocab_size is positive
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        # Ensure d_model is divisible by nhead
        if self.d_model % self.nhead != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead})")

        # Ensure split ratios sum to <= 1
        if self.train_test_split + self.val_split > 1.0:
            raise ValueError("train_test_split + val_split must be <= 1.0")

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_encoder_layers": self.num_encoder_layers,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "max_seq_length": self.max_seq_length,
            "kline_window_size": self.kline_window_size,
            "num_classes": self.num_classes,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "warmup_steps": self.warmup_steps,
            "weight_decay": self.weight_decay,
            "gradient_clip": self.gradient_clip,
            "train_test_split": self.train_test_split,
            "val_split": self.val_split,
            "device": self.device,
            "log_interval": self.log_interval,
            "save_interval": self.save_interval,
            "model_dir": self.model_dir,
            "log_dir": self.log_dir,
            "data_dir": self.data_dir,
            "seed": self.seed,
        }
