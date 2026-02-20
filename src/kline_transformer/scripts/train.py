"""Training script for K-Line Transformer."""

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from kline_transformer.model.transformer import KLineTransformer
from kline_transformer.model.config import ModelConfig
from kline_transformer.data.akshare_fetcher import AKShareFetcher
from kline_transformer.data.tokenizer import KLineTokenizer, TokenType


class KLineDataset(Dataset):
    """Dataset for K-line price prediction."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: KLineTokenizer,
        window_size: int = 500,
        max_seq_length: int = 6000,
        stride: int = 10,  # Number of K-lines to slide window
    ):
        """
        Initialize dataset.

        Args:
            df: DataFrame with K-line data
            tokenizer: K-line tokenizer
            window_size: Number of K-lines in input window
            max_seq_length: Maximum sequence length
            stride: Stride for sliding window
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.window_size = window_size
        self.max_seq_length = max_seq_length
        self.stride = stride

        # Compute volume distribution for tokenization
        self.volume_distribution = df["volume"].values

        # Pre-compute labels (next day price movement)
        self.labels = self._compute_labels()

        # Create sliding windows
        self.windows = self._create_windows()

    def _compute_labels(self) -> List[int]:
        """Compute labels (next day price movement)."""
        labels = []
        for i in range(len(self.df) - 1):
            today_close = self.df.iloc[i]["close"]
            tomorrow_close = self.df.iloc[i + 1]["close"]

            change_pct = (tomorrow_close - today_close) / today_close

            # 0: 跌 (< -0.5%)
            # 1: 平 (-0.5% to 0.5%)
            # 2: 涨 (> 0.5%)
            if change_pct < -0.005:
                labels.append(0)
            elif change_pct > 0.005:
                labels.append(2)
            else:
                labels.append(1)

        # Add placeholder for last K-line (no next day)
        labels.append(1)
        return labels

    def _create_windows(self) -> List[Tuple[int, int]]:
        """Create sliding windows."""
        windows = []
        for i in range(0, len(self.df) - self.window_size, self.stride):
            start_idx = i
            end_idx = i + self.window_size
            label_idx = end_idx
            if label_idx < len(self.labels):
                windows.append((start_idx, end_idx, label_idx))
        return windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        start_idx, end_idx, label_idx = self.windows[idx]

        # Get K-line window
        window_df = self.df.iloc[start_idx:end_idx].copy()

        # Tokenize
        sequences = self.tokenizer.tokenize_klines(
            window_df,
            max_length=self.window_size,
            add_cls_sep=True,
        )

        # Flatten sequences and pad
        tokens = []
        for seq in sequences:
            tokens.extend(seq)

        # Pad or truncate to max_seq_length
        if len(tokens) < self.max_seq_length:
            tokens = tokens + [TokenType.PAD] * (self.max_seq_length - len(tokens))
        elif len(tokens) > self.max_seq_length:
            tokens = tokens[:self.max_seq_length]

        return torch.tensor(tokens, dtype=torch.long), self.labels[label_idx]


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """Get learning rate scheduler with warmup."""

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) / float(max(1, num_training_steps - warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


def compute_accuracy(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Compute accuracy."""
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    device: str,
    gradient_clip: float = 1.0,
) -> Tuple[float, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_acc = 0.0

    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        inputs, labels = batch
        inputs, labels = inputs.to(device), labels.to(device)

        # Forward pass
        logits = model(inputs)
        loss = nn.CrossEntropyLoss()(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if gradient_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        optimizer.step()
        scheduler.step()

        # Metrics
        preds = logits.argmax(dim=-1)
        acc = compute_accuracy(preds, labels)

        total_loss += loss.item()
        total_acc += acc

        progress_bar.set_postfix({"loss": loss.item(), "acc": acc})

    avg_loss = total_loss / len(dataloader)
    avg_acc = total_acc / len(dataloader)

    return avg_loss, avg_acc


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
) -> Tuple[float, float]:
    """Evaluate model."""
    model.eval()
    total_loss = 0.0
    total_acc = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)

            logits = model(inputs)
            loss = nn.CrossEntropyLoss()(logits, labels)

            preds = logits.argmax(dim=-1)
            acc = compute_accuracy(preds, labels)

            total_loss += loss.item()
            total_acc += acc

    avg_loss = total_loss / len(dataloader)
    avg_acc = total_acc / len(dataloader)

    return avg_loss, avg_acc


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    config: ModelConfig,
    save_path: str,
):
    """Save model checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "config": config.to_dict(),
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: str,
) -> Dict:
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description="Train K-Line Transformer")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument("--symbol", type=str, default="000001", help="Stock symbol")
    parser.add_argument("--start_date", type=str, default="2020-01-01", help="Start date")
    parser.add_argument("--end_date", type=str, default="2023-12-31", help="End date")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")

    args = parser.parse_args()

    # Load config
    config = ModelConfig()
    if args.config:
        # Load from config file (not implemented yet)
        pass

    # Override config with command line arguments
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.device:
        config.device = args.device

    # Set device
    device = config.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Set random seed
    set_seed(config.seed)

    # Create directories
    os.makedirs(config.model_dir, exist_ok=True)
    os.makedirs(config.log_dir, exist_ok=True)

    # Fetch data
    print(f"Fetching data for {args.symbol} from {args.start_date} to {args.end_date}...")
    fetcher = AKShareFetcher()
    df = fetcher.fetch_stock_data(args.symbol, args.start_date, args.end_date)
    print(f"Fetched {len(df)} K-lines")

    # Split data
    train_size = int(len(df) * config.train_test_split)
    val_size = int(len(df) * config.val_split)
    train_df = df[:train_size]
    val_df = df[train_size:train_size + val_size]
    test_df = df[train_size + val_size:]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Create tokenizer
    tokenizer = KLineTokenizer()

    # Create datasets
    train_dataset = KLineDataset(
        train_df,
        tokenizer,
        window_size=config.kline_window_size,
        max_seq_length=config.max_seq_length,
    )
    val_dataset = KLineDataset(
        val_df,
        tokenizer,
        window_size=config.kline_window_size,
        max_seq_length=config.max_seq_length,
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=2,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=2,
    )

    # Create model
    model = KLineTransformer(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        nhead=config.nhead,
        num_encoder_layers=config.num_encoder_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        num_classes=config.num_classes,
        max_seq_length=config.max_seq_length,
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")
    print(f"Model size: {model.get_model_size_mb():.2f} MB")

    # Create optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    num_training_steps = len(train_loader) * config.num_epochs
    scheduler = get_lr_scheduler(optimizer, config.warmup_steps, num_training_steps)

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = load_checkpoint(model, optimizer, args.resume)
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["loss"]
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    print("Starting training...")
    for epoch in range(start_epoch, config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        # Train
        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            config.gradient_clip,
        )
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Evaluate
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(config.model_dir, "best_model.pth")
            save_checkpoint(model, optimizer, epoch, val_loss, config, save_path)

        # Save periodic checkpoint
        if (epoch + 1) % config.save_interval == 0:
            save_path = os.path.join(config.model_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            save_checkpoint(model, optimizer, epoch, val_loss, config, save_path)

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
