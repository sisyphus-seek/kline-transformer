"""Quick training script with mock data."""

import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from kline_transformer.model.transformer import KLineTransformer
from kline_transformer.data.tokenizer import KLineTokenizer, TokenType


class MockKLineDataset(Dataset):
    """Dataset for mock K-line data."""

    def __init__(self, df: pd.DataFrame, tokenizer: KLineTokenizer, window_size: int = 500):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.window_size = window_size
        self.volume_distribution = df["volume"].values

        # Compute labels
        self.labels = self._compute_labels()
        self.windows = self._create_windows()

    def _compute_labels(self):
        """Compute labels (next day price movement)."""
        labels = []
        for i in range(len(self.df) - 1):
            today_close = self.df.iloc[i]["close"]
            tomorrow_close = self.df.iloc[i + 1]["close"]
            change_pct = (tomorrow_close - today_close) / today_close

            if change_pct < -0.005:
                labels.append(0)  # 跌
            elif change_pct > 0.005:
                labels.append(2)  # 涨
            else:
                labels.append(1)  # 平
        labels.append(1)
        return labels

    def _create_windows(self):
        """Create sliding windows."""
        windows = []
        stride = 5  # Smaller stride for more samples
        for i in range(0, len(self.df) - self.window_size, stride):
            start_idx = i
            end_idx = i + self.window_size
            label_idx = end_idx
            if label_idx < len(self.labels):
                windows.append((start_idx, end_idx, label_idx))
        return windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        start_idx, end_idx, label_idx = self.windows[idx]
        window_df = self.df.iloc[start_idx:end_idx].copy()

        # Tokenize
        sequences = self.tokenizer.tokenize_klines(window_df, max_length=self.window_size, add_cls_sep=True)

        # Flatten and pad
        tokens = []
        for seq in sequences:
            tokens.extend(seq)

        if len(tokens) < 6000:
            tokens = tokens + [TokenType.PAD] * (6000 - len(tokens))
        elif len(tokens) > 6000:
            tokens = tokens[:6000]

        return torch.tensor(tokens, dtype=torch.long), self.labels[label_idx]


def main():
    print("Loading mock data...")
    df = pd.read_csv('data/mock_kline.csv')
    df['date'] = pd.to_datetime(df['date'])
    print(f"Loaded {len(df)} K-lines")

    # Split - use more data for training and validation
    # Need enough data for window_size
    train_size = int(len(df) * 0.8)
    val_size = int(len(df) * 0.2)
    train_df = df[:train_size]
    val_df = df[train_size:]  # Use remaining for val

    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Create tokenizer
    tokenizer = KLineTokenizer()

    # Create datasets - use appropriate window size for data size
    window_size = 100  # Smaller window for more samples
    train_dataset = MockKLineDataset(train_df, tokenizer, window_size=window_size)
    val_dataset = MockKLineDataset(val_df, tokenizer, window_size=window_size)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)

    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    model = KLineTransformer(
        vocab_size=22,
        d_model=128,
        nhead=4,
        num_encoder_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        num_classes=3,
        max_seq_length=6000,
    ).to(device)

    print(f"Model parameters: {model.count_parameters():,}")

    # Training
    optimizer = AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    num_epochs = 5

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in tqdm(train_loader, desc="Training"):
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss += loss.item()
            preds = outputs.argmax(dim=-1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        # Evaluate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating"):
                inputs, labels = batch
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = outputs.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # Save checkpoint
        if epoch == num_epochs - 1 or val_loss < 1.2:  # Save if good or final
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, 'models/mock_model.pth')
            print(f"Model saved")

    print("\nTraining completed!")


if __name__ == "__main__":
    main()
