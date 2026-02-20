"""Quick inference test with mock data."""

import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import torch

from kline_transformer.model.transformer import KLineTransformer
from kline_transformer.data.tokenizer import KLineTokenizer, TokenType


def prepare_input(df, tokenizer, window_size=100, max_seq_length=6000):
    """Prepare input tensor for inference."""
    recent_df = df.tail(window_size).copy()

    # Tokenize
    sequences = tokenizer.tokenize_klines(recent_df, max_length=window_size, add_cls_sep=True)

    # Flatten
    tokens = []
    for seq in sequences:
        tokens.extend(seq)

    # Pad or truncate
    if len(tokens) < max_seq_length:
        tokens = tokens + [TokenType.PAD] * (max_seq_length - len(tokens))
    elif len(tokens) > max_seq_length:
        tokens = tokens[:max_seq_length]

    return torch.tensor([tokens], dtype=torch.long)


def main():
    print("Loading mock data...")
    df = pd.read_csv('data/mock_kline.csv')
    df['date'] = pd.to_datetime(df['date'])

    # Load model
    print("Loading model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load('models/mock_model.pth', map_location=device)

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

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded from epoch {checkpoint['epoch']}")
    print(f"Validation loss: {checkpoint['val_loss']:.4f}")

    # Create tokenizer
    tokenizer = KLineTokenizer()

    # Test on different data points
    window_size = 100
    num_tests = 5

    print(f"\nTesting with window_size={window_size}")

    for i in range(num_tests):
        # Get data point
        test_idx = len(df) - window_size - 1 - i * 20
        if test_idx < 0:
            break

        test_df = df.iloc[:test_idx + window_size].copy()

        # Prepare input
        input_tensor = prepare_input(test_df, tokenizer, window_size, 6000)

        # Predict
        with torch.no_grad():
            logits = model(input_tensor.to(device))
            probs = torch.softmax(logits, dim=-1)
            pred = probs.argmax(dim=-1).item()

        # Get actual result
        actual_close = df.iloc[test_idx + window_size]['close']
        prev_close = df.iloc[test_idx + window_size - 1]['close']
        change_pct = (actual_close - prev_close) / prev_close

        if change_pct < -0.005:
            actual = 0  # 跌
        elif change_pct > 0.005:
            actual = 2  # 涨
        else:
            actual = 1  # 平

        labels = ["跌", "平", "涨"]
        pred_label = labels[pred]
        actual_label = labels[actual]

        print(f"\nTest {i + 1}:")
        print(f"  Date: {df.iloc[test_idx + window_size]['date'].date()}")
        print(f"  Prediction: {pred_label} (conf: {probs[0][pred]:.2%})")
        print(f"  Actual: {actual_label} (change: {change_pct:+.2%})")
        print(f"  Probabilities: 跌={probs[0][0]:.2%}, 平={probs[0][1]:.2%}, 涨={probs[0][2]:.2%}")
        print(f"  Correct: {'Yes' if pred == actual else 'No'}")


if __name__ == "__main__":
    main()
