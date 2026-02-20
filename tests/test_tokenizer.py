"""Tests for K-line tokenizer."""

import pytest
import pandas as pd
import numpy as np

from kline_transformer.data.tokenizer import KLineTokenizer, TokenType


@pytest.fixture
def tokenizer():
    """Create tokenizer instance."""
    return KLineTokenizer()


@pytest.fixture
def sample_kline_df():
    """Create sample K-line DataFrame."""
    data = {
        "date": pd.date_range("2023-01-01", periods=100),
        "open": np.random.uniform(10, 20, 100),
        "high": np.random.uniform(10, 20, 100),
        "low": np.random.uniform(10, 20, 100),
        "close": np.random.uniform(10, 20, 100),
        "volume": np.random.uniform(1000000, 10000000, 100),
    }
    df = pd.DataFrame(data)

    # Ensure high >= low and high/low contain open/close
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)

    return df


def test_tokenizer_init(tokenizer):
    """Test tokenizer initialization."""
    assert tokenizer.vocab_size == 22
    assert tokenizer.volume_percentiles == (0.3, 0.7)
    assert tokenizer.vol_change_threshold == 0.1


def test_compute_price_position(tokenizer):
    """Test price position computation."""
    # Up
    assert tokenizer.compute_price_position(11.0, 10.0) == TokenType.PRICE_UP
    # Down
    assert tokenizer.compute_price_position(9.0, 10.0) == TokenType.PRICE_DOWN
    # Same
    assert tokenizer.compute_price_position(10.0, 10.0) == TokenType.PRICE_SAME


def test_compute_range_position(tokenizer):
    """Test range position computation."""
    # Low
    assert tokenizer.compute_range_position(10.0, 10.0, 20.0) == TokenType.RANGE_LOW
    # Mid
    assert tokenizer.compute_range_position(15.0, 10.0, 20.0) == TokenType.RANGE_MID
    # High
    assert tokenizer.compute_range_position(19.0, 10.0, 20.0) == TokenType.RANGE_HIGH


def test_compute_volume_change(tokenizer):
    """Test volume change computation."""
    # Up
    assert tokenizer.compute_volume_change(1100, 1000) == TokenType.VOL_CHANGE_UP
    # Down
    assert tokenizer.compute_volume_change(900, 1000) == TokenType.VOL_CHANGE_DOWN
    # Same
    assert tokenizer.compute_volume_change(1000, 1000) == TokenType.VOL_CHANGE_SAME


def test_tokenize_single_kline(tokenizer, sample_kline_df):
    """Test single K-line tokenization."""
    row = sample_kline_df.iloc[0]
    tokens = tokenizer.tokenize_single_kline(row)

    # Should return 12 tokens
    assert len(tokens) == 12

    # All tokens should be valid
    for token in tokens:
        assert 0 <= token < tokenizer.vocab_size


def test_tokenize_klines(tokenizer, sample_kline_df):
    """Test multiple K-line tokenization."""
    sequences = tokenizer.tokenize_klines(sample_kline_df, max_length=10, add_cls_sep=True)

    # Should have sequences
    assert len(sequences) > 0

    # Each sequence should have CLS and SEP
    for seq in sequences:
        assert seq[0] == TokenType.CLS
        assert seq[-1] == TokenType.SEP


def test_pad_sequence(tokenizer):
    """Test sequence padding."""
    seq = [0, 1, 2]
    padded = tokenizer.pad_sequence(seq, max_len=10)

    assert len(padded) == 10
    assert padded[:3] == [0, 1, 2]
    assert all(token == TokenType.PAD for token in padded[3:])

    # Test left padding
    padded_left = tokenizer.pad_sequence(seq, max_len=10, padding_side="left")
    assert len(padded_left) == 10
    assert padded_left[-3:] == [0, 1, 2]
    assert all(token == TokenType.PAD for token in padded_left[:-3])


def test_batch_tokenize(tokenizer, sample_kline_df):
    """Test batch tokenization."""
    batch = tokenizer.batch_tokenize(sample_kline_df, batch_size=2, max_length=10)

    # Should be numpy array
    assert isinstance(batch, np.ndarray)

    # Check shape
    assert batch.ndim == 2
    assert batch.shape[1] == 10  # max_length
