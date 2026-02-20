"""Tests for K-Line Transformer model."""

import pytest
import torch

from kline_transformer.model.transformer import KLineTransformer
from kline_transformer.model.config import ModelConfig


@pytest.fixture
def config():
    """Create model config."""
    return ModelConfig(
        vocab_size=22,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        num_classes=3,
        max_seq_length=6000,
    )


@pytest.fixture
def model(config):
    """Create model instance."""
    return KLineTransformer(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        nhead=config.nhead,
        num_encoder_layers=config.num_encoder_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        num_classes=config.num_classes,
        max_seq_length=config.max_seq_length,
    )


def test_model_init(model):
    """Test model initialization."""
    assert model.vocab_size == 22
    assert model.d_model == 128
    assert model.nhead == 4
    assert model.num_encoder_layers == 2


def test_model_forward(model):
    """Test model forward pass."""
    batch_size = 2
    seq_len = 100

    # Create dummy input
    src = torch.randint(0, 22, (batch_size, seq_len))

    # Forward pass
    output = model(src)

    # Check output shape
    assert output.shape == (batch_size, 3)  # (batch_size, num_classes)


def test_model_predict(model):
    """Test model prediction."""
    batch_size = 2
    seq_len = 100

    # Create dummy input
    src = torch.randint(0, 22, (batch_size, seq_len))

    # Predict
    preds, probs = model.predict(src)

    # Check predictions
    assert preds.shape == (batch_size,)
    assert probs.shape == (batch_size, 3)

    # Probabilities should sum to 1
    assert torch.allclose(probs.sum(dim=1), torch.ones(batch_size), atol=1e-6)


def test_model_with_padding_mask(model):
    """Test model with padding mask."""
    batch_size = 2
    seq_len = 100

    # Create input with padding
    src = torch.randint(0, 22, (batch_size, seq_len))
    src[0, 50:] = 18  # PAD token
    src[1, 70:] = 18  # PAD token

    # Forward pass
    output = model(src)

    # Check output shape
    assert output.shape == (batch_size, 3)


def test_model_parameter_count(model):
    """Test parameter counting."""
    param_count = model.count_parameters()
    assert param_count > 0
    print(f"Model has {param_count:,} trainable parameters")


def test_model_size(model):
    """Test model size calculation."""
    model_size_mb = model.get_model_size_mb()
    assert model_size_mb > 0
    print(f"Model size: {model_size_mb:.2f} MB")


def test_model_embedding(model):
    """Test embedding extraction."""
    batch_size = 2
    seq_len = 100

    src = torch.randint(0, 22, (batch_size, seq_len))

    # Get embeddings
    embeddings = model.get_embedding(src)

    # Check shape
    assert embeddings.shape == (batch_size, seq_len, 128)  # (batch, seq, d_model)


def test_model_config_validation():
    """Test config validation."""
    # Invalid vocab_size
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=0)

    # Invalid d_model and nhead combination
    with pytest.raises(ValueError):
        ModelConfig(d_model=100, nhead=7)  # 100 not divisible by 7

    # Invalid split ratios
    with pytest.raises(ValueError):
        ModelConfig(train_test_split=0.8, val_split=0.5)  # 0.8 + 0.5 > 1.0
