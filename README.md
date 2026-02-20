# K-Line Transformer

A lightweight Transformer model for K-line (candlestick) price prediction using tokenized market data.

## Overview

This project implements a simplified GPT-2 style Transformer (2-4 layers, 128 hidden dimensions) trained on tokenized K-line data to predict price movements. The model processes 500 historical K-lines, each tokenized into 12 discrete tokens (8 for price/order book, 2 for volume, 2 for news sentiment), and outputs a probability distribution for the next price movement.

## Key Features

- **Tokenized K-line representation**: Discrete tokens for price, volume, and news sentiment
- **Lightweight architecture**: 2-4 layer Transformer with 128 hidden dimensions
- **Multi-modal inputs**: Combines market data with news sentiment
- **Easy training on single GPU**: Designed to run on consumer-grade GPUs
- **A股 support**: Uses AKShare for Chinese stock market data

## Architecture

```
Input: 500 K-lines × 12 tokens = 6000 token sequence
  ↓
Transformer Encoder (2-4 layers, 128 hidden dim)
  ↓
Output: Price movement probability (涨/平/跌)
```

### Token Design

| Category | Tokens | Description |
|----------|--------|-------------|
| Price/Order Book | 8 | Relative positions of open, high, low, close |
| Volume | 2 | Volume level + change rate |
| News Sentiment | 2 | Sentiment polarity + impact level |

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/kline-transformer.git
cd kline-transformer

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"
```

## Usage

### Fetch Data

```python
from kline_transformer.data.akshare_fetcher import AKShareFetcher

fetcher = AKShareFetcher()
df = fetcher.fetch_stock_data(
    symbol="000001",
    start_date="2020-01-01",
    end_date="2023-12-31"
)
```

### Tokenize K-lines

```python
from kline_transformer.data.tokenizer import KLineTokenizer

tokenizer = KLineTokenizer()
tokens = tokenizer.tokenize_klines(df)
```

### Train Model

```bash
kline-train --config configs/default.yaml
```

### Inference

```python
from kline_transformer.scripts.inference import predict_movement

prob = predict_movement(
    model_path="models/checkpoint.pth",
    recent_klines=recent_df
)
print(f"Probabilities: 涨={prob[0]:.2%}, 平={prob[1]:.2%}, 跌={prob[2]:.2%}")
```

## Project Structure

```
kline-transformer/
├── src/kline_transformer/
│   ├── data/
│   │   ├── akshare_fetcher.py    # AKShare data fetching
│   │   ├── tokenizer.py          # K-line tokenization
│   │   └── news_sentiment.py     # News sentiment analysis
│   ├── model/
│   │   ├── transformer.py        # Transformer model
│   │   └── config.py             # Model configuration
│   └── scripts/
│       ├── train.py              # Training script
│       └── inference.py          # Inference script
├── tests/                         # Unit tests
├── notebooks/                     # Jupyter notebooks
├── configs/                       # Configuration files
├── data/                          # Data directory
├── models/                        # Saved models
└── logs/                          # Training logs
```

## Development

```bash
# Run tests
pytest

# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type check
mypy src/
```

## Roadmap

- [x] Project initialization
- [ ] Data fetching and preprocessing
- [ ] Tokenization implementation
- [ ] Transformer model architecture
- [ ] Training pipeline
- [ ] Inference interface
- [ ] Performance evaluation
- [ ] Visualization tools

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details.

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

Inspired by the GPT architecture and modern tokenization techniques for financial time series.
