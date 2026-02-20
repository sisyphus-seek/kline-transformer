# Contributing to K-Line Transformer

Thank you for your interest in contributing to K-Line Transformer!

## Development Setup

```bash
# Clone repository
git clone https://github.com/yourusername/kline-transformer.git
cd kline-transformer

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install development dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=kline_transformer

# Run specific test file
pytest tests/test_tokenizer.py
```

## Code Style

We use Black for code formatting and flake8 for linting:

```bash
# Format code
black src/ tests/

# Lint code
flake8 src/ tests/
```

## Submitting Changes

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and linting
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

## Development Guidelines

- Follow PEP 8 style guide
- Write tests for new features
- Update documentation as needed
- Keep commits focused and clear

## Questions?

Feel free to open an issue for any questions or suggestions.
