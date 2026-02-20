"""K-line tokenization for Transformer model."""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from enum import IntEnum


class TokenType(IntEnum):
    """Token types for K-line representation."""

    # Price/Order Book tokens (8 tokens)
    # Each price (open/high/low/close) is represented by 2 tokens:
    # - Position relative to previous close (up/down/same)
    # - Position relative to intraday range (low/mid/high)

    PRICE_UP = 0  # Higher than previous close
    PRICE_SAME = 1  # Same as previous close
    PRICE_DOWN = 2  # Lower than previous close

    RANGE_LOW = 3  # In lower 1/3 of intraday range
    RANGE_MID = 4  # In middle 1/3 of intraday range
    RANGE_HIGH = 5  # In upper 1/3 of intraday range

    # Volume tokens (2 tokens)
    VOL_LOW = 6  # Low volume (below 30th percentile)
    VOL_MID = 7  # Medium volume (30-70th percentile)
    VOL_HIGH = 8  # High volume (above 70th percentile)

    VOL_CHANGE_DOWN = 9  # Volume decreased
    VOL_CHANGE_SAME = 10  # Volume similar
    VOL_CHANGE_UP = 11  # Volume increased

    # News sentiment tokens (2 tokens)
    SENT_NEG = 12  # Negative sentiment
    SENT_NEU = 13  # Neutral sentiment
    SENT_POS = 14  # Positive sentiment

    IMPACT_LOW = 15  # Low impact
    IMPACT_MID = 16  # Medium impact
    IMPACT_HIGH = 17  # High impact

    # Special tokens
    PAD = 18
    UNK = 19
    CLS = 20
    SEP = 21


class KLineTokenizer:
    """Tokenize K-line data into discrete tokens."""

    def __init__(
        self,
        volume_percentiles: Tuple[float, float, float] = (0.3, 0.7),
        vol_change_threshold: float = 0.1,  # 10% change threshold
    ):
        """
        Initialize K-line tokenizer.

        Args:
            volume_percentiles: Low/Mid/High volume percentile thresholds
            vol_change_threshold: Volume change threshold for discretization
        """
        self.volume_percentiles = volume_percentiles
        self.vol_change_threshold = vol_change_threshold
        self.vocab_size = 22  # 0-21

    def compute_price_position(
        self, price: float, prev_close: float
    ) -> int:
        """
        Compute price position relative to previous close.

        Args:
            price: Current price
            prev_close: Previous close price

        Returns:
            Token: PRICE_UP, PRICE_SAME, or PRICE_DOWN
        """
        if np.isnan(prev_close):
            return TokenType.PRICE_SAME

        change_pct = (price - prev_close) / prev_close

        if change_pct > 0.001:  # > 0.1% up
            return TokenType.PRICE_UP
        elif change_pct < -0.001:  # < -0.1% down
            return TokenType.PRICE_DOWN
        else:
            return TokenType.PRICE_SAME

    def compute_range_position(
        self, price: float, high: float, low: float
    ) -> int:
        """
        Compute price position within intraday range.

        Args:
            price: Price value
            high: High of the day
            low: Low of the day

        Returns:
            Token: RANGE_LOW, RANGE_MID, or RANGE_HIGH
        """
        if high == low:
            return TokenType.RANGE_MID

        position = (price - low) / (high - low)

        if position < 0.33:
            return TokenType.RANGE_LOW
        elif position < 0.67:
            return TokenType.RANGE_MID
        else:
            return TokenType.RANGE_HIGH

    def compute_volume_level(
        self, volume: float, volume_distribution: Optional[np.ndarray] = None
    ) -> int:
        """
        Compute volume level.

        Args:
            volume: Volume value
            volume_distribution: Historical volume distribution (for percentiles)

        Returns:
            Token: VOL_LOW, VOL_MID, or VOL_HIGH
        """
        if volume_distribution is None:
            # Default thresholds
            return TokenType.VOL_MID

        p30 = np.percentile(volume_distribution, self.volume_percentiles[0])
        p70 = np.percentile(volume_distribution, self.volume_percentiles[1])

        if volume < p30:
            return TokenType.VOL_LOW
        elif volume < p70:
            return TokenType.VOL_MID
        else:
            return TokenType.VOL_HIGH

    def compute_volume_change(
        self, volume: float, prev_volume: float
    ) -> int:
        """
        Compute volume change.

        Args:
            volume: Current volume
            prev_volume: Previous volume

        Returns:
            Token: VOL_CHANGE_DOWN, VOL_CHANGE_SAME, or VOL_CHANGE_UP
        """
        if np.isnan(prev_volume) or prev_volume == 0:
            return TokenType.VOL_CHANGE_SAME

        change_pct = (volume - prev_volume) / prev_volume

        if change_pct > self.vol_change_threshold:
            return TokenType.VOL_CHANGE_UP
        elif change_pct < -self.vol_change_threshold:
            return TokenType.VOL_CHANGE_DOWN
        else:
            return TokenType.VOL_CHANGE_SAME

    def tokenize_single_kline(
        self,
        row: pd.Series,
        prev_row: Optional[pd.Series] = None,
        volume_distribution: Optional[np.ndarray] = None,
    ) -> List[int]:
        """
        Tokenize a single K-line.

        Args:
            row: Single K-line data (open, high, low, close, volume)
            prev_row: Previous K-line data (for relative positions)
            volume_distribution: Historical volume distribution

        Returns:
            List of 12 tokens: [price_pos_1, range_pos_1, ..., price_pos_4, range_pos_4,
                               volume_level, volume_change, sentiment, impact]
        """
        tokens = []

        # Price/Order Book tokens (8 tokens)
        # Open
        price_pos = self.compute_price_position(row["open"], prev_row["close"] if prev_row is not None else np.nan)
        range_pos = self.compute_range_position(row["open"], row["high"], row["low"])
        tokens.extend([price_pos, range_pos])

        # High
        price_pos = self.compute_price_position(row["high"], prev_row["close"] if prev_row is not None else np.nan)
        range_pos = self.compute_range_position(row["high"], row["high"], row["low"])
        tokens.extend([price_pos, range_pos])

        # Low
        price_pos = self.compute_price_position(row["low"], prev_row["close"] if prev_row is not None else np.nan)
        range_pos = self.compute_range_position(row["low"], row["high"], row["low"])
        tokens.extend([price_pos, range_pos])

        # Close
        price_pos = self.compute_price_position(row["close"], prev_row["close"] if prev_row is not None else np.nan)
        range_pos = self.compute_range_position(row["close"], row["high"], row["low"])
        tokens.extend([price_pos, range_pos])

        # Volume tokens (2 tokens)
        vol_level = self.compute_volume_level(row["volume"], volume_distribution)
        vol_change = self.compute_volume_change(row["volume"], prev_row["volume"] if prev_row is not None else np.nan)
        tokens.extend([vol_level, vol_change])

        # News sentiment tokens (2 tokens) - default neutral/low impact
        # These should be filled by news sentiment analyzer
        tokens.extend([TokenType.SENT_NEU, TokenType.IMPACT_LOW])

        return tokens

    def tokenize_klines(
        self,
        df: pd.DataFrame,
        max_length: int = 500,
        add_cls_sep: bool = True,
    ) -> List[List[int]]:
        """
        Tokenize multiple K-lines.

        Args:
            df: DataFrame with K-line data
            max_length: Maximum sequence length
            add_cls_sep: Add CLS and SEP tokens

        Returns:
            List of token sequences
        """
        sequences = []

        # Compute volume distribution
        volume_distribution = df["volume"].values if len(df) > 0 else None

        # Get the last max_length rows
        df = df.tail(max_length).reset_index(drop=True)

        for i in range(len(df)):
            row = df.iloc[i]
            prev_row = df.iloc[i - 1] if i > 0 else None

            tokens = self.tokenize_single_kline(row, prev_row, volume_distribution)

            if add_cls_sep:
                tokens = [TokenType.CLS] + tokens + [TokenType.SEP]

            sequences.append(tokens)

        return sequences

    def pad_sequence(
        self,
        sequence: List[int],
        max_len: int,
        padding_side: str = "right",
    ) -> List[int]:
        """
        Pad sequence to max_len.

        Args:
            sequence: Token sequence
            max_len: Maximum length
            padding_side: "left" or "right"

        Returns:
            Padded sequence
        """
        if len(sequence) >= max_len:
            return sequence[:max_len]

        if padding_side == "right":
            return sequence + [TokenType.PAD] * (max_len - len(sequence))
        else:
            return [TokenType.PAD] * (max_len - len(sequence)) + sequence

    def batch_tokenize(
        self,
        df: pd.DataFrame,
        batch_size: int = 32,
        max_length: int = 500,
    ) -> np.ndarray:
        """
        Tokenize K-lines in batches.

        Args:
            df: DataFrame with K-line data
            batch_size: Batch size
            max_length: Maximum sequence length

        Returns:
            Batch of tokenized sequences with shape (batch_size, max_len)
        """
        sequences = self.tokenize_klines(df, max_length=max_length, add_cls_sep=True)

        # Pad sequences
        padded_sequences = []
        for seq in sequences:
            padded_seq = self.pad_sequence(seq, max_len=max_length)
            padded_sequences.append(padded_seq)

        return np.array(padded_sequences)

    def decode_token(self, token: int) -> str:
        """
        Decode token to string representation.

        Args:
            token: Token ID

        Returns:
            String representation
        """
        return TokenType(token).name
