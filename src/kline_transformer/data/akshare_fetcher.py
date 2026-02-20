"""AKShare data fetching for Chinese stock market."""

import akshare as ak
import pandas as pd
from typing import Optional, Dict, Any
from datetime import datetime


class AKShareFetcher:
    """Fetch stock data from AKShare."""

    def __init__(self):
        """Initialize AKShare fetcher."""
        self.cache: Dict[str, pd.DataFrame] = {}

    def fetch_stock_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        adjust: str = "qfq",  # qfq=前复权, hfq=后复权, ''=不复权
    ) -> pd.DataFrame:
        """
        Fetch stock historical data.

        Args:
            symbol: Stock code (e.g., "000001" for 平安银行)
            start_date: Start date in "YYYY-MM-DD" format
            end_date: End date in "YYYY-MM-DD" format
            adjust: Adjustment type (qfq/hfq/'')

        Returns:
            DataFrame with columns: date, open, high, low, close, volume, amount
        """
        try:
            # 使用 ak.stock_zh_a_hist 获取个股历史数据
            df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )

            # 重命名列以统一格式
            df = df.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "最高": "high",
                    "最低": "low",
                    "收盘": "close",
                    "成交量": "volume",
                    "成交额": "amount",
                    "换手率": "turnover",
                }
            )

            # 确保日期是datetime类型
            df["date"] = pd.to_datetime(df["date"])

            # 按日期排序
            df = df.sort_values("date").reset_index(drop=True)

            return df

        except Exception as e:
            raise RuntimeError(f"Failed to fetch data for {symbol}: {e}")

    def fetch_stock_list(self, market: str = "A股") -> pd.DataFrame:
        """
        Fetch stock list.

        Args:
            market: Market type (A股, 创业板, 科创板)

        Returns:
            DataFrame with stock list
        """
        try:
            df = ak.stock_zh_a_spot_em()
            # 重命名常用列
            df = df.rename(
                columns={
                    "代码": "symbol",
                    "名称": "name",
                    "最新价": "price",
                    "涨跌幅": "change_pct",
                    "成交量": "volume",
                    "成交额": "amount",
                }
            )
            return df
        except Exception as e:
            raise RuntimeError(f"Failed to fetch stock list: {e}")

    def fetch_index_data(
        self,
        index_code: str = "000001",  # 上证指数
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch index data.

        Args:
            index_code: Index code (000001=上证, 399001=深证)
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with index data
        """
        try:
            df = ak.index_zh_a_hist(
                symbol=index_code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
            )

            # 重命名列
            df = df.rename(
                columns={
                    "日期": "date",
                    "开盘": "open",
                    "最高": "high",
                    "最低": "low",
                    "收盘": "close",
                    "成交量": "volume",
                    "成交额": "amount",
                }
            )

            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").reset_index(drop=True)

            return df

        except Exception as e:
            raise RuntimeError(f"Failed to fetch index data: {e}")

    def fetch_macro_data(
        self,
        indicator: str = "gdp",  # gdp, cpi, ppi, etc.
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch macroeconomic data.

        Args:
            indicator: Economic indicator
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with macro data
        """
        try:
            # AKShare 提供多个宏观数据接口
            if indicator == "gdp":
                df = ak.macro_china_gdp()
            elif indicator == "cpi":
                df = ak.macro_china_cpi()
            elif indicator == "ppi":
                df = ak.macro_china_ppi()
            else:
                raise ValueError(f"Unsupported indicator: {indicator}")

            # 重命名列
            df = df.rename(
                columns={
                    "月份": "date",
                    "数值": "value",
                }
            )

            df["date"] = pd.to_datetime(df["date"])
            return df

        except Exception as e:
            raise RuntimeError(f"Failed to fetch macro data: {e}")
