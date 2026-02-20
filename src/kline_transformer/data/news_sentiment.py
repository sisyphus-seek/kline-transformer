"""News sentiment analysis for K-line context."""

import re
from typing import List, Dict, Tuple, Optional
from enum import IntEnum


class SentimentLabel(IntEnum):
    """Sentiment labels."""

    NEGATIVE = 0
    NEUTRAL = 1
    POSITIVE = 2


class ImpactLevel(IntEnum):
    """Impact levels."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2


# 简单的金融情感词典
FINANCIAL_SENTIMENT_WORDS = {
    # 利好词汇
    "positive": [
        "利好", "上涨", "增长", "突破", "创新高", "盈利", "盈利增长",
        "业绩", "营收增长", "净利润增长", "同比增长", "环比增长",
        "超预期", "大幅增长", "强势", "牛市", "牛市行情",
        "反弹", "回升", "复苏", "景气", "繁荣", "扩张",
        "投资", "增持", "买入", "推荐", "跑赢", "优于",
        "强劲", "稳健", "积极", "乐观", "看好", "信心",
        "战略", "合作", "并购", "重组", "转型", "升级",
    ],
    # 利空词汇
    "negative": [
        "利空", "下跌", "下滑", "回落", "暴跌", "崩盘", "暴跌",
        "亏损", "业绩下滑", "营收下降", "净利润下降", "同比下降",
        "环比下降", "低于预期", "大幅下滑", "弱势", "熊市",
        "熊市行情", "调整", "回调", "衰退", "萧条", "收缩",
        "减持", "卖出", "回避", "跑输", "弱于", "风险",
        "疲软", "悲观", "担忧", "看空", "质疑", "调查",
        "处罚", "罚款", "整改", "暂停", "退市", "停牌",
    ],
    # 强冲击词
    "high_impact": [
        "重大", "重磅", "突发", "紧急", "关键", "核心",
        "决定性", "里程碑", "历史性", "前所未有", "史无前例",
        "大幅", "急剧", "暴增", "暴跌", "暴涨", "崩盘",
        "突破", "新高", "新低", "破产", "倒闭", "重组",
        "并购", "收购", "战略", "转型", "变革", "改革",
    ],
}


class NewsSentimentAnalyzer:
    """Simple rule-based news sentiment analyzer."""

    def __init__(
        self,
        sentiment_dict: Optional[Dict[str, List[str]]] = None,
    ):
        """
        Initialize news sentiment analyzer.

        Args:
            sentiment_dict: Custom sentiment dictionary
        """
        self.sentiment_dict = sentiment_dict or FINANCIAL_SENTIMENT_WORDS

    def analyze_sentiment(self, text: str) -> SentimentLabel:
        """
        Analyze sentiment of news text.

        Args:
            text: News text

        Returns:
            SentimentLabel: POSITIVE, NEUTRAL, or NEGATIVE
        """
        if not text or not isinstance(text, str):
            return SentimentLabel.NEUTRAL

        text = text.lower()
        positive_score = sum(1 for word in self.sentiment_dict["positive"] if word in text)
        negative_score = sum(1 for word in self.sentiment_dict["negative"] if word in text)

        if positive_score > negative_score:
            return SentimentLabel.POSITIVE
        elif negative_score > positive_score:
            return SentimentLabel.NEGATIVE
        else:
            return SentimentLabel.NEUTRAL

    def analyze_impact(self, text: str) -> ImpactLevel:
        """
        Analyze impact level of news.

        Args:
            text: News text

        Returns:
            ImpactLevel: HIGH, MEDIUM, or LOW
        """
        if not text or not isinstance(text, str):
            return ImpactLevel.LOW

        text = text.lower()
        high_impact_count = sum(1 for word in self.sentiment_dict["high_impact"] if word in text)

        if high_impact_count >= 2:
            return ImpactLevel.HIGH
        elif high_impact_count >= 1:
            return ImpactLevel.MEDIUM
        else:
            return ImpactLevel.LOW

    def analyze_news(
        self,
        news_list: List[str],
    ) -> Tuple[SentimentLabel, ImpactLevel]:
        """
        Analyze multiple news items and return aggregated sentiment and impact.

        Args:
            news_list: List of news texts

        Returns:
            Tuple of (SentimentLabel, ImpactLevel)
        """
        if not news_list:
            return SentimentLabel.NEUTRAL, ImpactLevel.LOW

        sentiments = [self.analyze_sentiment(news) for news in news_list]
        impacts = [self.analyze_impact(news) for news in news_list]

        # Aggregate sentiment (majority vote)
        positive_count = sum(1 for s in sentiments if s == SentimentLabel.POSITIVE)
        negative_count = sum(1 for s in sentiments if s == SentimentLabel.NEGATIVE)

        if positive_count > negative_count:
            aggregated_sentiment = SentimentLabel.POSITIVE
        elif negative_count > positive_count:
            aggregated_sentiment = SentimentLabel.NEGATIVE
        else:
            aggregated_sentiment = SentimentLabel.NEUTRAL

        # Aggregate impact (maximum impact)
        aggregated_impact = max(impacts) if impacts else ImpactLevel.LOW

        return aggregated_sentiment, aggregated_impact

    def extract_keywords(self, text: str) -> List[str]:
        """
        Extract sentiment-related keywords from text.

        Args:
            text: News text

        Returns:
            List of matched keywords
        """
        if not text or not isinstance(text, str):
            return []

        keywords = []
        all_words = (
            self.sentiment_dict["positive"]
            + self.sentiment_dict["negative"]
            + self.sentiment_dict["high_impact"]
        )

        for word in all_words:
            if word in text.lower():
                keywords.append(word)

        return keywords

    def get_sentiment_distribution(
        self,
        news_list: List[str],
    ) -> Dict[str, int]:
        """
        Get distribution of sentiments in news list.

        Args:
            news_list: List of news texts

        Returns:
            Dictionary with sentiment counts
        """
        if not news_list:
            return {"positive": 0, "neutral": 0, "negative": 0}

        sentiments = [self.analyze_sentiment(news) for news in news_list]

        return {
            "positive": sum(1 for s in sentiments if s == SentimentLabel.POSITIVE),
            "neutral": sum(1 for s in sentiments if s == SentimentLabel.NEUTRAL),
            "negative": sum(1 for s in sentiments if s == SentimentLabel.NEGATIVE),
        }
