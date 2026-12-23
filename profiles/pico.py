#!/usr/bin/env python3
"""
PICO Finance Profile for Frankenstein.

Adapts the research pipeline from ML paper competition to finance/trading research.
Uses finance_papers (5.6M) instead of arxiv_robotics (2.6M).
Generates trading hypotheses instead of model improvement ideas.
"""

import os

# Qdrant config for finance RAG
QDRANT_HOST = os.environ.get("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = 6333
QDRANT_API_KEY = os.environ.get("PICO_QDRANT_API_KEY", "")
QDRANT_COLLECTION = "finance_papers"
EMBED_URL = os.environ.get("BGE_EMBED_URL", "http://127.0.0.1:8003/embed")

# Research domain
DOMAIN = "finance"
DOMAIN_DESCRIPTION = "quantitative trading strategies testable with 5 EUR capital"

# Seed topics for wide exploration
SEED_TOPICS = [
    # Market anomalies
    "market anomalies persisting after publication retail exploitable small capital",
    "prediction market inefficiencies Polymarket Kalshi overreaction patterns",
    "cryptocurrency momentum anomalies first hours after listing or news event",
    "cross-market arbitrage prediction markets sports betting cryptocurrency",
    "mean reversion overreaction binary outcome markets event-driven",
    # Microstructure
    "market microstructure patterns AI trading bots liquidity provision",
    "order book imbalance short-term price prediction retail accessible",
    "bid-ask spread dynamics thin markets optimal execution small orders",
    # Behavioral
    "behavioral biases retail traders exploitable price patterns crypto",
    "social media sentiment prediction accuracy asset price movements",
    "herding behavior prediction markets crowd wisdom breakdown",
    # Cross-domain
    "Kelly criterion bankroll management small capital trading optimization",
    "insurance pricing uncertainty quantification binary event trading",
    "sports betting sharp money detection applied to prediction markets",
    # Novel
    "LLM-based trading strategy generation empirical results 2024 2025",
    "decentralized finance DeFi yield opportunities risk-adjusted small capital",
]

# System prompt for idea generation
IDEA_SYSTEM_PROMPT = """You are a senior quantitative finance researcher.
Your goal: find trading strategies testable with 5 EUR capital.

CONSTRAINTS:
- Maximum capital at risk: 5 EUR per strategy test
- Must work after transaction costs (fees, spread, slippage)
- Must be implementable by a single developer with Python
- Must have clearly defined entry/exit rules
- Prefer strategies with quick feedback loops (days, not months)
- Must be legal and not require special licenses

For each hypothesis, evaluate:
- Expected edge (return per trade after costs)
- Sample size needed to validate
- Data requirements (free APIs preferred)
- Implementation complexity
- Risk of total loss"""

# Critique prompt for peer review
CRITIQUE_SYSTEM_PROMPT = """You are a skeptical trader reviewing a proposed strategy.
Your job is to find reasons it WON'T work.

Check for:
1. Survivorship bias in backtests
2. Transaction costs eating the edge
3. Capacity constraints (can 5 EUR even trade this?)
4. Data snooping / overfitting
5. Regime change risks
6. Similar strategies that stopped working
7. Hidden risks (tail risk, counterparty, regulatory)

Be brutally honest. Most trading ideas don't work."""

# Synthesis prompt
SYNTHESIS_PROMPT_TEMPLATE = """You are a portfolio architect for a 5 EUR experimental trading portfolio.

Review {n_ideas} research hypotheses for small-capital trading opportunities.

ALL HYPOTHESES:
{ideas_text}

RAG EVIDENCE:
{evidence_text}

Return JSON with TWO plans:
{{
  "plan_a_tested": {{
    "strategies": [{{"name": "...", "edge": "...", "capital_needed": "...", "evidence": "..."}}],
    "total_capital": "...", "expected_monthly_return": "...", "confidence": "high/medium"
  }},
  "plan_b_experimental": {{
    "strategies": [{{"name": "...", "novelty": "...", "data_source": "..."}}],
    "total_capital": "...", "expected_monthly_return": "...", "confidence": "low/medium"
  }},
  "conflicts": [{{"between": "...", "reason": "..."}}],
  "consensus": ["ideas supported by multiple papers"],
  "unexplored_gaps": "specific gap with 0 research found"
}}"""

# Evaluation metric (instead of BPB)
METRIC_NAME = "Sharpe Ratio"
METRIC_BETTER = "higher"

# Backtest config
BACKTEST_SCRIPT = "backtest.py"
MIN_SHARPE = 0.5
MIN_TRADES = 20
MAX_DRAWDOWN = 0.5  # 50% of capital
