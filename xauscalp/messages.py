"""Typed messages passed between agents. Every hop in the pipeline is one of these."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict


def as_dict(obj):
    return asdict(obj) if obj is not None else None


@dataclass
class Tick:
    ts: float          # unix seconds (UTC)
    bid: float
    ask: float
    dxy: float
    dom_imb: float     # -1..+1 order-book imbalance (bid-heavy > 0)


@dataclass
class Bar:
    ts: float
    o: float
    h: float
    l: float
    c: float
    vwap: float = 0.0


@dataclass
class MarketState:
    ts: float
    bid: float
    ask: float
    mid: float
    spread: float
    atr: float
    vwap: float
    vwap_sd: float
    dom_imb: float
    dxy: float
    feed_ok: bool
    feed_reason: str
    bar_closed: bool
    session: str
    asia_hi: float | None = None
    asia_lo: float | None = None
    or_hi: float | None = None
    or_lo: float | None = None
    or_age_min: float | None = None


@dataclass
class Regime:
    tag: str            # trend | range | high_vol | dead | mixed | warmup
    allowed: bool
    bias: int           # +1 long, -1 short, 0 none
    size_mult: float
    reason: str
    source: str = "rules"   # rules | llm | fallback
    next_event: str = ""


@dataclass
class Signal:
    model: str
    side: int
    entry: float
    sl: float
    tp: float
    confidence: float
    reason: str


@dataclass
class TradeIntent:
    signal: Signal
    score: float
    rr_net: float
    candidates: int


@dataclass
class ApprovedOrder:
    side: int
    lots: float
    entry: float
    sl: float
    tp: float
    model: str
    risk_usd: float
    features: dict = field(default_factory=dict)


@dataclass
class Veto:
    reason: str


@dataclass
class Fill:
    pos_id: int
    side: int
    lots: float
    price: float
    sl: float | None
    tp: float | None
    slippage: float
    latency_ms: float
    ts: float


@dataclass
class Exit:
    pos_id: int
    price: float
    lots: float
    reason: str
    pnl: float
    ts: float
