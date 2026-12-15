"""[2] Regime / Context agent: classifies the tape and decides IF trading is allowed.

Rules run every bar. An optional LLM layer (mock or real Claude) reviews context on a
schedule; it may only make things *more* conservative, never unblock a hard rule.
"""
from __future__ import annotations
import json
import os
import threading

from ..clock import minute_of_day, hhmm_to_min
from ..messages import Regime


class RegimeAgent:
    name = "regime"

    def __init__(self, cfg, calendar_fn):
        self.cfg = cfg
        self.calendar_fn = calendar_fn
        self.atr_hist = []
        self.ema = None
        self.llm_view = None          # last valid LLM verdict
        self.llm_last_ok = None
        self.llm_next = 0
        self.llm_pending = None
        self.llm_fault = False
        self.last = Regime("warmup", False, 0, 0.0, "warming up")

    def snapshot(self):
        return {k: getattr(self, k) for k in ("atr_hist", "ema", "llm_view", "llm_last_ok", "last")}

    def restore(self, s):
        for k, v in s.items():
            setattr(self, k, v)

    def on_bar(self, ms, bars) -> Regime:
        c = self.cfg["regime"]
        self.atr_hist.append(ms.atr)
        self.atr_hist = self.atr_hist[-1440:]
        close = bars[-1].c if bars else ms.mid
        self.ema = close if self.ema is None else self.ema + (close - self.ema) * (2 / 51)
        n = c["er_len"]
        if len(bars) < n + 5 or len(self.atr_hist) < 60:
            self.last = Regime("warmup", False, 0, 0.0, f"warming up ({len(bars)}/{n + 5} bars)")
            return self.last

        closes = [b.c for b in list(bars)[-n - 1:]]
        path = sum(abs(closes[i] - closes[i - 1]) for i in range(1, len(closes))) or 1e-9
        er = abs(closes[-1] - closes[0]) / path
        pct = sum(1 for a in self.atr_hist if a <= ms.atr) / len(self.atr_hist)
        slope = closes[-1] - closes[-10]
        if pct > 0.92:
            tag = "high_vol"
        elif pct < 0.12:
            tag = "dead"
        elif er >= c["trend_er"]:
            tag = "trend"
        elif er <= c["range_er"]:
            tag = "range"
        else:
            tag = "mixed"
        bias = (1 if close > self.ema and slope > 0 else -1 if close < self.ema and slope < 0 else 0)
        size = {"trend": 1.0, "range": 1.0, "mixed": 0.7, "high_vol": 0.5, "dead": 0.0}[tag]

        # ---- hard blocks -----------------------------------------------
        m = minute_of_day(ms.ts)
        allowed, why = True, f"{tag} ER={er:.2f} ATR%={pct:.0%}"
        nxt = ""
        for ets, name in self.calendar_fn():
            dt = (ets - ms.ts) / 60
            if -c["news_post_min"] <= dt <= c["news_pre_min"]:
                allowed, why = False, f"news window: {name}"
            if 0 <= dt <= 120 and not nxt:
                nxt = f"{name} in {dt:.0f}m"
        r0, r1 = (hhmm_to_min(x) for x in c["rollover"])
        if r0 <= m < r1:
            allowed, why = False, "rollover (spreads wide)"
        if c["block_asia"] and m < hhmm_to_min(c["asia_end"]):
            allowed, why = False, "asian session blocked"
        if not ms.feed_ok:
            allowed, why = False, f"feed: {ms.feed_reason}"
        if tag == "dead":
            allowed, why = False, "dead tape"

        reg = Regime(tag, allowed, bias, size, why, "rules", nxt)
        reg = self._llm_layer(reg, ms, er, pct)
        self.last = reg
        return reg

    # ---- LLM context layer -------------------------------------------------
    def _llm_layer(self, reg, ms, er, pct):
        lc = self.cfg["regime"]["llm"]
        mode = lc.get("mode", "off")
        if mode == "off":
            return reg
        if self.llm_pending and self.llm_pending.get("done"):
            res = self.llm_pending
            self.llm_pending = None
            if res.get("ok"):
                self.llm_view, self.llm_last_ok = res["view"], ms.ts
        if ms.ts >= self.llm_next and not self.llm_pending:
            self.llm_next = ms.ts + lc["every_min"] * 60
            summary = {"utc": ms.ts, "session": ms.session, "rules_tag": reg.tag, "efficiency_ratio": round(er, 3),
                       "atr_percentile": round(pct, 2), "atr_1m": round(ms.atr, 3), "price_vs_vwap_sd":
                       round((ms.mid - ms.vwap) / (ms.vwap_sd or 1), 2), "dxy": ms.dxy, "next_event": reg.next_event}
            self.llm_pending = {"done": False, "sent": ms.ts}
            job = self.llm_pending
            if mode == "mock":
                job.update(done=True, ok=not self.llm_fault,
                           view={"tag": reg.tag, "allow": True, "bias": reg.bias, "size_mult": 1.0,
                                 "reason": "mock concurs"})
            else:
                threading.Thread(target=_claude_job, args=(job, summary, lc), daemon=True).start()
        # stale-pending -> treat as timeout
        if self.llm_pending and ms.ts - self.llm_pending["sent"] > lc["timeout_s"] * 10 and not self.llm_pending.get("done"):
            self.llm_pending = None
        age = None if self.llm_last_ok is None else ms.ts - self.llm_last_ok
        budget = lc["every_min"] * 60 + 60
        if age is None or age > budget + 600:
            reg.allowed, reg.reason, reg.source = False, "LLM context unavailable > 10m -> no trading", "fallback"
            reg.size_mult = 0.0
            return reg
        if age > budget:
            reg.size_mult = min(reg.size_mult, 0.5)
            reg.source = "fallback"
            reg.reason += " | LLM stale -> half size"
            return reg
        v = self.llm_view
        reg.source = "llm" if mode == "claude" else "llm-mock"
        if not v.get("allow", True):
            reg.allowed, reg.reason = False, "LLM veto: " + v.get("reason", "")
        reg.size_mult = min(reg.size_mult, float(v.get("size_mult", 1.0)))
        if v.get("bias") in (-1, 1) and reg.bias == 0:
            reg.bias = v["bias"]
        return reg


SCHEMA = {
    "type": "object",
    "properties": {
        "tag": {"type": "string", "enum": ["trend", "range", "high_vol", "dead", "mixed"]},
        "allow": {"type": "boolean"},
        "bias": {"type": "integer", "enum": [-1, 0, 1]},
        "size_mult": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["tag", "allow", "bias", "size_mult", "reason"],
    "additionalProperties": False,
}

SYSTEM = ("You are the context/regime reviewer for an automated XAUUSD scalping system. Given a market summary, "
          "decide whether conditions are suitable for 1-10 minute scalps. Veto (allow=false) on imminent tier-1 "
          "US data, disorderly volatility or dead tape. size_mult is 0.0-1.0. Keep reason under 20 words.")


def _claude_job(job, summary, lc):
    """Runs in a background thread so a slow/failed LLM can never stall the tick loop."""
    try:
        import anthropic  # optional dependency: pip install anthropic
        client = anthropic.Anthropic(timeout=lc["timeout_s"], max_retries=0)
        resp = client.beta.messages.create(
            model=lc.get("model", "claude-opus-5-5"),
            max_tokens=2048,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=SYSTEM,
            messages=[{"role": "user", "content": json.dumps(summary)}],
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("refusal")
        view = json.loads(next(b.text for b in resp.content if b.type == "text"))
        view["size_mult"] = max(0.0, min(1.0, float(view["size_mult"])))
        job.update(ok=True, view=view)
    except Exception as e:  # timeout, auth, network, bad JSON -> regime falls back
        job.update(ok=False, error=repr(e)[:200])
    finally:
        job["done"] = True


def llm_available():
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
