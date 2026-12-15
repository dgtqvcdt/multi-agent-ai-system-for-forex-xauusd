"""[1] Market Data agent: validates the feed and builds the MarketState every tick."""
from __future__ import annotations
import math
from collections import deque

from ..clock import minute_of_day, session_of, day_key
from ..messages import Bar, MarketState

OPENS = {"london": 7 * 60, "ny": 13 * 60 + 30}


class MarketDataAgent:
    name = "data"

    def __init__(self, cfg):
        self.cfg = cfg
        self.bars = deque(maxlen=1500)
        self.cur = None
        self.atr = 0.0
        self.last_ts = None
        self.last_mid = None
        self.spreads = deque(maxlen=600)
        self.p95 = None
        self.bad_until = 0.0
        self.bad_reason = ""
        self.day = None
        self._reset_day()
        self.n = 0

    # snapshot/restore lets the Supervisor restart the agent without losing history
    def snapshot(self):
        return {k: getattr(self, k) for k in ("bars", "atr", "day", "vw", "asia", "orng", "spreads", "p95")}

    def restore(self, s):
        for k, v in s.items():
            setattr(self, k, v)

    def _reset_day(self):
        self.vw = [0, 0.0, 0.0]                 # n, sum, sumsq
        self.asia = [None, None]
        self.orng = {k: [None, None] for k in OPENS}

    def on_tick(self, t) -> MarketState:
        c = self.cfg["data"]
        mid = (t.bid + t.ask) / 2
        spread = t.ask - t.bid
        self.n += 1

        # ---- feed validation ---------------------------------------------
        if self.last_ts is not None and t.ts - self.last_ts > c["stale_s"]:
            self._bad(t.ts + 5, f"stale gap {t.ts - self.last_ts:.0f}s")
        if self.last_mid is not None and self.atr > 0 and abs(mid - self.last_mid) > c["gap_atr_mult"] * self.atr:
            self._bad(t.ts + 30, f"price gap {mid - self.last_mid:+.2f}")
        self.spreads.append(spread)
        if self.n % 60 == 0 and len(self.spreads) >= 120:
            self.p95 = sorted(self.spreads)[int(len(self.spreads) * 0.95)]
        spread_bad = self.p95 is not None and spread > c["spread_mult_p95"] * self.p95
        self.last_ts, self.last_mid = t.ts, mid

        # ---- day / session structures ------------------------------------
        dk = day_key(t.ts)
        if dk != self.day:
            self.day = dk
            self._reset_day()
        m = minute_of_day(t.ts)
        v = self.vw
        v[0] += 1; v[1] += mid; v[2] += mid * mid
        vwap = v[1] / v[0]
        sd = math.sqrt(max(0.0, v[2] / v[0] - vwap * vwap))
        if m < 420:
            a = self.asia
            a[0] = mid if a[0] is None else max(a[0], mid)
            a[1] = mid if a[1] is None else min(a[1], mid)
        rmin = self.cfg["signals"]["orb"]["range_min"]
        or_hi = or_lo = or_age = None
        for k, start in OPENS.items():
            r = self.orng[k]
            if start <= m < start + rmin:
                r[0] = mid if r[0] is None else max(r[0], mid)
                r[1] = mid if r[1] is None else min(r[1], mid)
            elif m >= start + rmin and r[0] is not None:
                or_hi, or_lo, or_age = r[0], r[1], (t.ts % 86400) / 60 - (start + rmin)

        # ---- 1-minute bars + Wilder ATR ------------------------------------
        bucket = int(t.ts // 60) * 60
        closed = False
        if self.cur is None or bucket != self.cur.ts:
            if self.cur is not None:
                b = self.cur
                b.vwap = vwap
                prev_c = self.bars[-1].c if self.bars else b.o
                tr = max(b.h - b.l, abs(b.h - prev_c), abs(b.l - prev_c))
                n = c["atr_len"]
                self.atr = tr if self.atr == 0 else (self.atr * (n - 1) + tr) / n
                self.bars.append(b)
                closed = True
            self.cur = Bar(bucket, mid, mid, mid, mid)
        else:
            b = self.cur
            b.h, b.l, b.c = max(b.h, mid), min(b.l, mid), mid

        ok = t.ts >= self.bad_until and not spread_bad
        reason = "ok" if ok else (f"spread {spread:.2f} > {c['spread_mult_p95']}x p95 {self.p95:.2f}"
                                  if spread_bad else self.bad_reason)
        return MarketState(
            ts=t.ts, bid=t.bid, ask=t.ask, mid=mid, spread=round(spread, 2), atr=self.atr,
            vwap=vwap, vwap_sd=sd, dom_imb=t.dom_imb, dxy=t.dxy, feed_ok=ok, feed_reason=reason,
            bar_closed=closed, session=session_of(t.ts), asia_hi=self.asia[0] if m >= 420 else None,
            asia_lo=self.asia[1] if m >= 420 else None, or_hi=or_hi, or_lo=or_lo, or_age_min=or_age)

    def _bad(self, until, reason):
        self.bad_until = max(self.bad_until, until)
        self.bad_reason = reason
