"""Synthetic XAUUSD market (1 tick / second) and a paper broker with server-side SL/TP.

The market model is deliberately "gold-like": session-dependent volatility, breakout
trends at London/NY opens, mean reversion in quiet tape, scheduled news shocks with
spread blow-outs, wide rollover spreads and a DXY that moves inversely to gold.
"""
from __future__ import annotations
import math
import random
from datetime import datetime, timezone

from .clock import minute_of_day
from .messages import Tick, Fill, Exit

SESSION_SIGMA = [(0, 0.045), (420, 0.10), (720, 0.14), (960, 0.08), (1260, 0.04)]
SESSION_SPREAD = [(0, 0.22), (420, 0.16), (720, 0.15), (960, 0.20), (1320, 0.70), (1380, 0.24)]
NEWS = [("13:30", 0.55, ["US CPI", "NFP", "Retail Sales", "PPI", "Jobless Claims"]),
        ("15:00", 0.25, ["ISM Services", "JOLTS", "UMich Sentiment"]),
        ("19:00", 0.08, ["FOMC Decision"])]


def _lookup(table, m):
    v = table[0][1]
    for start, val in table:
        if m >= start:
            v = val
    return v


def day_start(date_str):
    d = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return d.timestamp()


class SyntheticFeed:
    def __init__(self, seed=1, start_price=4200.0, start_day="2026-12-07"):
        self.rng = random.Random(seed)
        self.ts = day_start(start_day) - 1
        self.mid = start_price
        self.dxy = 99.0
        self.state, self.drift, self.anchor = "range", 0.0, start_price
        self.news_vol = self.news_spread = 1.0
        self.calendar = []          # [(ts, name)] - known in advance, like a real calendar
        self._planned = set()
        self.faults = {"stale_until": 0, "spread_until": 0}
        self.days_done = 0
        self._last_day = None
        self._plan(int(self.ts + 1) // 86400)

    # ---- calendar -------------------------------------------------------
    def _plan(self, day):
        for d in (day, day + 1):
            if d in self._planned:
                continue
            self._planned.add(d)
            if datetime.fromtimestamp(d * 86400, tz=timezone.utc).weekday() >= 5:
                continue
            for hm, p, names in NEWS:
                if self.rng.random() < p:
                    h, m = map(int, hm.split(":"))
                    self.calendar.append((d * 86400 + h * 3600 + m * 60, self.rng.choice(names)))
        self.calendar.sort()
        self._event_ts = {e[0] for e in self.calendar}

    # ---- fault injection --------------------------------------------------
    def inject(self, kind):
        if kind == "feed_stale":
            self.faults["stale_until"] = self.ts + 10
        elif kind == "spread_blowout":
            self.faults["spread_until"] = self.ts + 60
        elif kind == "news_shock":
            self._shock(self.rng.choice([-1, 1]) * self.rng.uniform(6, 12))

    def _shock(self, jump):
        self.mid += jump
        self.news_vol, self.news_spread = 4.0, 4.0
        if self.rng.random() < 0.6:
            self.state, self.drift = "trend", math.copysign(self.rng.uniform(0.006, 0.015), jump)

    # ---- main generator -------------------------------------------------
    def next(self):
        """Advance one second. Returns a Tick, or None when the feed is stale."""
        self.ts += 1
        if datetime.fromtimestamp(self.ts, tz=timezone.utc).weekday() >= 5:   # skip weekend
            self.ts = (int(self.ts) // 86400 + (7 - datetime.fromtimestamp(self.ts, tz=timezone.utc).weekday())) * 86400
        day = int(self.ts) // 86400
        if day != self._last_day:
            if self._last_day is not None:
                self.days_done += 1
            self._last_day = day
            self._plan(day)
        m = minute_of_day(self.ts)
        r = self.rng

        if m in (420, 810) and int(self.ts) % 60 == 0 and r.random() < 0.6:    # session-open breakouts
            self.state, self.drift = "trend", r.choice([-1, 1]) * r.uniform(0.005, 0.012)
        if int(self.ts) in self._event_ts:
            self._shock(r.choice([-1, 1]) * r.uniform(4, 10))
        if r.random() < 1 / 2400:
            if self.state == "trend":
                self.state, self.anchor = "range", self.mid
            else:
                self.state, self.drift = "trend", r.choice([-1, 1]) * r.uniform(0.004, 0.010)

        sig = _lookup(SESSION_SIGMA, m) * self.news_vol
        mu = self.drift if self.state == "trend" else (self.anchor - self.mid) / 600.0
        shock = r.gauss(0, 1) * (4 if r.random() < 0.002 else 1)
        d = mu + sig * shock
        self.mid += d
        self.news_vol = 1 + (self.news_vol - 1) * 0.992
        self.news_spread = 1 + (self.news_spread - 1) * 0.983
        self.dxy += -d * 0.004 + r.gauss(0, 0.002)

        spread = _lookup(SESSION_SPREAD, m) * self.news_spread + abs(r.gauss(0, 0.03))
        if self.ts < self.faults["spread_until"]:
            spread *= 8
        spread = round(max(0.08, spread), 2)
        if self.ts < self.faults["stale_until"]:
            return None
        bid = round(self.mid - spread / 2, 2)
        imb = math.tanh(mu / max(sig, 1e-6) * 6) * 0.7 + r.gauss(0, 0.35)
        return Tick(ts=self.ts, bid=bid, ask=round(bid + spread, 2), dxy=round(self.dxy, 3),
                    dom_imb=max(-1.0, min(1.0, imb)))


class ReplayFeed:
    """Replays one recorded day (runs/ticks/YYYY-MM-DD.csv: ts,bid,ask,dxy,dom) for walk-forward tests."""

    def __init__(self, path, calendar=None):
        import csv
        self.rows = [Tick(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]))
                     for r in csv.reader(open(path)) if r and not r[0].startswith("#")]
        self.calendar = calendar or []
        self.i, self.days_done = 0, 0
        self.ts = self.rows[0].ts - 1 if self.rows else 0

    def inject(self, kind):
        pass

    def next(self):
        if self.i >= len(self.rows):
            self.days_done = 1
            self.ts += 1
            return None
        t = self.rows[self.i]
        if t.ts > self.ts + 1:            # recorded gap -> report a missing second first
            self.ts += 1
            return None
        self.i += 1
        self.ts = t.ts
        return t


class BrokerError(Exception):
    pass


class OrderRejected(BrokerError):
    pass


class PaperBroker:
    """Fills, slippage, rejects, latency, and SL/TP enforced *at the broker* every tick."""

    def __init__(self, cfg, seed=0):
        self.cfg = cfg
        self.rng = random.Random(seed + 991)
        self.balance = cfg["account"]["equity"]
        self.positions = {}
        self.events = []
        self.next_id = 1
        self.tick = None
        self.faults = {"reject_n": 0, "sl_fail_n": 0, "disconnected_until": 0}

    def inject(self, kind):
        if kind == "order_reject":
            self.faults["reject_n"] = 2
        elif kind == "sl_attach_fail":
            self.faults["sl_fail_n"] = 1
        elif kind == "broker_disconnect":
            self.faults["disconnected_until"] = (self.tick.ts if self.tick else 0) + 30

    def connected(self):
        return not self.tick or self.tick.ts >= self.faults["disconnected_until"]

    def _need_conn(self):
        if not self.connected():
            raise BrokerError("broker disconnected")

    @property
    def equity(self):
        return self.balance + sum(self._upnl(p) for p in self.positions.values())

    def _px_close(self, side):
        return self.tick.bid if side > 0 else self.tick.ask

    def _upnl(self, p):
        if not self.tick:
            return 0.0
        return p["side"] * (self._px_close(p["side"]) - p["price"]) * p["lots"] * self.cfg["contract_oz"]

    def market_order(self, side, lots, sl, tp, ref_price, max_dev):
        self._need_conn()
        if self.faults["reject_n"] > 0:
            self.faults["reject_n"] -= 1
            raise OrderRejected("requote / off quotes")
        t = self.tick
        spread = t.ask - t.bid
        latency = self.rng.uniform(40, 220) * (3 if spread > 0.5 else 1)
        slip = abs(self.rng.gauss(0, 0.03)) * max(1.0, spread / 0.15)
        price = round((t.ask + slip) if side > 0 else (t.bid - slip), 2)
        if abs(price - ref_price) > max_dev:
            raise OrderRejected(f"deviation {abs(price - ref_price):.2f} > {max_dev}")
        if self.faults["sl_fail_n"] > 0:
            self.faults["sl_fail_n"] -= 1
            sl = tp = None
        pid = self.next_id
        self.next_id += 1
        self.positions[pid] = dict(id=pid, side=side, lots=lots, price=price, sl=sl, tp=tp, ts=t.ts)
        return Fill(pid, side, lots, price, sl, tp, round(abs(price - ref_price), 2), round(latency), t.ts)

    def modify(self, pid, sl=None, tp=None):
        self._need_conn()
        p = self.positions[pid]
        if sl is not None:
            p["sl"] = round(sl, 2)
        if tp is not None:
            p["tp"] = round(tp, 2)

    def close(self, pid, lots=None, reason="manual"):
        self._need_conn()
        return self._close(pid, lots, reason, self._px_close(self.positions[pid]["side"]))

    def _close(self, pid, lots, reason, price):
        p = self.positions[pid]
        lots = round(min(lots or p["lots"], p["lots"]), 2)
        pnl = p["side"] * (price - p["price"]) * lots * self.cfg["contract_oz"]
        pnl -= self.cfg["account"]["commission_per_lot"] * lots
        self.balance += pnl
        p["lots"] = round(p["lots"] - lots, 2)
        if p["lots"] <= 0:
            del self.positions[pid]
        ex = Exit(pid, round(price, 2), lots, reason, round(pnl, 2), self.tick.ts)
        self.events.append(ex)
        return ex

    def on_tick(self, t):
        self.tick = t
        for pid, p in list(self.positions.items()):
            px = self._px_close(p["side"])
            if p["sl"] is not None and p["side"] * (px - p["sl"]) <= 0:
                self._close(pid, None, "SL (server)", px)
            elif p["tp"] is not None and p["side"] * (px - p["tp"]) >= 0:
                self._close(pid, None, "TP (server)", p["tp"])

    def drain(self):
        ev, self.events = self.events, []
        return ev
