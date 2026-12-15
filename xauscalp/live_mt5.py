"""MetaTrader 5 adapter: drop-in replacements for SyntheticFeed / PaperBroker.

Windows only (the official `MetaTrader5` package talks to a running MT5 terminal):
    pip install MetaTrader5
    python -m xauscalp live                # refuses non-demo accounts
    python -m xauscalp live --allow-real   # only after weeks of clean demo results

Economic calendar: put upcoming events in runs/calendar.csv as lines like
    2026-12-16T13:30,US CPI
(UTC). The Regime agent blocks trading around them exactly as in the simulator.
"""
from __future__ import annotations
import csv
import os
import time
from datetime import datetime, timezone

from .messages import Tick, Fill, Exit
from .sim import BrokerError, OrderRejected

MAGIC = 50505


def _mt5():
    import MetaTrader5 as mt5  # noqa: N813
    return mt5


def connect(allow_real=False):
    mt5 = _mt5()
    if not mt5.initialize():
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()} - is the terminal running and logged in?")
    acc = mt5.account_info()
    if acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO and not allow_real:
        mt5.shutdown()
        raise SystemExit("Refusing to trade a REAL account. Use a demo account, or pass --allow-real deliberately.")
    return acc


def load_calendar(path="runs/calendar.csv"):
    out = []
    if os.path.exists(path):
        for row in csv.reader(open(path)):
            if len(row) >= 2 and not row[0].startswith("#"):
                ts = datetime.fromisoformat(row[0]).replace(tzinfo=timezone.utc).timestamp()
                out.append((int(ts), row[1].strip()))
    return sorted(out)


class MT5Feed:
    def __init__(self, symbol="XAUUSD", dxy_symbol=None):
        self.mt5 = _mt5()
        self.symbol = symbol
        if not self.mt5.symbol_select(symbol, True):
            raise SystemExit(f"symbol {symbol} not available at this broker")
        self.dxy_symbol = dxy_symbol if dxy_symbol and self.mt5.symbol_select(dxy_symbol, True) else None
        self.book = self.mt5.market_book_add(symbol)
        self.calendar = load_calendar()
        self.ts = time.time()
        self.days_done = 0
        self._day = int(self.ts // 86400)
        self._last_msc = 0

    def inject(self, kind):
        pass  # fault injection is a simulator feature

    def _imbalance(self):
        if not self.book:
            return 0.0
        b = self.mt5.market_book_get(self.symbol) or []
        bid = sum(x.volume for x in b if x.type == self.mt5.BOOK_TYPE_BUY)
        ask = sum(x.volume for x in b if x.type == self.mt5.BOOK_TYPE_SELL)
        return (bid - ask) / (bid + ask) if bid + ask else 0.0

    def next(self):
        time.sleep(max(0.0, 1 - (time.time() % 1)))     # 1 Hz, aligned to the second
        self.ts = float(int(time.time()))
        if int(self.ts // 86400) != self._day:
            self._day, self.days_done = int(self.ts // 86400), self.days_done + 1
            self.calendar = load_calendar()
        t = self.mt5.symbol_info_tick(self.symbol)
        if t is None or t.time_msc == self._last_msc and time.time() - t.time_msc / 1000 > 5:
            return None                                   # no fresh quote -> supervisor sees a gap
        self._last_msc = t.time_msc
        dxy = 0.0
        if self.dxy_symbol:
            d = self.mt5.symbol_info_tick(self.dxy_symbol)
            dxy = d.bid if d else 0.0
        return Tick(ts=self.ts, bid=t.bid, ask=t.ask, dxy=dxy, dom_imb=self._imbalance())


class MT5Broker:
    """Same surface as PaperBroker. SL/TP live on the broker's server from the first instant."""

    def __init__(self, cfg, symbol="XAUUSD"):
        self.mt5 = _mt5()
        self.cfg = cfg
        self.symbol = symbol
        self.info = self.mt5.symbol_info(symbol)
        self.positions = {}
        self.events = []
        self.tick = None
        self.faults = {}
        self._sync()

    # ---- account -----------------------------------------------------------
    @property
    def equity(self):
        a = self.mt5.account_info()
        return a.equity if a else 0.0

    @property
    def balance(self):
        a = self.mt5.account_info()
        return a.balance if a else 0.0

    def connected(self):
        ti = self.mt5.terminal_info()
        return bool(ti and ti.connected and ti.trade_allowed)

    def inject(self, kind):
        pass

    def _upnl(self, p):
        q = self.mt5.positions_get(ticket=p["id"])
        return q[0].profit if q else 0.0

    # ---- orders ----------------------------------------------------------
    def _filling(self):
        fm = self.info.filling_mode
        return self.mt5.ORDER_FILLING_FOK if fm & 1 else self.mt5.ORDER_FILLING_IOC if fm & 2 else self.mt5.ORDER_FILLING_RETURN

    def _send(self, req):
        if not self.connected():
            raise BrokerError("terminal disconnected / trading disabled")
        t0 = time.time()
        r = self.mt5.order_send(req)
        lat = (time.time() - t0) * 1000
        if r is None:
            raise BrokerError(f"order_send failed: {self.mt5.last_error()}")
        if r.retcode != self.mt5.TRADE_RETCODE_DONE:
            raise OrderRejected(f"retcode {r.retcode}: {r.comment}")
        return r, lat

    def market_order(self, side, lots, sl, tp, ref_price, max_dev):
        m = self.mt5
        r, lat = self._send({
            "action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": float(lots),
            "type": m.ORDER_TYPE_BUY if side > 0 else m.ORDER_TYPE_SELL, "price": ref_price,
            "sl": float(sl), "tp": float(tp), "deviation": int(round(max_dev / self.info.point)),
            "magic": MAGIC, "comment": "xauscalp", "type_time": m.ORDER_TIME_GTC, "type_filling": self._filling()})
        pos = m.positions_get(ticket=r.order) or [p for p in (m.positions_get(symbol=self.symbol) or []) if p.magic == MAGIC]
        if not pos:
            raise BrokerError("filled but position not found")
        p = pos[-1]
        self.positions[p.ticket] = dict(id=p.ticket, side=side, lots=p.volume, price=p.price_open,
                                        sl=p.sl or None, tp=p.tp or None, ts=time.time())
        return Fill(p.ticket, side, p.volume, p.price_open, p.sl or None, p.tp or None,
                    round(abs(p.price_open - ref_price), 2), round(lat), time.time())

    def modify(self, pid, sl=None, tp=None):
        p = self.positions[pid]
        self._send({"action": self.mt5.TRADE_ACTION_SLTP, "symbol": self.symbol, "position": pid,
                    "sl": float(sl if sl is not None else p["sl"] or 0), "tp": float(tp if tp is not None else p["tp"] or 0)})
        if sl is not None:
            p["sl"] = sl
        if tp is not None:
            p["tp"] = tp

    def close(self, pid, lots=None, reason="manual"):
        m = self.mt5
        p = self.positions[pid]
        lots = float(min(lots or p["lots"], p["lots"]))
        t = m.symbol_info_tick(self.symbol)
        r, _ = self._send({
            "action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "position": pid, "volume": lots,
            "type": m.ORDER_TYPE_SELL if p["side"] > 0 else m.ORDER_TYPE_BUY,
            "price": t.bid if p["side"] > 0 else t.ask, "deviation": 50, "magic": MAGIC,
            "comment": reason[:25], "type_time": m.ORDER_TIME_GTC, "type_filling": self._filling()})
        pnl = sum(d.profit + d.commission + d.swap for d in (m.history_deals_get(ticket=r.deal) or []))
        p["lots"] = round(p["lots"] - lots, 2)
        if p["lots"] <= 0:
            self.positions.pop(pid, None)
        ex = Exit(pid, r.price, lots, reason, round(pnl, 2), time.time())
        self.events.append(ex)
        return ex

    # ---- sync with server: detects server-side SL/TP exits ---------------
    def _sync(self):
        live = {p.ticket: p for p in (self.mt5.positions_get(symbol=self.symbol) or []) if p.magic == MAGIC}
        for pid in list(self.positions):
            if pid not in live:
                deals = [d for d in (self.mt5.history_deals_get(position=pid) or []) if d.entry == self.mt5.DEAL_ENTRY_OUT]
                pnl = sum(d.profit + d.commission + d.swap for d in deals)
                price = deals[-1].price if deals else 0.0
                reason = "TP (server)" if deals and deals[-1].reason == self.mt5.DEAL_REASON_TP else "SL (server)"
                lots = self.positions.pop(pid)["lots"]
                self.events.append(Exit(pid, price, lots, reason, round(pnl, 2), time.time()))
        for pid, p in live.items():                  # adopt positions we did not open this session
            if pid not in self.positions:
                self.positions[pid] = dict(id=pid, side=1 if p.type == 0 else -1, lots=p.volume,
                                           price=p.price_open, sl=p.sl or None, tp=p.tp or None, ts=p.time)

    def on_tick(self, t):
        self.tick = t
        self._sync()

    def drain(self):
        ev, self.events = self.events, []
        return ev
