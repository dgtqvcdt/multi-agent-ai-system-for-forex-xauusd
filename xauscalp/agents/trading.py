"""[3] Signal ensemble  [4] Arbiter  [5] Risk  [6] Execution  [7] Position manager."""
from __future__ import annotations
import math

from ..clock import day_key, minute_of_day
from ..messages import Signal, TradeIntent, ApprovedOrder, Veto
from ..sim import BrokerError, OrderRejected


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# --------------------------------------------------------------------------- [3]
class SignalAgent:
    name = "signals"

    def __init__(self, cfg):
        self.cfg = cfg
        self.fired = set()
        self.crash_next = False       # fault injection

    def snapshot(self):
        return {"fired": self.fired}

    def restore(self, s):
        self.fired = s["fired"]

    def on_bar(self, ms, bars, regime):
        if self.crash_next:
            self.crash_next = False
            raise RuntimeError("injected crash in signal agent")
        if len(bars) < 3 or not regime.allowed or ms.atr <= 0:
            return []
        sc = self.cfg["signals"]
        b, p = bars[-1], bars[-2]
        atr, out = ms.atr, []
        dk = day_key(ms.ts)

        def mk(model, side, sl, reason, conf):
            entry = ms.ask if side > 0 else ms.bid
            risk = abs(entry - sl)
            if risk <= 0 or side * (entry - sl) <= 0:
                return
            tp = entry + side * sc[model]["tp_r"] * risk
            out.append(Signal(model, side, round(entry, 2), round(sl, 2), round(tp, 2), round(_clamp(conf), 3), reason))

        # A) opening-range breakout (London 07:00 / NY 13:30)
        o = sc["orb"]
        if o["enabled"] and ms.or_hi is not None and ms.or_age_min is not None and ms.or_age_min <= o["window_min"] \
                and regime.tag in ("trend", "mixed", "high_vol"):
            name = "ny" if minute_of_day(ms.ts) >= 13 * 60 + 30 else "ldn"
            lvl_u, lvl_d = ms.or_hi + o["buffer_atr"] * atr, ms.or_lo - o["buffer_atr"] * atr
            body = abs(b.c - b.o) / atr
            for side, cross in ((1, b.c > lvl_u >= p.c), (-1, b.c < lvl_d <= p.c)):
                key = ("orb", dk, name, side)
                if cross and key not in self.fired:
                    self.fired.add(key)
                    conf = 0.4 + 0.3 * min(1, body) + 0.2 * max(0, ms.dom_imb * side) + (0.1 if regime.tag == "trend" else 0)
                    entry = ms.ask if side > 0 else ms.bid
                    mk("orb", side, entry - side * o["sl_atr"] * atr, f"{name} OR break {'up' if side > 0 else 'down'}", conf)

        # B) VWAP +/- k*sd reversion (range tape only)
        v = sc["vwap"]
        if v["enabled"] and regime.tag in ("range", "mixed") and ms.vwap_sd > 0:
            lo, hi = ms.vwap - v["k_sd"] * ms.vwap_sd, ms.vwap + v["k_sd"] * ms.vwap_sd
            stretch = abs(min(p.l, b.l) - ms.vwap) / ms.vwap_sd if p.l < lo else abs(max(p.h, b.h) - ms.vwap) / ms.vwap_sd
            if p.l < lo and b.c > lo and b.c > b.o:
                mk("vwap", 1, min(p.l, b.l) - v["sl_atr"] * atr, f"reclaim VWAP-{v['k_sd']}sd",
                   0.45 + 0.25 * _clamp(stretch - v["k_sd"]) + 0.2 * max(0, ms.dom_imb))
            elif p.h > hi and b.c < hi and b.c < b.o:
                mk("vwap", -1, max(p.h, b.h) + v["sl_atr"] * atr, f"reject VWAP+{v['k_sd']}sd",
                   0.45 + 0.25 * _clamp(stretch - v["k_sd"]) + 0.2 * max(0, -ms.dom_imb))

        # C) Asian range liquidity sweep + reclaim
        s = sc["sweep"]
        if s["enabled"] and ms.asia_hi is not None and ms.session in ("london", "ny_overlap"):
            buf = s["buffer_atr"] * atr
            rng = (b.h - b.l) or 1e-9
            if b.l < ms.asia_lo - buf and b.c > ms.asia_lo and ("sweep", dk, 1) not in self.fired:
                self.fired.add(("sweep", dk, 1))
                mk("sweep", 1, b.l - s["sl_atr"] * atr, "swept Asia low, reclaimed",
                   0.5 + 0.3 * (b.c - b.l) / rng + 0.15 * max(0, ms.dom_imb))
            if b.h > ms.asia_hi + buf and b.c < ms.asia_hi and ("sweep", dk, -1) not in self.fired:
                self.fired.add(("sweep", dk, -1))
                mk("sweep", -1, b.h + s["sl_atr"] * atr, "swept Asia high, rejected",
                   0.5 + 0.3 * (b.h - b.c) / rng + 0.15 * max(0, -ms.dom_imb))
        return out


# --------------------------------------------------------------------------- [4]
class Arbiter:
    name = "arbiter"

    def __init__(self, cfg):
        self.cfg = cfg

    def decide(self, signals, ms, regime):
        if not signals:
            return None, "no signals"
        if len({s.side for s in signals}) > 1:
            return None, "conflict: long & short signals -> stand aside"
        a, w = self.cfg["arbiter"], self.cfg["signals"]
        best, best_score, best_rr, why = None, -1, 0, ""
        for s in signals:
            risk, reward = abs(s.entry - s.sl), abs(s.tp - s.entry)
            rr = (reward - ms.spread) / (risk + ms.spread)
            score = s.confidence * w[s.model]["weight"] + (a["bias_bonus"] if s.side == regime.bias else 0)
            if rr < a["min_rr"]:
                why = f"{s.model}: net R:R {rr:.2f} < {a['min_rr']}"
                continue
            if score > best_score:
                best, best_score, best_rr = s, score, rr
        if best is None:
            return None, why
        if best_score < a["min_score"]:
            return None, f"{best.model}: score {best_score:.2f} < {a['min_score']}"
        return TradeIntent(best, round(best_score, 3), round(best_rr, 2), len(signals)), "selected"


# --------------------------------------------------------------------------- [5]
class RiskAgent:
    """Deterministic and non-negotiable. The Learning agent can never edit these limits."""
    name = "risk"

    def __init__(self, cfg):
        self.cfg = cfg
        self.day = None
        self.day_R = 0.0
        self.trades_today = 0
        self.consec_losses = 0
        self.lockout_until = 0.0
        self.cum_R = 0.0
        self.peak_R = 0.0
        self.frozen = False
        self.day_locked = False

    def snapshot(self):
        return dict(self.__dict__, cfg=None)

    def restore(self, s):
        cfg = self.cfg
        self.__dict__.update(s)
        self.cfg = cfg

    def roll_day(self, ts):
        dk = day_key(ts)
        if dk != self.day:
            self.day, self.day_R, self.trades_today, self.day_locked = dk, 0.0, 0, False
            if self.frozen:                      # new day: resume on the rolled-back config
                self.frozen, self.peak_R = False, self.cum_R

    def on_trade_closed(self, R, ts):
        r = self.cfg["risk"]
        self.day_R += R
        self.cum_R += R
        self.peak_R = max(self.peak_R, self.cum_R)
        self.consec_losses = self.consec_losses + 1 if R < 0 else 0
        events = []
        if self.consec_losses >= r["consec_loss_lockout"]:
            self.lockout_until = ts + r["lockout_min"] * 60
            self.consec_losses = 0
            events.append(("warn", f"{r['consec_loss_lockout']} losses in a row -> {r['lockout_min']}m lockout"))
        if self.day_R <= r["daily_loss_R"] and not self.day_locked:
            self.day_locked = True
            events.append(("crit", f"daily loss cap {self.day_R:.2f}R hit -> done for the day"))
        if self.cum_R - self.peak_R <= -r["freeze_dd_R"] and not self.frozen:
            self.frozen = True
            events.append(("crit", f"drawdown {self.cum_R - self.peak_R:.1f}R from peak -> FREEZE + rollback"))
        return events

    def check(self, intent, ms, regime, equity, open_positions, halted):
        r = self.cfg["risk"]
        s = intent.signal
        if halted:
            return Veto("supervisor HALT active")
        if self.frozen:
            return Veto("strategy frozen (drawdown)")
        if self.day_locked:
            return Veto(f"daily loss cap ({self.day_R:.2f}R)")
        if ms.ts < self.lockout_until:
            return Veto(f"loss-streak lockout {int((self.lockout_until - ms.ts) / 60)}m left")
        if self.trades_today >= r["max_trades_day"]:
            return Veto(f"max trades/day {r['max_trades_day']}")
        if open_positions >= r["max_positions"]:
            return Veto("position already open")
        if not ms.feed_ok:
            return Veto(f"feed not ok: {ms.feed_reason}")
        sl_dist = abs(s.entry - s.sl)
        if ms.spread > r["max_spread_frac_sl"] * sl_dist:
            return Veto(f"spread {ms.spread:.2f} > {r['max_spread_frac_sl']:.0%} of SL {sl_dist:.2f}")
        risk_usd = equity * r["risk_pct"] / 100 * regime.size_mult
        if risk_usd <= 0:
            return Veto("size multiplier is 0")
        per_lot = sl_dist * self.cfg["contract_oz"]
        lots = math.floor(risk_usd / per_lot / r["lot_step"]) * r["lot_step"]
        if lots < r["min_lot"]:
            if r["min_lot"] * per_lot > 1.5 * risk_usd:
                return Veto(f"min lot risks ${r['min_lot'] * per_lot:.0f} > 1.5x budget ${risk_usd:.0f}")
            lots = r["min_lot"]
        lots = round(min(lots, r["max_lot"]), 2)
        self.trades_today += 1
        return ApprovedOrder(s.side, lots, s.entry, s.sl, s.tp, s.model, round(lots * per_lot, 2),
                             features={"model": s.model, "regime": regime.tag, "session": ms.session,
                                       "spread": ms.spread, "atr": round(ms.atr, 3), "conf": s.confidence,
                                       "score": intent.score, "rr_net": intent.rr_net, "setup": s.reason,
                                       "size_mult": regime.size_mult, "regime_src": regime.source})


# --------------------------------------------------------------------------- [6]
class ExecutionAgent:
    name = "execution"

    def __init__(self, cfg):
        self.cfg = cfg

    def execute(self, order, broker, log, alert):
        e = self.cfg["execution"]
        attempts = 1 + e["retries"]
        fill = None
        for i in range(attempts):
            t = broker.tick
            ref = t.ask if order.side > 0 else t.bid
            try:
                fill = broker.market_order(order.side, order.lots, order.sl, order.tp, ref, e["max_slippage"])
                break
            except OrderRejected as ex:
                log(f"reject #{i + 1}: {ex}" + (" -> retry with fresh quote" if i + 1 < attempts else " -> cancel"))
            except BrokerError as ex:
                log(f"broker error: {ex} -> cancel")
                return None
        if fill is None:
            alert("warn", "order cancelled after retries")
            return None
        if fill.latency_ms > e["fill_timeout_ms"]:
            alert("warn", f"slow fill {fill.latency_ms:.0f}ms")
        if fill.sl is None or broker.positions.get(fill.pos_id, {}).get("sl") is None:
            # Policy: never hold a naked position, not even for one tick.
            try:
                broker.close(fill.pos_id, reason="naked fill -> flatten")
            except Exception as ex:
                alert("crit", f"FLATTEN FAILED on naked fill: {ex}")
            alert("crit", "fill arrived without SL -> flattened immediately")
            return None
        return fill


# --------------------------------------------------------------------------- [7]
class PositionManager:
    name = "position"

    def __init__(self, cfg):
        self.cfg = cfg
        self.book = {}

    def snapshot(self):
        return {"book": self.book}

    def restore(self, s):
        self.book = s["book"]

    def track(self, fill, order):
        self.book[fill.pos_id] = dict(
            id=fill.pos_id, side=fill.side, entry=fill.price, sl0=order.sl, sl=order.sl, tp=order.tp,
            risk_usd=abs(fill.price - order.sl) * fill.lots * self.cfg["contract_oz"],
            risk_px=abs(fill.price - order.sl), lots0=fill.lots, open_ts=fill.ts, be=False, partial=False,
            mfe=0.0, mae=0.0, pnl=0.0, slippage=fill.slippage, latency=fill.latency_ms, model=order.model,
            features=order.features, exits=[])

    def on_tick(self, ms, regime, broker, log):
        pc = self.cfg["position"]
        for pid, p in list(self.book.items()):
            bp = broker.positions.get(pid)
            if bp is None:
                continue
            side = p["side"]
            px = ms.bid if side > 0 else ms.ask
            R = side * (px - p["entry"]) / p["risk_px"]
            p["mfe"], p["mae"] = max(p["mfe"], R), min(p["mae"], R)
            try:
                if not p["be"] and R >= pc["be_R"]:
                    broker.modify(pid, sl=p["entry"] + side * 0.05)
                    p["be"], p["sl"] = True, p["entry"] + side * 0.05
                    log(f"#{pid} +{R:.2f}R -> stop to breakeven")
                if not p["partial"] and R >= pc["partial_R"]:
                    lots = round(math.floor(bp["lots"] * pc["partial_frac"] * 100) / 100, 2)
                    if lots >= 0.01 and bp["lots"] - lots >= 0.01:
                        broker.close(pid, lots, reason=f"partial {pc['partial_frac']:.0%} @1R")
                        log(f"#{pid} partial close {lots} lots")
                    p["partial"] = True
                if p["partial"] and ms.atr > 0:
                    new_sl = px - side * pc["trail_atr"] * ms.atr
                    if side * (new_sl - p["sl"]) > 0.02:
                        broker.modify(pid, sl=new_sl)
                        p["sl"] = new_sl
                age = (ms.ts - p["open_ts"]) / 60
                if age >= pc["time_stop_min"] and R < pc["time_stop_min_R"]:
                    broker.close(pid, reason=f"time stop {pc['time_stop_min']}m")
                elif regime and regime.next_event and regime.next_event.endswith((" in 0m", " in 1m", " in 2m")):
                    broker.close(pid, reason="news imminent -> flat")
                elif regime and regime.tag == "trend" and regime.bias == -side and R < 0.5:
                    broker.close(pid, reason="regime flipped against position")
            except BrokerError as ex:
                log(f"#{pid} manage failed: {ex} (server-side SL still protects)")

    def on_exit(self, ex):
        """Returns a finished trade record once the position is fully closed."""
        p = self.book.get(ex.pos_id)
        if p is None:
            return None
        p["pnl"] += ex.pnl
        p["exits"].append({"ts": ex.ts, "price": ex.price, "lots": ex.lots, "reason": ex.reason})
        closed_lots = sum(e["lots"] for e in p["exits"])
        if closed_lots + 1e-9 < p["lots0"]:
            return None
        del self.book[ex.pos_id]
        return dict(id=p["id"], model=p["model"], side=p["side"], entry=p["entry"], sl=p["sl0"], tp=p["tp"],
                    lots=p["lots0"], open_ts=p["open_ts"], close_ts=ex.ts, exit=ex.price, reason=ex.reason,
                    pnl=round(p["pnl"], 2), R=round(p["pnl"] / p["risk_usd"], 3) if p["risk_usd"] else 0.0,
                    mfe=round(p["mfe"], 2), mae=round(p["mae"], 2), slippage=p["slippage"],
                    latency=p["latency"], **{k: v for k, v in p["features"].items() if k != "model"})
