"""Engine = the pipeline + [0] Supervisor + [8] Journal.

data -> regime -> signals -> arbiter -> risk -> execution -> position manager
Every agent call goes through Supervisor.call(): crashes are caught, the agent is
restarted from its last snapshot, and repeated failures HALT + FLATTEN the system.
"""
from __future__ import annotations
import json
import os
import threading
import urllib.request
from collections import deque

from .clock import day_key, fmt
from .messages import ApprovedOrder, Veto, Regime, as_dict
from .agents.data import MarketDataAgent
from .agents.regime import RegimeAgent, llm_available
from .agents.trading import SignalAgent, Arbiter, RiskAgent, ExecutionAgent, PositionManager

AGENTS = ["supervisor", "data", "regime", "signals", "arbiter", "risk", "execution", "position", "journal", "learning"]


class Supervisor:
    def __init__(self, engine):
        self.e = engine
        self.fail_ts = {}
        self.halted = False
        self.halt_reason = ""
        self.status = {a: {"state": "idle", "msg": "", "ts": 0, "n": 0} for a in AGENTS}
        self.alerts = deque(maxlen=60)
        self.last_data_ts = None

    def mark(self, agent, state, msg, ts=None):
        s = self.status[agent]
        s["state"], s["msg"], s["ts"] = state, msg, ts if ts is not None else self.e.now
        s["n"] += 1

    def alert(self, level, msg):
        a = {"ts": self.e.now, "level": level, "msg": msg}
        self.alerts.appendleft(a)
        self.e.trace("supervisor", f"[{level.upper()}] {msg}", level)
        hook = os.environ.get("XAU_ALERT_WEBHOOK")
        if hook and self.e.live_alerts and level == "crit":
            threading.Thread(target=_post, args=(hook, f"XAUUSD bot: {msg}"), daemon=True).start()

    def call(self, name, fn, *args):
        try:
            return fn(*args)
        except Exception as ex:
            now = self.e.now
            w = self.e.cfg["supervisor"]["failure_window_min"] * 60
            q = [t for t in self.fail_ts.get(name, []) if now - t < w] + [now]
            self.fail_ts[name] = q
            self.mark(name, "fail", f"crashed: {ex!r}"[:120])
            if len(q) >= self.e.cfg["supervisor"]["max_failures"]:
                self.halt(f"{name} failed {len(q)}x in {w // 60}m", flatten=True)
            else:
                self.alert("warn", f"{name} crashed ({ex}) -> restarting from snapshot")
                self.e.restart(name)
            return None

    def heartbeat(self, ts):
        hb = self.e.cfg["supervisor"]["heartbeat_s"]
        if self.last_data_ts is not None and ts - self.last_data_ts > hb:
            if self.status["data"]["state"] != "fail":
                self.mark("data", "fail", f"no ticks for {ts - self.last_data_ts:.0f}s - entries blocked", ts)
                self.alert("warn", "feed heartbeat lost -> no new entries; broker SL protects open trades")
            return False
        return True

    def halt(self, reason, flatten=True, auto_resume_min=30):
        """auto_resume_min=None means only the operator can resume (kill switch)."""
        self.halted, self.halt_reason = True, reason
        self.halt_until = self.e.now + auto_resume_min * 60 if auto_resume_min else None
        self.mark("supervisor", "fail", f"HALT: {reason}")
        self.alert("crit", f"HALT: {reason}" + (" -> flattening" if flatten else ""))
        if flatten:
            self.e.flatten("halt")

    def maybe_auto_resume(self):
        if self.halted and getattr(self, "halt_until", None) and self.e.now >= self.halt_until:
            self.resume("auto-resume after cooldown; agents healthy")

    def resume(self, why="resumed by operator"):
        self.halted, self.halt_reason = False, ""
        self.fail_ts.clear()
        self.mark("supervisor", "ok", "resumed")
        self.alert("info", why)


def _post(url, text):
    try:
        req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


class Journal:
    name = "journal"

    def __init__(self, path=None):
        self.trades = []
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def record(self, trade):
        self.trades.append(trade)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(trade) + "\n")


class Engine:
    def __init__(self, cfg, broker, calendar_fn, name="live", journal_path=None, live_alerts=False, trace_on=True):
        self.cfg = cfg
        self.broker = broker
        self.calendar_fn = calendar_fn
        self.name = name
        self.live_alerts = live_alerts
        self.trace_on = trace_on
        self.now = 0.0
        self.msgs = deque(maxlen=80)
        self.sup = Supervisor(self)
        self.journal = Journal(journal_path)
        self.regime = Regime("warmup", False, 0, 0.0, "warming up")
        self.last_ms = None
        self.last_decision = ""
        self.markers = deque(maxlen=60)
        self.on_trade = []            # callbacks(trade)
        self.on_day_end = []          # callbacks(day_key)
        self.day = None
        self.llm_fault_until = 0
        mode = cfg["regime"]["llm"].get("mode", "off")
        if mode == "claude" and not llm_available():
            cfg["regime"]["llm"]["mode"] = "mock"
            self.sup.alert("warn", "LLM mode 'claude' needs `pip install anthropic` + ANTHROPIC_API_KEY -> using mock")
        self._build()

    # ---- agent lifecycle ----------------------------------------------------
    def _build(self):
        self.data = MarketDataAgent(self.cfg)
        self.regime_agent = RegimeAgent(self.cfg, self.calendar_fn)
        self.signals = SignalAgent(self.cfg)
        self.arbiter = Arbiter(self.cfg)
        self.risk = RiskAgent(self.cfg)
        self.execution = ExecutionAgent(self.cfg)
        self.position = PositionManager(self.cfg)

    def _agent(self, name):
        return {"data": self.data, "regime": self.regime_agent, "signals": self.signals, "arbiter": self.arbiter,
                "risk": self.risk, "execution": self.execution, "position": self.position}[name]

    def restart(self, name):
        old = self._agent(name)
        new = type(old)(self.cfg) if name != "regime" else RegimeAgent(self.cfg, self.calendar_fn)
        if hasattr(old, "snapshot"):
            new.restore(old.snapshot())
        attr = {"regime": "regime_agent"}.get(name, name)
        setattr(self, attr, new)
        self.sup.mark(name, "warn", "restarted from snapshot")

    def apply_config(self, cfg):
        self.cfg = cfg
        for n in ("data", "regime", "signals", "arbiter", "risk", "execution", "position"):
            self._agent(n).cfg = cfg

    def trace(self, agent, text, level="info"):
        if self.trace_on:
            self.msgs.appendleft({"ts": self.now, "agent": agent, "text": text, "level": level})

    # ---- operator / supervisor actions ---------------------------------------
    def flatten(self, why):
        for pid in list(self.broker.positions):
            try:
                self.broker.close(pid, reason=f"flatten: {why}")
            except Exception as ex:
                self.sup.alert("crit", f"flatten #{pid} failed: {ex} (retry next tick)")
        self._drain()

    def inject(self, kind):
        if kind == "agent_crash":
            self.signals.crash_next = True
        elif kind == "llm_timeout":
            self.llm_fault_until = self.now + 30 * 60
        self.trace("supervisor", f"fault injected: {kind}", "warn")

    # ---- the tick loop -------------------------------------------------------
    def on_gap(self, ts):
        """Called for seconds where the feed delivered nothing."""
        self.now = ts
        self.sup.heartbeat(ts)

    def on_tick(self, t):
        self.now = t.ts
        self.broker.on_tick(t)
        self._drain()
        if self.sup.last_data_ts is not None and t.ts - self.sup.last_data_ts > self.cfg["supervisor"]["heartbeat_s"]:
            self.sup.mark("data", "ok", "feed restored")
            self.sup.alert("info", "feed restored")
            self._reconcile()
        self.sup.last_data_ts = t.ts
        if not self.broker.connected():
            if self.sup.status["execution"]["state"] != "warn":
                self.sup.mark("execution", "warn", "broker disconnected - server SL/TP protecting")
                self.sup.alert("warn", "broker disconnected")
            self._was_dc = True
        elif getattr(self, "_was_dc", False):
            self._was_dc = False
            self.sup.mark("execution", "ok", "reconnected")
            self._reconcile()

        ms = self.sup.call("data", self.data.on_tick, t)
        if ms is None:
            return
        self.last_ms = ms
        dk = day_key(t.ts)
        if dk != self.day:
            if self.day is not None:
                for cb in self.on_day_end:
                    cb(self.day)
            self.day = dk
        self.risk.roll_day(t.ts)
        self.sup.maybe_auto_resume()
        self.sup.call("position", self.position.on_tick, ms, self.regime, self.broker,
                      lambda m: self._log("position", m))
        self._drain()
        if not ms.bar_closed:
            return
        self.sup.mark("data", "ok" if ms.feed_ok else "warn",
                      f"{ms.mid:.2f} spr {ms.spread:.2f} ATR {ms.atr:.2f} | {ms.feed_reason}")

        # regime (LLM fault simulated by flag)
        self.regime_agent.llm_fault = self.now < self.llm_fault_until
        reg = self.sup.call("regime", self.regime_agent.on_bar, ms, self.data.bars)
        if reg is None:
            reg = Regime(self.regime.tag, False, 0, 0.0, "regime agent failed -> blocked", "fallback")
        self.regime = reg
        self.sup.mark("regime", "ok" if reg.allowed else "warn",
                      f"{reg.tag} {'ALLOW' if reg.allowed else 'BLOCK'} x{reg.size_mult} [{reg.source}] {reg.reason}")
        if self.sup.halted:
            return
        sigs = self.sup.call("signals", self.signals.on_bar, ms, self.data.bars, reg) or []
        if sigs:
            self.sup.mark("signals", "ok", "; ".join(f"{s.model} {'L' if s.side > 0 else 'S'} c={s.confidence}" for s in sigs))
            for s in sigs:
                self._log("signals", f"{s.model} {'LONG' if s.side > 0 else 'SHORT'} {s.entry} SL {s.sl} TP {s.tp} "
                                     f"conf {s.confidence} - {s.reason}")
        else:
            self.sup.mark("signals", "idle", "no setup" if reg.allowed else "standing down (regime)")
        intent, why = self.arbiter.decide(sigs, ms, reg)
        if not sigs:
            return
        self.sup.mark("arbiter", "ok" if intent else "warn", why if not intent else
                      f"{intent.signal.model} score {intent.score} netRR {intent.rr_net}")
        self._log("arbiter", why if not intent else f"-> TradeIntent {intent.signal.model} score {intent.score}")
        if not intent:
            return
        dec = self.sup.call("risk", self.risk.check, intent, ms, reg, self.broker.equity,
                            len(self.broker.positions), self.sup.halted)
        if isinstance(dec, Veto) or dec is None:
            msg = dec.reason if dec else "risk agent error -> veto"
            self.sup.mark("risk", "warn", "VETO " + msg)
            self._log("risk", "VETO: " + msg, "warn")
            return
        self.sup.mark("risk", "ok", f"approved {dec.lots} lots, risk ${dec.risk_usd}")
        self._log("risk", f"APPROVED {dec.lots} lots risking ${dec.risk_usd}")
        fill = self.sup.call("execution", self.execution.execute, dec, self.broker,
                             lambda m: self._log("execution", m, "warn"), self.sup.alert)
        if fill:
            self.position.track(fill, dec)
            self.markers.append({"ts": fill.ts, "price": fill.price, "side": fill.side, "kind": "entry"})
            self.sup.mark("execution", "ok", f"filled #{fill.pos_id} @ {fill.price} slip {fill.slippage} {fill.latency_ms:.0f}ms")
            self._log("execution", f"FILL #{fill.pos_id} {'BUY' if fill.side > 0 else 'SELL'} {fill.lots} @ {fill.price} "
                                   f"(slip {fill.slippage}, {fill.latency_ms:.0f}ms) SL {fill.sl} TP {fill.tp}")
        else:
            self.sup.mark("execution", "warn", "no fill")

    def _log(self, agent, text, level="info"):
        self.trace(agent, text, level)

    def _drain(self):
        for ex in self.broker.drain():
            self._log("position", f"#{ex.pos_id} exit {ex.lots} @ {ex.price} ({ex.reason}) pnl ${ex.pnl:+.2f}")
            trade = self.position.on_exit(ex)
            if trade:
                self.markers.append({"ts": ex.ts, "price": ex.price, "side": trade["side"], "kind": "exit",
                                     "win": trade["R"] > 0})
                self.journal.record(trade)
                self.sup.mark("journal", "ok", f"trade #{trade['id']} {trade['model']} {trade['R']:+.2f}R logged")
                self.sup.mark("position", "ok", f"#{trade['id']} closed {trade['R']:+.2f}R ({trade['reason']})")
                for level, msg in self.risk.on_trade_closed(trade["R"], ex.ts):
                    self.sup.alert(level, msg)
                for cb in self.on_trade:
                    cb(trade)

    def _reconcile(self):
        """Broker is the source of truth: drop/adopt positions so internal state matches."""
        bk, ours = set(self.broker.positions), set(self.position.book)
        for pid in ours - bk:
            self.sup.alert("warn", f"reconcile: #{pid} closed at broker while we were blind")
        for pid in bk - ours:
            self.sup.alert("crit", f"reconcile: unknown broker position #{pid} -> flatten")
            try:
                self.broker.close(pid, reason="reconcile: unknown")
            except Exception:
                pass
        self._drain()
        self.trace("supervisor", f"reconciled with broker: {len(bk)} open")
