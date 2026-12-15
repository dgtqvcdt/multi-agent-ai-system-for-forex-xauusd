"""Runner: drives the clock and owns the self-improvement lifecycle around the live engine.

nightly learning -> challenger -> shadow engine on the same ticks -> promote/drop
live CUSUM drift -> disable model | post-promotion decay -> rollback | DD freeze -> rollback
"""
from __future__ import annotations
import copy
import os
import threading
import time
from collections import deque

from .clock import fmt, minute_of_day
from .config import ConfigStore
from .engine import Engine, AGENTS
from .learning import LearningAgent, Cusum, stats, breakdown
from .sim import SyntheticFeed, PaperBroker

FAULTS = ["feed_stale", "spread_blowout", "news_shock", "order_reject", "sl_attach_fail",
          "broker_disconnect", "agent_crash", "llm_timeout"]


class Runner:
    def __init__(self, seed=1, speed=60, root="runs", auto_learn=True, fresh=False, feed=None, broker_factory=None):
        self.root = root
        if fresh and os.path.isdir(root):
            import shutil
            shutil.rmtree(root)
        self.store = ConfigStore(os.path.join(root, "configs"))
        self.seed = seed
        self.speed = speed
        self.paused = False
        self.auto_learn = auto_learn
        self.lock = threading.RLock()
        self.live = feed is not None
        self.feed = feed or SyntheticFeed(seed=seed)
        cfg = self.store.champion()
        self.broker = broker_factory(cfg) if broker_factory else PaperBroker(cfg, seed)
        self.engine = Engine(cfg, self.broker, lambda: self.feed.calendar,
                             journal_path=os.path.join(root, "journal.jsonl"), live_alerts=True)
        self.engine.on_trade.append(self._on_trade)
        self.engine.on_day_end.append(self._on_day_end)
        self.learner = LearningAgent(self.store)
        self.learn_log = deque(maxlen=40)
        self.learning_busy = False
        self.cusum = Cusum(cfg["learning"]["cusum_k"], cfg["learning"]["cusum_h"])
        self.equity_curve = deque(maxlen=400)
        self.promo = None            # {"version", "trade_idx"} after a promotion
        self.shadow = None
        self.shadow_meta = None
        self._start_shadow()
        self.engine.sup.mark("supervisor", "ok", "system up")
        self.engine.sup.mark("learning", "idle", "waiting for end of day")

    # ------------------------------------------------------------------ clock
    def step(self, n):
        with self.lock:
            for _ in range(n):
                t = self.feed.next()
                if t is None:
                    self.engine.on_gap(self.feed.ts)
                    if self.shadow:
                        self.shadow.on_gap(self.feed.ts)
                    continue
                if self.live:
                    self._record(t)
                self.engine.on_tick(t)
                if self.shadow:
                    self.shadow.on_tick(t)

    def _record(self, t):
        """Live mode: persist every tick so learning can replay real market days."""
        day = time.strftime("%Y-%m-%d", time.gmtime(t.ts))
        if getattr(self, "_rec_day", None) != day:
            if getattr(self, "_rec_f", None):
                self._rec_f.close()
            os.makedirs(os.path.join(self.root, "ticks"), exist_ok=True)
            self._rec_f = open(os.path.join(self.root, "ticks", day + ".csv"), "a", buffering=1)
            self._rec_day = day
        self._rec_f.write(f"{t.ts:.0f},{t.bid},{t.ask},{t.dxy},{t.dom_imb:.3f}\n")

    def loop(self):
        while True:
            if self.paused:
                time.sleep(0.05)
                continue
            if self.live:                 # real feed paces itself at 1 Hz
                self.step(1)
                continue
            self.step(max(1, int(self.speed * 0.05)))
            time.sleep(0.05)

    # ------------------------------------------------------------------ learning lifecycle
    def _log(self, msg):
        self.learn_log.appendleft({"ts": self.engine.now, "msg": msg})
        self.engine.trace("learning", msg)
        self.engine.sup.mark("learning", "ok" if not self.learning_busy else "warn", msg[:110])

    def _on_trade(self, tr):
        self.equity_curve.append(round(self.broker.equity, 2))
        eng = self.engine
        if self.cusum.update(tr["model"], tr["R"]):
            cfg = copy.deepcopy(self.store.champion())
            cfg["signals"][tr["model"]]["weight"] = 0.0
            cfg = self.store.commit(cfg, f"drift: CUSUM alarm on {tr['model']} -> weight 0")
            self._apply(cfg)
            eng.sup.alert("crit", f"edge drift on '{tr['model']}' -> model disabled (v{cfg['version']})")
        if eng.risk.frozen and not getattr(self, "_froze_handled", False):
            self._froze_handled = True
            cfg = self.store.rollback("drawdown freeze")
            if cfg:
                self._apply(cfg)
                eng.sup.alert("crit", f"rolled back to v{cfg['version']} after drawdown freeze")
        if not eng.risk.frozen:
            self._froze_handled = False
        if self.promo:
            lc = self.store.champion()["learning"]
            since = eng.journal.trades[self.promo["trade_idx"]:]
            if len(since) >= lc["decay_trades"]:
                if stats(since)["avgR"] < 0:
                    cfg = self.store.rollback(f"post-promotion decay ({stats(since)['avgR']:+.2f}R/trade)")
                    if cfg:
                        self._apply(cfg)
                        eng.sup.alert("crit", f"promoted config decayed -> rolled back (v{cfg['version']})")
                self.promo = None

    def _apply(self, cfg):
        mode = self.engine.cfg["regime"]["llm"].get("mode")
        cfg["regime"]["llm"]["mode"] = mode
        self.engine.apply_config(cfg)

    def _start_shadow(self):
        ch = self.store.challenger()
        if not ch:
            self.shadow = self.shadow_meta = None
            return
        ch["regime"]["llm"]["mode"] = "mock"
        sb = PaperBroker(ch, self.seed + 77)
        self.shadow = Engine(ch, sb, lambda: self.feed.calendar, name="shadow", trace_on=False)
        self.shadow_meta = {"start_trade": len(self.engine.journal.trades), "days": 0, "note": ch.get("note", "")}
        self._log(f"shadow started for challenger: {ch.get('note', '')}")

    def _on_day_end(self, day):
        if self.shadow:
            self.shadow_meta["days"] += 1
            lc = self.store.champion()["learning"]
            if self.shadow_meta["days"] >= lc["shadow_days"]:
                live = self.engine.journal.trades[self.shadow_meta["start_trade"]:]
                sh = self.shadow.journal.trades
                sl, ss = stats(live), stats(sh)
                if ss["n"] >= 3 and ss["avgR"] > sl["avgR"] and ss["maxDD"] >= sl["maxDD"] - 1:
                    cfg = self.store.promote_challenger()
                    self._apply(cfg)
                    self.promo = {"version": cfg["version"], "trade_idx": len(self.engine.journal.trades)}
                    self.engine.sup.alert("info", f"PROMOTED challenger -> v{cfg['version']} ({cfg['note']})")
                    self._log(f"shadow {ss['avgR']:+.2f}R vs live {sl['avgR']:+.2f}R -> promoted v{cfg['version']}")
                else:
                    self.store.drop_challenger()
                    self._log(f"shadow {ss['avgR']:+.2f}R ({ss['n']}) vs live {sl['avgR']:+.2f}R -> challenger dropped")
                self.shadow = self.shadow_meta = None
        if self.auto_learn and not self.shadow:
            self.learn_now()

    def learn_now(self):
        if self.learning_busy:
            return False
        self.learning_busy = True
        recent = list(self.engine.journal.trades[-200:])
        self.engine.sup.mark("learning", "warn", "nightly cycle running (backtests in worker processes)")

        def job():
            try:
                rep = self.learner.cycle(recent, seed=int(self.engine.now) % 100000, progress=self._log)
                with self.lock:
                    if self.store.challenger() and not self.shadow:
                        self._start_shadow()
            except Exception as ex:
                self._log(f"learning cycle failed: {ex!r} -> champion unchanged")
            finally:
                self.learning_busy = False
                self.engine.sup.mark("learning", "ok", "cycle complete")
        threading.Thread(target=job, daemon=True).start()
        return True

    # ------------------------------------------------------------------ operator commands
    def command(self, cmd, arg=None):
        e = self.engine
        with self.lock:
            if cmd == "pause":
                self.paused = not self.paused
            elif cmd == "speed":
                self.speed = max(1, min(5000, float(arg)))
            elif cmd == "kill":
                e.sup.halt("KILL SWITCH (operator)", flatten=True, auto_resume_min=None)
            elif cmd == "resume":
                e.sup.resume()
            elif cmd == "flatten":
                e.flatten("operator")
            elif cmd == "fault" and arg in FAULTS:
                if arg in ("feed_stale", "spread_blowout", "news_shock"):
                    self.feed.inject(arg)
                elif arg in ("order_reject", "sl_attach_fail", "broker_disconnect"):
                    self.broker.inject(arg)
                e.inject(arg)
            elif cmd == "learn":
                return {"ok": self.learn_now()}
            elif cmd == "auto_learn":
                self.auto_learn = not self.auto_learn
            elif cmd == "llm_mode" and arg in ("off", "mock", "claude"):
                from .agents.regime import llm_available
                if arg == "claude" and not llm_available():
                    e.sup.alert("warn", "claude mode needs `pip install anthropic` + ANTHROPIC_API_KEY")
                else:
                    e.cfg["regime"]["llm"]["mode"] = arg
                    e.regime_agent.llm_last_ok = None if arg == "claude" else e.regime_agent.llm_last_ok
            elif cmd == "rollback":
                cfg = self.store.rollback("operator")
                if cfg:
                    self._apply(cfg)
            else:
                return {"ok": False, "error": f"unknown command {cmd}"}
        return {"ok": True}

    # ------------------------------------------------------------------ dashboard state
    def state(self):
        with self.lock:
            e, ms, b = self.engine, self.engine.last_ms, self.broker
            bars = list(e.data.bars)[-120:]
            if e.data.cur:
                bars = bars + [e.data.cur]
            t0 = bars[0].ts if bars else 0
            pos = []
            for pid, p in b.positions.items():
                bk = e.position.book.get(pid, {})
                pos.append({"id": pid, "side": p["side"], "lots": p["lots"], "price": p["price"], "sl": p["sl"],
                            "tp": p["tp"], "upnl": round(b._upnl(p), 2), "model": bk.get("model", "?"),
                            "R": round(p["side"] * ((ms.bid if p["side"] > 0 else ms.ask) - p["price"]) /
                                       bk["risk_px"], 2) if bk and ms else 0, "be": bk.get("be"), "partial": bk.get("partial")})
            r = e.risk
            trades = e.journal.trades
            cfg = e.cfg
            sh = None
            if self.shadow:
                sh = {"note": self.shadow_meta["note"], "days": self.shadow_meta["days"],
                      "need": cfg["learning"]["shadow_days"], "stats": stats(self.shadow.journal.trades),
                      "live": stats(trades[self.shadow_meta["start_trade"]:])}
            rep = self.learner.last_report
            upcoming = [{"ts": ts, "name": n, "in_min": round((ts - e.now) / 60)} for ts, n in self.feed.calendar
                        if ts >= e.now - 300][:4]
            return {
                "clock": fmt(e.now) if e.now else "-", "now": e.now, "paused": self.paused, "speed": self.speed,
                "minute": minute_of_day(e.now) if e.now else 0,
                "market": None if not ms else {"bid": ms.bid, "ask": ms.ask, "spread": ms.spread, "atr": round(ms.atr, 3),
                                               "vwap": round(ms.vwap, 2), "sd": round(ms.vwap_sd, 2), "session": ms.session,
                                               "feed_ok": ms.feed_ok, "feed_reason": ms.feed_reason, "dom": round(ms.dom_imb, 2),
                                               "dxy": ms.dxy, "asia": [ms.asia_hi, ms.asia_lo], "or": [ms.or_hi, ms.or_lo]},
                "bars": [[x.ts, round(x.o, 2), round(x.h, 2), round(x.l, 2), round(x.c, 2), round(x.vwap or 0, 2)] for x in bars],
                "markers": [m for m in e.markers if m["ts"] >= t0],
                "positions": pos,
                "regime": vars(e.regime),
                "agents": [{"name": a, **e.sup.status[a]} for a in AGENTS],
                "msgs": list(e.msgs)[:45],
                "alerts": list(e.sup.alerts)[:25],
                "risk": {"equity": round(b.equity, 2), "balance": round(b.balance, 2), "day_R": round(r.day_R, 2),
                         "trades_today": r.trades_today, "max_trades": cfg["risk"]["max_trades_day"],
                         "daily_cap": cfg["risk"]["daily_loss_R"], "consec": r.consec_losses,
                         "lockout_min": max(0, round((r.lockout_until - e.now) / 60)), "cum_R": round(r.cum_R, 2),
                         "dd_R": round(r.cum_R - r.peak_R, 2), "freeze_dd": cfg["risk"]["freeze_dd_R"],
                         "frozen": r.frozen, "day_locked": r.day_locked, "halted": e.sup.halted,
                         "halt_reason": e.sup.halt_reason, "connected": b.connected()},
                "trades": list(reversed(trades[-30:])),
                "stats": stats(trades), "by_model": breakdown(trades, "model"),
                "equity_curve": [cfg["account"]["equity"]] + list(self.equity_curve),
                "config": {"version": cfg["version"], "note": cfg.get("note", ""), "llm_mode": cfg["regime"]["llm"]["mode"],
                           "weights": {k: v["weight"] for k, v in cfg["signals"].items()},
                           "params": {"orb.sl_atr": cfg["signals"]["orb"]["sl_atr"], "orb.tp_r": cfg["signals"]["orb"]["tp_r"],
                                      "vwap.k_sd": cfg["signals"]["vwap"]["k_sd"], "vwap.tp_r": cfg["signals"]["vwap"]["tp_r"],
                                      "sweep.sl_atr": cfg["signals"]["sweep"]["sl_atr"], "sweep.tp_r": cfg["signals"]["sweep"]["tp_r"],
                                      "time_stop": cfg["position"]["time_stop_min"], "trail_atr": cfg["position"]["trail_atr"]},
                           "versions": self.store.versions()[-8:]},
                "learning": {"busy": self.learning_busy, "auto": self.auto_learn, "log": list(self.learn_log)[:14],
                             "verdict": rep.get("verdict") if rep else None, "gates": rep.get("gates") if rep else None,
                             "oos": [rep.get("oos_champion"), rep.get("oos_challenger")] if rep else None,
                             "p": rep.get("p_value") if rep else None, "shadow": sh,
                             "notes": rep["diagnosis"]["notes"] if rep else []},
                "calendar": upcoming,
                "faults": FAULTS,
            }
