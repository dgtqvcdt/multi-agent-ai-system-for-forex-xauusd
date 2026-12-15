"""[9] Learning agent: diagnose -> propose -> walk-forward validate -> shadow -> promote / rollback.

Guardrails: only whitelisted params, bounded, max +/-15 % per cycle, out-of-sample test,
minimum sample size, bootstrap significance, then live shadow before promotion.
"""
from __future__ import annotations
import copy
import glob
import os
import random
from collections import defaultdict

from .config import get_path, set_path
from .engine import Engine
from .sim import SyntheticFeed, PaperBroker, ReplayFeed


# ---------------------------------------------------------------- statistics
def stats(trades):
    n = len(trades)
    if not n:
        return {"n": 0, "win": 0, "avgR": 0, "totR": 0, "pf": 0, "maxDD": 0, "pnl": 0}
    Rs = [t["R"] for t in trades]
    wins = [r for r in Rs if r > 0]
    loss = -sum(r for r in Rs if r < 0)
    eq = peak = dd = 0.0
    for r in Rs:
        eq += r
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return {"n": n, "win": round(len(wins) / n, 3), "avgR": round(sum(Rs) / n, 3), "totR": round(sum(Rs), 2),
            "pf": round(sum(wins) / loss, 2) if loss else 99.0, "maxDD": round(dd, 2),
            "pnl": round(sum(t["pnl"] for t in trades), 2)}


def breakdown(trades, key):
    g = defaultdict(list)
    for t in trades:
        g[t.get(key, "?")].append(t)
    return {k: stats(v) for k, v in sorted(g.items())}


def bootstrap_p(a, b, n=2000, seed=0):
    """P(mean(a) - mean(b) <= 0) under resampling. Small = a is reliably better."""
    if not a or not b:
        return 1.0
    rng = random.Random(seed)
    worse = 0
    for _ in range(n):
        ma = sum(rng.choice(a) for _ in a) / len(a)
        mb = sum(rng.choice(b) for _ in b) / len(b)
        worse += ma - mb <= 0
    return worse / n


class Cusum:
    """One-sided CUSUM on trade R per model: flags a persistent drop in edge."""

    def __init__(self, k, h):
        self.k, self.h, self.s = k, h, defaultdict(float)

    def update(self, model, R):
        self.s[model] = max(0.0, self.s[model] - R - self.k)
        if self.s[model] > self.h:
            self.s[model] = 0.0
            return True
        return False


# ---------------------------------------------------------------- backtest
def backtest(cfg, seed, days, start_day="2026-12-07"):
    """seed=int -> synthetic market; seed=str -> path of a recorded tick file (real data)."""
    cfg = copy.deepcopy(cfg)
    if isinstance(seed, str):
        from .live_mt5 import load_calendar
        feed, days, seed = ReplayFeed(seed, load_calendar()), 1, abs(hash(seed)) % 10000
    else:
        feed = SyntheticFeed(seed=seed, start_day=start_day)
    broker = PaperBroker(cfg, seed)
    eng = Engine(cfg, broker, lambda: feed.calendar, name=f"bt{seed}", trace_on=False)
    while feed.days_done < days:
        t = feed.next()
        if t is None:
            eng.on_gap(feed.ts)
        else:
            eng.on_tick(t)
    eng.flatten("end of backtest")
    return eng.journal.trades, broker.equity


def _bt_job(args):
    return backtest(*args)[0]


_POOL = None


def run_many(cfg, seeds, days, parallel=True):
    """Backtests run in worker processes so learning never steals CPU from the live loop."""
    global _POOL
    jobs = [(cfg, s, days) for s in seeds]
    if parallel and len(jobs) > 1:
        try:
            if _POOL is None:
                from concurrent.futures import ProcessPoolExecutor
                _POOL = ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1))
            results = list(_POOL.map(_bt_job, jobs))
            return [t for r in results for t in r]
        except Exception:
            _POOL = None
    return [t for j in jobs for t in _bt_job(j)]


# ---------------------------------------------------------------- the agent
class LearningAgent:
    def __init__(self, store, log=print):
        self.store = store
        self.log = log
        self.last_report = None

    def diagnose(self, trades):
        rep = {"overall": stats(trades), "by_model": breakdown(trades, "model"),
               "by_session": breakdown(trades, "session"), "by_regime": breakdown(trades, "regime")}
        notes = []
        for k, s in rep["by_model"].items():
            if s["n"] >= 8 and s["avgR"] < -0.1:
                notes.append(f"{k}: losing ({s['avgR']:+.2f}R over {s['n']}) -> candidate weight cut")
            elif s["n"] >= 8 and s["avgR"] > 0.15:
                notes.append(f"{k}: strong ({s['avgR']:+.2f}R over {s['n']}) -> candidate weight raise")
        for k, s in rep["by_session"].items():
            if s["n"] >= 8 and s["avgR"] < -0.2:
                notes.append(f"session {k} bleeding {s['avgR']:+.2f}R")
        slip = [t["slippage"] for t in trades]
        if slip:
            notes.append(f"avg slippage ${sum(slip) / len(slip):.3f}")
        rep["notes"] = notes
        return rep

    def propose(self, champ, diag, rng):
        lc = champ["learning"]
        wl, step = lc["whitelist"], lc["max_step"]
        cands = []

        def bounded(path, factor):
            lo, hi = wl[path]
            old = get_path(champ, path)
            new = max(lo, min(hi, round(old * factor, 3)))
            if isinstance(old, int):
                new = int(round(new))
            return old, new

        wcfg, changes = copy.deepcopy(champ), []
        for m, s in diag["by_model"].items():
            p = f"signals.{m}.weight"
            if p in wl and s["n"] >= 8 and abs(s["avgR"]) > 0.1:
                old, new = bounded(p, 1 - step if s["avgR"] < 0 else 1 + step)
                if new != old:
                    set_path(wcfg, p, new)
                    changes.append(f"{p} {old}->{new}")
        if changes:
            cands.append((wcfg, ", ".join(changes)))
        params = [p for p in wl if not p.endswith("weight")]
        rng.shuffle(params)
        for p in params[: max(0, lc["candidates"] - len(cands))]:
            c = copy.deepcopy(champ)
            old, new = bounded(p, 1 + rng.choice([-1, 1]) * step)
            if new == old:
                continue
            set_path(c, p, new)
            cands.append((c, f"{p} {old}->{new}"))
        return cands

    def cycle(self, recent_trades, seed=None, progress=None):
        """One full nightly cycle. Returns a report; may write a challenger for shadowing."""
        champ = self.store.champion()
        lc = champ["learning"]
        rng = random.Random(seed)
        diag = self.diagnose(recent_trades)
        say = progress or self.log
        say(f"diagnosed {len(recent_trades)} trades: " + ("; ".join(diag["notes"]) or "nothing notable"))
        cands = self.propose(champ, diag, rng)
        rec = sorted(glob.glob(os.path.join("runs", "ticks", "*.csv")))[:-1]   # completed days only
        need = lc["train_days"] + lc["test_days"]
        if len(rec) >= need:      # real recorded data: train on older days, test on the most recent
            train, test = rec[-need:-lc["test_days"]], rec[-lc["test_days"]:]
            say(f"walk-forward on {len(train)}+{len(test)} recorded days of real ticks")
        else:
            base = 1000 + rng.randrange(10_000)
            train = [base + i for i in range(lc["train_days"])]
            test = [base + 500 + i for i in range(lc["test_days"])]
        # train screen (in-sample)
        champ_train = stats(run_many(champ, train, 1))
        scored = []
        for i, (c, desc) in enumerate(cands):
            st = stats(run_many(c, train, 1))
            fitness = st["totR"] + 0.5 * st["maxDD"]
            scored.append((fitness, c, desc, st))
            say(f"screen {i + 1}/{len(cands)}: {desc} -> {st['totR']:+.1f}R dd {st['maxDD']}")
        report = {"diagnosis": diag, "candidates": [(d, s) for _, _, d, s in scored], "champion_train": champ_train}
        if not scored:
            report["verdict"] = "no candidates"
            self.last_report = report
            return report
        scored.sort(key=lambda x: -x[0])
        _, best, desc, _ = scored[0]
        # walk-forward: out-of-sample days never seen in screening
        tc, tb = run_many(champ, test, 1), run_many(best, test, 1)
        sc, sb = stats(tc), stats(tb)
        p = bootstrap_p([t["R"] for t in tb], [t["R"] for t in tc])
        gates = {
            f"min trades >= {lc['min_trades']}": sb["n"] >= lc["min_trades"],
            "expectancy beats champion": sb["avgR"] > sc["avgR"],
            "max DD not worse (1R tol)": sb["maxDD"] >= sc["maxDD"] - 1.0,
            f"bootstrap p < {lc['p_value']}": p < lc["p_value"],
        }
        report.update(best=desc, oos_champion=sc, oos_challenger=sb, p_value=round(p, 3), gates=gates)
        if all(gates.values()):
            best = copy.deepcopy(best)
            best["note"] = desc
            self.store.set_challenger(best)
            report["verdict"] = f"PASSED -> challenger '{desc}' enters {lc['shadow_days']}-day shadow"
        else:
            report["verdict"] = "REJECTED: " + ", ".join(k for k, v in gates.items() if not v)
        say(report["verdict"])
        self.last_report = report
        return report
