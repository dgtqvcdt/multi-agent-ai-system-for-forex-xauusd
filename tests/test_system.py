"""Smoke tests for every error path. Run: python -m pytest -q  (or: python tests/test_system.py)"""
import copy
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from xauscalp.config import DEFAULT, ConfigStore
from xauscalp.engine import Engine
from xauscalp.messages import Signal, TradeIntent, Regime, Veto
from xauscalp.sim import SyntheticFeed, PaperBroker


def warm_engine(minutes=600, seed=3):
    cfg = copy.deepcopy(DEFAULT)
    feed = SyntheticFeed(seed=seed)
    br = PaperBroker(cfg, seed)
    e = Engine(cfg, br, lambda: feed.calendar)
    for _ in range(minutes * 60):
        t = feed.next()
        e.on_tick(t) if t else e.on_gap(feed.ts)
    e.flatten("test setup")
    return e, feed, br


def order(e, side=1):
    ms = e.last_ms
    entry = ms.ask if side > 0 else ms.bid
    sl = entry - side * 2.0
    sig = Signal("orb", side, entry, sl, entry + side * 3.2, 0.9, "test")
    intent = TradeIntent(sig, 0.9, 1.5, 1)
    reg = Regime("trend", True, side, 1.0, "test")
    e.risk.lockout_until = 0
    e.risk.day_locked = False
    e.risk.trades_today = 0
    return e.risk.check(intent, ms, reg, e.broker.equity, len(e.broker.positions), False)


def test_order_reject_retry_then_cancel():
    e, _, br = warm_engine()
    br.inject("order_reject")        # next 2 orders rejected; 1 retry allowed -> cancel
    logs = []
    fill = e.execution.execute(order(e), br, logs.append, lambda *a: logs.append(a))
    assert fill is None and any("retry" in str(l) for l in logs)
    br.faults["reject_n"] = 1        # one reject -> retry succeeds
    fill = e.execution.execute(order(e), br, logs.append, lambda *a: None)
    assert fill is not None and fill.sl is not None


def test_naked_fill_is_flattened():
    e, _, br = warm_engine()
    br.inject("sl_attach_fail")
    alerts = []
    fill = e.execution.execute(order(e), br, lambda m: None, lambda lvl, m: alerts.append((lvl, m)))
    assert fill is None and not br.positions and any(l == "crit" for l, _ in alerts)


def test_server_side_sl_protects_while_disconnected():
    e, feed, br = warm_engine()
    o = order(e)
    fill = e.execution.execute(o, br, lambda m: None, lambda *a: None)
    e.position.track(fill, o)
    br.inject("broker_disconnect")
    br.positions[fill.pos_id]["sl"] = br.tick.bid + 50     # force SL to be hit next tick
    t = feed.next()
    e.on_tick(t)
    assert fill.pos_id not in br.positions                  # broker closed it on its own
    assert e.journal.trades and e.journal.trades[-1]["reason"].startswith("SL")


def test_agent_crash_restart_then_halt():
    e, feed, _ = warm_engine()
    for i in range(2):
        e.signals.crash_next = True
        while True:
            t = feed.next()
            if not t:
                continue
            e.on_tick(t)
            if e.last_ms.bar_closed and e.regime.allowed:
                break
            if e.signals.crash_next is False:
                break
    assert e.sup.halted, "two crashes inside the window must HALT"


def test_risk_vetoes():
    e, _, br = warm_engine()
    e.risk.day_locked = True
    ms = e.last_ms
    sig = Signal("orb", 1, ms.ask, ms.ask - 2, ms.ask + 3, 0.9, "t")
    v = e.risk.check(TradeIntent(sig, 1, 1.5, 1), ms, Regime("trend", True, 1, 1, ""), br.equity, 0, False)
    assert isinstance(v, Veto) and "daily" in v.reason
    v = e.risk.check(TradeIntent(sig, 1, 1.5, 1), ms, Regime("trend", True, 1, 1, ""), br.equity, 0, True)
    assert isinstance(v, Veto) and "HALT" in v.reason


def test_config_versioning_and_rollback():
    with tempfile.TemporaryDirectory() as d:
        st = ConfigStore(d)
        c = st.champion()
        c["signals"]["orb"]["tp_r"] = 2.0
        st.commit(c, "test change")
        assert st.champion()["version"] == 2
        rb = st.rollback("test")
        assert rb["version"] == 3 and rb["signals"]["orb"]["tp_r"] == DEFAULT["signals"]["orb"]["tp_r"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
