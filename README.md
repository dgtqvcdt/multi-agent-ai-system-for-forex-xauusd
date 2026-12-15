# XAUUSD Autonomous Scalper: multi-agent system

A runnable, interactive implementation of the 10-agent design. It has no dependencies (Python 3.10+ stdlib only) and runs a simulated gold market and paper broker out of the box. A MetaTrader 5 adapter is included for demo accounts.

```
python -m xauscalp dashboard          # opens http://127.0.0.1:8000  (or ./run.sh / run.bat)
```

## Pipeline

```
[0] Supervisor ── heartbeats · restarts from snapshot · HALT+FLAT · auto-resume · kill switch · alerts
 │
[1] Market Data ─► [2] Regime ─► [3] Signals ─► [4] Arbiter ─► [5] Risk ─► [6] Execution ─► [7] Position Mgr
     feed checks     rules + LLM    ORB / VWAP /   conflicts,      hard limits,  retry, slip cap,    BE, partial,
     ATR VWAP ORs    news/rollover  Asia sweep     net R:R gate    sizing, veto  naked-fill flatten  trail, time stop
                                                                                         │
[8] Journal (every trade + features) ─► [9] Learning (nightly) ─► challenger ─► shadow ─► promote / drop
                                         drift CUSUM ─► disable model · decay / drawdown ─► rollback
```

| Agent | File |
|---|---|
| 0 Supervisor, 8 Journal, pipeline | `xauscalp/engine.py` |
| 1 Market Data | `xauscalp/agents/data.py` |
| 2 Regime (+ optional Claude) | `xauscalp/agents/regime.py` |
| 3–7 Signals, Arbiter, Risk, Execution, Position | `xauscalp/agents/trading.py` |
| 9 Learning, backtester, stats | `xauscalp/learning.py` |
| Lifecycle (shadow, promote, rollback) | `xauscalp/runner.py` |
| Simulated market, paper broker, replay | `xauscalp/sim.py` |
| MT5 live adapter | `xauscalp/live_mt5.py` |
| Versioned config (champion/history) | `xauscalp/config.py` → `runs/configs/` |

## Commands

| Command | What it does |
|---|---|
| `python -m xauscalp dashboard [--speed 300] [--fresh]` | live sim + interactive UI |
| `python -m xauscalp headless --days 5` | fully autonomous, no UI, nightly learning |
| `python -m xauscalp backtest --days 10 --seed 3` | champion config, breakdown by model/session/regime |
| `python -m xauscalp learn` | one diagnose → propose → walk-forward cycle |
| `python -m xauscalp live` | MT5 terminal (Windows), **demo accounts only** unless `--allow-real` |
| `python tests/test_system.py` | tests for every error path |

## Dashboard controls

- **Pause / speed** (1× … max), **Flatten**, **Resume**, **KILL** (halt and flatten; only you can resume).
- **Fault injection:** feed stale, spread blowout, news shock, order reject, SL attach fail, broker disconnect, agent crash, LLM timeout. Each one runs the real recovery path.
- **Self-improvement:** run a cycle now, toggle auto, roll back. You can watch the gates, the out-of-sample stats and the shadow run.
- **LLM layer:** `off`, `mock`, or `claude`. Claude mode needs `pip install anthropic` and an `ANTHROPIC_API_KEY`. The call runs in a background thread, so it can never block the tick loop.

## Error handling

| Failure | Response |
|---|---|
| Stale feed / spread > 2× p95 / price gap | `feed_ok=false`; no entries; the broker SL keeps protecting open trades |
| Order reject | 1 retry with a fresh quote, then cancel |
| Fill without SL | flatten immediately |
| Agent crash | restart from snapshot; 2 crashes in 10 min → HALT + FLAT, auto-resume after 30 min |
| Broker disconnect | server SL/TP still protect; reconcile on reconnect (the broker is the truth) |
| LLM stale / timeout | half size, then no trading after 10 min |
| −2R day · 3-loss streak · −6R from peak | done for the day · 30 min lockout · freeze + roll back config |

## Self-improvement guardrails

The Learning agent may only touch whitelisted parameters (`config.learning.whitelist`). Each change stays inside hard bounds and moves at most ±15% per cycle. Risk limits are never on the whitelist.

A candidate goes through these steps:
1. Screen on training days.
2. Test out-of-sample on unseen days. It must clear the minimum trade count, beat the champion's expectancy, keep drawdown no worse, and pass a bootstrap test (p < threshold).
3. Run as a **live shadow** on the same ticks for N days.
4. Get promoted as a new version.

After promotion, two monitors run:
- **CUSUM drift** on each model's R sets that model's weight to 0.
- **Post-promotion decay** rolls back automatically.

In live mode every tick is recorded to `runs/ticks/`. Once enough days exist, learning walks forward on **your broker's real data** instead of the simulator.

## Backtest results (synthetic market)

Defaults were tuned on 60 simulated days, checked on 60 more, then validated on two further sets of 60 days that were never used for tuning:

| Config | Unseen days | Trades | Avg R/trade | Total R | Profit factor |
|---|---|---|---|---|---|
| original | set 1 | 209 | +0.13 | +26 | 1.30 |
| **tuned** | set 1 | 189 | **+0.33** | **+62** | **1.94** |
| original | set 2 | 220 | +0.17 | +38 | 1.44 |
| **tuned** | set 2 | 198 | **+0.33** | **+64** | **1.96** |

Changes: wider ORB stop (1.2 to 1.5 ATR), ORB target 1.6R to 2.0R, sweep target 1.8R to 1.4R, breakeven trigger 0.8R to 1.0R.

**Caveat:** these numbers come from a market model written by the same authors as the strategies, so they show the plumbing and the parameters are coherent, not that gold will pay you. Real tick data (recorded in live/demo mode) is the only honest test.

## Before real money

The simulator only proves the plumbing works; it does not prove an edge. Run demo for weeks, compare the journal with the backtest, then go live at 0.1× size. Use a VPS near your broker (< 5 ms) with XAUUSD spreads under 20¢. Set `XAU_ALERT_WEBHOOK` (Slack, Discord, ntfy…) so critical alerts reach your phone.
