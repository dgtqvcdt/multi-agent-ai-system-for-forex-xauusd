"""CLI.

  python -m xauscalp dashboard            # live sim + interactive dashboard on http://127.0.0.1:8000
  python -m xauscalp headless --days 5    # fully autonomous run, nightly learning, no UI
  python -m xauscalp backtest --days 5    # champion config over synthetic days
  python -m xauscalp learn                # one learning cycle now
"""
import argparse
import json
import time
import webbrowser


def main():
    ap = argparse.ArgumentParser(prog="xauscalp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dashboard")
    d.add_argument("--port", type=int, default=8000)
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--speed", type=float, default=300, help="sim seconds per real second")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--fresh", action="store_true", help="wipe runs/ (configs + journal) first")
    d.add_argument("--no-browser", action="store_true")
    h = sub.add_parser("headless")
    h.add_argument("--days", type=int, default=5)
    h.add_argument("--seed", type=int, default=1)
    h.add_argument("--fresh", action="store_true")
    b = sub.add_parser("backtest")
    b.add_argument("--days", type=int, default=5)
    b.add_argument("--seed", type=int, default=1)
    sub.add_parser("learn")
    lv = sub.add_parser("live", help="MetaTrader 5 (Windows). Demo accounts only unless --allow-real")
    lv.add_argument("--symbol", default="XAUUSD")
    lv.add_argument("--dxy", default=None, help="broker symbol for the dollar index, e.g. USDX")
    lv.add_argument("--allow-real", action="store_true")
    lv.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    if a.cmd == "dashboard":
        from .runner import Runner
        from .web import serve
        r = Runner(seed=a.seed, speed=a.speed, fresh=a.fresh)
        serve(r, a.host, a.port)
        url = f"http://{a.host}:{a.port}"
        print(f"dashboard: {url}   (Ctrl+C to stop)")
        if not a.no_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            r.loop()
        except KeyboardInterrupt:
            pass

    elif a.cmd == "headless":
        from .runner import Runner
        from .learning import stats
        r = Runner(seed=a.seed, fresh=a.fresh)
        day = None
        t0 = time.time()
        while r.feed.days_done < a.days:
            r.step(3600)
            if r.feed.days_done != day:
                day = r.feed.days_done
                st = stats(r.engine.journal.trades)
                print(f"[{r.engine.now and __import__('xauscalp.clock', fromlist=['fmt']).fmt(r.engine.now)}] "
                      f"equity ${r.broker.equity:,.2f} | {st['n']} trades {st['avgR']:+.3f}R avg | "
                      f"cfg v{r.engine.cfg['version']} | shadow={'yes' if r.shadow else 'no'}")
            while r.learning_busy:          # headless: let the nightly cycle finish before trading on
                time.sleep(0.2)
        for al in list(r.engine.sup.alerts)[::-1]:
            print("  alert:", al["level"], al["msg"])
        for l in list(r.learn_log)[::-1]:
            print("  learn:", l["msg"])
        print(json.dumps(stats(r.engine.journal.trades)), f"({time.time() - t0:.0f}s)")

    elif a.cmd == "backtest":
        from .config import ConfigStore
        from .learning import backtest, stats, breakdown
        cfg = ConfigStore().champion()
        tr, eq = backtest(cfg, a.seed, a.days)
        print(f"config v{cfg['version']}  equity ${eq:,.2f}")
        print("overall ", stats(tr))
        for k in ("model", "session", "regime"):
            for name, s in breakdown(tr, k).items():
                print(f"  {k:8s} {name:11s} n={s['n']:3d} win={s['win']:.0%} avgR={s['avgR']:+.3f} totR={s['totR']:+.2f}")

    elif a.cmd == "live":
        from .live_mt5 import connect, MT5Feed, MT5Broker
        from .runner import Runner
        from .web import serve
        acc = connect(a.allow_real)
        print(f"MT5 account {acc.login} ({'DEMO' if acc.trade_mode == 0 else 'REAL'}) equity {acc.equity}")
        r = Runner(feed=MT5Feed(a.symbol, a.dxy), broker_factory=lambda cfg: MT5Broker(cfg, a.symbol))
        r.engine.live_alerts = True
        serve(r, "127.0.0.1", a.port)
        print(f"dashboard: http://127.0.0.1:{a.port}")
        r.loop()

    elif a.cmd == "learn":
        from .config import ConfigStore
        from .learning import LearningAgent, run_many
        store = ConfigStore()
        champ = store.champion()
        recent = run_many(champ, [11, 12, 13], 1)
        rep = LearningAgent(store).cycle(recent, seed=42)
        print(json.dumps({k: rep.get(k) for k in ("best", "oos_champion", "oos_challenger", "p_value", "gates", "verdict")},
                         indent=2))


if __name__ == "__main__":
    main()
