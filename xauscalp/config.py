"""Versioned configuration store: champion / challenger / history with rollback."""
from __future__ import annotations
import copy
import json
import os
import time

DEFAULT = {
    "version": 1,
    "note": "tuned default (orb sl1.5/tp2.0, sweep tp1.4, BE 1.0R)",
    "symbol": "XAUUSD",
    "contract_oz": 100,                    # 1 lot = 100 oz -> $1 move = $100/lot
    "account": {"equity": 10000.0, "commission_per_lot": 7.0},
    "risk": {
        "risk_pct": 0.4, "daily_loss_R": -2.0, "max_trades_day": 8, "max_positions": 1,
        "consec_loss_lockout": 3, "lockout_min": 30, "max_spread_frac_sl": 0.25,
        "freeze_dd_R": 6.0, "min_lot": 0.01, "lot_step": 0.01, "max_lot": 5.0,
    },
    "data": {"stale_s": 1.5, "spread_mult_p95": 2.0, "gap_atr_mult": 8.0, "atr_len": 14},
    "regime": {
        "er_len": 30, "trend_er": 0.35, "range_er": 0.22,
        "news_pre_min": 2, "news_post_min": 5,
        "rollover": ["21:55", "23:05"], "block_asia": True, "asia_end": "06:30",
        "llm": {"mode": "mock", "every_min": 15, "timeout_s": 8, "model": "claude-opus-5-5"},
    },
    "signals": {
        "orb":   {"enabled": True, "weight": 1.0, "range_min": 15, "window_min": 90,
                  "buffer_atr": 0.1, "sl_atr": 1.5, "tp_r": 2.0},
        "vwap":  {"enabled": True, "weight": 1.0, "k_sd": 2.0, "sl_atr": 0.6, "tp_r": 1.4},
        "sweep": {"enabled": True, "weight": 1.0, "buffer_atr": 0.1, "sl_atr": 0.4, "tp_r": 1.4},
    },
    "arbiter": {"min_rr": 1.2, "min_score": 0.45, "bias_bonus": 0.1},
    "execution": {"max_slippage": 0.15, "retries": 1, "fill_timeout_ms": 500},
    "position": {"be_R": 1.0, "partial_R": 1.0, "partial_frac": 0.5, "trail_atr": 1.0,
                 "time_stop_min": 10, "time_stop_min_R": 0.3},
    "supervisor": {"heartbeat_s": 3, "max_failures": 2, "failure_window_min": 10},
    "learning": {
        # Only these paths may ever be changed by the Learning agent. Risk limits are NOT here.
        "whitelist": {
            "signals.orb.sl_atr": [0.8, 2.0], "signals.orb.tp_r": [1.2, 3.0],
            "signals.orb.weight": [0.0, 1.5],
            "signals.vwap.k_sd": [1.5, 3.0], "signals.vwap.tp_r": [1.0, 2.5],
            "signals.vwap.weight": [0.0, 1.5],
            "signals.sweep.sl_atr": [0.2, 1.0], "signals.sweep.tp_r": [1.2, 3.0],
            "signals.sweep.weight": [0.0, 1.5],
            "position.time_stop_min": [5, 20], "position.trail_atr": [0.6, 2.0],
        },
        "max_step": 0.15, "candidates": 6, "train_days": 4, "test_days": 8,
        "min_trades": 20, "p_value": 0.10, "shadow_days": 2,
        "decay_trades": 40, "cusum_k": 0.25, "cusum_h": 4.0,
    },
}


def get_path(cfg, path):
    cur = cfg
    for k in path.split("."):
        cur = cur[k]
    return cur


def set_path(cfg, path, value):
    keys = path.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur[k]
    cur[keys[-1]] = value


class ConfigStore:
    def __init__(self, root="runs/configs"):
        self.root = root
        os.makedirs(os.path.join(root, "history"), exist_ok=True)
        self.champ_path = os.path.join(root, "champion.json")
        self.chall_path = os.path.join(root, "challenger.json")
        if not os.path.exists(self.champ_path):
            self._write(self.champ_path, copy.deepcopy(DEFAULT))
            self._write(self._hist(1), copy.deepcopy(DEFAULT))

    def _hist(self, v):
        return os.path.join(self.root, "history", f"v{v:04d}.json")

    @staticmethod
    def _write(path, cfg):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, path)  # atomic

    @staticmethod
    def _read(path):
        with open(path) as f:
            return json.load(f)

    def champion(self):
        return self._read(self.champ_path)

    def challenger(self):
        return self._read(self.chall_path) if os.path.exists(self.chall_path) else None

    def set_challenger(self, cfg):
        self._write(self.chall_path, cfg)

    def drop_challenger(self):
        if os.path.exists(self.chall_path):
            os.remove(self.chall_path)

    def versions(self):
        d = os.path.join(self.root, "history")
        return sorted(int(f[1:5]) for f in os.listdir(d) if f.startswith("v"))

    def commit(self, cfg, note):
        """Save cfg as the new champion with a new version number."""
        cfg = copy.deepcopy(cfg)
        cfg["version"] = max(self.versions() or [0]) + 1
        cfg["note"] = note
        cfg["committed_at"] = time.time()
        self._write(self._hist(cfg["version"]), cfg)
        self._write(self.champ_path, cfg)
        return cfg

    def promote_challenger(self):
        ch = self.challenger()
        if not ch:
            return None
        cfg = self.commit(ch, "promoted: " + ch.get("note", ""))
        self.drop_challenger()
        return cfg

    def rollback(self, reason):
        cur = self.champion()["version"]
        older = [v for v in self.versions() if v < cur]
        if not older:
            return None
        prev = self._read(self._hist(older[-1]))
        return self.commit(prev, f"rollback to v{older[-1]}: {reason}")
