#!/usr/bin/env python3
"""
================================================================================
SYSTEM 7 — GLOBAL #1 MECHANICAL NON-SCALP INTRADAY STRATEGY:
"STOCKS IN PLAY" RVOL + OPENING RANGE BREAKOUT (ORB) + VWAP ENGINE
================================================================================
Synthesized from the highest-audited global institutional intraday research &
prop-desk playbooks (Zarattini, Barbon & Aziz 2024 University of St. Gallen /
Concretum Research — Sharpe 2.81, >1,600% net return — combined with SMB Capital
"Stocks in Play" RVOL + 2nd-Chance Pullback discipline).

100% MECHANICAL · ZERO INDICATOR SOUP · ZERO SCALPING · ZERO BLUR · 100% UPSTOX v2

EXACT RULES (ONLY 3 OBJECTIVE NUMBERS — RVOL, ORB/VWAP, DAILY ATR14):
  1. STOCKS IN PLAY FILTER (At 09:20 IST for 5m ORB, or 09:30 IST for 15m ORB):
       - Liquid NSE F&O stocks (live dynamically discovered via Upstox NSE master).
       - Opening Relative Volume:
           RVOL = Today's Opening Window Volume / Avg Same-Window Volume (prior 14 days)
       - Keep ONLY stocks with RVOL >= 2.0 and Daily ATR(14) >= 1.2% of price.
       - Rank strictly by highest RVOL -> take ONLY the Top 10 Stocks in Play.
       - 1st Candle Direction Lock:
           * Green (Close > Open, body >= 10% range) -> LONG / BUY CE ONLY.
           * Red   (Close < Open, body >= 10% range) -> SHORT / BUY PE ONLY.
           * Doji                                    -> SKIP.

  2. EXACT ENTRY (EXACT PRICE — ZERO DISCRETION):
       - Primary Trigger (09:20–11:30 IST):
           * LONG : Entry = Opening_High + 0.05 (must close/hold above Session VWAP)
           * SHORT: Entry = Opening_Low  - 0.05 (must close/hold below Session VWAP)
       - SMB 2nd-Chance Pullback (09:30–12:30 IST, if you scan mid-morning):
           * Top-RVOL stock that already broke ORB, pulls back to touch VWAP or ORB
             edge without hitting SL, and closes a 5m bar back in trend direction.
       - Hard Cutoff: Cancel untouched pending breakout orders at 11:30 IST.

  3. EXACT STOP LOSS (MATHEMATICALLY FIXED — NEVER EMOTIONAL):
       - CASH_EQUITY (Zarattini Quant): SL = 0.10 * Daily_ATR(14) (floor 0.30%, cap 1.20%).
       - STOCK_FNO (Options CE/PE)    : SL = 0.20 * Daily_ATR(14) (floor 0.40%, cap 1.25% Spot).
       - INDEX_OPTIONS                : SL = 0.20 * Daily_ATR(14) (floor 0.20%, cap 0.65% Spot).
       - Position Size                : Qty = (1% of Capital) / (SL_Dist * Delta).

  4. EXACT EXIT (NON-SCALP — HOLDS WINNERS 1–5 HOURS FOR +2R TO +8R TRENDS):
       - Options Exit Style (default for F&O/Index):
           * Book 50% at T1 (+2.0R) & IMMEDIATELY lock SL at Cost (Breakeven 0R).
           * Trail remaining 50% on 15-minute candle close across 15m EMA(20).
           * Mandatory intraday square-off at 15:10 IST.
       - Pure EOD Quant Style (default for CASH_EQUITY):
           * No capped profit target (captures +3R to +10R catalyst runners!).
           * At +1.5R lock SL at Cost (Breakeven 0R).
           * Unconditional square-off at 15:15 IST.

USAGE (Zero pip dependencies beyond Python 3 stdlib; optional 'requests' supported):
  export UPSTOX_ACCESS_TOKEN="your_token"
  python3 System7_RVOL_ORB.py --mode STOCK_FNO --capital 500000
  python3 System7_RVOL_ORB.py --mode CASH_EQUITY --orb-min 5 --exit-style eod
  python3 System7_RVOL_ORB.py --mode INDEX_OPTIONS --orb-min 15
  python3 System7_RVOL_ORB.py --mode STOCK_FNO --date 2026-12-07 --time 10:30
  python3 System7_RVOL_ORB.py --mode STOCK_FNO --backtest --days 10
  python3 System7_RVOL_ORB.py --mode STOCK_FNO --watch --poll-interval 180
================================================================================
"""

import argparse
import concurrent.futures
import gzip
import html as html_lib
import json
import math
import os
import random
import re
import smtplib
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None

# ==============================================================================
# 0. GLOBAL CONSTANTS & EXACT STRATEGY PARAMETERS
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN_MIN = 9 * 60 + 15        # 09:15 IST
AUDIT_START_MIN = 9 * 30 + 0         # 10:00 IST — start running & audit all 5 post-10:00 checks
SESSION_CLOSE_MIN = 15 * 60 + 30      # 15:30 IST
DEFAULT_ENTRY_CUTOFF_MIN = 11 * 60 + 30  # 11:30 IST — no fresh ORB breakouts after morning flow
PULLBACK_CUTOFF_MIN = 12 * 60 + 30    # 12:30 IST — SMB 2nd-chance pullback window
EOD_EXIT_OPTIONS_MIN = 15 * 60 + 10   # 15:10 IST — options EOD square-off
EOD_EXIT_CASH_MIN = 15 * 60 + 15      # 15:15 IST — equity/futures EOD square-off
TICK_SIZE = 0.05
EPS = 1e-9

# Environment variables (100% compatible with System4.py / System5.py)
ENV_UPSTOX_TOKEN = "UPSTOX_ACCESS_TOKEN"
ENV_FALLBACK_TOKEN = "ACCESS_TOKEN"
ENV_SENDER_EMAIL = "SENDER_EMAIL"
ENV_SENDER_PASSWORD = "SENDER_PASSWORD"
ENV_RECIPIENT_EMAIL = "RECIPIENT_EMAIL"
ENV_SMTP_SERVER = "SMTP_SERVER"
ENV_SMTP_PORT = "SMTP_PORT"
ENV_TELEGRAM_TOKEN = "TELEGRAM_BOT_TOKEN"
ENV_TELEGRAM_CHAT_ID = "TELEGRAM_CHAT_ID"

API_HOST = "https://api.upstox.com"
MASTER_NSE_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
DEFAULT_SMTP_SERVER = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587
SMTP_SSL_PORT = 465

VALID_MODES = ("STOCK_FNO", "CASH_EQUITY", "INDEX_OPTIONS")
VALID_AUDIT_ACTIONS = ("report", "exit_10", "tight_sl")
VALID_RVOL_MODES = ("both", "open", "session")
DEFAULT_RVOL_MODE = "both"    # Capture BOTH 09:15-09:20 Opening Catalysts AND post-09:20 Session Surge movers
DEFAULT_START_TIME = "10:00"  # Start running live scanner & 5-check audit after 10:00 IST
DEFAULT_AUDIT_FAIL_LIMIT = 3  # >= 3 failed items out of 5 = STALL WARNING
DEFAULT_ORB_MIN = 15           # 5-min ORB (highest Zarattini Sharpe); 15 also supported
DEFAULT_MIN_RVOL = 2.0        # >= 2.0x 14-day average volume ("Stocks in Play")
DEFAULT_MIN_ATR_PCT = 1.20    # >= 1.2% daily ATR(14) for tradable intraday expansion
DEFAULT_TOP_N = 10            # Focus ONLY on the top 10 highest-RVOL stocks of the day
DEFAULT_MAX_REENTRIES = 1     # Allow 1 causal post-shakeout re-entry before 11:30 IST
DEFAULT_RISK_PCT = 1.0        # Exact 1.0% account risk per trade
DEFAULT_CAPITAL = 500000.0
DEFAULT_WORKERS = 24

# Mode-specific mathematical SL bounds (pure volatility-scaled, zero guesswork)
SL_PROFILES = {
    "CASH_EQUITY":   {"atr_frac": 0.10, "min_pct": 0.0030, "max_pct": 0.0120, "default_exit": "eod"},
    "STOCK_FNO":     {"atr_frac": 0.20, "min_pct": 0.0040, "max_pct": 0.0125, "default_exit": "options"},
    "INDEX_OPTIONS": {"atr_frac": 0.20, "min_pct": 0.0020, "max_pct": 0.0065, "default_exit": "options"},
}

FNO_INDEX_NAMES = {
    "NIFTY":      "NSE_INDEX|Nifty 50",
    "BANKNIFTY":  "NSE_INDEX|Nifty Bank",
    "FINNIFTY":   "NSE_INDEX|Nifty Fin Service",
    "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT",
}


# ==============================================================================
# 1. PURE MATH HELPERS (ZERO EXTERNAL DEPENDENCIES)
# ==============================================================================
def round_tick(price: float, direction: int = 0) -> float:
    """Round price to exact NSE Rs.0.05 tick (direction: +1 ceil, -1 floor, 0 nearest)."""
    p = float(price or 0.0)
    if p <= 0.0:
        return 0.0
    ticks = p / TICK_SIZE
    if direction > 0:
        return round(math.ceil(ticks - 1e-9) * TICK_SIZE, 2)
    if direction < 0:
        return round(math.floor(ticks + 1e-9) * TICK_SIZE, 2)
    return round(round(ticks) * TICK_SIZE, 2)


def compute_ema(vals, period: int):
    """Strictly causal Exponential Moving Average."""
    n = len(vals)
    if n == 0:
        return []
    out = [0.0] * n
    k = 2.0 / (float(period) + 1.0)
    out[0] = float(vals[0])
    for i in range(1, n):
        out[i] = float(vals[i]) * k + out[i - 1] * (1.0 - k)
    return out


def compute_wilder_atr(highs, lows, closes, period: int = 14):
    """Strictly causal Wilder ATR(period) series."""
    n = len(closes)
    if n == 0:
        return []
    tr = [0.0] * n
    tr[0] = max(float(highs[0]) - float(lows[0]), EPS)
    for i in range(1, n):
        h, l, pc = float(highs[i]), float(lows[i]), float(closes[i - 1])
        tr[i] = max(h - l, abs(h - pc), abs(l - pc), EPS)
    atr = [0.0] * n
    p = min(period, n)
    first_avg = sum(tr[:p]) / float(p)
    for i in range(p):
        atr[i] = first_avg
    for i in range(p, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / float(period)
    return atr


def compute_daily_atr_by_session(daily_bars):
    """
    Compute strictly CAUSAL prior-day Daily ATR(14) and Prev Close for every session date.
    For session date D, uses ONLY completed daily bars strictly BEFORE date D (zero lookahead!).
    Returns dict: { "YYYY-MM-DD": {"daily_atr14": float, "prev_close": float, "daily_atr_pct": float} }
    """
    if not daily_bars:
        return {}
    ordered = sorted(daily_bars, key=lambda b: b["sess"])
    highs = [b["h"] for b in ordered]
    lows = [b["l"] for b in ordered]
    closes = [b["c"] for b in ordered]
    atrs = compute_wilder_atr(highs, lows, closes, period=14)
    out = {}
    for i in range(1, len(ordered)):
        prev_c = float(closes[i - 1])
        prev_h = float(highs[i - 1])
        prev_l = float(lows[i - 1])
        prev_atr = float(atrs[i - 1])
        out[ordered[i]["sess"]] = {
            "daily_atr14": round(prev_atr, 2),
            "prev_close": round(prev_c, 2),
            "prev_high": round(prev_h, 2),
            "prev_low": round(prev_l, 2),
            "prev_range": round(max(prev_h - prev_l, 0.0), 2),
            "daily_atr_pct": round((prev_atr / max(prev_c, EPS)) * 100.0, 2),
        }
    # Also map "NEXT" / latest completed bar for today's live session if today isn't in daily_bars yet
    last_c = float(closes[-1])
    last_h = float(highs[-1])
    last_l = float(lows[-1])
    last_atr = float(atrs[-1])
    out["__LATEST__"] = {
        "daily_atr14": round(last_atr, 2),
        "prev_close": round(last_c, 2),
        "prev_high": round(last_h, 2),
        "prev_low": round(last_l, 2),
        "prev_range": round(max(last_h - last_l, 0.0), 2),
        "daily_atr_pct": round((last_atr / max(last_c, EPS)) * 100.0, 2),
    }
    return out


def derive_daily_from_intraday(bars_1m):
    """Fallback daily OHLCV builder directly from 1-minute bars if daily history is unavailable."""
    by_sess = {}
    for b in bars_1m:
        s = b["sess"]
        if s not in by_sess:
            by_sess[s] = {"sess": s, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "v": b["v"]}
        else:
            d = by_sess[s]
            if b["h"] > d["h"]:
                d["h"] = b["h"]
            if b["l"] < d["l"]:
                d["l"] = b["l"]
            d["c"] = b["c"]
            d["v"] += b["v"]
    return [by_sess[k] for k in sorted(by_sess.keys())]


def resample_session_bars(bars_1m, tf_min: int):
    """
    Resample sorted 1-minute bars into exact NSE session-aligned bars (09:15, 09:20, ... or 09:15, 09:30, ...).
    Each resampled bar carries:
      sess, min_open, min_close, ts_lbl (close time HH:MM), o, h, l, c, v, vwap
    """
    if not bars_1m:
        return []
    buckets = {}
    order = []
    for b in bars_1m:
        m = int(b["min"])
        if m < SESSION_OPEN_MIN or m >= SESSION_CLOSE_MIN:
            continue
        offset = ((m - SESSION_OPEN_MIN) // tf_min) * tf_min
        b_open = SESSION_OPEN_MIN + offset
        b_close = min(SESSION_CLOSE_MIN, b_open + tf_min)
        key = (b["sess"], b_open)
        if key not in buckets:
            hh, mm = divmod(b_close, 60)
            buckets[key] = {
                "sess": b["sess"],
                "min_open": b_open,
                "min_close": b_close,
                "ts_lbl": f"{hh:02d}:{mm:02d}",
                "o": float(b["o"]),
                "h": float(b["h"]),
                "l": float(b["l"]),
                "c": float(b["c"]),
                "v": float(b["v"]),
            }
            order.append(key)
        else:
            bk = buckets[key]
            if b["h"] > bk["h"]:
                bk["h"] = float(b["h"])
            if b["l"] < bk["l"]:
                bk["l"] = float(b["l"])
            bk["c"] = float(b["c"])
            bk["v"] += float(b["v"])

    out = [buckets[k] for k in order]
    # Compute strictly causal per-session VWAP
    cur_sess = None
    cum_pv = 0.0
    cum_v = 0.0
    for bk in out:
        if bk["sess"] != cur_sess:
            cur_sess = bk["sess"]
            cum_pv = 0.0
            cum_v = 0.0
        tp = (bk["h"] + bk["l"] + bk["c"]) / 3.0
        vol = bk["v"] if bk["v"] > 0.0 else 1.0
        cum_pv += tp * vol
        cum_v += vol
        bk["vwap"] = round(cum_pv / max(cum_v, EPS), 2)
    return out


# ==============================================================================
# 2. UPSTOX v2 API CONNECTOR + LIVE NSE UNIVERSE DISCOVERY (100% NATIVE UPSTOX)
# ==============================================================================
_HTTP_LOCAL = threading.local()
_UNIVERSE_CACHE = None
_UNIVERSE_LOCK = threading.Lock()


def get_upstox_token() -> str:
    return (os.environ.get(ENV_UPSTOX_TOKEN) or os.environ.get(ENV_FALLBACK_TOKEN) or "").strip()


def _get_session():
    if requests is None:
        return None
    sess = getattr(_HTTP_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        if HTTPAdapter is not None:
            ad = HTTPAdapter(pool_connections=16, pool_maxsize=24)
            sess.mount("https://", ad)
            sess.mount("http://", ad)
        _HTTP_LOCAL.sess = sess
    return sess


def _http_get_bytes(url: str, headers=None, timeout: int = 25, retries: int = 2) -> bytes:
    hdrs = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) System7-RVOL-ORB/1.0",
        "Accept": "*/*",
    }
    if headers:
        hdrs.update(headers)
    last_err = None
    for attempt in range(retries + 1):
        try:
            sess = _get_session()
            if sess is not None:
                r = sess.get(url, headers=hdrs, timeout=timeout)
                if r.status_code == 200:
                    return r.content
                if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.4 * (attempt + 1) + random.uniform(0.05, 0.25))
                    continue
                last_err = RuntimeError(f"HTTP {r.status_code}")
                break
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.4 * (attempt + 1) + random.uniform(0.05, 0.25))
                continue
            break
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.35 * (attempt + 1))
                continue
            break
    if last_err is not None:
        raise last_err
    return b""


def _upstox_get_json(url: str, timeout: int = 20, retries: int = 3):
    tok = get_upstox_token()
    if not tok:
        return None
    try:
        raw = _http_get_bytes(
            url,
            headers={"Authorization": f"Bearer {tok}", "Accept": "application/json"},
            timeout=timeout,
            retries=retries,
        )
        return json.loads(raw.decode("utf-8")) if raw else None
    except Exception:
        return None


def load_nse_universe(ref_date=None):
    """
    100% live dynamic NSE F&O & Index discovery from Upstox official NSE.json.gz master.
    Extracts every active NSE F&O equity stock + F&O index, exact nearest expiry,
    live strike list, strike step, lot size, and NSE_EQ / NSE_INDEX instrument keys.
    """
    global _UNIVERSE_CACHE
    with _UNIVERSE_LOCK:
        if _UNIVERSE_CACHE is not None:
            return _UNIVERSE_CACHE

        ref_d = ref_date or datetime.now(IST).date()
        raw_gz = _http_get_bytes(MASTER_NSE_URL, timeout=35, retries=2)
        items = json.loads(gzip.decompress(raw_gz).decode("utf-8")) if raw_gz else []

        eq_by_sym = {}
        fno_meta = {}
        for it in items:
            seg = str(it.get("segment") or "")
            itype = str(it.get("instrument_type") or "")
            if seg == "NSE_EQ" and itype == "EQ":
                sym = str(it.get("trading_symbol") or "").strip().upper()
                if sym:
                    eq_by_sym[sym] = {
                        "symbol": sym,
                        "instrument_key": str(it.get("instrument_key") or ""),
                        "name": str(it.get("name") or sym),
                    }
            elif seg == "NSE_FO" and itype in ("CE", "PE", "FUT"):
                usym = str(it.get("underlying_symbol") or it.get("asset_symbol") or "").strip().upper()
                exp_ms = it.get("expiry")
                if not usym or not exp_ms:
                    continue
                try:
                    exp_d = datetime.fromtimestamp(float(exp_ms) / 1000.0, tz=IST).date()
                except Exception:
                    continue
                if exp_d < ref_d:
                    continue
                rec = fno_meta.setdefault(usym, {"expiries": {}, "fut_expiries": {}, "lot_size": int(it.get("lot_size") or 0)})
                if rec["lot_size"] <= 0 and it.get("lot_size"):
                    rec["lot_size"] = int(it["lot_size"])
                exp_s = exp_d.strftime("%Y-%m-%d")
                ikey = str(it.get("instrument_key") or "")
                if itype == "FUT":
                    if ikey:
                        rec["fut_expiries"][exp_s] = ikey
                    continue
                eb = rec["expiries"].setdefault(exp_s, {"strikes": set(), "ce_keys": {}, "pe_keys": {}})
                sk = float(it.get("strike_price") or 0.0)
                if sk > 0.0:
                    eb["strikes"].add(sk)
                    if itype == "CE":
                        eb["ce_keys"][sk] = ikey
                    else:
                        eb["pe_keys"][sk] = ikey

        stocks = []
        indices = []
        for usym, fm in sorted(fno_meta.items()):
            exp_list = sorted(fm["expiries"].keys())
            if not exp_list:
                continue
            near_exp = exp_list[0]
            eb = fm["expiries"][near_exp]
            fut_exps = sorted(fm.get("fut_expiries", {}).keys())
            near_fut_key = fm["fut_expiries"][fut_exps[0]] if fut_exps else ""
            strikes = sorted(eb["strikes"])
            step = 0.0
            if len(strikes) >= 2:
                diffs = sorted(round(strikes[i + 1] - strikes[i], 2) for i in range(len(strikes) - 1) if strikes[i + 1] > strikes[i])
                step = diffs[len(diffs) // 2] if diffs else 0.0

            if usym in FNO_INDEX_NAMES:
                indices.append({
                    "symbol": usym,
                    "kind": "INDEX",
                    "instrument_key": FNO_INDEX_NAMES[usym],
                    "fut_key": near_fut_key,
                    "lot_size": fm["lot_size"],
                    "expiry": near_exp,
                    "strikes": strikes,
                    "step": step,
                    "ce_keys": eb["ce_keys"],
                    "pe_keys": eb["pe_keys"],
                })
            elif usym in eq_by_sym:
                eq = eq_by_sym[usym]
                stocks.append({
                    "symbol": usym,
                    "kind": "STOCK",
                    "instrument_key": eq["instrument_key"],
                    "fut_key": near_fut_key,
                    "name": eq["name"],
                    "lot_size": fm["lot_size"],
                    "expiry": near_exp,
                    "strikes": strikes,
                    "step": step,
                    "ce_keys": eb["ce_keys"],
                    "pe_keys": eb["pe_keys"],
                })

        _UNIVERSE_CACHE = {"stocks": stocks, "indices": indices}
        return _UNIVERSE_CACHE


def fetch_upstox_candles(instrument_key: str, interval: str, from_d: date, to_d: date,
                         include_intraday: bool = True, cutoff_dt=None):
    """
    Fetch sorted OHLCV bars strictly from Upstox v2 API.
    Returns list of dicts: {dt, sess, min, o, h, l, c, v}.
    """
    if not instrument_key or not get_upstox_token():
        return []
    enc_k = urllib.parse.quote(instrument_key, safe="")
    today_d = datetime.now(IST).date()
    is_daily = (interval == "day")
    chunk_days = 365 if is_daily else (28 if interval == "1minute" else 90)
    raw_rows = []

    cur_end = to_d
    while cur_end >= from_d:
        cur_start = max(from_d, cur_end - timedelta(days=chunk_days))
        url_h = f"{API_HOST}/v2/historical-candle/{enc_k}/{interval}/{cur_end:%Y-%m-%d}/{cur_start:%Y-%m-%d}"
        js = _upstox_get_json(url_h, timeout=20, retries=3)
        if isinstance(js, dict):
            raw_rows.extend((js.get("data") or {}).get("candles") or [])
        cur_end = cur_start - timedelta(days=1)

    if include_intraday and (not is_daily) and to_d >= today_d:
        url_i = f"{API_HOST}/v2/historical-candle/intraday/{enc_k}/{interval}"
        js_i = _upstox_get_json(url_i, timeout=16, retries=2)
        if isinstance(js_i, dict):
            raw_rows.extend((js_i.get("data") or {}).get("candles") or [])

    parsed = {}
    for row in raw_rows:
        if len(row) < 6:
            continue
        try:
            dt = datetime.fromisoformat(str(row[0]).replace("Z", "+00:00")).astimezone(IST).replace(tzinfo=None)
        except Exception:
            continue
        if is_daily:
            if dt.date() > to_d:
                continue
        else:
            # Upstox 1m candle timestamp is bar-OPEN time: at cutoff 12:30, last completed bar is 12:29 (closes 12:30)
            if cutoff_dt is not None and dt >= cutoff_dt:
                continue
            m = dt.hour * 60 + dt.minute
            if m < SESSION_OPEN_MIN or m >= SESSION_CLOSE_MIN:
                continue
        parsed[dt] = (
            float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5] or 0.0)
        )

    out = []
    for dt in sorted(parsed.keys()):
        bo, bh, bl, bc, bv = parsed[dt]
        out.append({
            "dt": dt,
            "sess": dt.strftime("%Y-%m-%d"),
            "min": dt.hour * 60 + dt.minute,
            "o": bo, "h": bh, "l": bl, "c": bc, "v": bv,
        })
    return out


def select_atm_option_strike(target, side: str, spot_px: float, prefer_itm1: bool = False):
    """
    Pick exact liquid ATM (or ITM-1) CE/PE strike from live Upstox NSE master strikes.
    Zero guesswork: returns exact contract label, strike, opt_type, lot_size, est_delta.
    """
    strikes = target.get("strikes") or []
    if not strikes or spot_px <= 0.0:
        return None
    opt_type = "CE" if side == "LONG" else "PE"
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot_px))
    pick_idx = atm_idx
    if prefer_itm1:
        if side == "LONG" and atm_idx > 0:
            pick_idx = atm_idx - 1
        elif side == "SHORT" and atm_idx + 1 < len(strikes):
            pick_idx = atm_idx + 1
    k = strikes[pick_idx]
    k_str = f"{int(k)}" if abs(k - round(k)) < 1e-6 else f"{k:.2f}"
    exp = str(target.get("expiry") or "")
    lot_sz = int(target.get("lot_size") or 0)
    est_delta = 0.62 if prefer_itm1 else 0.50
    return {
        "contract": f"{target['symbol']} {k_str} {opt_type} ({exp})",
        "strike": k,
        "opt_type": opt_type,
        "expiry": exp,
        "lot_size": lot_sz,
        "moneyness": "ITM-1" if prefer_itm1 else "ATM",
        "est_delta": est_delta,
    }


def build_nifty_benchmark_ctx(bars_1m, daily_ctx=None):
    """
    Build strictly causal per-session NIFTY 50 ATR-normalized intraday return lookup
    for Global Filter #5 (Residual Relative Strength vs NIFTY 50).
    Returns: { sess: { "open": float, "atr14": float, "bars": { min_close: close_px } } }
    """
    if not bars_1m:
        return {}
    bars_5m = resample_session_bars(bars_1m, 5)
    if not daily_ctx:
        d_bars = derive_daily_from_intraday(bars_1m)
        daily_ctx = compute_daily_atr_by_session(d_bars) if d_bars else {}
    ctx = {}
    for b in bars_5m:
        s = b["sess"]
        rec = ctx.get(s)
        if rec is None:
            dinfo = (daily_ctx or {}).get(s) or (daily_ctx or {}).get("__LATEST__") or {}
            atr14 = float(dinfo.get("daily_atr14") or (b["o"] * 0.01))
            rec = {"open": float(b["o"]), "atr14": max(atr14, EPS), "bars": {}}
            ctx[s] = rec
        rec["bars"][int(b["min_close"])] = float(b["c"])
    return ctx


def fetch_live_derivatives_context(target, spot_px: float):
    """
    Fetch LIVE Upstox v2 Option Chain (OI Walls, PCR, Call/Put ΔOI) + Near-Month Futures OI
    for Global Filter #2 (Forced-Hedging & Trapped-Position Fuel).
    Called ONLY for Top-N qualified Stocks in Play during live scans (fast & zero rate-limit bloat).
    Returns None gracefully if unavailable (e.g., offline / backtest / missing expiry).
    """
    if not target or not get_upstox_token() or spot_px <= 0.0:
        return None
    ikey = str(target.get("instrument_key") or "")
    exp = str(target.get("expiry") or "")
    fut_key = str(target.get("fut_key") or "")
    out = {
        "live": False,
        "call_wall": 0.0,
        "put_wall": 0.0,
        "pcr": 0.0,
        "ce_oi": 0.0,
        "pe_oi": 0.0,
        "ce_oi_chg": 0.0,
        "pe_oi_chg": 0.0,
        "fut_oi": 0.0,
        "fut_oi_chg_pct": 0.0,
        "fut_chg_pct": 0.0,
    }

    # 1. Upstox v2 Live Option Chain (near-spot ±8% strikes)
    if ikey and exp:
        qs = urllib.parse.urlencode({"instrument_key": ikey, "expiry_date": exp})
        js_oc = _upstox_get_json(f"{API_HOST}/v2/option/chain?{qs}", timeout=12, retries=2)
        rows = (js_oc.get("data") if isinstance(js_oc, dict) else None) or []
        best_ce_oi, best_pe_oi = -1.0, -1.0
        for r in rows:
            try:
                sk = float(r.get("strike_price") or 0.0)
            except Exception:
                continue
            if sk <= 0.0 or abs(sk - spot_px) / max(spot_px, EPS) > 0.08:
                continue
            ce_md = ((r.get("call_options") or {}).get("market_data") or {})
            pe_md = ((r.get("put_options") or {}).get("market_data") or {})
            ce_oi = float(ce_md.get("oi") or 0.0)
            ce_poi = float(ce_md.get("prev_oi") or ce_oi)
            pe_oi = float(pe_md.get("oi") or 0.0)
            pe_poi = float(pe_md.get("prev_oi") or pe_oi)
            out["ce_oi"] += ce_oi
            out["pe_oi"] += pe_oi
            out["ce_oi_chg"] += (ce_oi - ce_poi)
            out["pe_oi_chg"] += (pe_oi - pe_poi)
            if sk >= spot_px * 0.985 and ce_oi > best_ce_oi:
                best_ce_oi = ce_oi
                out["call_wall"] = sk
            if sk <= spot_px * 1.015 and pe_oi > best_pe_oi:
                best_pe_oi = pe_oi
                out["put_wall"] = sk
        if out["ce_oi"] > 0.0 or out["pe_oi"] > 0.0:
            out["pcr"] = round(out["pe_oi"] / max(out["ce_oi"], 1.0), 2)
            out["live"] = True

    # 2. Upstox v2 Live Futures Quote (Futures OI & OI Change %)
    if fut_key:
        qs_f = urllib.parse.urlencode({"instrument_key": fut_key})
        js_f = _upstox_get_json(f"{API_HOST}/v2/market-quote/quotes?{qs_f}", timeout=10, retries=2)
        data_f = (js_f.get("data") if isinstance(js_f, dict) else None) or {}
        q = next(iter(data_f.values()), None) if isinstance(data_f, dict) else None
        if isinstance(q, dict):
            foi = float(q.get("oi") or 0.0)
            # Upstox full quote exposes oi_day_low/oi_day_high or net_change; prefer prev_oi if present
            fpoi = float(q.get("prev_oi") or q.get("oi_day_low") or 0.0)
            if foi > 0.0:
                out["fut_oi"] = foi
                if fpoi > 0.0:
                    out["fut_oi_chg_pct"] = round(((foi - fpoi) / fpoi) * 100.0, 2)
                ohlc = q.get("ohlc") or {}
                f_open = float(ohlc.get("open") or 0.0)
                f_ltp = float(q.get("last_price") or 0.0)
                if f_open > 0.0 and f_ltp > 0.0:
                    out["fut_chg_pct"] = round(((f_ltp - f_open) / f_open) * 100.0, 2)
                out["live"] = True

    return out if out["live"] else None


# ==============================================================================
# 3. CORE MECHANICAL RVOL + ORB + VWAP ENGINE (100% CAUSAL, ZERO BLUR)
# ==============================================================================
def compute_opening_rvol(bars_1m, target_sess: str, orb_min: int = DEFAULT_ORB_MIN, lookback_days: int = 14):
    """
    Exact Zarattini-Barbon-Aziz Opening Relative Volume (RVOL):
      RVOL = Today's volume in [09:15, 09:15 + orb_min)
             / Mean volume in [09:15, 09:15 + orb_min) across prior 14 sessions.
    Returns (rvol: float, today_open_vol: float, avg_hist_open_vol: float, hist_days_used: int).
    """
    open_end = SESSION_OPEN_MIN + orb_min
    vol_by_sess = {}
    for b in bars_1m:
        m = int(b["min"])
        if SESSION_OPEN_MIN <= m < open_end:
            s = b["sess"]
            vol_by_sess[s] = vol_by_sess.get(s, 0.0) + float(b["v"] or 0.0)

    today_vol = float(vol_by_sess.get(target_sess, 0.0))
    prior_sessions = sorted(s for s in vol_by_sess.keys() if s < target_sess)[-lookback_days:]
    prior_vols = [vol_by_sess[s] for s in prior_sessions if vol_by_sess[s] > 0.0]
    if not prior_vols or today_vol <= 0.0:
        return 0.0, today_vol, 0.0, len(prior_vols)
    avg_vol = sum(prior_vols) / float(len(prior_vols))
    return round(today_vol / max(avg_vol, EPS), 2), today_vol, avg_vol, len(prior_vols)


def compute_cumulative_rvol(bars_1m, target_sess: str, cutoff_min: int, lookback_days: int = 14):
    """
    Strictly Causal Cumulative Session Relative Volume (09:15 -> cutoff_min):
      CumRVOL = Today's cumulative volume in [09:15, cutoff_min)
                / Mean cumulative volume in [09:15, cutoff_min) across prior 14 sessions.
    Catches institutional movers (e.g. post-09:20 breakouts) whose volume surges AFTER the first 5m candle.
    Returns (cum_rvol: float, today_cum_vol: float, avg_hist_cum_vol: float, hist_days_used: int).
    """
    end_m = max(SESSION_OPEN_MIN + 1, min(int(cutoff_min), SESSION_CLOSE_MIN))
    vol_by_sess = {}
    for b in bars_1m:
        m = int(b["min"])
        if SESSION_OPEN_MIN <= m < end_m:
            s = b["sess"]
            vol_by_sess[s] = vol_by_sess.get(s, 0.0) + float(b["v"] or 0.0)

    today_vol = float(vol_by_sess.get(target_sess, 0.0))
    prior_sessions = sorted(s for s in vol_by_sess.keys() if s < target_sess)[-lookback_days:]
    prior_vols = [vol_by_sess[s] for s in prior_sessions if vol_by_sess[s] > 0.0]
    if not prior_vols or today_vol <= 0.0:
        return 0.0, today_vol, 0.0, len(prior_vols)
    avg_vol = sum(prior_vols) / float(len(prior_vols))
    return round(today_vol / max(avg_vol, EPS), 2), today_vol, avg_vol, len(prior_vols)


def find_session_qualify_time(bars_1m, target_sess: str, cutoff_min: int, min_rvol: float, lookback_days: int = 14) -> str:
    """
    Strictly causal first 5-minute bar close time (HH:MM IST) where today's cumulative
    session volume from 09:15 first crossed >= min_rvol vs the 14-day average at that exact clock slot.
    """
    end_m = max(SESSION_OPEN_MIN + 5, min(int(cutoff_min), SESSION_CLOSE_MIN))
    by_sess_slot = {}
    for b in bars_1m:
        m = int(b["min"])
        if SESSION_OPEN_MIN <= m < end_m:
            slot_end = min(SESSION_CLOSE_MIN, SESSION_OPEN_MIN + (((m - SESSION_OPEN_MIN) // 5) + 1) * 5)
            s = b["sess"]
            d = by_sess_slot.setdefault(s, {})
            d[slot_end] = d.get(slot_end, 0.0) + float(b["v"] or 0.0)
    today_slots = by_sess_slot.get(target_sess) or {}
    if not today_slots:
        return ""
    prior_sessions = sorted(s for s in by_sess_slot.keys() if s < target_sess)[-lookback_days:]
    if not prior_sessions:
        return ""
    all_slots = sorted(today_slots.keys())
    today_cum = 0.0
    prior_cums = {s: 0.0 for s in prior_sessions}
    for sl in all_slots:
        today_cum += today_slots.get(sl, 0.0)
        vals = []
        for s in prior_sessions:
            prior_cums[s] += by_sess_slot[s].get(sl, 0.0)
            if prior_cums[s] > 0.0:
                vals.append(prior_cums[s])
        if vals and today_cum > 0.0:
            avg_h = sum(vals) / float(len(vals))
            if (today_cum / max(avg_h, EPS)) >= min_rvol:
                hh, mm = divmod(sl, 60)
                return f"{hh:02d}:{mm:02d}"
    hh, mm = divmod(all_slots[-1], 60)
    return f"{hh:02d}:{mm:02d}"


def compute_exact_sl_and_targets(entry_px: float, daily_atr14: float, side: str, mode: str,
                                 orb_high: float, orb_low: float):
    """
    Exact, zero-discretion mathematical Stop Loss & Targets:
      - CASH_EQUITY  : 0.10 * Daily_ATR(14), bounded [0.30%, 1.20%]
      - STOCK_FNO    : 0.20 * Daily_ATR(14), bounded [0.40%, 1.25%]
      - INDEX_OPTIONS: 0.20 * Daily_ATR(14), bounded [0.20%, 0.65%]
      - If opposite edge of the Opening Candle is tighter AND >= min_pct, anchor to ORB edge.
    Returns (spot_sl, target_1_2r, risk_dist, risk_pct, sl_basis).
    """
    prof = SL_PROFILES.get(mode, SL_PROFILES["STOCK_FNO"])
    min_r = max(entry_px * prof["min_pct"], TICK_SIZE)
    max_r = max(entry_px * prof["max_pct"], min_r)
    atr_r = prof["atr_frac"] * max(float(daily_atr14 or 0.0), 0.0)
    risk = min(max(atr_r, min_r), max_r)
    basis = f"{int(prof['atr_frac'] * 100)}% Daily ATR"

    # Tighten to opening-range edge if it sits cleanly inside [min_r, risk]
    if orb_high > 0.0 and orb_low > 0.0:
        orb_edge = (orb_low - TICK_SIZE) if side == "LONG" else (orb_high + TICK_SIZE)
        orb_risk = (entry_px - orb_edge) if side == "LONG" else (orb_edge - entry_px)
        if min_r <= orb_risk < risk:
            risk = orb_risk
            basis = "ORB Edge"

    risk = max(round_tick(risk, 0), TICK_SIZE)
    if side == "LONG":
        sl = round_tick(entry_px - risk, -1)
        t1 = round_tick(entry_px + 2.0 * risk, 1)
    else:
        sl = round_tick(entry_px + risk, 1)
        t1 = round_tick(entry_px - 2.0 * risk, -1)
    actual_risk = max(abs(entry_px - sl), TICK_SIZE)
    risk_pct = round((actual_risk / max(entry_px, EPS)) * 100.0, 2)
    return sl, t1, actual_risk, risk_pct, basis


def _compute_hist_intraday_profiles(bars_5m_all, target_sess: str, lookback_days: int = 14):
    """
    Strictly causal 14-day intraday profile prior to target_sess (zero lookahead):
      - noise_sigma_by_min[m_close] : Zarattini-Aziz-Barbon (2024) 14-day mean |Close(t)/Open - 1|
      - avg_vol_by_min[m_open]      : 14-day mean 5m bar volume at exact clock slot m_open
    """
    by_sess = {}
    for b in bars_5m_all:
        s = b["sess"]
        if s >= target_sess:
            continue
        by_sess.setdefault(s, []).append(b)
    prior_sessions = sorted(by_sess.keys())[-lookback_days:]
    noise_acc = {}
    vol_acc = {}
    for s in prior_sessions:
        s_bars = by_sess[s]
        if not s_bars:
            continue
        s_open = float(s_bars[0]["o"])
        if s_open <= 0.0:
            continue
        for b in s_bars:
            mc = int(b["min_close"])
            mo = int(b["min_open"])
            abs_mv = abs(float(b["c"]) / s_open - 1.0)
            noise_acc.setdefault(mc, []).append(abs_mv)
            bv = float(b["v"] or 0.0)
            if bv > 0.0:
                vol_acc.setdefault(mo, []).append(bv)
    noise_sigma = {mc: (sum(vals) / float(len(vals))) for mc, vals in noise_acc.items() if vals}
    avg_vol = {mo: (sum(vals) / float(len(vals))) for mo, vals in vol_acc.items() if vals}
    return noise_sigma, avg_vol, len(prior_sessions)


def evaluate_post10_5checks(
    window_bars,
    eval_bar,
    side: str,
    ref_entry_px: float,
    risk_dist: float,
    fail_limit: int = DEFAULT_AUDIT_FAIL_LIMIT,
    *,
    daily_atr14: float = 0.0,
    prev_close: float = 0.0,
    prev_high: float = 0.0,
    prev_low: float = 0.0,
    prev_range: float = 0.0,
    noise_sigma_by_min=None,
    avg_vol_by_min=None,
    nifty_sess_ctx=None,
    deriv_ctx=None,
    orb_high: float = 0.0,
    orb_low: float = 0.0,
):
    """
    Global Top 5 Institutional Anti-Stall Continuation Audit (100% Causal, Live at Any Run Time >= 10:00 IST):
      G1. 14-Day Dynamic Noise-Area Escape      (Zarattini, Aziz & Barbon 2024 — Swiss Finance Institute)
      G2. Forced-Hedging OI Wall & Futures Fuel (Live Upstox Option Chain OI Wall / PCR / ΔOI + Futures OI;
                                                 falls back cleanly to Volume-Price Sponsorship Proxy in backtests)
      G3. Overnight-vs-Intraday + ATR Fuel Left (Lou-Polk-Skouras 2019 JF + Gao-Han-Li-Zhou 2018 JFE)
      G4. Order-Flow Persistence & Non-Climax   (HEC Montréal / Oxford / China OFI & Volume Persistence)
      G5. Prior-Day Clear Air + Residual NIFTY RS (Market Profile + Crabel + NSE/EU Residual Leadership)

    Evaluates strictly up to eval_bar (10:00, 11:00, 13:30, etc.) and returns exact failed_count (0..5) & failed_items.
    """
    sgn = 1 if side == "LONG" else -1
    day_high = max(float(b["h"]) for b in window_bars)
    day_low = min(float(b["l"]) for b in window_bars)
    day_rng = max(day_high - day_low, EPS)
    day_open = float(window_bars[0]["o"])
    cur_c = float(eval_bar["c"])
    m_close = int(eval_bar["min_close"])
    p_close = float(prev_close or day_open)
    atr14 = float(daily_atr14 or 0.0)
    if atr14 <= 0.0:
        atr14 = max(day_open * 0.015, day_rng)

    # ------------------------------------------------------------------
    # G1: 14-Day Dynamic Noise-Area Escape (Zarattini, Aziz & Barbon 2024)
    # ------------------------------------------------------------------
    sigma_t = None
    if isinstance(noise_sigma_by_min, dict) and noise_sigma_by_min:
        sigma_t = noise_sigma_by_min.get(m_close)
        if sigma_t is None:
            # Nearest historical clock slot <= m_close
            cand = [k for k in noise_sigma_by_min.keys() if k <= m_close]
            if cand:
                sigma_t = noise_sigma_by_min[max(cand)]
    if sigma_t is None or sigma_t <= 0.0:
        elapsed_frac = max(0.08, min(1.0, (m_close - SESSION_OPEN_MIN) / 375.0))
        sigma_t = 0.35 * (atr14 / max(p_close, EPS)) * math.sqrt(elapsed_frac)
    sigma_t = max(float(sigma_t), 0.0020)  # floor 0.20% to avoid zero-noise distortion
    upper_noise = max(day_open, p_close) * (1.0 + sigma_t)
    lower_noise = min(day_open, p_close) * (1.0 - sigma_t)
    if side == "LONG":
        g1 = (cur_c > upper_noise)
        g1_ref = max(day_open, p_close)
        g1_mv_pct = ((cur_c / max(g1_ref, EPS)) - 1.0) * 100.0
    else:
        g1 = (cur_c < lower_noise)
        g1_ref = min(day_open, p_close)
        g1_mv_pct = (1.0 - (cur_c / max(g1_ref, EPS))) * 100.0
    g1_val = f"{g1_mv_pct:+.2f}% vs {sigma_t*100:.2f}%"

    # ------------------------------------------------------------------
    # G2: Forced-Hedging Fuel (Live Upstox OI Wall / ΔOI / Futures OI; Proxy in Backtests)
    # ------------------------------------------------------------------
    if isinstance(deriv_ctx, dict) and deriv_ctx.get("live"):
        pcr = float(deriv_ctx.get("pcr") or 0.0)
        ce_chg = float(deriv_ctx.get("ce_oi_chg") or 0.0)
        pe_chg = float(deriv_ctx.get("pe_oi_chg") or 0.0)
        c_wall = float(deriv_ctx.get("call_wall") or 0.0)
        p_wall = float(deriv_ctx.get("put_wall") or 0.0)
        fut_oi_pct = float(deriv_ctx.get("fut_oi_chg_pct") or 0.0)
        if side == "LONG":
            wall_or_pcr = ((c_wall > 0.0 and cur_c >= c_wall * 0.997) or (pcr >= 0.85))
            oi_flow_ok = ((pe_chg > ce_chg and pe_chg > 0.0) or (ce_chg < 0.0))
            fut_ok = (fut_oi_pct >= 1.5) or (fut_oi_pct <= -1.5 and cur_c > day_open)
            g2 = (wall_or_pcr and (oi_flow_ok or fut_ok)) or (oi_flow_ok and fut_ok)
            w_str = f"CW {c_wall:.0f}" if c_wall > 0 else f"PCR {pcr:.2f}"
        else:
            wall_or_pcr = ((p_wall > 0.0 and cur_c <= p_wall * 1.003) or (0.0 < pcr <= 0.85))
            oi_flow_ok = ((ce_chg > pe_chg and ce_chg > 0.0) or (pe_chg < 0.0))
            fut_ok = (fut_oi_pct >= 1.5) or (fut_oi_pct <= -1.5 and cur_c < day_open)
            g2 = (wall_or_pcr and (oi_flow_ok or fut_ok)) or (oi_flow_ok and fut_ok)
            w_str = f"PW {p_wall:.0f}" if p_wall > 0 else f"PCR {pcr:.2f}"
        g2_name = "OI Wall & Futures Fuel"
        g2_val = f"PCR {pcr:.2f} · {w_str} · FutOI {fut_oi_pct:+.1f}%"
    else:
        # Causal Historical / Offline Proxy: directional volume skew + breakout follow-through
        pos_v = sum(float(b["v"]) for b in window_bars if ((b["c"] >= b["o"]) if side == "LONG" else (b["c"] <= b["o"])))
        neg_v = sum(float(b["v"]) for b in window_bars if ((b["c"] < b["o"]) if side == "LONG" else (b["c"] > b["o"])))
        vol_skew = pos_v / max(neg_v, 1.0)
        beyond_orb = (cur_c > orb_high) if (side == "LONG" and orb_high > 0) else ((cur_c < orb_low) if (side == "SHORT" and orb_low > 0) else ((cur_c - day_open) * sgn > 0))
        g2 = (vol_skew >= 1.25) and beyond_orb
        g2_name = "OI/Sponsorship Fuel"
        g2_val = f"VolSkew {vol_skew:.2f}x (Proxy)"

    # ------------------------------------------------------------------
    # G3: Overnight-vs-Intraday Tug-of-War + Morning ATR Fuel (JF 2019 + JFE 2018)
    #     Measure exhaustion strictly on 09:15–10:00 IB range so post-10:00 winners
    #     are NEVER penalized for expanding in the trade's favor!
    # ------------------------------------------------------------------
    gap_atr = abs(day_open - p_close) / max(atr14, EPS)
    intraday_mv = (cur_c - day_open) * sgn
    total_mv = (cur_c - p_close) * sgn
    intraday_share = (intraday_mv / max(total_mv, EPS)) if total_mv > 0 else (1.0 if intraday_mv > 0 else 0.0)
    not_gap_fade = (gap_atr <= 0.65) and (intraday_mv > 0.0) and (intraday_share >= 0.45)

    ib_window = [b for b in window_bars if int(b["min_close"]) <= AUDIT_START_MIN] or window_bars
    ib_high = max(float(b["h"]) for b in ib_window)
    ib_low = min(float(b["l"]) for b in ib_window)
    ib_rng_atr = max(ib_high - ib_low, EPS) / max(atr14, EPS)
    day_rng_atr = day_rng / max(atr14, EPS)
    # Post-10:00 winners that empirically break past 10:00 IB in trend direction prove fuel was NOT exhausted
    post10_expanded = (
        (m_close > AUDIT_START_MIN)
        and ((cur_c > ib_high) if side == "LONG" else (cur_c < ib_low))
        and (intraday_mv >= 0.50 * atr14)
    )
    atr_fuel_ok = (0.25 <= ib_rng_atr <= 0.75) or (post10_expanded and day_rng_atr >= 0.25)
    g3 = not_gap_fade and atr_fuel_ok
    g3_val = f"Gap {gap_atr:.2f}x · IB {ib_rng_atr:.2f}x · Day {day_rng_atr:.2f}x ATR"

    # ------------------------------------------------------------------
    # G4: Order-Flow Persistence & Structure Hold (Lunch-Hour & Flag Resilient)
    # ------------------------------------------------------------------
    post_open_bars = [b for b in window_bars if b["min_open"] >= SESSION_OPEN_MIN + 15] or window_bars
    recent_6 = post_open_bars[-6:]
    # Non-climax volume persistence vs 14-day clock-slot average (or vs opening 15m baseline)
    slot_ratios = []
    if isinstance(avg_vol_by_min, dict) and avg_vol_by_min:
        for b in recent_6:
            hv = float(avg_vol_by_min.get(int(b["min_open"])) or 0.0)
            if hv > 0.0:
                slot_ratios.append(float(b["v"] or 0.0) / hv)
    if slot_ratios:
        vol_persist = sum(slot_ratios) / float(len(slot_ratios))
        vol_ok = (vol_persist >= 1.00)
        vp_str = f"Vol {vol_persist:.2f}x"
    else:
        open_3 = window_bars[:3]
        avg_open_v = sum(float(b["v"] or 0.0) for b in open_3) / max(len(open_3), 1)
        avg_rec_v = sum(float(b["v"] or 0.0) for b in recent_6) / max(len(recent_6), 1)
        vol_persist = avg_rec_v / max(avg_open_v, EPS)
        vol_ok = (vol_persist >= 0.40)
        vp_str = f"VolRet {vol_persist*100:.0f}%"

    vw_ok = sum(1 for b in recent_6 if ((b["c"] > b["vwap"]) if side == "LONG" else (b["c"] < b["vwap"])))
    req_vw = min(4, len(recent_6))
    vwap_persist = ((cur_c > eval_bar["vwap"]) if side == "LONG" else (cur_c < eval_bar["vwap"])) and (vw_ok >= req_vw)
    # Bar-level Order-Flow Imbalance (CLV * Volume) over last 6 bars
    ofi_sum = 0.0
    for b in recent_6:
        br = max(float(b["h"]) - float(b["l"]), EPS)
        clv = ((2.0 * float(b["c"]) - float(b["h"]) - float(b["l"])) / br)
        ofi_sum += clv * float(b["v"] or 1.0)
    ofi_ok = (ofi_sum * sgn > 0.0)
    pos_range = ((cur_c - day_low) / day_rng) if side == "LONG" else ((day_high - cur_c) / day_rng)
    shallow_hold = (pos_range >= 0.60)
    pinned_extreme = (pos_range >= 0.80)
    # Require intact trend structure (VWAP + Hold >= 60%) AND at least one flow/dominance proof
    # (prevents false stall alerts during quiet NSE lunch hours or healthy bull/bear flags)
    g4 = vwap_persist and shallow_hold and (vol_ok or ofi_ok or pinned_extreme)
    g4_val = f"{vp_str} · VWAP {vw_ok}/{len(recent_6)} · Hold {pos_range*100:.0f}%"

    # ------------------------------------------------------------------
    # G5: Prior-Day Clear Air (PDH/PDL) + Residual Relative Strength vs NIFTY 50
    #     Dominant institutional leadership (RRS >= +0.75) overrides inside-day PDH/PDL.
    # ------------------------------------------------------------------
    p_hi = float(prev_high or 0.0)
    p_lo = float(prev_low or 0.0)
    if side == "LONG":
        clear_air = (cur_c > p_hi) if p_hi > 0.0 else (cur_c > day_open)
        ca_lbl = ">PDH" if clear_air else "<PDH"
    else:
        clear_air = (cur_c < p_lo) if p_lo > 0.0 else (cur_c < day_open)
        ca_lbl = "<PDL" if clear_air else ">PDL"
    nr_tag = " NR" if (prev_range > 0.0 and prev_range <= 0.85 * atr14) else ""

    stock_rs_atr = intraday_mv / max(atr14, EPS)
    rrs_spread = None
    if isinstance(nifty_sess_ctx, dict) and nifty_sess_ctx.get("bars"):
        nbars = nifty_sess_ctx["bars"]
        nc = nbars.get(m_close)
        if nc is None:
            cand = [k for k in nbars.keys() if k <= m_close]
            if cand:
                nc = nbars[max(cand)]
        if nc is not None and nifty_sess_ctx.get("open", 0.0) > 0.0:
            nifty_rs_atr = ((float(nc) - float(nifty_sess_ctx["open"])) * sgn) / max(float(nifty_sess_ctx.get("atr14") or 1.0), EPS)
            rrs_spread = stock_rs_atr - nifty_rs_atr
    if rrs_spread is not None:
        rrs_ok = (rrs_spread >= 0.15)
        dominant_leader = (rrs_spread >= 0.75)
        g5 = (clear_air and rrs_ok) or dominant_leader
        ldr_tag = " Leader" if ((not clear_air) and dominant_leader) else ""
        g5_val = f"{ca_lbl}{nr_tag} ·{ldr_tag} RRS {rrs_spread:+.2f}"
    else:
        rrs_ok = (stock_rs_atr >= 0.25)
        dominant_leader = (stock_rs_atr >= 0.85)
        g5 = (clear_air and rrs_ok) or dominant_leader
        ldr_tag = " Leader" if ((not clear_air) and dominant_leader) else ""
        g5_val = f"{ca_lbl}{nr_tag} ·{ldr_tag} RS {stock_rs_atr:+.2f} ATR"

    checks = [
        {"id": "G1", "name": "14d Noise-Area Escape",       "passed": g1, "val": g1_val},
        {"id": "G2", "name": g2_name,                       "passed": g2, "val": g2_val},
        {"id": "G3", "name": "Tug-of-War + ATR Fuel",       "passed": g3, "val": g3_val},
        {"id": "G4", "name": "OFI & Non-Climax Vol",        "passed": g4, "val": g4_val},
        {"id": "G5", "name": "Clear Air + NIFTY RRS",       "passed": g5, "val": g5_val},
    ]
    failed_items = [f"{d['id']} {d['name']} ({d['val']})" for d in checks if not d["passed"]]
    passed_items = [f"{d['id']} {d['name']} ({d['val']})" for d in checks if d["passed"]]
    failed_cnt = len(failed_items)
    passed_cnt = len(passed_items)
    stall_risk = (failed_cnt >= fail_limit)
    if failed_cnt == 0:
        verdict = "ALL-DAY TREND (0/5 Failed)"
    elif not stall_risk:
        verdict = f"CONFIRMED TREND ({failed_cnt}/5 Failed)"
    else:
        verdict = f"STALL RISK ({failed_cnt}/5 Failed)"

    return {
        "evaluated": True,
        "time": eval_bar["ts_lbl"],
        "failed_count": failed_cnt,
        "passed_count": passed_cnt,
        "failed_items": failed_items,
        "passed_items": passed_items,
        "checks": checks,
        "verdict": verdict,
        "stall_risk": stall_risk,
    }


def evaluate_symbol_session(
    symbol: str,
    bars_1m,
    target_sess: str,
    mode: str = "STOCK_FNO",
    orb_min: int = DEFAULT_ORB_MIN,
    exit_style: str = "",
    daily_ctx=None,
    target_meta=None,
    capital: float = DEFAULT_CAPITAL,
    risk_pct_cap: float = DEFAULT_RISK_PCT,
    min_rvol: float = DEFAULT_MIN_RVOL,
    min_atr_pct: float = DEFAULT_MIN_ATR_PCT,
    entry_cutoff_min: int = DEFAULT_ENTRY_CUTOFF_MIN,
    audit_action: str = "report",
    audit_fail_limit: int = DEFAULT_AUDIT_FAIL_LIMIT,
    live_audit: bool = True,
    nifty_ctx=None,
    deriv_ctx=None,
    max_reentries: int = DEFAULT_MAX_REENTRIES,
    rvol_mode: str = DEFAULT_RVOL_MODE,
):
    """
    Evaluate ONE symbol on ONE trading session using 100% strictly causal bars (zero lookahead!).
    Keeps all existing RVOL + ORB + VWAP + Pullback + SL/T1/EMA20/EOD logic intact,
    and layers the Global Top 5 post-10:00 IST anti-stall checks with exact Failed Count (0/5..5/5).
    """
    is_idx = (mode == "INDEX_OPTIONS")
    prof = SL_PROFILES.get(mode, SL_PROFILES["STOCK_FNO"])
    ex_style = (exit_style or prof["default_exit"]).lower()  # "options" | "eod"
    eod_min = EOD_EXIT_CASH_MIN if ex_style == "eod" else EOD_EXIT_OPTIONS_MIN

    # Slice bars strictly up to target_sess (zero future session leakage!)
    hist_1m = [b for b in bars_1m if b["sess"] <= target_sess]
    day_1m = [b for b in hist_1m if b["sess"] == target_sess]
    if not day_1m:
        return None

    # Resample to 5m (execution bars) and 15m (trailing EMA20 bars)
    bars_5m_all = resample_session_bars(hist_1m, 5)
    bars_15m_all = resample_session_bars(hist_1m, 15)
    # Attach strictly causal 5m EMA(9) and EMA(20) for post-10:00 Check 4 (Smooth Efficiency + EMA)
    c5_all = [b["c"] for b in bars_5m_all]
    e9_5m_all = compute_ema(c5_all, 9)
    e20_5m_all = compute_ema(c5_all, 20)
    for b5, v9, v20 in zip(bars_5m_all, e9_5m_all, e20_5m_all):
        b5["ema9"] = round(v9, 2)
        b5["ema20"] = round(v20, 2)

    day_5m = [b for b in bars_5m_all if b["sess"] == target_sess]
    day_15m = [b for b in bars_15m_all if b["sess"] == target_sess]
    if not day_5m:
        return None

    # Strictly causal 15m EMA(20) computed across multi-day 15m history
    ema20_15m_vals = compute_ema([b["c"] for b in bars_15m_all], 20)
    # Map each completed 15m bar's close-time -> (15m_close, 15m_ema20) for target_sess
    ema20_15m_by_min = {}
    for b15, e20 in zip(bars_15m_all, ema20_15m_vals):
        if b15["sess"] == target_sess:
            ema20_15m_by_min[b15["min_close"]] = (b15["c"], round(e20, 2))

    # Prior-day causal Daily ATR(14) & Prev Close
    d_info = None
    if isinstance(daily_ctx, dict):
        d_info = daily_ctx.get(target_sess) or daily_ctx.get("__LATEST__")
    if not d_info:
        d_bars = derive_daily_from_intraday(hist_1m)
        d_map = compute_daily_atr_by_session(d_bars)
        d_info = d_map.get(target_sess) or d_map.get("__LATEST__") or {}

    daily_atr14 = float(d_info.get("daily_atr14") or d_info.get("atr14") or 0.0)
    prev_close = float(d_info.get("prev_close") or day_1m[0]["o"])
    prev_high = float(d_info.get("prev_high") or 0.0)
    prev_low = float(d_info.get("prev_low") or 0.0)
    prev_range = float(d_info.get("prev_range") or (max(prev_high - prev_low, 0.0) if (prev_high > 0 and prev_low > 0) else 0.0))
    daily_atr_pct = float(d_info.get("daily_atr_pct") or d_info.get("atr_pct") or ((daily_atr14 / max(prev_close, EPS)) * 100.0))
    noise_sigma_by_min, avg_vol_by_min, _ = _compute_hist_intraday_profiles(bars_5m_all, target_sess, lookback_days=14)
    nifty_sess_ctx = nifty_ctx.get(target_sess) if isinstance(nifty_ctx, dict) else None

    # Step 1: Opening Range Formation [09:15, 09:15 + orb_min)
    open_end = SESSION_OPEN_MIN + orb_min
    orb_1m = [b for b in day_1m if SESSION_OPEN_MIN <= b["min"] < open_end]
    # Check if opening range window is complete (either we have bars >= open_end or last 1m bar is open_end - 1)
    orb_complete = bool(orb_1m) and (day_1m[-1]["min"] >= open_end - 1)
    if not orb_complete:
        return {
            "symbol": symbol, "session": target_sess, "qualified": False,
            "reject_reason": f"Opening range ({orb_min}m) still forming",
            "rvol": 0.0, "daily_atr_pct": round(daily_atr_pct, 2),
        }

    orb_open = float(orb_1m[0]["o"])
    orb_high = max(float(b["h"]) for b in orb_1m)
    orb_low = min(float(b["l"]) for b in orb_1m)
    orb_close = float(orb_1m[-1]["c"])
    orb_mid = 0.5 * (orb_high + orb_low)
    orb_range = max(orb_high - orb_low, EPS)
    orb_body_pct = abs(orb_close - orb_open) / orb_range

    open_rvol, today_open_vol, avg_open_vol, hist_days = compute_opening_rvol(hist_1m, target_sess, orb_min=orb_min)
    # Causal Cumulative Session RVOL:
    # - In live/snapshot scans (live_audit=True): uses [09:15, current last bar] (exact point-in-time).
    # - In full-day backtests (live_audit=False): caps strictly at 10:00 IST so afternoon volume NEVER leaks!
    last_1m_end = int(day_1m[-1]["min"]) + 1
    cum_rvol_end = last_1m_end if live_audit else min(last_1m_end, AUDIT_START_MIN)
    cum_rvol, today_cum_vol, _, _ = compute_cumulative_rvol(hist_1m, target_sess, cutoff_min=cum_rvol_end)

    rmode = (rvol_mode or DEFAULT_RVOL_MODE).lower()
    if rmode == "open":
        rvol = open_rvol
    elif rmode == "session":
        rvol = cum_rvol
    else:
        rvol = round(max(open_rvol, cum_rvol), 2)

    # Stock-in-Play eligibility check
    last_bar = day_5m[-1]
    ltp = float(last_bar["c"])
    vwap_now = float(last_bar["vwap"])
    day_chg_pct = round(((ltp - prev_close) / max(prev_close, EPS)) * 100.0, 2)

    if not is_idx:
        if rvol < min_rvol:
            return {
                "symbol": symbol, "session": target_sess, "qualified": False,
                "reject_reason": f"RVOL {rvol:.2f}x (Open {open_rvol:.1f}x / Sess {cum_rvol:.1f}x) < {min_rvol:.1f}x",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "day_chg_pct": day_chg_pct,
            }
        if daily_atr_pct < min_atr_pct:
            return {
                "symbol": symbol, "session": target_sess, "qualified": False,
                "reject_reason": f"Daily ATR {daily_atr_pct:.2f}% < {min_atr_pct:.1f}%",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "day_chg_pct": day_chg_pct,
            }

    post_bars = [b for b in day_5m if b["min_open"] >= open_end]
    is_doji = (orb_body_pct < 0.10 or abs(orb_close - orb_open) < TICK_SIZE)
    # Classic Opening Catalyst: Opening 5m RVOL qualified & non-Doji -> 100% original 1st-candle direction lock
    # Post-09:20 Session Surge: Woke up AFTER 09:20 (quiet open or opening Doji, but Cum Session RVOL >= min_rvol)
    is_session_surge = (not is_idx) and (rmode != "open") and (cum_rvol >= min_rvol) and ((open_rvol < min_rvol) or is_doji)
    rvol_source = "SESSION" if is_session_surge else ("SESSION" if (cum_rvol > open_rvol and rmode != "open") else "OPEN")
    eff_entry_cutoff = max(entry_cutoff_min, PULLBACK_CUTOFF_MIN) if is_session_surge else entry_cutoff_min
    qh, qm = divmod(open_end, 60)
    qualify_time = (
        find_session_qualify_time(hist_1m, target_sess, cum_rvol_end, min_rvol)
        if is_session_surge
        else f"{qh:02d}:{qm:02d}"
    ) or f"{qh:02d}:{qm:02d}"

    if not is_session_surge:
        # 1st Candle Direction Lock (Green = LONG only, Red = SHORT only, Doji = SKIP)
        if is_doji:
            return {
                "symbol": symbol, "session": target_sess, "qualified": False,
                "reject_reason": "Opening candle Doji (no directional bias)",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "day_chg_pct": day_chg_pct,
            }
        side = "LONG" if orb_close > orb_open else "SHORT"
    else:
        # Strictly causal direction for post-09:20 Session Surge movers:
        # Lock to the FIRST 5m bar that cleanly breaks ORB High/Low with VWAP alignment (before 12:30 IST).
        side = None
        up_trig = round_tick(orb_high + TICK_SIZE, 1)
        dn_trig = round_tick(orb_low - TICK_SIZE, -1)
        for pb in post_bars:
            if int(pb["min_close"]) > eff_entry_cutoff:
                break
            if float(pb["h"]) >= up_trig and float(pb["c"]) > float(pb["vwap"]) and float(pb["c"]) > orb_high:
                side = "LONG"
                break
            if float(pb["l"]) <= dn_trig and float(pb["c"]) < float(pb["vwap"]) and float(pb["c"]) < orb_low:
                side = "SHORT"
                break
        if side is None:
            # Still coiling inside ORB with elevated session volume: infer current live bias from LTP vs VWAP/Open
            if ltp > vwap_now and ltp >= orb_open:
                side = "LONG"
            elif ltp < vwap_now and ltp <= orb_open:
                side = "SHORT"
            else:
                side = "LONG" if ltp >= orb_open else "SHORT"

    sgn = 1 if side == "LONG" else -1
    entry_trigger = round_tick(orb_high + TICK_SIZE, 1) if side == "LONG" else round_tick(orb_low - TICK_SIZE, -1)
    spot_sl, tgt_1, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
        entry_trigger, daily_atr14, side, mode, orb_high, orb_low
    )

    # Step 2–4: Strictly Causal Bar-by-Bar Execution & Exit Replay (after opening range!)
    atr_5m_series = compute_wilder_atr(
        [b["h"] for b in day_5m], [b["l"] for b in day_5m], [b["c"] for b in day_5m], period=14
    )
    atr_5m_by_open = {b["min_open"]: a for b, a in zip(day_5m, atr_5m_series)}

    state = "PENDING"  # PENDING -> ACTIVE | IN_TREND -> WAIT_REENTRY -> SL_HIT | TRAIL_EXIT | EOD_EXIT | EXPIRED
    entry_time = ""
    entry_px = entry_trigger
    active_sl = spot_sl
    sl_stage = "INIT"
    t1_booked = False
    peak_r = 0.0
    exit_time = ""
    exit_px = 0.0
    exit_reason = ""
    realized_r = 0.0
    prior_realized_r = 0.0
    reentry_count = 0
    first_sl_time = ""
    first_sl_px = 0.0
    reentry_watching = False
    setup_kind = "SESSION SURGE" if is_session_surge else "ORB BREAKOUT"
    pullback_time = ""
    pullback_px = 0.0
    latest_ema20_15m = 0.0
    ib_bars_10am = [b for b in day_5m if b["min_close"] <= AUDIT_START_MIN]
    audit_res = {
        "evaluated": False, "time": "", "failed_count": None, "passed_count": None,
        "failed_items": [], "passed_items": [], "checks": [],
        "verdict": "WAITING 10:00 IST", "stall_risk": False,
    }

    for b in post_bars:
        m_close = int(b["min_close"])
        m_open = int(b["min_open"])
        bo, bh, bl, bc, bvw = float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"]), float(b["vwap"])
        if m_close in ema20_15m_by_min:
            latest_ema20_15m = ema20_15m_by_min[m_close][1]

        # Evaluate the Global Top 5 Post-10:00 Anti-Stall Checks cleanly once session reaches 10:00 IST
        if (not audit_res["evaluated"]) and m_close >= AUDIT_START_MIN and ib_bars_10am:
            ref_px = entry_px if entry_time else entry_trigger
            audit_res = evaluate_post10_5checks(
                ib_bars_10am, b, side, ref_px, risk_dist, fail_limit=audit_fail_limit,
                daily_atr14=daily_atr14, prev_close=prev_close, prev_high=prev_high,
                prev_low=prev_low, prev_range=prev_range,
                noise_sigma_by_min=noise_sigma_by_min, avg_vol_by_min=avg_vol_by_min,
                nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
                orb_high=orb_high, orb_low=orb_low,
            )

        if state == "PENDING":
            if m_close > eff_entry_cutoff:
                state = "EXPIRED"
                exit_reason = f"No breakout before {eff_entry_cutoff // 60:02d}:{eff_entry_cutoff % 60:02d} IST"
                break
            # Trigger check: exact ORB break + VWAP alignment (zero fakeout wicks!)
            triggered = (
                (bh >= entry_trigger and bc > bvw and bc > orb_mid)
                if side == "LONG"
                else (bl <= entry_trigger and bc < bvw and bc < orb_mid)
            )
            # For post-09:20 Session Surge breakouts after 10:00 IST, require causal 5-Check Audit to be TREND OK
            if triggered and is_session_surge and m_close >= AUDIT_START_MIN:
                causal_win = [xb for xb in day_5m if int(xb["min_close"]) <= m_close]
                ss_aud = evaluate_post10_5checks(
                    causal_win, b, side, entry_trigger, risk_dist, fail_limit=audit_fail_limit,
                    daily_atr14=daily_atr14, prev_close=prev_close, prev_high=prev_high,
                    prev_low=prev_low, prev_range=prev_range,
                    noise_sigma_by_min=noise_sigma_by_min, avg_vol_by_min=avg_vol_by_min,
                    nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
                    orb_high=orb_high, orb_low=orb_low,
                )
                if ss_aud["stall_risk"]:
                    triggered = False
            if triggered:
                # Realistic fill: exact trigger price (or bar open if gapped past trigger)
                if side == "LONG":
                    entry_px = round_tick(max(entry_trigger, bo) if bo > entry_trigger else entry_trigger, 0)
                else:
                    entry_px = round_tick(min(entry_trigger, bo) if bo < entry_trigger else entry_trigger, 0)
                spot_sl, tgt_1, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
                    entry_px, daily_atr14, side, mode, orb_high, orb_low
                )
                active_sl = spot_sl
                sl_stage = "INIT"
                entry_time = b["ts_lbl"]
                state = "ACTIVE"

                # Conservative same-bar adverse check (if entry bar itself whipped straight to SL!)
                same_bar_sl = (bl <= active_sl and bc < entry_px) if side == "LONG" else (bh >= active_sl and bc > entry_px)
                if same_bar_sl:
                    prior_realized_r = round(prior_realized_r - 1.0, 2)
                    realized_r = prior_realized_r
                    exit_time = b["ts_lbl"]
                    exit_px = active_sl
                    exit_reason = f"SL hit ({active_sl:.2f})"
                    if reentry_count < max_reentries and m_close < entry_cutoff_min:
                        first_sl_time = exit_time
                        first_sl_px = exit_px
                        state = "WAIT_REENTRY"
                        continue
                    state = "SL_HIT"
                    break

                # Update favorable excursion on entry bar
                fav_px = bh if side == "LONG" else bl
                peak_r = max(peak_r, ((fav_px - entry_px) * sgn) / max(risk_dist, EPS))
                if ex_style == "options" and peak_r >= 2.0:
                    t1_booked = True
                    active_sl = entry_px
                    sl_stage = "BE LOCK (0R)"
                elif ex_style == "eod" and peak_r >= 1.5:
                    active_sl = entry_px
                    sl_stage = "BE LOCK (0R)"

        elif state == "WAIT_REENTRY":
            # 1 Causal Re-Entry after early morning shakeout (before 11:30 IST)
            if m_close > entry_cutoff_min:
                state = "SL_HIT"
                exit_time = first_sl_time
                exit_px = first_sl_px
                realized_r = prior_realized_r
                exit_reason = f"SL hit ({first_sl_px:.2f}) · No reclaim before {entry_cutoff_min // 60:02d}:{entry_cutoff_min % 60:02d}"
                break
            # Strict reclaim: 5m bar CLOSES back past ORB trigger, on right side of VWAP, in trend direction
            reclaimed = (
                (bc >= entry_trigger and bc > bvw and bc > bo)
                if side == "LONG"
                else (bc <= entry_trigger and bc < bvw and bc < bo)
            )
            if reclaimed:
                # If >= 10:00 IST, require causal 5-Check Audit to be TREND OK (not STALL RISK) before re-entering
                reentry_audit_ok = True
                if m_close >= AUDIT_START_MIN:
                    causal_window = [xb for xb in day_5m if int(xb["min_close"]) <= m_close]
                    re_aud = evaluate_post10_5checks(
                        causal_window, b, side, bc, risk_dist, fail_limit=audit_fail_limit,
                        daily_atr14=daily_atr14, prev_close=prev_close, prev_high=prev_high,
                        prev_low=prev_low, prev_range=prev_range,
                        noise_sigma_by_min=noise_sigma_by_min, avg_vol_by_min=avg_vol_by_min,
                        nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
                        orb_high=orb_high, orb_low=orb_low,
                    )
                    reentry_audit_ok = not re_aud["stall_risk"]
                if reentry_audit_ok:
                    reentry_count += 1
                    entry_px = round_tick(bc, 0)
                    spot_sl, tgt_1, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
                        entry_px, daily_atr14, side, mode, orb_high, orb_low
                    )
                    active_sl = spot_sl
                    sl_stage = "INIT"
                    t1_booked = False
                    peak_r = 0.0
                    entry_time = b["ts_lbl"]
                    exit_time = ""
                    exit_px = 0.0
                    exit_reason = ""
                    setup_kind = "RE-ENTRY (2ND)"
                    state = "ACTIVE"

        elif state in ("ACTIVE", "IN_TREND"):
            # 1. CONSERVATIVE SL CHECK FIRST (SL-before-Target guarantees honest backtest!)
            sl_hit = (bl <= active_sl) if side == "LONG" else (bh >= active_sl)
            if sl_hit:
                exit_time = b["ts_lbl"]
                exit_px = active_sl
                rem_r = ((active_sl - entry_px) * sgn) / max(risk_dist, EPS)
                if t1_booked:
                    # 50% booked at +2.0R, 50% exited at active_sl (BE or profit lock)
                    realized_r = round(prior_realized_r + 0.5 * 2.0 + 0.5 * rem_r, 2)
                    state = "TRAIL_EXIT"
                    exit_reason = f"50% @ +2.0R + 50% @ {sl_stage} ({active_sl:.2f})"
                elif sl_stage != "INIT":
                    realized_r = round(prior_realized_r + rem_r, 2)
                    state = "TRAIL_EXIT"
                    exit_reason = f"Protected {sl_stage} hit ({active_sl:.2f}, Peak +{peak_r:.1f}R)"
                else:
                    prior_realized_r = round(prior_realized_r - 1.0, 2)
                    realized_r = prior_realized_r
                    if reentry_count < max_reentries and m_close < entry_cutoff_min:
                        first_sl_time = exit_time
                        first_sl_px = exit_px
                        exit_reason = f"SL hit ({active_sl:.2f})"
                        state = "WAIT_REENTRY"
                        continue
                    state = "SL_HIT"
                    exit_reason = (
                        f"Re-Entry SL hit ({active_sl:.2f}) · Net {realized_r:+.1f}R"
                        if reentry_count > 0
                        else f"SL hit ({active_sl:.2f})"
                    )
                break

            # 1b. Optional 10:00 IST Auto-Action (only if user selects --audit-action exit_10 or tight_sl; default 'report' keeps existing logic untouched)
            if audit_res["evaluated"] and m_close == AUDIT_START_MIN and audit_res["stall_risk"]:
                cur_r_10 = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                if audit_action == "exit_10":
                    exit_time = b["ts_lbl"]
                    exit_px = bc
                    leg_r = (0.5 * 2.0 + 0.5 * cur_r_10) if t1_booked else cur_r_10
                    realized_r = round(prior_realized_r + leg_r, 2)
                    state = "STALL_EXIT_10AM"
                    exit_reason = f"10:00 Stall Exit (Failed {audit_res['failed_count']}/5)"
                    break
                elif audit_action == "tight_sl":
                    if cur_r_10 > 0.15:
                        tight = round_tick(entry_px, 0)
                        sl_stage = f"10AM TIGHT BE (Fail {audit_res['failed_count']}/5)"
                    else:
                        tight = round_tick(bl if side == "LONG" else bh, -1 if side == "LONG" else 1)
                        sl_stage = f"10AM STALL SL (Fail {audit_res['failed_count']}/5)"
                    active_sl = max(active_sl, tight) if side == "LONG" else min(active_sl, tight)

            # 2. Update favorable peak & lock BE / book T1
            fav_px = bh if side == "LONG" else bl
            bar_r = ((fav_px - entry_px) * sgn) / max(risk_dist, EPS)
            if bar_r > peak_r:
                peak_r = bar_r

            if ex_style == "options":
                if (not t1_booked) and peak_r >= 2.0:
                    t1_booked = True
                    active_sl = max(active_sl, entry_px) if side == "LONG" else min(active_sl, entry_px)
                    sl_stage = "BE LOCK (0R)"
                # 15-minute EMA(20) trailing exit for remaining 50% after T1 (+2.0R)
                if t1_booked and m_close in ema20_15m_by_min:
                    c15, e20_15 = ema20_15m_by_min[m_close]
                    ema_broke = (c15 < e20_15) if side == "LONG" else (c15 > e20_15)
                    if ema_broke:
                        exit_time = b["ts_lbl"]
                        exit_px = bc
                        rem_r = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                        realized_r = round(prior_realized_r + 0.5 * 2.0 + 0.5 * rem_r, 2)
                        state = "TRAIL_EXIT"
                        exit_reason = f"50% @ +2.0R + 50% 15m EMA20 exit ({e20_15:.2f})"
                        break
            else:
                # Pure Zarattini EOD Quant: lock BE at +1.5R, ride fat tail to 15:15 IST!
                if peak_r >= 1.5 and sl_stage == "INIT":
                    active_sl = entry_px
                    sl_stage = "BE LOCK (0R)"

            # 3. Mandatory Intraday Square-Off (15:10 IST Options / 15:15 IST Cash)
            if m_close >= eod_min:
                exit_time = b["ts_lbl"]
                exit_px = bc
                end_r = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                leg_r = (0.5 * 2.0 + 0.5 * end_r) if t1_booked else end_r
                realized_r = round(prior_realized_r + leg_r, 2)
                state = "EOD_EXIT"
                exit_reason = f"Intraday EOD Square-Off @ {b['ts_lbl']} IST"
                break

            # 4. SMB Capital 2nd-Chance Pullback detector (mid-morning VWAP / ORB edge retest)
            cur_r_now = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
            if m_close <= PULLBACK_CUTOFF_MIN and peak_r >= 0.60 and (not t1_booked):
                a5 = float(atr_5m_by_open.get(m_open) or (risk_dist * 0.5))
                if side == "LONG":
                    touched_val = (bl <= max(bvw, orb_high) + 0.25 * a5)
                    resumed = (bc > bo and bc > bvw and bc > orb_high)
                else:
                    touched_val = (bh >= min(bvw, orb_low) - 0.25 * a5)
                    resumed = (bc < bo and bc < bvw and bc < orb_low)
                if touched_val and resumed:
                    pullback_time = b["ts_lbl"]
                    pullback_px = bc
                    setup_kind = "2ND-CHANCE PULLBACK"

            # 5. Live actionable entry zone (-0.35R .. +0.55R from entry, OR fresh 2nd-Chance pullback bar)
            if (-0.35 <= cur_r_now <= 0.55) and (not t1_booked):
                state = "ACTIVE"
            elif pullback_time == b["ts_lbl"]:
                state = "ACTIVE"
            else:
                state = "IN_TREND"

    # If snapshot ended while waiting for a pre-11:30 re-entry, display honestly as SL_HIT (with watch flag)
    if state == "WAIT_REENTRY":
        reentry_watching = True
        state = "SL_HIT"
        exit_time = first_sl_time
        exit_px = first_sl_px
        realized_r = prior_realized_r
        exit_reason = f"SL hit ({first_sl_px:.2f}) · Watching 1x Re-Entry till {entry_cutoff_min // 60:02d}:{entry_cutoff_min % 60:02d}"

    # Live / Snapshot 5-Check Audit as of current run time (whenever session >= 10:00 IST):
    # - In live scans & point-in-time snapshots (live_audit=True), re-evaluate on all bars 09:15..now so running
    #   at 10:00, 11:00, or 13:30 always shows the exact LIVE failed count & failed items as of that run time.
    # - In multi-day full-session backtests (live_audit=False), keep the causal 10:00 IST snapshot score.
    if day_5m[-1]["min_close"] >= AUDIT_START_MIN:
        ref_px = entry_px if entry_time else entry_trigger
        if live_audit:
            audit_res = evaluate_post10_5checks(
                day_5m, day_5m[-1], side, ref_px, risk_dist, fail_limit=audit_fail_limit,
                daily_atr14=daily_atr14, prev_close=prev_close, prev_high=prev_high,
                prev_low=prev_low, prev_range=prev_range,
                noise_sigma_by_min=noise_sigma_by_min, avg_vol_by_min=avg_vol_by_min,
                nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
                orb_high=orb_high, orb_low=orb_low,
            )
        elif (not audit_res["evaluated"]) and ib_bars_10am:
            b10 = next((b for b in day_5m if b["min_close"] >= AUDIT_START_MIN), day_5m[-1])
            audit_res = evaluate_post10_5checks(
                ib_bars_10am, b10, side, ref_px, risk_dist, fail_limit=audit_fail_limit,
                daily_atr14=daily_atr14, prev_close=prev_close, prev_high=prev_high,
                prev_low=prev_low, prev_range=prev_range,
                noise_sigma_by_min=noise_sigma_by_min, avg_vol_by_min=avg_vol_by_min,
                nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
                orb_high=orb_high, orb_low=orb_low,
            )

    # Compute honest NET unrealized R (including any prior -1.0R morning shakeout if re-entered!)
    cur_leg_r = round(((ltp - entry_px) * sgn) / max(risk_dist, EPS), 2) if state in ("ACTIVE", "IN_TREND") else 0.0
    cur_move_pct = round(((ltp - entry_px) * sgn / max(entry_px, EPS)) * 100.0, 2) if entry_time else 0.0
    if state in ("ACTIVE", "IN_TREND"):
        leg_blended = (0.5 * 2.0 + 0.5 * cur_leg_r) if t1_booked else cur_leg_r
        blended_open_r = round(prior_realized_r + leg_blended, 2)
    else:
        blended_open_r = round(realized_r, 2)

    # Exact Option Strike + Exact 1%-Risk Position Sizing
    strike_info = None
    qty_label = ""
    risk_inr = 0
    risk_budget = max(0.0, float(capital or 0.0) * (float(risk_pct_cap or 1.0) / 100.0))
    if mode in ("STOCK_FNO", "INDEX_OPTIONS") and target_meta:
        strike_info = select_atm_option_strike(target_meta, side, entry_px, prefer_itm1=False)
        if strike_info and strike_info["lot_size"] > 0:
            per_lot_risk = max(1.0, risk_dist * strike_info["est_delta"] * strike_info["lot_size"])
            lots = max(1, int(risk_budget // per_lot_risk)) if risk_budget > 0 else 1
            risk_inr = int(round(lots * per_lot_risk))
            qty_label = f"{lots} Lot ({lots * strike_info['lot_size']} qty) · ~Rs.{risk_inr:,} risk"
    else:
        shares = max(1, int(risk_budget // max(risk_dist, EPS))) if risk_budget > 0 else 1
        risk_inr = int(round(shares * risk_dist))
        qty_label = f"{shares} sh · ~Rs.{risk_inr:,} risk"

    action_label = (
        ("BUY CASH" if side == "LONG" else "SELL CASH")
        if mode == "CASH_EQUITY"
        else ("BUY CE" if side == "LONG" else "BUY PE")
    )

    return {
        "symbol": symbol,
        "session": target_sess,
        "qualified": True,
        "mode": mode,
        "side": side,
        "action_label": action_label,
        "setup_kind": setup_kind,
        "status": state,
        "rvol": rvol,
        "open_rvol": open_rvol,
        "cum_rvol": cum_rvol,
        "rvol_source": rvol_source,
        "is_session_surge": is_session_surge,
        "today_open_vol": int(today_open_vol),
        "today_cum_vol": int(today_cum_vol),
        "hist_days_rvol": hist_days,
        "daily_atr14": round(daily_atr14, 2),
        "daily_atr_pct": round(daily_atr_pct, 2),
        "orb_min": orb_min,
        "orb_high": round(orb_high, 2),
        "orb_low": round(orb_low, 2),
        "qualify_time": qualify_time,
        "entry_trigger": entry_trigger,
        "entry_time": entry_time,
        "entry_px": round(entry_px, 2),
        "pullback_time": pullback_time,
        "pullback_px": round(pullback_px, 2),
        "spot_sl": round(active_sl, 2),
        "initial_sl": round(spot_sl, 2),
        "sl_stage": sl_stage,
        "sl_basis": sl_basis,
        "risk_dist": round(risk_dist, 2),
        "risk_pct": risk_pct,
        "target_1": round(tgt_1, 2),
        "t1_booked": t1_booked,
        "trail_ema20_15m": round(latest_ema20_15m, 2),
        "eod_time": f"{eod_min // 60:02d}:{eod_min % 60:02d} IST",
        "exit_style": ex_style,
        "ltp": round(ltp, 2),
        "vwap": round(vwap_now, 2),
        "day_chg_pct": day_chg_pct,
        "peak_r": round(peak_r, 2),
        "move_pct": cur_move_pct,
        "move_r": blended_open_r,
        "exit_time": exit_time,
        "exit_px": round(exit_px, 2),
        "exit_reason": exit_reason,
        "realized_r": round(realized_r, 2),
        "prior_realized_r": round(prior_realized_r, 2),
        "reentry_count": reentry_count,
        "first_sl_time": first_sl_time,
        "reentry_watching": reentry_watching,
        "strike_info": strike_info,
        "qty_label": qty_label,
        "risk_inr": risk_inr,
        "audit_evaluated": audit_res["evaluated"],
        "audit_time": audit_res["time"],
        "audit_failed_count": audit_res["failed_count"],
        "audit_passed_count": audit_res["passed_count"],
        "audit_failed_items": audit_res["failed_items"],
        "audit_passed_items": audit_res["passed_items"],
        "audit_checks": audit_res["checks"],
        "audit_verdict": audit_res["verdict"],
        "audit_stall_risk": audit_res["stall_risk"],
    }


def select_top_stocks_in_play(results, top_n: int = DEFAULT_TOP_N, rvol_mode: str = DEFAULT_RVOL_MODE):
    """
    Balanced Top-N Institutional Selection:
      - rvol_mode == 'open'    : Top N strictly by Opening 5m/15m RVOL descending.
      - rvol_mode == 'session' : Top N strictly by Cumulative Session RVOL (09:15..now) descending.
      - rvol_mode == 'both'    : Guaranteed balanced blend — Top ~60% by Opening RVOL + Top ~40%
                                 distinct stocks by Cumulative Session RVOL, so 1-candle opening spikes
                                 can NEVER crowd out sustained post-09:20 institutional movers (e.g. NAUKRI/TATAELXSI)!
    """
    quals = [r for r in (results or []) if r and r.get("qualified")]
    n = max(1, int(top_n or DEFAULT_TOP_N))
    rmode = (rvol_mode or DEFAULT_RVOL_MODE).lower()
    if rmode == "open":
        quals.sort(key=lambda x: (float(x.get("open_rvol", x.get("rvol")) or 0.0), float(x.get("daily_atr_pct") or 0.0)), reverse=True)
        return quals[:n]
    if rmode == "session":
        quals.sort(key=lambda x: (float(x.get("cum_rvol", x.get("rvol")) or 0.0), float(x.get("daily_atr_pct") or 0.0)), reverse=True)
        return quals[:n]

    # Balanced "both" mode: reserve ~60% slots for Opening RVOL catalysts & ~40% for Cumulative Session RVOL movers
    open_quota = max(1, int(math.ceil(n * 0.60)))
    by_open = sorted(quals, key=lambda x: (float(x.get("open_rvol", x.get("rvol")) or 0.0), float(x.get("cum_rvol") or 0.0)), reverse=True)
    by_sess = sorted(quals, key=lambda x: (float(x.get("cum_rvol", x.get("rvol")) or 0.0), float(x.get("open_rvol") or 0.0)), reverse=True)

    picked = []
    seen = set()
    for r in by_open:
        if len(picked) >= open_quota:
            break
        sym = r["symbol"]
        if sym not in seen:
            seen.add(sym)
            picked.append(r)
    for r in by_sess:
        if len(picked) >= n:
            break
        sym = r["symbol"]
        if sym not in seen:
            seen.add(sym)
            picked.append(r)
    for r in by_open:
        if len(picked) >= n:
            break
        sym = r["symbol"]
        if sym not in seen:
            seen.add(sym)
            picked.append(r)

    picked.sort(key=lambda x: (float(x.get("rvol") or 0.0), float(x.get("cum_rvol") or 0.0)), reverse=True)
    return picked[:n]


# ==============================================================================
# 4. BACKTEST METRICS SUMMARY (HONEST EXPECTANCY, PROFIT FACTOR & SHARPE)
# ==============================================================================
def summarize_backtest(trades, mode: str, orb_min: int, exit_style: str, days_cnt: int):
    closed = [t for t in trades if t.get("status") in ("SL_HIT", "TRAIL_EXIT", "EOD_EXIT", "STALL_EXIT_10AM")]
    n = len(closed)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "total_r": 0.0, "avg_r": 0.0, "profit_factor": 0.0,
            "max_dd_r": 0.0, "sharpe": 0.0,
            "text": f"Backtest [{mode} | {orb_min}m ORB | {exit_style.upper()}]: 0 closed trades over {days_cnt} sessions.",
        }
    rs = [float(t["realized_r"]) for t in closed]
    wins = [x for x in rs if x > 0.0]
    losses = [x for x in rs if x < 0.0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_win / max(gross_loss, EPS), 2) if gross_loss > 0 else 99.0
    total_r = round(sum(rs), 2)
    avg_r = round(total_r / n, 3)
    wr = round((len(wins) / n) * 100.0, 1)

    # Max drawdown in R
    eq = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    for x in rs:
        eq += x
        if eq > peak_eq:
            peak_eq = eq
        dd = peak_eq - eq
        if dd > max_dd:
            max_dd = dd

    # Daily-R annualized Sharpe
    by_day = {}
    for t in closed:
        by_day[t["session"]] = by_day.get(t["session"], 0.0) + float(t["realized_r"])
    day_rs = list(by_day.values())
    mean_d = sum(day_rs) / max(len(day_rs), 1)
    var_d = sum((x - mean_d) ** 2 for x in day_rs) / max(len(day_rs) - 1, 1)
    std_d = math.sqrt(var_d) if var_d > 0 else 0.0
    sharpe = round((mean_d / std_d) * math.sqrt(252.0), 2) if std_d > 0 else 0.0

    txt = (
        f"SYSTEM 7 BACKTEST [{mode} | {orb_min}m ORB | {exit_style.upper()} | {days_cnt} sessions]\n"
        f"Trades: {n} | Wins: {len(wins)} ({wr:.1f}%) | Losses: {len(losses)} | "
        f"Net: {total_r:+.2f}R (Avg {avg_r:+.3f}R/tr) | Profit Factor: {pf:.2f} | "
        f"Max DD: -{max_dd:.2f}R | Ann. Sharpe: {sharpe:.2f}"
    )
    return {
        "trades": n, "wins": len(wins), "losses": len(losses), "win_rate": wr,
        "total_r": total_r, "avg_r": avg_r, "profit_factor": pf,
        "max_dd_r": round(max_dd, 2), "sharpe": sharpe, "text": txt,
    }


# ==============================================================================
# 5. CONSOLE OUTPUT + DARK INSTITUTIONAL HTML REPORT + GMAIL SMTP ALERTS
# ==============================================================================
def print_console_report(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int, exit_style: str):
    print("\n" + "=" * 142)
    print(f" SYSTEM 7 — DUAL RVOL 'STOCKS IN PLAY' {orb_min}m ORB + VWAP + POST-10:00 5-POINT AUDIT [{mode}] | {snap_label} | Exit: {exit_style.upper()}")
    print(f" Scanned: {total_scanned} live NSE scrips | Top Stocks in Play Selected: {len(selected)}")
    print("=" * 142)
    if not selected:
        print("  NO QUALIFYING RVOL STOCKS IN PLAY IN THIS SNAPSHOT — STAY CASH.")
        print("=" * 142)
        return
    hdr = f"{'SYMBOL':<11} {'RVOL':>5} {'ACTION':<7} {'QUAL':>5} {'ENTRY@':>6} {'STATUS':<13} {'ENTRY':>8} {'LTP':>8} {'MOVE':>7} {'EXACT SL':>8} {'T1(+2R)':>8} {'FAIL':>5}  {'STRIKE / QTY'}"
    print(hdr)
    print("-" * 142)
    status_order = {"ACTIVE": 0, "PENDING": 1, "IN_TREND": 2, "TRAIL_EXIT": 3, "EOD_EXIT": 4, "STALL_EXIT_10AM": 5, "SL_HIT": 6, "EXPIRED": 7}
    ordered = sorted(selected, key=lambda x: (status_order.get(x["status"], 9), (x.get("audit_failed_count") if x.get("audit_failed_count") is not None else 9), -float(x["rvol"])))
    for r in ordered:
        st_lbl = r["status"]
        if st_lbl == "ACTIVE" and r["setup_kind"] == "2ND-CHANCE PULLBACK":
            st_lbl = "ACTIVE(PB)"
        elif st_lbl == "ACTIVE" and r.get("reentry_count", 0) > 0:
            st_lbl = "ACTIVE(RE)"
        elif st_lbl == "ACTIVE" and r.get("is_session_surge"):
            st_lbl = "ACTIVE(SS)"
        elif st_lbl == "IN_TREND" and r.get("reentry_count", 0) > 0:
            st_lbl = "IN_TREND(RE)"
        elif st_lbl == "IN_TREND" and r.get("is_session_surge"):
            st_lbl = "IN_TREND(SS)"
        fail_str = f"{r['audit_failed_count']}/5" if r.get("audit_evaluated") else "WAIT"
        q_str = str(r.get("qualify_time") or "--")
        et_str = str(r.get("entry_time") or "--")
        e_str = f"{r['entry_px']:.2f}"
        sl_str = f"{r['spot_sl']:.2f}"
        t1_str = f"{r['target_1']:.2f}"
        mv_str = f"{r['move_r']:+.2f}R" if r["entry_time"] else "WAIT"
        stk = r["strike_info"]["contract"] if r.get("strike_info") else "CASH"
        rvol_tag = "S" if r.get("rvol_source") == "SESSION" else "O"
        print(
            f"{r['symbol']:<11} {r['rvol']:>4.1f}{rvol_tag} {r['action_label']:<7} {q_str:>5} {et_str:>6} {st_lbl:<13} "
            f"{e_str:>8} {r['ltp']:>8.2f} {mv_str:>7} {sl_str:>8} {t1_str:>8} {fail_str:>5}  {stk} | {r['qty_label']}"
        )
        if r.get("audit_evaluated"):
            at_lbl = r.get("audit_time") or "10:00"
            if r.get("audit_failed_items"):
                print(f"    -> 5-Check Audit @ {at_lbl} [{r['audit_verdict']}]: FAILED ({r['audit_failed_count']}/5): " + " | ".join(r["audit_failed_items"]))
            else:
                print(f"    -> 5-Check Audit @ {at_lbl} [{r['audit_verdict']}]: ALL 5/5 PASSED (0 Failed)")
    print("=" * 142)


def build_html_report(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int,
                      exit_style: str, backtest_text: str = "") -> str:
    status_order = {"ACTIVE": 0, "PENDING": 1, "IN_TREND": 2, "TRAIL_EXIT": 3, "EOD_EXIT": 4, "STALL_EXIT_10AM": 5, "SL_HIT": 6, "EXPIRED": 7}
    ordered = sorted(selected, key=lambda x: (status_order.get(x["status"], 9), (x.get("audit_failed_count") if x.get("audit_failed_count") is not None else 9), -float(x["rvol"])))

    act_cnt = sum(1 for r in ordered if r["status"] == "ACTIVE")
    pnd_cnt = sum(1 for r in ordered if r["status"] == "PENDING")
    trd_cnt = sum(1 for r in ordered if r["status"] == "IN_TREND")
    win_cnt = sum(1 for r in ordered if r["status"] in ("TRAIL_EXIT", "EOD_EXIT") and r["realized_r"] >= 0)
    sl_cnt = sum(1 for r in ordered if r["status"] == "SL_HIT")
    ok_audit_cnt = sum(1 for r in ordered if r.get("audit_evaluated") and not r.get("audit_stall_risk"))
    stall_audit_cnt = sum(1 for r in ordered if r.get("audit_evaluated") and r.get("audit_stall_risk"))

    def _badge(r):
        st = r["status"]
        re_n = int(r.get("reentry_count") or 0)
        re_tag = f" · Re-Entry after {r.get('first_sl_time')} SL (-1R)" if re_n > 0 else ""
        ss_tag = " · Session Surge" if r.get("is_session_surge") else ""
        if st == "ACTIVE":
            if r["setup_kind"] == "2ND-CHANCE PULLBACK":
                sub = "🎯 2ND-CHANCE PULLBACK"
            elif re_n > 0:
                sub = "🔁 2ND RE-ENTRY"
            elif r.get("is_session_surge"):
                sub = "🚀 SESSION SURGE"
            else:
                sub = "⚡ ORB BREAKOUT"
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#064e3b;color:#fef08a;border:1px solid #34d399;font-weight:700;white-space:nowrap;'>★ ACTIVE — ENTER</span>"
                f"<div style='font-size:10px;color:#86efac;margin-top:4px;'>{sub}{html_lib.escape(re_tag)}</div>"
            )
        if st == "PENDING":
            ord_t = "Buy-Stop" if r["side"] == "LONG" else "Sell-Stop"
            cut_lbl = "12:30" if r.get("is_session_surge") else "11:30"
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#1e3a8a;color:#bfdbfe;border:1px solid #60a5fa;font-weight:700;white-space:nowrap;'>⏳ PENDING ORDER</span>"
                f"<div style='font-size:10px;color:#93c5fd;margin-top:4px;'>{ord_t} @ <b>{r['entry_trigger']:.2f}</b> (till {cut_lbl}){html_lib.escape(ss_tag)}</div>"
            )
        if st == "IN_TREND":
            note = "50% Booked @ +2R · SL at BE" if r["t1_booked"] else "Holding · Trail to T1 / BE"
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#0c4a6e;color:#7dd3fc;border:1px solid #38bdf8;font-weight:700;white-space:nowrap;'>🔥 IN TREND — HOLD</span>"
                f"<div style='font-size:10px;color:#bae6fd;margin-top:4px;'>{html_lib.escape(note + ss_tag + re_tag)}</div>"
            )
        if st == "STALL_EXIT_10AM":
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#78350f;color:#fdba74;border:1px solid #f59e0b;font-weight:700;white-space:nowrap;'>⚠️ 10:00 STALL EXIT</span>"
                f"<div style='font-size:10px;color:#fed7aa;margin-top:4px;'>@ {r['exit_px']:.2f} · {html_lib.escape(r['exit_reason'])}</div>"
            )
        if st in ("TRAIL_EXIT", "EOD_EXIT"):
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#064e3b;color:#6ee7b7;border:1px solid #10b981;font-weight:700;white-space:nowrap;'>✅ {st.replace('_', ' ')}</span>"
                f"<div style='font-size:10px;color:#a7f3d0;margin-top:4px;'>@ {r['exit_px']:.2f} · {html_lib.escape(r['exit_reason'] + re_tag)}</div>"
            )
        if st == "SL_HIT":
            sub_sl = (
                f"@ {r['exit_px']:.2f} (-1.0R) · Watching 1x Re-Entry till 11:30"
                if r.get("reentry_watching")
                else f"@ {r['exit_px']:.2f} ({r['realized_r']:+.1f}R) · Stay Out"
            )
            return (
                f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#450a0a;color:#fca5a5;border:1px solid #ef4444;font-weight:700;white-space:nowrap;'>⛔ SL HIT</span>"
                f"<div style='font-size:10px;color:#fca5a5;margin-top:4px;'>{html_lib.escape(sub_sl)}</div>"
            )
        return (
            f"<span style='display:inline-block;padding:3px 7px;border-radius:4px;background:#1e293b;color:#94a3b8;font-weight:700;white-space:nowrap;'>⌛ EXPIRED</span>"
            f"<div style='font-size:10px;color:#94a3b8;margin-top:4px;'>{html_lib.escape(r['exit_reason'])}</div>"
        )

    def _time_cell(r):
        qt = html_lib.escape(str(r.get("qualify_time") or "--"))
        et = html_lib.escape(str(r.get("entry_time") or ""))
        xt = html_lib.escape(str(r.get("exit_time") or ""))
        re_n = int(r.get("reentry_count") or 0)
        q_lbl = "Sess" if r.get("is_session_surge") else "Open"
        lines = [f"<div style='font-weight:700;color:#fef08a;white-space:nowrap;'>Qual: {qt} IST</div>"]
        lines.append(f"<div style='font-size:9.5px;color:#94a3b8;white-space:nowrap;'>({q_lbl} RVOL)</div>")
        if et:
            e_tag = "Re-Ent" if re_n > 0 else "Entry"
            lines.append(f"<div style='font-size:10.5px;color:#6ee7b7;font-weight:700;margin-top:3px;white-space:nowrap;'>{e_tag}: {et} IST</div>")
        else:
            lines.append("<div style='font-size:10px;color:#64748b;margin-top:3px;white-space:nowrap;'>Entry: --</div>")
        if xt:
            lines.append(f"<div style='font-size:10px;color:#fca5a5;margin-top:2px;white-space:nowrap;'>Exit: {xt} IST</div>")
        return "".join(lines)

    def _audit_cell(r):
        if not r.get("audit_evaluated"):
            return "<span style='color:#94a3b8;font-size:11px;'>⏳ Waiting 10:00 IST</span>"
        fc = int(r["audit_failed_count"])
        pc = int(r["audit_passed_count"])
        at_lbl = html_lib.escape(str(r.get("audit_time") or "10:00"))
        if fc == 0:
            bg, fg, brd = "#064e3b", "#6ee7b7", "#10b981"
            tag = f"✅ Failed: 0/5 @ {at_lbl} (ALL-DAY TREND)"
        elif not r.get("audit_stall_risk"):
            bg, fg, brd = "#0c4a6e", "#7dd3fc", "#38bdf8"
            tag = f"✅ Failed: {fc}/5 @ {at_lbl} (TREND OK · {pc}/5 Pass)"
        else:
            bg, fg, brd = "#7f1d1d", "#fca5a5", "#ef4444"
            tag = f"⚠️ Failed: {fc}/5 @ {at_lbl} (STALL RISK)"
        lines = [f"<span style='display:inline-block;padding:2px 6px;border-radius:4px;background:{bg};color:{fg};border:1px solid {brd};font-weight:700;font-size:10px;'>{tag}</span>"]
        if r.get("audit_failed_items"):
            fail_html = "".join(
                f"<div style='font-size:10px;color:#fca5a5;margin-top:3px;line-height:1.35;'>✗ {html_lib.escape(item)}</div>"
                for item in r["audit_failed_items"]
            )
            lines.append(fail_html)
        else:
            lines.append(f"<div style='font-size:10px;color:#86efac;margin-top:3px;'>✓ All 5 live checks passed @ {at_lbl} IST</div>")
        return "".join(lines)

    rows_html = []
    for r in ordered:
        dir_c = "#34d399" if r["side"] == "LONG" else "#f87171"
        mv_c = "#34d399" if r["move_r"] >= 0 else "#f87171"
        sl_c = "#6ee7b7" if r["sl_stage"] != "INIT" else "#fbbf24"
        stk_html = (
            f"<div style='font-weight:700;color:#f8fafc;white-space:nowrap;'>{html_lib.escape(r['strike_info']['contract'])}</div>"
            f"<div style='font-size:10px;color:#94a3b8;margin-top:2px;'>{html_lib.escape(r['qty_label'])}</div>"
            if r.get("strike_info")
            else f"<div style='font-weight:700;color:#f8fafc;white-space:nowrap;'>CASH / FUT</div><div style='font-size:10px;color:#94a3b8;margin-top:2px;'>{html_lib.escape(r['qty_label'])}</div>"
        )
        ema_line = (
            f"<div style='font-size:10px;color:#cbd5e1;margin-top:2px;white-space:nowrap;'>15m EMA20: <b>{r['trail_ema20_15m']:.2f}</b></div>"
            if r["trail_ema20_15m"] > 0
            else ""
        )
        open_rv = float(r.get("open_rvol", r["rvol"]) or 0.0)
        cum_rv = float(r.get("cum_rvol", r["rvol"]) or 0.0)
        rv_sub = f"O:{open_rv:.1f}x · S:{cum_rv:.1f}x"
        rv_col = "#c084fc" if r.get("is_session_surge") else "#38bdf8"
        rows_html.append(
            f"<tr style='background:#0f172a;border-bottom:1px solid #1e293b;'>"
            # 1. Symbol / ORB
            f"<td style='padding:9px 7px;vertical-align:top;'>"
            f"<div style='font-weight:700;color:#fef08a;font-size:13px;white-space:nowrap;'>{html_lib.escape(r['symbol'])}</div>"
            f"<div style='font-size:10px;color:#94a3b8;margin-top:2px;white-space:nowrap;'>ORB {r['orb_low']:.2f}–{r['orb_high']:.2f}</div>"
            f"<div style='font-size:10px;color:#64748b;white-space:nowrap;'>ATR {r['daily_atr_pct']:.1f}%</div></td>"
            # 2. RVOL / Dir
            f"<td style='padding:9px 7px;vertical-align:top;text-align:center;'>"
            f"<div style='font-weight:700;color:{rv_col};font-size:13px;white-space:nowrap;'>{r['rvol']:.1f}x</div>"
            f"<div style='font-size:9.5px;color:#94a3b8;white-space:nowrap;'>{rv_sub}</div>"
            f"<div style='font-size:10.5px;color:{dir_c};font-weight:700;margin-top:3px;white-space:nowrap;'>{html_lib.escape(r['action_label'])}</div></td>"
            # 3. Qual / Entry Time
            f"<td style='padding:9px 7px;vertical-align:top;text-align:center;'>{_time_cell(r)}</td>"
            # 4. Status / Action
            f"<td style='padding:9px 7px;vertical-align:top;'>{_badge(r)}</td>"
            # 5. Strike & 1% Risk Qty
            f"<td style='padding:9px 7px;vertical-align:top;'>{stk_html}</td>"
            # 6. Entry / LTP / Move
            f"<td style='padding:9px 7px;vertical-align:top;text-align:right;white-space:nowrap;'>"
            f"<div style='font-size:10px;color:#94a3b8;'>Ent <b style='color:#f8fafc;font-size:12px;'>{r['entry_px']:.2f}</b></div>"
            f"<div style='font-size:10px;color:#94a3b8;margin-top:2px;'>LTP <b style='color:#f8fafc;font-size:12px;'>{r['ltp']:.2f}</b></div>"
            f"<div style='font-size:10.5px;font-weight:700;color:{mv_c};margin-top:2px;'>{r['move_r']:+.2f}R ({r['day_chg_pct']:+.2f}%)</div>"
            f"<div style='font-size:9.5px;color:#64748b;margin-top:1px;'>VWAP {r['vwap']:.2f}</div></td>"
            # 7. Exact SL
            f"<td style='padding:9px 7px;vertical-align:top;text-align:right;white-space:nowrap;'>"
            f"<div style='font-weight:700;color:{sl_c};font-size:12px;'>{r['spot_sl']:.2f}</div>"
            f"<div style='font-size:10px;color:#cbd5e1;margin-top:2px;'>{html_lib.escape(r['sl_stage'])}</div>"
            f"<div style='font-size:9.5px;color:#94a3b8;margin-top:1px;'>{r['risk_pct']:.2f}% ({html_lib.escape(r['sl_basis'])})</div></td>"
            # 8. T1 (+2R) / Trail
            f"<td style='padding:9px 7px;vertical-align:top;text-align:right;white-space:nowrap;'>"
            f"<div style='font-weight:700;color:#86efac;font-size:12px;'>T1 {r['target_1']:.2f}</div>"
            f"<div style='font-size:9.5px;color:#7dd3fc;'>+2.0R (50%+BE)</div>"
            f"{ema_line}"
            f"<div style='font-size:9.5px;color:#64748b;margin-top:1px;'>EOD {html_lib.escape(r['eod_time'])}</div></td>"
            # 9. Live 5-Check Audit (right-most so variable-height failure lists never distort price columns!)
            f"<td style='padding:9px 7px;vertical-align:top;min-width:210px;'>{_audit_cell(r)}</td>"
            f"</tr>"
        )

    table_block = (
        f"<div style='margin-top:14px;overflow-x:auto;border:1px solid #334155;border-radius:8px;'>"
        f"<table style='width:100%;border-collapse:collapse;font-size:11.5px;background:#0b111b;color:#e2e8f0;'>"
        f"<thead><tr style='background:#111827;color:#94a3b8;font-size:10px;text-transform:uppercase;border-bottom:1px solid #334155;'>"
        f"<th style='padding:9px 7px;text-align:left;vertical-align:bottom;white-space:nowrap;'>Symbol / ORB</th>"
        f"<th style='padding:9px 7px;text-align:center;vertical-align:bottom;white-space:nowrap;'>RVOL / Dir</th>"
        f"<th style='padding:9px 7px;text-align:center;vertical-align:bottom;white-space:nowrap;'>Qual / Entry Time</th>"
        f"<th style='padding:9px 7px;text-align:left;vertical-align:bottom;white-space:nowrap;'>Status / Action</th>"
        f"<th style='padding:9px 7px;text-align:left;vertical-align:bottom;white-space:nowrap;'>Strike &amp; 1% Qty</th>"
        f"<th style='padding:9px 7px;text-align:right;vertical-align:bottom;white-space:nowrap;'>Entry / LTP</th>"
        f"<th style='padding:9px 7px;text-align:right;vertical-align:bottom;white-space:nowrap;'>Exact SL</th>"
        f"<th style='padding:9px 7px;text-align:right;vertical-align:bottom;white-space:nowrap;'>T1 (+2R) / Trail</th>"
        f"<th style='padding:9px 7px;text-align:left;vertical-align:bottom;'>Live 5-Check Audit (Failed Count &amp; Items)</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
        if rows_html
        else "<div style='margin-top:14px;padding:18px;background:#0f172a;border:1px solid #334155;border-radius:8px;text-align:center;color:#fbbf24;font-weight:700;'>NO STOCKS IN PLAY (RVOL &ge; 2.0x) — STAY CASH</div>"
    )

    bt_bar = (
        f"<pre style='margin-top:10px;padding:10px 12px;background:#0f172a;border:1px solid #334155;border-radius:8px;color:#86efac;font-size:11.5px;white-space:pre-wrap;'>{html_lib.escape(backtest_text)}</pre>"
        if backtest_text
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>System 7 — RVOL ORB + Post-10:00 Live 5-Point Audit ({html_lib.escape(mode)})</title></head>
<body style="margin:0;padding:14px;background:#0b111b;color:#e2e8f0;font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;">
  <div style="max-width:1360px;margin:0 auto;">
    <div style="background:#111827;border:1px solid #34d399;border-radius:10px;padding:14px 16px;">
      <div style="font-size:16px;font-weight:700;color:#fef08a;">★ SYSTEM 7 — RVOL &ldquo;STOCKS IN PLAY&rdquo; {orb_min}m ORB + VWAP + POST-10:00 LIVE 5-CHECK AUDIT [{html_lib.escape(mode)}]</div>
      <div style="font-size:12px;color:#cbd5e1;margin-top:4px;">
        Snapshot: <b>{html_lib.escape(snap_label)}</b> | Scanned: <b>{total_scanned}</b> NSE scrips |
        Active: <b style="color:#34d399;">{act_cnt}</b> · Pending: <b style="color:#60a5fa;">{pnd_cnt}</b> ·
        In-Trend: <b style="color:#38bdf8;">{trd_cnt}</b> · Profit Exits: <b style="color:#6ee7b7;">{win_cnt}</b> ·
        SL Hit: <b style="color:#f87171;">{sl_cnt}</b> &nbsp;|&nbsp;
        5-Check Audit: <b style="color:#6ee7b7;">{ok_audit_cnt} Trend OK (0–2 Failed)</b> ·
        <b style="color:#fca5a5;">{stall_audit_cnt} Stall Risk (&ge;3 Failed)</b>
      </div>
      <div style="margin-top:8px;padding:8px 10px;background:#0f172a;border:1px solid #1e293b;border-radius:6px;font-size:11px;color:#cbd5e1;line-height:1.5;">
        <b style="color:#fef08a;">DUAL RVOL (OPENING + CUMULATIVE SESSION) ORB+VWAP (+1x RE-ENTRY) + GLOBAL TOP 5 LIVE ANTI-STALL AUDIT (&ge; 10:00 IST):</b>
        <b>G1</b> 14d Noise-Area Escape (Zarattini 2024) · <b>G2</b> OI Wall / &Delta;OI &amp; Futures Fuel · <b>G3</b> Tug-of-War + Morning IB ATR Fuel (0.25–0.75&times; / Post-10 Expansion) ·
        <b>G4</b> Structure Hold + OFI/Vol (Lunch-Resilient) · <b>G5</b> Clear Air (PDH/PDL) or Leader RRS (&ge;+0.75). &nbsp;|&nbsp;
        <b style="color:#6ee7b7;">Failed 0–2/5 = Confirmed All-Day Trend</b> · <b style="color:#fca5a5;">Failed 3–5/5 = Stall Risk (Exit / Tight SL)</b>.
      </div>
    </div>
    {bt_bar}
    {table_block}
  </div>
</body>
</html>"""


def send_rvol_email(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int,
                    exit_style: str, html_doc: str, always_send: bool = False) -> bool:
    act_or_pnd = [r for r in selected if r["status"] in ("ACTIVE", "PENDING", "IN_TREND", "STALL_EXIT_10AM")]
    if (not always_send) and not act_or_pnd:
        print("[System 7 Email] Skipped: 0 active/pending Stocks in Play.")
        return False
    sender = (os.environ.get(ENV_SENDER_EMAIL) or "").strip()
    pwd = (os.environ.get(ENV_SENDER_PASSWORD) or "").strip()
    rcpt_raw = (os.environ.get(ENV_RECIPIENT_EMAIL) or "").strip()
    if not (sender and pwd and rcpt_raw):
        print("[System 7 Email] SMTP env vars not set; saved HTML report locally.")
        return False

    rcpts = [x.strip() for x in re.split(r"[,;]+", rcpt_raw) if x.strip()]
    act_n = sum(1 for r in selected if r["status"] == "ACTIVE")
    pnd_n = sum(1 for r in selected if r["status"] == "PENDING")
    trd_n = sum(1 for r in selected if r["status"] == "IN_TREND")
    ok_n = sum(1 for r in selected if r.get("audit_evaluated") and not r.get("audit_stall_risk"))
    stl_n = sum(1 for r in selected if r.get("audit_evaluated") and r.get("audit_stall_risk"))
    msg = EmailMessage()
    msg["Subject"] = (
        f"[System7 RVOL-ORB {mode}] [{snap_label}] {act_n} Active | {pnd_n} Pending | {trd_n} Trend | "
        f"5-Check Audit: {ok_n} OK, {stl_n} Stall(>=3 Fail)"
    )
    msg["From"] = sender
    msg["To"] = ", ".join(rcpts)
    lines = [
        f"System 7 RVOL {orb_min}m ORB + VWAP + Live Post-10:00 5-Point Audit [{mode}] @ {snap_label}",
        f"Summary: Active={act_n} | Pending={pnd_n} | In-Trend={trd_n} | 5-Check Audit OK(0-2 Fail)={ok_n} | StallRisk(>=3 Fail)={stl_n}",
        "",
    ]
    for r in selected:
        stk = r["strike_info"]["contract"] if r.get("strike_info") else "CASH"
        qt = r.get("qualify_time") or "--"
        et = r.get("entry_time") or "--"
        if r.get("audit_evaluated"):
            fc = r["audit_failed_count"]
            at_lbl = r.get("audit_time") or "10:00"
            fi = "; ".join(r["audit_failed_items"]) if r["audit_failed_items"] else "None (All 5 Passed)"
            audit_line = f" | Failed @{at_lbl}: {fc}/5 [{fi}]"
        else:
            audit_line = " | Failed: WAIT 10:00 IST"
        lines.append(
            f"- {r['symbol']} ({r['rvol']:.1f}x) {r['action_label']} | Qual {qt} / Entry {et} | [{r['status']}] "
            f"{stk} | Entry {r['entry_px']:.2f} | LTP {r['ltp']:.2f} ({r['move_r']:+.2f}R) | SL {r['spot_sl']:.2f} | T1 {r['target_1']:.2f}{audit_line}"
        )
    msg.set_content("\n".join(lines))
    msg.add_alternative(html_doc, subtype="html")
    msg.add_attachment(
        html_doc.encode("utf-8"), maintype="text", subtype="html",
        filename=f"System7_RVOL_ORB_{mode}.html",
    )

    host = (os.environ.get(ENV_SMTP_SERVER) or DEFAULT_SMTP_SERVER).strip()
    port = int(os.environ.get(ENV_SMTP_PORT) or DEFAULT_SMTP_PORT)
    for try_port, use_ssl in ((port, port == SMTP_SSL_PORT), (SMTP_SSL_PORT, True)):
        try:
            if use_ssl:
                with smtplib.SMTP_SSL(host, try_port, timeout=20) as srv:
                    srv.login(sender, pwd)
                    srv.send_message(msg)
            else:
                with smtplib.SMTP(host, try_port, timeout=20) as srv:
                    srv.starttls()
                    srv.login(sender, pwd)
                    srv.send_message(msg)
            print(f"[System 7 Email] Sent alert email to {', '.join(rcpts)} via {host}:{try_port}")
            return True
        except Exception as e:
            print(f"[System 7 Email] [warn] SMTP {host}:{try_port} failed ({e})")
    return False


# ==============================================================================
# 6. LIVE SCANNER, HISTORICAL BACKTEST & WATCH DAEMON (100% UPSTOX v2)
# ==============================================================================
def _fetch_symbol_bundle(target, from_1m: date, to_d: date, include_intraday: bool, cutoff_dt):
    b1m = fetch_upstox_candles(
        target["instrument_key"], "1minute", from_1m, to_d,
        include_intraday=include_intraday, cutoff_dt=cutoff_dt,
    )
    if len(b1m) < 20:
        return None
    from_d_daily = from_1m - timedelta(days=35)
    bdaily = fetch_upstox_candles(
        target["instrument_key"], "day", from_d_daily, to_d, include_intraday=False,
    )
    daily_ctx = compute_daily_atr_by_session(bdaily) if bdaily else None
    return target["symbol"], b1m, daily_ctx, target


def _parse_hhmm_min(hhmm: str, default_min: int = AUDIT_START_MIN) -> int:
    try:
        hh, mm = map(int, str(hhmm or "").strip().split(":"))
        return hh * 60 + mm
    except Exception:
        return default_min


def run_live_scan(args):
    if not get_upstox_token():
        print(f"[System 7] [ERROR] Set {ENV_UPSTOX_TOKEN} (or {ENV_FALLBACK_TOKEN}) before running live scan.")
        sys.exit(1)

    start_min = _parse_hhmm_min(getattr(args, "start_time", DEFAULT_START_TIME), AUDIT_START_MIN)
    now_ist = datetime.now(IST)
    # Enforce starting after 10:00 IST during live market hours (unless historical --date/--time or --allow-before-10)
    if (not args.date) and (not args.time) and (not getattr(args, "allow_before_10", False)):
        if now_ist.weekday() < 5 and SESSION_OPEN_MIN <= (now_ist.hour * 60 + now_ist.minute) < start_min:
            wait_sec = max(1, (start_min - (now_ist.hour * 60 + now_ist.minute)) * 60 - now_ist.second)
            print(f"[System 7] Waiting until {start_min // 60:02d}:{start_min % 60:02d} IST ({wait_sec}s) before running live scan & 5-point audit...", flush=True)
            time.sleep(wait_sec)
            now_ist = datetime.now(IST)

    target_d = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else now_ist.date()
    cutoff_dt = None
    if args.time:
        hh, mm = map(int, args.time.split(":"))
        cutoff_dt = datetime(target_d.year, target_d.month, target_d.day, hh, mm)
        snap_label = f"{target_d:%Y-%m-%d} {hh:02d}:{mm:02d} IST"
    else:
        snap_label = f"{target_d:%Y-%m-%d} {now_ist:%H:%M} IST" if target_d == now_ist.date() else f"{target_d:%Y-%m-%d} 15:30 IST"

    univ = load_nse_universe(ref_date=target_d)
    targets = univ["indices"] if args.mode == "INDEX_OPTIONS" else univ["stocks"]
    if args.max_stocks > 0:
        targets = targets[:args.max_stocks]

    from_1m = target_d - timedelta(days=24)  # >= 14 trading days for exact opening RVOL & 14d Noise Area
    inc_intra = (target_d >= now_ist.date())
    print(f"[System 7] Fetching Upstox 1m + Daily data for {len(targets)} NSE symbols + NIFTY 50 benchmark ({from_1m}..{target_d})...", flush=True)

    # Fetch NIFTY 50 benchmark once for Global Filter #5 (Residual Relative Strength vs NIFTY 50)
    nifty_ctx = {}
    try:
        nb1m = fetch_upstox_candles(
            FNO_INDEX_NAMES["NIFTY"], "1minute", from_1m, target_d,
            include_intraday=inc_intra, cutoff_dt=cutoff_dt,
        )
        ndaily = fetch_upstox_candles(
            FNO_INDEX_NAMES["NIFTY"], "day", from_1m - timedelta(days=35), target_d, include_intraday=False,
        )
        nifty_ctx = build_nifty_benchmark_ctx(nb1m, compute_daily_atr_by_session(ndaily) if ndaily else None)
    except Exception:
        nifty_ctx = {}

    results = []
    bundle_by_sym = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(targets)))) as ex:
        futs = [ex.submit(_fetch_symbol_bundle, t, from_1m, target_d, inc_intra, cutoff_dt) for t in targets]
        for f in concurrent.futures.as_completed(futs):
            try:
                res = f.result()
                if not res:
                    continue
                sym, b1m, dctx, tmeta = res
                sess_avail = sorted({b["sess"] for b in b1m})
                use_sess = target_d.strftime("%Y-%m-%d")
                if use_sess not in sess_avail:
                    use_sess = sess_avail[-1]
                ev = evaluate_symbol_session(
                    sym, b1m, use_sess, mode=args.mode, orb_min=args.orb_min,
                    exit_style=args.exit_style, daily_ctx=dctx, target_meta=tmeta,
                    capital=args.capital, risk_pct_cap=args.risk_pct,
                    min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                    audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                    nifty_ctx=nifty_ctx, max_reentries=args.max_reentries,
                    rvol_mode=args.rvol_mode,
                )
                if ev:
                    results.append(ev)
                    if ev.get("qualified"):
                        bundle_by_sym[sym] = (b1m, dctx, tmeta, use_sess)
            except Exception:
                continue

    print(f"[System 7] Scanned {len(results)}/{len(targets)} live NSE symbols in {time.time() - t0:.1f}s.", flush=True)
    selected = select_top_stocks_in_play(results, top_n=args.top_n, rvol_mode=args.rvol_mode)

    # Enrich ONLY the Top-N selected stocks with LIVE Upstox Option Chain OI Wall + Futures OI (Global Filter #2)
    if selected and inc_intra and (not args.date) and (not args.time):
        def _enrich_one(row):
            sym = row["symbol"]
            tup = bundle_by_sym.get(sym)
            if not tup:
                return row
            b1m, dctx, tmeta, use_sess = tup
            deriv = fetch_live_derivatives_context(tmeta, float(row.get("ltp") or 0.0))
            if not deriv:
                return row
            updated = evaluate_symbol_session(
                sym, b1m, use_sess, mode=args.mode, orb_min=args.orb_min,
                exit_style=args.exit_style, daily_ctx=dctx, target_meta=tmeta,
                capital=args.capital, risk_pct_cap=args.risk_pct,
                min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                nifty_ctx=nifty_ctx, deriv_ctx=deriv, max_reentries=args.max_reentries,
                rvol_mode=args.rvol_mode,
            )
            return updated or row

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(selected))) as ex_d:
            selected = list(ex_d.map(_enrich_one, selected))

    ex_style = args.exit_style or SL_PROFILES[args.mode]["default_exit"]
    print_console_report(selected, len(results), args.mode, snap_label, args.orb_min, ex_style)

    html_doc = build_html_report(selected, len(results), args.mode, snap_label, args.orb_min, ex_style)
    out_path = args.html_out or f"System7_RVOL_ORB_{args.mode}.html"
    if args.save_html:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        print(f"[System 7] HTML report saved -> {out_path}")
    if args.send_email:
        send_rvol_email(selected, len(results), args.mode, snap_label, args.orb_min, ex_style, html_doc, always_send=args.email_always_send)
    return selected


def run_backtest(args):
    if not get_upstox_token():
        print(f"[System 7] [ERROR] Set {ENV_UPSTOX_TOKEN} (or {ENV_FALLBACK_TOKEN}) before running backtest.")
        sys.exit(1)

    now_d = datetime.now(IST).date()
    to_d = datetime.strptime(args.to_date, "%Y-%m-%d").date() if args.to_date else now_d
    from_d = datetime.strptime(args.from_date, "%Y-%m-%d").date() if args.from_date else (to_d - timedelta(days=max(1, args.days)))
    fetch_from = from_d - timedelta(days=24)

    univ = load_nse_universe(ref_date=to_d)
    targets = univ["indices"] if args.mode == "INDEX_OPTIONS" else univ["stocks"]
    if args.max_stocks > 0:
        targets = targets[:args.max_stocks]

    print(f"[System 7 BT] Loading Upstox 1m + Daily history for {len(targets)} NSE symbols + NIFTY 50 ({from_d}..{to_d})...", flush=True)
    nifty_ctx = {}
    try:
        nb1m = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "1minute", fetch_from, to_d, include_intraday=False)
        ndaily = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "day", fetch_from - timedelta(days=35), to_d, include_intraday=False)
        nifty_ctx = build_nifty_benchmark_ctx(nb1m, compute_daily_atr_by_session(ndaily) if ndaily else None)
    except Exception:
        nifty_ctx = {}

    bundles = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(targets)))) as ex:
        futs = [ex.submit(_fetch_symbol_bundle, t, fetch_from, to_d, False, None) for t in targets]
        for f in concurrent.futures.as_completed(futs):
            try:
                res = f.result()
                if res:
                    bundles[res[0]] = res
            except Exception:
                continue

    f_str, t_str = from_d.strftime("%Y-%m-%d"), to_d.strftime("%Y-%m-%d")
    all_sessions = sorted({
        b["sess"] for (_, b1m, _, _) in bundles.values() for b in b1m
        if f_str <= b["sess"] <= t_str
    })
    ex_style = args.exit_style or SL_PROFILES[args.mode]["default_exit"]
    all_trades = []
    last_selected = []
    for sess in all_sessions:
        day_res = []
        for sym, (_, b1m, dctx, tmeta) in bundles.items():
            ev = evaluate_symbol_session(
                sym, b1m, sess, mode=args.mode, orb_min=args.orb_min,
                exit_style=ex_style, daily_ctx=dctx, target_meta=tmeta,
                capital=args.capital, risk_pct_cap=args.risk_pct,
                min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                live_audit=False, nifty_ctx=nifty_ctx, max_reentries=args.max_reentries,
                rvol_mode=args.rvol_mode,
            )
            if ev and ev.get("qualified"):
                day_res.append(ev)
        top_day = select_top_stocks_in_play(day_res, top_n=args.top_n, rvol_mode=args.rvol_mode)
        all_trades.extend(top_day)
        last_selected = top_day

    bt = summarize_backtest(all_trades, args.mode, args.orb_min, ex_style, len(all_sessions))
    print("\n" + bt["text"])
    snap_lbl = f"BT {f_str}..{t_str}"
    html_doc = build_html_report(last_selected, len(bundles), args.mode, snap_lbl, args.orb_min, ex_style, backtest_text=bt["text"])
    out_path = args.html_out or f"System7_RVOL_ORB_BT_{args.mode}.html"
    if args.save_html:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        print(f"[System 7 BT] HTML report saved -> {out_path}")
    return bt, all_trades


def run_watch(args):
    iv = max(30, int(args.poll_interval or 180))
    start_min = _parse_hhmm_min(getattr(args, "start_time", DEFAULT_START_TIME), AUDIT_START_MIN)
    print(f"[System 7 WATCH] Starts at {start_min // 60:02d}:{start_min % 60:02d} IST | Polling every {iv}s [{args.mode} | {args.orb_min}m ORB + 5-Check Audit] (Ctrl+C to stop)...", flush=True)
    try:
        while True:
            now_ist = datetime.now(IST)
            m = now_ist.hour * 60 + now_ist.minute
            if now_ist.weekday() >= 5 or m < start_min:
                time.sleep(min(iv, 30))
                continue
            if m > SESSION_CLOSE_MIN + 5:
                print("[System 7 WATCH] Market closed. Exiting cleanly.")
                break
            try:
                run_live_scan(args)
            except Exception as e:
                print(f"[System 7 WATCH] [warn] Poll error: {e}", flush=True)
            time.sleep(iv)
    except KeyboardInterrupt:
        print("\n[System 7 WATCH] Stopped by user.")


def main():
    p = argparse.ArgumentParser(
        description="System 7 — RVOL 'Stocks in Play' ORB + VWAP + Post-10:00 IST 5-Point Anti-Stall Audit (100% Upstox v2)"
    )
    p.add_argument("--mode", default="STOCK_FNO", choices=VALID_MODES, help="Trading mode (default: STOCK_FNO)")
    p.add_argument("--orb-min", type=int, default=DEFAULT_ORB_MIN, choices=[5, 15], help="Opening Range minutes: 5 (Zarattini) or 15 (default: 5)")
    p.add_argument("--exit-style", default="", choices=["", "options", "eod"], help="Exit rule: 'options' (50%%@+2R+BE + 15m EMA20 trail) or 'eod' (+1.5R BE + 15:15 EOD)")
    p.add_argument("--start-time", default=DEFAULT_START_TIME, help="Live start time HH:MM IST (default: 10:00 — runs after 10:00 IST)")
    p.add_argument("--allow-before-10", action="store_true", default=False, help="Run live scan immediately even before --start-time")
    p.add_argument("--audit-action", default="report", choices=VALID_AUDIT_ACTIONS,
                   help="Post-10:00 action when >=3/5 checks fail: 'report' (keep existing logic & flag failed count in email, default), 'exit_10', or 'tight_sl'")
    p.add_argument("--audit-fail-limit", type=int, default=DEFAULT_AUDIT_FAIL_LIMIT, choices=[1, 2, 3, 4, 5],
                   help="Failed-check count out of 5 that triggers STALL RISK warning/action (default: 3)")
    p.add_argument("--min-rvol", type=float, default=DEFAULT_MIN_RVOL, help="Minimum Relative Volume multiple (default: 2.0)")
    p.add_argument("--rvol-mode", default=DEFAULT_RVOL_MODE, choices=VALID_RVOL_MODES,
                   help="RVOL discovery mode: 'both' (Opening + Cumulative Session RVOL blend, default), 'open' (09:15-09:20 only), or 'session' (09:15-now only)")
    p.add_argument("--min-atr-pct", type=float, default=DEFAULT_MIN_ATR_PCT, help="Minimum 14-day Daily ATR %% (default: 1.2)")
    p.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="Top N highest-RVOL Stocks in Play per day (default: 10)")
    p.add_argument("--max-reentries", type=int, default=DEFAULT_MAX_REENTRIES, choices=[0, 1],
                   help="Max causal post-shakeout re-entries before 11:30 IST (default: 1; set 0 to disable)")
    p.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help="Trading capital in INR for 1%% exact sizing (default: 500000)")
    p.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT, help="Exact %% account risk per trade (default: 1.0)")
    p.add_argument("--max-stocks", type=int, default=0, help="Limit scanned stocks (0 = ALL active NSE F&O stocks)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel Upstox fetch workers (default: 12)")
    p.add_argument("--date", default="", help="Point-in-time snapshot date YYYY-MM-DD (IST)")
    p.add_argument("--time", default="", help="Point-in-time snapshot cutoff time HH:MM (IST)")
    p.add_argument("--backtest", action="store_true", help="Run multi-day Upstox historical backtest")
    p.add_argument("--from", dest="from_date", default="", help="Backtest start YYYY-MM-DD")
    p.add_argument("--to", dest="to_date", default="", help="Backtest end YYYY-MM-DD")
    p.add_argument("--days", type=int, default=10, help="Backtest lookback days (default: 10)")
    p.add_argument("--watch", action="store_true", help="Run live polling loop starting after --start-time (default 10:00 IST)")
    p.add_argument("--poll-interval", type=int, default=180, help="Seconds between polls in --watch mode")
    p.add_argument("--send-email", dest="send_email", action="store_true", default=True)
    p.add_argument("--no-send-email", "--no-email", dest="send_email", action="store_false")
    p.add_argument("--email-always-send", action="store_true", default=False)
    p.add_argument("--save-html", dest="save_html", action="store_true", default=True)
    p.add_argument("--no-save-html", dest="save_html", action="store_false")
    p.add_argument("--html-out", default="", help="Custom HTML report output path")

    args, unknown = p.parse_known_args()
    if unknown:
        print(f"[System 7] [info] Ignoring extra compatibility args: {' '.join(unknown)}", flush=True)

    if args.backtest:
        run_backtest(args)
    elif args.watch:
        run_watch(args)
    else:
        run_live_scan(args)


if __name__ == "__main__":
    main()
