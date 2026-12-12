#!/usr/bin/env python3
"""
================================================================================
SYSTEM 7 v3 — 10-PILLAR × 5-SOLUTION (50-POINT) GLOBAL INSTITUTIONAL ENGINE
================================================================================
100% Upstox v2 · Zero Yahoo · Strictly Causal · Stdlib Only

Implements ALL 10 Institutional Pillars × 5 Worldwide Solutions (= 50 checks):
  Every pillar starts at 5/5 and deducts 1 point per broken solution (e.g., if
  1 of 5 solutions breaks -> Pillar Score = 4/5). Stocks passing ALL 10 Pillars
  (each pillar >= 4/5) are promoted as ELITE ALL-10-PILLARS SNIPER CANDIDATES.

  P1  — Real Move vs. Fake Opening Noise (09:15–09:45)        [0..5]
  P2  — Post-10:00 AM Momentum Survival ("Anti-Sobering")     [0..5]
  P3  — Anti-Trap & Direction-Flip Integrity                  [0..5]
  P4  — Entry Timing Quality (VWAP Disparity / Coil / Retest) [0..5]
  P5  — Spot-to-Option Alignment (ITM-1 / Spread / IV / DTE)  [0..5]
  P6  — Market Regime & Sector Rotation (ER / Dispersion)     [0..5]
  P7  — Stop-Loss & Profit-Lock Asymmetry (3-Stage + MAE/MFE) [0..5]
  P8  — Portfolio Risk, Concentration & Anti-Overtrading      [0..5]
  P9  — Statistical Integrity & Anti-Curve-Fitting            [0..5]
  P10 — Pre-Breakout Stealth Accumulation & Early Ignition    [0..5]

SELECTABLE MODELS (--strategy):
  - hybrid  (default) : Unified 10-Pillar Global Engine (Quant + Profile + Trap + 3-Stage Exit + Coil)
  - quant             : Model A — Crabel Stretch/NR7 + Korea Noise20 + China Kaufman ER + AVWAP
  - profile           : Model B — NSE Narrow/Virgin CPR + 1-Hr IB + Retest/Flag + Fisher Trap Flip
  - classic           : Original Zarattini 5m RVOL ORB (kept for apples-to-apples benchmarking)
================================================================================
"""

import argparse
import concurrent.futures
import csv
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
# 0. GLOBAL CONSTANTS, 9-PILLAR THRESHOLDS & NSE F&O SECTOR MAP
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN_MIN = 9 * 60 + 15           # 09:15 IST
IB_END_MIN = 10 * 60 + 15                # 10:15 IST — True 1-Hr Initial Balance
AUDIT_START_MIN = 10 * 60 + 0            # 10:00 IST — Default live start / audit time
MIDDAY_CHOP_START_MIN = 11 * 60 + 15     # 11:15 IST — Intraday U-curve midday chop start
MIDDAY_CHOP_END_MIN = 13 * 60 + 30       # 13:30 IST — Intraday U-curve midday chop end
SESSION_CLOSE_MIN = 15 * 60 + 30         # 15:30 IST
DEFAULT_ENTRY_CUTOFF_MIN = 11 * 60 + 30  # 11:30 IST — Morning breakout cutoff
PULLBACK_CUTOFF_MIN = 12 * 60 + 30       # 12:30 IST — Flag pullback / Session Surge / Trap cutoff
EOD_EXIT_OPTIONS_MIN = 15 * 60 + 10      # 15:10 IST — Options EOD square-off
EOD_EXIT_CASH_MIN = 15 * 60 + 15         # 15:15 IST — Equity/Futures EOD square-off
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
VALID_STRATEGIES = ("hybrid", "quant", "profile", "classic")
VALID_AUDIT_ACTIONS = ("report", "exit_10", "tight_sl")
VALID_RVOL_MODES = ("both", "open", "session")

DEFAULT_STRATEGY = "hybrid"
DEFAULT_RVOL_MODE = "both"
DEFAULT_START_TIME = "10:00"
DEFAULT_AUDIT_START = "09:45"     # Live health / 9-pillar evaluation start (decoupled from 10:15 IB)
DEFAULT_AUDIT_FAIL_LIMIT = 2      # Pillar-failure threshold for legacy stall flag
DEFAULT_MIN_PILLAR_SCORE = 4      # Minimum score per pillar (out of 5) to be "GOOD" on that pillar
DEFAULT_MIN_TOTAL_45 = 36         # Minimum 9-pillar total (out of 45) for Elite All-9 designation
DEFAULT_MAX_OPT_SPREAD_PCT = 1.25 # P5.2: Hard option bid-ask spread ceiling (%)
DEFAULT_DTE_ROLL_DAYS = 5         # P5.5: Auto-roll stock options to next-month expiry inside <= 5 DTE
DEFAULT_MAX_PORTFOLIO_HEAT = 3.0  # P8.2: Max open portfolio heat (% of account)
DEFAULT_MAX_SAME_DIR = 3          # P8.2: Max simultaneous same-direction positions
DEFAULT_KILL_SWITCH_R = -2.5      # P8.3: Daily drawdown kill-switch in R
DEFAULT_FRICTION_PCT = 0.12       # P9.3: Realistic NSE round-trip spot-equivalent slippage + STT/brokerage %
DEFAULT_ORB_MIN = 15              # 15m ORB eliminates NSE 09:15-09:20 pre-open clearing whipsaw (5 also supported)
DEFAULT_MIN_RVOL = 2.0            # >= 2.0x 14-day average volume ("Stocks in Play")
DEFAULT_MIN_ATR_PCT = 1.20        # >= 1.2% daily ATR(14)
DEFAULT_TOP_N = 10                # Top N institutional candidates
DEFAULT_TOP_LIST_N = 5            # Top N per sorted list (List 1: Pillars /10, List 2: Score /50)
DEFAULT_INDEX_STRIKE_WINDOW = 5   # Strictly max 5 strikes up & 5 strikes down from Index spot
DEFAULT_EXPIRY_CHOICE = "current" # User-selectable expiry: current, next, next2, 0/1/2.., monthly, YYYY-MM-DD
DEFAULT_MAX_REENTRIES = 1         # Max 1 causal re-entry before cutoff
DEFAULT_TIME_STOP_MIN = 45        # P2.1: Hard time stop (45 min without +0.65R expansion)
DEFAULT_MAX_NOISE_20 = 0.74       # Korea Quant 20-day Noise Ratio ceiling
DEFAULT_MAX_GAP_ATR = 0.75        # Hard exhaustion gap cap (>0.75x Daily ATR gap rejected upfront)
DEFAULT_RISK_PCT = 1.0            # Exact 1.0% account risk per trade
DEFAULT_CAPITAL = 500000.0
DEFAULT_WORKERS = 12

# Volatility-honest structural SL bounds (auto-scales lots so exact rupee risk stays strictly 1%!)
SL_PROFILES = {
    "CASH_EQUITY":         {"atr_frac": 0.15, "min_pct": 0.0035, "max_pct": 0.0125, "default_exit": "eod"},
    "STOCK_FNO":           {"atr_frac": 0.30, "min_pct": 0.0055, "max_pct": 0.0140, "default_exit": "options"},
    "INDEX_OPTIONS":       {"atr_frac": 0.25, "min_pct": 0.0025, "max_pct": 0.0075, "default_exit": "options"},
    "INDEX_OPTION_STRIKE": {"atr_frac": 0.30, "min_pct": 0.0500, "max_pct": 0.2000, "default_exit": "options"},
}
CLASSIC_SL_PROFILES = {
    "CASH_EQUITY":         {"atr_frac": 0.10, "min_pct": 0.0030, "max_pct": 0.0120, "default_exit": "eod"},
    "STOCK_FNO":           {"atr_frac": 0.20, "min_pct": 0.0040, "max_pct": 0.0125, "default_exit": "options"},
    "INDEX_OPTIONS":       {"atr_frac": 0.20, "min_pct": 0.0020, "max_pct": 0.0065, "default_exit": "options"},
    "INDEX_OPTION_STRIKE": {"atr_frac": 0.25, "min_pct": 0.0500, "max_pct": 0.1800, "default_exit": "options"},
}

FNO_INDEX_NAMES = {
    "NIFTY":      "NSE_INDEX|Nifty 50",
    "BANKNIFTY":  "NSE_INDEX|Nifty Bank",
    "FINNIFTY":   "NSE_INDEX|Nifty Fin Service",
    "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT",
}

# Comprehensive NSE F&O Sector Classification (drives P6 Sector Pack & P8 Max-1-Per-Sector Cap)
NSE_SECTOR_GROUPS = {
    "BANKING": [
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA",
        "PNB", "CANBK", "AUBANK", "FEDERALBNK", "IDFCFIRSTB", "BANDHANBNK", "RBLBANK",
        "UNIONBANK", "INDIANB", "YESBANK", "BANKINDIA",
    ],
    "NBFC_FIN": [
        "BAJFINANCE", "BAJAJFINSV", "JIOFIN", "CHOLAFIN", "SHRIRAMFIN", "MUTHOOTFIN",
        "MANAPPURAM", "LICHSGFIN", "PFC", "RECLTD", "IRFC", "HUDCO", "SBILIFE", "HDFCLIFE",
        "ICICIPRULI", "ICICIGI", "SBICARD", "MFSL", "LICI", "BSE", "MCX", "CDSL", "ANGELONE",
        "CAMS", "HDFCAMC", "NAM-INDIA", "ABCAPITAL", "LTF", "M&MFIN", "POONAWALLA", "PNBHOUSING",
        "IIFL", "360ONE", "NUVAMA", "KFINTECH", "PAYTM", "POLICYBZR", "SAMMAANCAP",
    ],
    "IT": [
        "TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "LTTS", "PERSISTENT", "COFORGE",
        "MPHASIS", "OFSS", "KPITTECH", "TATAELXSI", "CYIENT", "BSOFT", "SONATSOFTW", "HFCL",
    ],
    "EMS_TECH": [
        "DIXON", "KAYNES", "SYRMA", "AMBER",
    ],
    "AUTO": [
        "MARUTI", "M&M", "TATAMOTORS", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO", "TVSMOTOR",
        "ASHOKLEY", "ESCORTS", "BHARATFORG", "MOTHERSON", "BALKRISIND", "MRF", "APOLLOTYRE",
        "EXIDEIND", "BOSCHLTD", "SONACOMS", "TIINDIA", "UNOMINDA",
    ],
    "PHARMA_HEALTH": [
        "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "LUPIN", "AUROPHARMA", "TORNTPHARM",
        "ZYDUSLIFE", "ALKEM", "BIOCON", "GLENMARK", "GRANULES", "LAURUSLABS", "SYNGENE",
        "IPCALAB", "ABBOTINDIA", "APOLLOHOSP", "MAXHEALTH", "FORTIS", "LALPATHLAB", "METROPOLIS",
        "MANKIND", "PPLPHARMA",
    ],
    "METALS": [
        "TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "JINDALSTEL", "SAIL", "NMDC",
        "NATIONALUM", "HINDCOPPER", "HINDZINC", "APLAPOLLO", "JSL", "COALINDIA",
    ],
    "OIL_GAS_ENERGY": [
        "RELIANCE", "ONGC", "IOC", "BPCL", "HINDPETRO", "GAIL", "IGL", "MGL", "PETRONET",
        "GUJGASLTD", "ATGL", "OIL", "MRPL", "CASTROLIND",
    ],
    "POWER_INFRA": [
        "NTPC", "POWERGRID", "TATAPOWER", "ADANIPOWER", "ADANIGREEN", "ADANIENSOL",
        "JSWENERGY", "NHPC", "SJVN", "TORNTPOWER", "CESC", "IREDA", "SUZLON", "INOXWIND",
        "IEX", "ADANIPORTS", "ADANIENT", "CONCOR", "NBCC", "NCC", "RVNL", "IRCON",
        "TITAGARH", "KPIL",
    ],
    "CAPITAL_DEFENCE": [
        "LT", "SIEMENS", "ABB", "CGPOWER", "CUMMINSIND", "BHEL", "HAL", "BEL", "MAZDOCK",
        "BDL", "SOLARINDS", "THERMAX", "AIAENG", "TIMKEN", "SCHAEFFLER", "COCHINSHIP", "GRSE",
    ],
    "PIPES_DURABLES": [
        "SUPREMEIND", "ASTRAL", "POLYCAB", "KEI", "HAVELLS", "VOLTAS", "BLUESTARCO",
        "CROMPTON", "WHIRLPOOL", "PGEL",
    ],
    "FMCG": [
        "HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "TATACONSUM", "DABUR", "GODREJCP",
        "MARICO", "COLPAL", "VBL", "UBL", "UNITDSPR", "PATANJALI",
    ],
    "RETAIL_PAINTS": [
        "TITAN", "TRENT", "DMART", "VMM", "ASIANPAINT", "BERGEPAINT", "PIDILITIND", "PAGEIND",
        "ABFRL", "KALYANKJIL", "BATAINDIA",
    ],
    "HOSP_PLATFORM": [
        "INDHOTEL", "INDIGO", "IRCTC", "GMRAIRPORT", "SWIGGY", "ZOMATO", "ETERNAL",
        "NYKAA", "JUBLFOOD", "DEVYANI", "PVRINOX", "NAUKRI", "DELHIVERY", "INDIAMART",
    ],
    "REALTY_CEMENT": [
        "DLF", "GODREJPROP", "OBEROIRLTY", "LODHA", "PRESTIGE", "PHOENIXLTD", "BRIGADE",
        "ULTRACEMCO", "AMBUJACEM", "SHREECEM", "ACC", "GRASIM", "DALBHARAT", "RAMCOCEM",
        "JKCEMENT",
    ],
    "CHEM_FERT": [
        "SRF", "PIIND", "UPL", "DEEPAKNTR", "NAVINFLUOR", "TATACHEM", "AARTIIND",
        "ATUL", "COROMANDEL", "CHAMBLFERT", "GNFC", "BALRAMCHIN",
    ],
    "TELECOM_MEDIA": [
        "BHARTIARTL", "IDEA", "INDUSTOWER", "TATACOMM", "INFOBEAN", "SUNTV", "ZEEL",
    ],
}

NSE_SECTOR_MAP = {}
for _sec_name, _syms in NSE_SECTOR_GROUPS.items():
    for _s in _syms:
        NSE_SECTOR_MAP[_s] = _sec_name


def get_stock_sector(symbol: str) -> str:
    """Resolve NSE F&O stock symbol to its institutional sector bucket."""
    s = str(symbol or "").strip().upper()
    if s in FNO_INDEX_NAMES:
        return "INDEX"
    return NSE_SECTOR_MAP.get(s, "OTHER")



# ==============================================================================
# 1. PURE GLOBAL QUANT & MARKET PROFILE MATH (100% STRICTLY CAUSAL)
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


def _parse_hhmm_min(hhmm: str, default_min: int = AUDIT_START_MIN) -> int:
    try:
        hh, mm = map(int, str(hhmm or "").strip().split(":"))
        return hh * 60 + mm
    except Exception:
        return default_min


def _fmt_min(m: int) -> str:
    hh, mm = divmod(max(0, int(m)), 60)
    return f"{hh:02d}:{mm:02d}"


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


def compute_kaufman_er(closes, period: int = 10) -> float:
    """
    China Quant Standard (Kaufman Efficiency Ratio, Perry Kaufman 1995):
      ER = |Close_t - Close_{t-N}| / sum_{i=1..N} |Close_i - Close_{i-1}|
    0.0 = pure zigzag chop; 1.0 = straight-line institutional trend.
    """
    n = len(closes)
    if n < 2:
        return 0.0
    w = closes[-(period + 1):] if n > period else closes
    if len(w) < 2:
        return 0.0
    net_move = abs(float(w[-1]) - float(w[0]))
    path_len = sum(abs(float(w[i]) - float(w[i - 1])) for i in range(1, len(w)))
    if path_len <= EPS:
        return 0.0
    return round(min(1.0, max(0.0, net_move / path_len)), 3)


def compute_daily_atr_by_session(daily_bars):
    """
    Compute strictly CAUSAL prior-day multi-country quant & Market Profile context for every session D
    using ONLY completed daily bars strictly BEFORE date D (zero lookahead!):
      - Wilder Daily ATR(14), Prev OHLC & Range
      - Toby Crabel 10-day Statistical Stretch + NR7 + IDNR4 compression
      - Korea Quant 20-day Noise Ratio (1 - |C-O|/(H-L)) & Adaptive K
      - India NSE CPR (Pivot, BC, TC, Width %, Narrow/Wide CPR) + Virgin CPR detection
      - Prior-Day Value Area proxy (VAL, VAH, POC)
    """
    if not daily_bars:
        return {}
    ordered = sorted(daily_bars, key=lambda b: b["sess"])
    opens = [float(b["o"]) for b in ordered]
    highs = [float(b["h"]) for b in ordered]
    lows = [float(b["l"]) for b in ordered]
    closes = [float(b["c"]) for b in ordered]
    ranges = [max(h - l, EPS) for h, l in zip(highs, lows)]
    atrs = compute_wilder_atr(highs, lows, closes, period=14)

    # Precompute daily Noise Ratio & Crabel Stretch components per day
    day_noises = [
        max(0.0, min(1.0, 1.0 - (abs(c - o) / max(h - l, EPS))))
        for o, h, l, c in zip(opens, highs, lows, closes)
    ]
    day_stretches = [
        min(abs(h - o), abs(o - l))
        for o, h, l in zip(opens, highs, lows)
    ]

    def _cpr_of(h: float, l: float, c: float):
        piv = (h + l + c) / 3.0
        bc = (h + l) / 2.0
        tc = 2.0 * piv - bc
        lo_c = min(bc, tc)
        hi_c = max(bc, tc)
        w_pct = ((hi_c - lo_c) / max(piv, EPS)) * 100.0
        return piv, lo_c, hi_c, w_pct

    def _build_entry(idx: int):
        """Build causal prior-day metrics as of the close of ordered[idx] (for session idx+1)."""
        prev_o = opens[idx]
        prev_h = highs[idx]
        prev_l = lows[idx]
        prev_c = closes[idx]
        prev_rng = max(prev_h - prev_l, 0.0)
        prev_atr = float(atrs[idx])

        # Toby Crabel 10-day Stretch & strict NR7 / IDNR4
        st_win = day_stretches[max(0, idx - 9): idx + 1]
        crabel_stretch = (sum(st_win) / float(len(st_win))) if st_win else (prev_atr * 0.25)
        r6_prev = ranges[max(0, idx - 6): idx]
        is_nr7 = (len(r6_prev) >= 3) and (ranges[idx] < min(r6_prev) - EPS)
        r3_prev = ranges[max(0, idx - 3): idx]
        is_inside = (idx >= 1) and (prev_h <= highs[idx - 1] + EPS) and (prev_l >= lows[idx - 1] - EPS)
        is_idnr4 = is_inside and (len(r3_prev) >= 2) and (ranges[idx] < min(r3_prev) - EPS)

        # Korea Quant 20-day Noise Ratio & Adaptive K
        n20_win = day_noises[max(0, idx - 19): idx + 1]
        noise_20 = (sum(n20_win) / float(len(n20_win))) if n20_win else 0.50
        adaptive_k = max(0.30, min(0.70, noise_20))

        # India NSE CPR (for session idx+1, computed from bar idx)
        # Guard Narrow CPR against giant high-noise Doji bars (close==mid creates 0% CPR width!)
        piv, cpr_lo, cpr_hi, cpr_w_pct = _cpr_of(prev_h, prev_l, prev_c)
        is_narrow_cpr = (cpr_w_pct <= 0.25) and (prev_rng <= 1.10 * max(prev_atr, EPS)) and (day_noises[idx] < 0.75)
        is_wide_cpr = (cpr_w_pct >= 0.65)

        # India NSE Virgin CPR: was bar idx's OWN CPR (computed from idx-1) left untouched during bar idx?
        has_virgin_cpr = False
        virgin_lo, virgin_hi = 0.0, 0.0
        if idx >= 1:
            _, p_cpr_lo, p_cpr_hi, _ = _cpr_of(highs[idx - 1], lows[idx - 1], closes[idx - 1])
            if prev_l > p_cpr_hi or prev_h < p_cpr_lo:
                has_virgin_cpr = True
                virgin_lo, virgin_hi = round(p_cpr_lo, 2), round(p_cpr_hi, 2)

        # Prior-Day Value Area proxy (middle 70% centered on typical price / POC)
        poc_proxy = piv
        val_proxy = max(prev_l, poc_proxy - 0.35 * prev_rng)
        vah_proxy = min(prev_h, poc_proxy + 0.35 * prev_rng)

        return {
            "daily_atr14": round(prev_atr, 2),
            "prev_open": round(prev_o, 2),
            "prev_close": round(prev_c, 2),
            "prev_high": round(prev_h, 2),
            "prev_low": round(prev_l, 2),
            "prev_range": round(prev_rng, 2),
            "daily_atr_pct": round((prev_atr / max(prev_c, EPS)) * 100.0, 2),
            # Global Quant & Market Profile Context
            "crabel_stretch": round(crabel_stretch, 2),
            "is_nr7": bool(is_nr7),
            "is_idnr4": bool(is_idnr4),
            "noise_20": round(noise_20, 3),
            "adaptive_k": round(adaptive_k, 3),
            "cpr_pivot": round(piv, 2),
            "cpr_low": round(cpr_lo, 2),
            "cpr_high": round(cpr_hi, 2),
            "cpr_width_pct": round(cpr_w_pct, 3),
            "is_narrow_cpr": bool(is_narrow_cpr),
            "is_wide_cpr": bool(is_wide_cpr),
            "has_virgin_cpr": bool(has_virgin_cpr),
            "virgin_cpr_low": virgin_lo,
            "virgin_cpr_high": virgin_hi,
            "prev_poc": round(poc_proxy, 2),
            "prev_val": round(val_proxy, 2),
            "prev_vah": round(vah_proxy, 2),
        }

    out = {}
    for i in range(1, len(ordered)):
        out[ordered[i]["sess"]] = _build_entry(i - 1)
    out["__LATEST__"] = _build_entry(len(ordered) - 1)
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


def compute_prior_session_value_area(bars_1m, target_sess: str):
    """
    Compute exact 70% Volume Value Area (VAL, POC, VAH) from the prior trading session's
    intraday bars (strictly < target_sess). Returns None if insufficient prior intraday bars.
    """
    prior_sessions = sorted({b["sess"] for b in bars_1m if b["sess"] < target_sess})
    if not prior_sessions:
        return None
    ps = prior_sessions[-1]
    pbars = [b for b in bars_1m if b["sess"] == ps]
    if len(pbars) < 10:
        return None
    p_hi = max(float(b["h"]) for b in pbars)
    p_lo = min(float(b["l"]) for b in pbars)
    rng = max(p_hi - p_lo, EPS)
    n_bins = 24
    step = rng / float(n_bins)
    bins = [0.0] * n_bins
    for b in pbars:
        tp = (float(b["h"]) + float(b["l"]) + float(b["c"])) / 3.0
        idx = min(n_bins - 1, max(0, int((tp - p_lo) / max(step, EPS))))
        bins[idx] += max(float(b["v"] or 0.0), 1.0)
    tot_v = sum(bins)
    if tot_v <= 0.0:
        return None
    poc_i = max(range(n_bins), key=lambda i: bins[i])
    lo_i = hi_i = poc_i
    acc = bins[poc_i]
    target_v = 0.70 * tot_v
    while acc < target_v and (lo_i > 0 or hi_i < n_bins - 1):
        v_dn = bins[lo_i - 1] if lo_i > 0 else -1.0
        v_up = bins[hi_i + 1] if hi_i < n_bins - 1 else -1.0
        if v_up >= v_dn and hi_i < n_bins - 1:
            hi_i += 1
            acc += bins[hi_i]
        elif lo_i > 0:
            lo_i -= 1
            acc += bins[lo_i]
        else:
            break
    return {
        "prev_val": round(p_lo + lo_i * step, 2),
        "prev_poc": round(p_lo + (poc_i + 0.5) * step, 2),
        "prev_vah": round(p_lo + (hi_i + 1.0) * step, 2),
        "prev_sess": ps,
    }


def compute_prior_day_avwap_by_5m(bars_5m_all, target_sess: str):
    """
    Brian Shannon Prior-Day Anchored VWAP (AVWAP):
    Anchors VWAP strictly at the open of the immediately preceding trading session
    and carries it forward causally bar-by-bar through target_sess.
    Returns dict: { min_close: avwap_value } for target_sess.
    """
    prior_sessions = sorted({b["sess"] for b in bars_5m_all if b["sess"] < target_sess})
    anchor_sess = prior_sessions[-1] if prior_sessions else target_sess
    cum_pv = 0.0
    cum_v = 0.0
    out = {}
    for b in bars_5m_all:
        s = b["sess"]
        if s < anchor_sess or s > target_sess:
            continue
        tp = (float(b["h"]) + float(b["l"]) + float(b["c"])) / 3.0
        vol = float(b["v"] or 0.0) if float(b["v"] or 0.0) > 0.0 else 1.0
        cum_pv += tp * vol
        cum_v += vol
        if s == target_sess:
            out[int(b["min_close"])] = round(cum_pv / max(cum_v, EPS), 2)
    return out


def classify_dalton_opening_type(day_5m, orb_min: int, prev_vah: float, prev_val: float,
                                 orb_high: float, orb_low: float, orb_open: float, orb_close: float) -> str:
    """
    James Dalton Market Profile Opening Type Classification (Strictly Causal):
      - OPEN_DRIVE (OD)             : Aggressive directional drive from open, minimal opposite tail (<=22%)
      - OPEN_TEST_DRIVE (OTD)       : Brief probe against open, rejected, strong close near opposite extreme
      - OPEN_REJECTION_REVERSE (ORR): Swept one side then reversed decisively back across Open/VWAP
      - OPEN_AUCTION (OA)           : Balanced rotation inside prior Value Area with weak conviction
    """
    rng = max(orb_high - orb_low, EPS)
    body_frac = abs(orb_close - orb_open) / rng
    up_tail = (orb_high - max(orb_open, orb_close)) / rng
    dn_tail = (min(orb_open, orb_close) - orb_low) / rng
    open_end = SESSION_OPEN_MIN + orb_min
    early_post = [b for b in day_5m if open_end <= int(b["min_open"]) < open_end + 30]

    # Detect Open-Rejection-Reverse (ORR) if post-ORB bars aggressively flipped across Open + VWAP
    if early_post:
        last_ep = early_post[-1]
        ec, evw = float(last_ep["c"]), float(last_ep["vwap"])
        if orb_close < orb_open and ec > orb_high and ec > evw:
            return "OPEN_REJECTION_REVERSE"
        if orb_close > orb_open and ec < orb_low and ec < evw:
            return "OPEN_REJECTION_REVERSE"

    if orb_close > orb_open:
        if body_frac >= 0.55 and dn_tail <= 0.22:
            return "OPEN_DRIVE"
        if body_frac >= 0.35 and dn_tail > 0.22 and up_tail <= 0.25:
            return "OPEN_TEST_DRIVE"
    elif orb_close < orb_open:
        if body_frac >= 0.55 and up_tail <= 0.22:
            return "OPEN_DRIVE"
        if body_frac >= 0.35 and up_tail > 0.22 and dn_tail <= 0.25:
            return "OPEN_TEST_DRIVE"

    if prev_val > 0.0 and prev_vah > 0.0 and prev_val <= orb_open <= prev_vah:
        return "OPEN_AUCTION"
    return "OPEN_TEST_DRIVE" if body_frac >= 0.30 else "OPEN_AUCTION"


def resample_session_bars(bars_1m, tf_min: int):
    """
    Resample sorted 1-minute bars into exact NSE session-aligned bars (09:15, 09:20, ...).
    Each resampled bar carries: sess, min_open, min_close, ts_lbl, o, h, l, c, v, vwap.
    """
    if not bars_1m:
        return []
    buckets = {}
    order = []
    sess_last_min = {}
    for b in bars_1m:
        m = int(b["min"])
        if m < SESSION_OPEN_MIN or m >= SESSION_CLOSE_MIN:
            continue
        s_k = b["sess"]
        if m > sess_last_min.get(s_k, -1):
            sess_last_min[s_k] = m
        offset = ((m - SESSION_OPEN_MIN) // tf_min) * tf_min
        b_open = SESSION_OPEN_MIN + offset
        b_close = min(SESSION_CLOSE_MIN, b_open + tf_min)
        key = (s_k, b_open)
        if key not in buckets:
            hh, mm = divmod(b_close, 60)
            buckets[key] = {
                "sess": s_k,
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
        bk["is_complete"] = (sess_last_min.get(bk["sess"], -1) >= int(bk["min_close"]) - 1)
    return out


# ==============================================================================
# 2. UPSTOX v2 API CONNECTOR + LIVE NSE UNIVERSE + OPTION SPREAD GUARD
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
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) System7-Global-Engine/2.0",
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
                eb = rec["expiries"].setdefault(exp_s, {"strikes": set(), "ce_keys": {}, "pe_keys": {}, "lot_size": 0})
                if eb["lot_size"] <= 0 and it.get("lot_size"):
                    eb["lot_size"] = int(it.get("lot_size") or 0)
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
            next_exp = exp_list[1] if len(exp_list) >= 2 else ""
            eb_next = fm["expiries"][next_exp] if next_exp else None
            fut_exps = sorted(fm.get("fut_expiries", {}).keys())
            near_fut_key = fm["fut_expiries"][fut_exps[0]] if fut_exps else ""
            strikes = sorted(eb["strikes"])
            next_strikes = sorted(eb_next["strikes"]) if eb_next else []
            step = 0.0
            if len(strikes) >= 2:
                diffs = sorted(round(strikes[i + 1] - strikes[i], 2) for i in range(len(strikes) - 1) if strikes[i + 1] > strikes[i])
                step = diffs[len(diffs) // 2] if diffs else 0.0

            expiry_map = {
                e_str: {
                    "strikes": sorted(fm["expiries"][e_str]["strikes"]),
                    "ce_keys": dict(fm["expiries"][e_str]["ce_keys"]),
                    "pe_keys": dict(fm["expiries"][e_str]["pe_keys"]),
                    "lot_size": int(fm["expiries"][e_str].get("lot_size") or fm["lot_size"]),
                }
                for e_str in exp_list
            }

            sec = get_stock_sector(usym)
            if usym in FNO_INDEX_NAMES:
                indices.append({
                    "symbol": usym,
                    "kind": "INDEX",
                    "sector": "INDEX",
                    "instrument_key": FNO_INDEX_NAMES[usym],
                    "fut_key": near_fut_key,
                    "lot_size": fm["lot_size"],
                    "expiry": near_exp,
                    "strikes": strikes,
                    "step": step,
                    "ce_keys": eb["ce_keys"],
                    "pe_keys": eb["pe_keys"],
                    "next_expiry": next_exp,
                    "next_strikes": next_strikes,
                    "next_ce_keys": eb_next["ce_keys"] if eb_next else {},
                    "next_pe_keys": eb_next["pe_keys"] if eb_next else {},
                    "all_expiries": exp_list,
                    "expiry_map": expiry_map,
                })
            elif usym in eq_by_sym:
                eq = eq_by_sym[usym]
                stocks.append({
                    "symbol": usym,
                    "kind": "STOCK",
                    "sector": sec,
                    "instrument_key": eq["instrument_key"],
                    "fut_key": near_fut_key,
                    "name": eq["name"],
                    "lot_size": fm["lot_size"],
                    "expiry": near_exp,
                    "strikes": strikes,
                    "step": step,
                    "ce_keys": eb["ce_keys"],
                    "pe_keys": eb["pe_keys"],
                    "next_expiry": next_exp,
                    "next_strikes": next_strikes,
                    "next_ce_keys": eb_next["ce_keys"] if eb_next else {},
                    "next_pe_keys": eb_next["pe_keys"] if eb_next else {},
                    "all_expiries": exp_list,
                    "expiry_map": expiry_map,
                })

        _UNIVERSE_CACHE = {"stocks": stocks, "indices": indices}
        return _UNIVERSE_CACHE


def fetch_upstox_candles(instrument_key: str, interval: str, from_d: date, to_d: date,
                         include_intraday: bool = True, cutoff_dt=None):
    """Fetch sorted OHLCV bars strictly from Upstox v2 API."""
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


def _calc_dte_days(expiry_str: str, ref_sess: str = "") -> int:
    """Compute calendar days remaining to option expiry (strictly causal wrt ref_sess)."""
    if not expiry_str:
        return 15
    try:
        exp_d = datetime.strptime(str(expiry_str)[:10], "%Y-%m-%d").date()
        ref_d = datetime.strptime(str(ref_sess)[:10], "%Y-%m-%d").date() if ref_sess else datetime.now(IST).date()
        return (exp_d - ref_d).days
    except Exception:
        return 15


def resolve_expiry_for_target(target, expiry_choice: str = DEFAULT_EXPIRY_CHOICE, ref_sess: str = ""):
    """
    Resolve a user-selected expiry from an index/stock target's available Upstox expiries.
    Supported expiry_choice values:
      - 'current' / 'near' / '0'   : nearest upcoming expiry (index 0)
      - 'next' / '1'               : next expiry after current (index 1)
      - 'next2' / '2', 'next3' / '3', ... : N-th upcoming expiry (0-indexed)
      - 'monthly'                  : last expiry of the nearest active expiry month
      - 'YYYY-MM-DD'               : exact date match, or nearest available expiry >= date
    """
    if not isinstance(target, dict):
        return None
    exp_map = dict(target.get("expiry_map") or {})
    all_exps = list(target.get("all_expiries") or [])

    # Backward-compatible fallback if target dict only has expiry / next_expiry
    if not exp_map:
        if target.get("expiry"):
            exp_map[str(target["expiry"])] = {
                "strikes": list(target.get("strikes") or []),
                "ce_keys": dict(target.get("ce_keys") or {}),
                "pe_keys": dict(target.get("pe_keys") or {}),
            }
        if target.get("next_expiry"):
            exp_map[str(target["next_expiry"])] = {
                "strikes": list(target.get("next_strikes") or []),
                "ce_keys": dict(target.get("next_ce_keys") or {}),
                "pe_keys": dict(target.get("next_pe_keys") or {}),
            }
    if not all_exps:
        all_exps = sorted(exp_map.keys())
    if not all_exps:
        return None

    choice = str(expiry_choice or DEFAULT_EXPIRY_CHOICE).strip().lower()
    chosen_idx = 0
    if choice in ("", "current", "near", "0"):
        chosen_idx = 0
    elif choice in ("next", "1"):
        chosen_idx = min(1, len(all_exps) - 1)
    elif choice == "monthly":
        first_ym = all_exps[0][:7]
        same_month_idxs = [i for i, e in enumerate(all_exps) if e[:7] == first_ym]
        chosen_idx = same_month_idxs[-1] if same_month_idxs else 0
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", choice):
        if choice in all_exps:
            chosen_idx = all_exps.index(choice)
        else:
            ge_idxs = [i for i, e in enumerate(all_exps) if e >= choice]
            chosen_idx = ge_idxs[0] if ge_idxs else (len(all_exps) - 1)
    else:
        m_num = re.match(r"^(?:next\+?|exp\+?)?(\d+)$", choice)
        if m_num:
            idx_req = int(m_num.group(1))
            chosen_idx = max(0, min(idx_req, len(all_exps) - 1))
        else:
            chosen_idx = 0

    chosen_exp = all_exps[chosen_idx]
    slot = exp_map.get(chosen_exp) or {}
    if chosen_idx == 0:
        tag = "Current"
    elif chosen_idx == 1:
        tag = "Next"
    else:
        tag = f"Exp+{chosen_idx}"
    if choice == "monthly":
        tag = "Monthly"
    return {
        "expiry": chosen_exp,
        "expiry_idx": chosen_idx,
        "expiry_label": f"{chosen_exp} ({tag})",
        "dte": _calc_dte_days(chosen_exp, ref_sess),
        "strikes": list(slot.get("strikes") or []),
        "ce_keys": dict(slot.get("ce_keys") or {}),
        "pe_keys": dict(slot.get("pe_keys") or {}),
        "lot_size": int(slot.get("lot_size") or target.get("lot_size") or 0),
        "all_expiries": all_exps,
    }


def select_atm_option_strike(
    target,
    side: str,
    spot_px: float,
    prefer_itm1: bool = True,
    ref_sess: str = "",
    target_1_px: float = 0.0,
    high_iv_mode: bool = False,
    dte_roll_days: int = DEFAULT_DTE_ROLL_DAYS,
    expiry_choice: str = "",
):
    """
    P5 Institutional Option Strike Selector (0.60-0.70Δ Mild-ITM + DTE<=5 Roll + Vertical Debit Spread):
      - P5.1: Prefers ITM-1 (~0.64 Delta) to minimize Vega/Theta bleed without deep-ITM illiquidity.
      - P5.5: Auto-rolls stock options to Next-Month Expiry when DTE <= 5 days (if next_expiry exists).
      - P5.3: Builds companion Vertical Debit Spread (Buy ITM-1 / Sell OTM at T1) for elevated IV regimes.
      - Honors explicit user-selected expiry_choice (current / next / next2 / monthly / YYYY-MM-DD) when provided.
    """
    if not isinstance(target, dict) or spot_px <= 0.0:
        return None
    opt_type = "CE" if side == "LONG" else "PE"
    exp_choice_norm = str(expiry_choice or "").strip().lower()
    explicit_non_default = exp_choice_norm not in ("", "current", "near", "0")

    strikes = target.get("strikes") or []
    near_exp = str(target.get("expiry") or "")
    exp = near_exp
    key_map = (target.get("ce_keys") if opt_type == "CE" else target.get("pe_keys")) or {}
    rolled_next = False

    if explicit_non_default:
        resolved = resolve_expiry_for_target(target, expiry_choice=exp_choice_norm, ref_sess=ref_sess)
        if resolved and resolved.get("strikes"):
            exp = resolved["expiry"]
            strikes = resolved["strikes"]
            key_map = resolved["ce_keys"] if opt_type == "CE" else resolved["pe_keys"]
            rolled_next = (resolved["expiry_idx"] > 0)
    else:
        dte_near = _calc_dte_days(near_exp, ref_sess)
        if (
            str(target.get("kind") or "STOCK") == "STOCK"
            and dte_near <= dte_roll_days
            and target.get("next_expiry")
            and target.get("next_strikes")
        ):
            exp = str(target["next_expiry"])
            strikes = target["next_strikes"]
            key_map = (target.get("next_ce_keys") if opt_type == "CE" else target.get("next_pe_keys")) or {}
            rolled_next = True

    if not strikes:
        return None

    dte_active = _calc_dte_days(exp, ref_sess)
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot_px))
    pick_idx = atm_idx
    if prefer_itm1:
        if side == "LONG" and atm_idx > 0:
            pick_idx = atm_idx - 1
        elif side == "SHORT" and atm_idx + 1 < len(strikes):
            pick_idx = atm_idx + 1
    k = strikes[pick_idx]
    k_str = f"{int(k)}" if abs(k - round(k)) < 1e-6 else f"{k:.2f}"
    exp_lot_sz = int(((target.get("expiry_map") or {}).get(exp) or {}).get("lot_size") or 0)
    lot_sz = int(exp_lot_sz or target.get("lot_size") or 0)
    is_itm1 = (pick_idx != atm_idx) if prefer_itm1 else False
    est_delta = 0.64 if is_itm1 else 0.50
    opt_key = str(key_map.get(k) or "")

    # Companion OTM short leg for P5.3 Vertical Debit Spread (placed near T1 or +2 strikes OTM)
    if target_1_px > 0.0:
        short_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - target_1_px))
        if side == "LONG" and short_idx <= pick_idx:
            short_idx = min(len(strikes) - 1, pick_idx + 2)
        elif side == "SHORT" and short_idx >= pick_idx:
            short_idx = max(0, pick_idx - 2)
    else:
        short_idx = min(len(strikes) - 1, pick_idx + 2) if side == "LONG" else max(0, pick_idx - 2)
    short_k = strikes[short_idx]
    short_k_str = f"{int(short_k)}" if abs(short_k - round(short_k)) < 1e-6 else f"{short_k:.2f}"
    spread_contract = (
        f"DEBIT SPREAD: Buy {k_str} / Sell {short_k_str} {opt_type} ({exp})"
        if short_k != k
        else ""
    )
    return {
        "contract": f"{target['symbol']} {k_str} {opt_type} ({exp})",
        "strike": k,
        "opt_type": opt_type,
        "expiry": exp,
        "dte": dte_active,
        "rolled_next_month": rolled_next,
        "lot_size": lot_sz,
        "moneyness": "ITM-1" if is_itm1 else "ATM",
        "est_delta": est_delta,
        "opt_key": opt_key,
        "short_leg_strike": short_k,
        "debit_spread_contract": spread_contract,
        "use_debit_spread": bool(high_iv_mode and spread_contract),
    }


def build_index_option_strike_targets(
    index_target,
    spot_px: float,
    expiry_choice: str = DEFAULT_EXPIRY_CHOICE,
    max_steps: int = DEFAULT_INDEX_STRIKE_WINDOW,
    ref_sess: str = "",
    underlying_atr_pct: float = 0.0,
    allowed_side: str = "",
):
    """
    Build the exact ±N (strictly capped <= 5 up and <= 5 down) Index Option Strike targets
    around the underlying index spot value for the user-selected expiry (current / next / next2 /
    monthly / YYYY-MM-DD). Per McMillan / Natenberg, when allowed_side ('LONG' or 'SHORT') is
    provided from the underlying thesis, only matching directional options (CE or PE) are built.
    Returns (strike_targets, expiry_info).
    """
    if not isinstance(index_target, dict) or spot_px <= 0.0:
        return [], None
    steps = max(1, min(DEFAULT_INDEX_STRIKE_WINDOW, int(max_steps or DEFAULT_INDEX_STRIKE_WINDOW)))
    exp_info = resolve_expiry_for_target(index_target, expiry_choice=expiry_choice, ref_sess=ref_sess)
    if not exp_info or not exp_info.get("strikes"):
        return [], exp_info

    strikes = exp_info["strikes"]
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot_px))
    lo_idx = max(0, atm_idx - steps)
    hi_idx = min(len(strikes) - 1, atm_idx + steps)

    usym = str(index_target.get("symbol") or "NIFTY")
    lot_sz = int(exp_info.get("lot_size") or index_target.get("lot_size") or 0)
    exp_s = exp_info["expiry"]
    dte_val = int(exp_info["dte"])
    atm_strike = strikes[atm_idx]
    itm_deltas = {1: 0.62, 2: 0.72, 3: 0.80, 4: 0.86, 5: 0.90}
    otm_deltas = {1: 0.40, 2: 0.30, 3: 0.22, 4: 0.16, 5: 0.11}

    side_norm = str(allowed_side or "").strip().upper()
    opt_types = ("CE",) if side_norm == "LONG" else (("PE",) if side_norm == "SHORT" else ("CE", "PE"))

    out = []
    for idx in range(lo_idx, hi_idx + 1):
        offset = idx - atm_idx  # Strictly in [-steps, +steps] (never > 5 or < -5!)
        k = strikes[idx]
        k_str = f"{int(k)}" if abs(k - round(k)) < 1e-6 else f"{k:.2f}"
        for opt_type in opt_types:
            key_map = exp_info["ce_keys"] if opt_type == "CE" else exp_info["pe_keys"]
            opt_key = str(key_map.get(k) or "")
            if not opt_key:
                continue
            if offset == 0:
                moneyness = "ATM"
                est_delta = 0.50
            elif (opt_type == "CE" and offset < 0) or (opt_type == "PE" and offset > 0):
                dist = abs(offset)
                moneyness = f"ITM-{dist}"
                est_delta = itm_deltas.get(dist, 0.90)
            else:
                dist = abs(offset)
                moneyness = f"OTM-{dist}"
                est_delta = otm_deltas.get(dist, 0.10)

            # Companion 2-step OTM short leg for P5.3 Vega-Neutral Vertical Debit Spread on high-IV/gap days
            short_idx = min(len(strikes) - 1, idx + 2) if opt_type == "CE" else max(0, idx - 2)
            short_k = strikes[short_idx]
            short_k_str = f"{int(short_k)}" if abs(short_k - round(short_k)) < 1e-6 else f"{short_k:.2f}"
            spread_contract = (
                f"DEBIT SPREAD: Buy {k_str} / Sell {short_k_str} {opt_type} ({exp_s})"
                if short_k != k
                else ""
            )
            use_spread_init = bool((float(underlying_atr_pct or 0.0) >= 1.8) and spread_contract)

            contract = f"{usym} {k_str} {opt_type} ({exp_s})"
            preset_si = {
                "contract": contract,
                "strike": k,
                "opt_type": opt_type,
                "expiry": exp_s,
                "expiry_label": exp_info["expiry_label"],
                "dte": dte_val,
                "rolled_next_month": exp_info["expiry_idx"] > 0,
                "lot_size": lot_sz,
                "moneyness": moneyness,
                "est_delta": est_delta,
                "opt_key": opt_key,
                "strike_offset": offset,
                "atm_strike": atm_strike,
                "underlying_symbol": usym,
                "underlying_spot": round(float(spot_px), 2),
                "short_leg_strike": short_k,
                "debit_spread_contract": spread_contract,
                "use_debit_spread": use_spread_init,
            }
            out.append({
                "symbol": f"{usym} {k_str} {opt_type}",
                "contract": contract,
                "kind": "INDEX_OPTION_STRIKE",
                "sector": "INDEX",
                "instrument_key": opt_key,
                "underlying_symbol": usym,
                "underlying_spot": round(float(spot_px), 2),
                "underlying_atr_pct": float(underlying_atr_pct or 0.0),
                "strike": k,
                "opt_type": opt_type,
                "strike_offset": offset,
                "atm_strike": atm_strike,
                "moneyness": moneyness,
                "est_delta": est_delta,
                "expiry": exp_s,
                "expiry_label": exp_info["expiry_label"],
                "all_expiries": exp_info["all_expiries"],
                "dte": dte_val,
                "lot_size": lot_sz,
                "is_option_strike": True,
                "preset_strike_info": preset_si,
            })
    return out, exp_info


def fetch_live_option_quote(opt_key: str):
    """
    P5.2 Live Upstox Option Liquidity & Bid-Ask Spread Guard (<= 1.25%):
    Fetches real-time option LTP, best bid/ask, spread %, OI & volume on the exact recommended strike.
    """
    if not opt_key or not get_upstox_token():
        return None
    qs = urllib.parse.urlencode({"instrument_key": opt_key})
    js = _upstox_get_json(f"{API_HOST}/v2/market-quote/quotes?{qs}", timeout=10, retries=2)
    data = (js.get("data") if isinstance(js, dict) else None) or {}
    q = next(iter(data.values()), None) if isinstance(data, dict) else None
    if not isinstance(q, dict):
        # Fallback to Upstox LTP endpoint if full quote failed
        js_ltp = _upstox_get_json(f"{API_HOST}/v2/market-quote/ltp?{qs}", timeout=8, retries=1)
        data_ltp = (js_ltp.get("data") if isinstance(js_ltp, dict) else None) or {}
        q_ltp = next(iter(data_ltp.values()), None) if isinstance(data_ltp, dict) else None
        if isinstance(q_ltp, dict) and float(q_ltp.get("last_price") or 0.0) > 0.0:
            q = {"last_price": q_ltp.get("last_price"), "oi": 0, "volume": 0, "depth": {}}
        else:
            return None
    ltp = float(q.get("last_price") or 0.0)
    depth = q.get("depth") or {}
    buys = depth.get("buy") or []
    sells = depth.get("sell") or []
    bid = float((buys[0] or {}).get("price") or 0.0) if buys else 0.0
    ask = float((sells[0] or {}).get("price") or 0.0) if sells else 0.0
    mid = 0.5 * (bid + ask) if (bid > 0.0 and ask > 0.0) else ltp
    has_book = (bid > 0.0 and ask >= bid and mid > 0.0)
    spread_pct = round(((ask - bid) / max(mid, EPS)) * 100.0, 2) if has_book else None
    oi = int(float(q.get("oi") or 0.0))
    vol = int(float(q.get("volume") or 0.0))
    # Fail-closed quote hygiene: never treat missing order book as 0.0% spread!
    liquid_ok = (ltp > 0.0) and (
        (has_book and spread_pct <= DEFAULT_MAX_OPT_SPREAD_PCT and (oi > 0 or vol > 0))
        or ((not has_book) and vol >= 50000 and oi >= 50000)
    )
    return {
        "opt_ltp": round(ltp, 2),
        "opt_bid": round(bid, 2),
        "opt_ask": round(ask, 2),
        "opt_spread_pct": spread_pct,
        "has_book": has_book,
        "opt_oi": oi,
        "opt_vol": vol,
        "liquid_ok": liquid_ok,
        "fallback_vehicle": "" if liquid_ok else "FUTURES / CASH ONLY",
    }


def build_nifty_benchmark_ctx(bars_1m, daily_ctx=None):
    """Build strictly causal per-session NIFTY 50 benchmark context (Open, PrevClose, VWAP, 15m ORB, ATR14)."""
    if not bars_1m:
        return {}
    bars_5m = resample_session_bars(bars_1m, 5)
    # Strictly causal prior-session close map derived directly from 1-minute bars as reliable fallback
    d_from_1m = derive_daily_from_intraday(bars_1m)
    d_ctx_1m = compute_daily_atr_by_session(d_from_1m) if d_from_1m else {}
    prior_close_by_sess = {}
    ordered_d1m = sorted(d_from_1m, key=lambda x: x["sess"])
    for idx_d in range(1, len(ordered_d1m)):
        prior_close_by_sess[ordered_d1m[idx_d]["sess"]] = float(ordered_d1m[idx_d - 1]["c"])
    if not daily_ctx:
        daily_ctx = d_ctx_1m

    ctx = {}
    for b in bars_5m:
        s = b["sess"]
        rec = ctx.get(s)
        if rec is None:
            dinfo = (daily_ctx or {}).get(s) or (d_ctx_1m or {}).get(s) or (daily_ctx or {}).get("__LATEST__") or {}
            atr14 = float(dinfo.get("daily_atr14") or (b["o"] * 0.01))
            # Prefer strictly prior session close (never accidentally use today's close as prev_close!)
            p_close = float(prior_close_by_sess.get(s) or dinfo.get("prev_close") or b["o"])
            if p_close <= 0.0:
                p_close = float(b["o"])
            rec = {
                "open": float(b["o"]),
                "prev_close": p_close,
                "atr14": max(atr14, EPS),
                "orb15_high": 0.0,
                "orb15_low": 0.0,
                "bars": {},
                "vwaps": {},
            }
            ctx[s] = rec
        mc = int(b["min_close"])
        rec["bars"][mc] = float(b["c"])
        rec["vwaps"][mc] = float(b["vwap"])
        if mc <= SESSION_OPEN_MIN + 15:
            rec["orb15_high"] = max(rec["orb15_high"], float(b["h"]))
            rec["orb15_low"] = float(b["l"]) if rec["orb15_low"] <= 0.0 else min(rec["orb15_low"], float(b["l"]))
    return ctx


def compute_market_regime(all_scan_rows, nifty_ctx, target_sess: str):
    """
    P6 Worldwide Market Regime, Cross-Sectional Dispersion & Sector Rotation Engine:
      - P6.1: 3-State + Rotation Regime via NIFTY Efficiency Ratio (ER) + 218-Stock Volume Breadth
      - P6.2: Live Sector Pack Ranking (Top-3 Leading & Bottom-3 Lagging NSE Sectors)
      - P6.4: Cross-Sectional Return Dispersion (σ_XS) to separate Sector-Rotation from Dead Chop
      - P6.5: Per-Sector #1/#2 Leader Ranking (대장주 / 龙头股)
    """
    valid = [r for r in (all_scan_rows or []) if isinstance(r, dict) and float(r.get("ltp") or 0.0) > 0.0]
    n_tot = len(valid)
    above_vw = sum(1 for r in valid if float(r.get("ltp") or 0.0) > float(r.get("vwap") or 0.0))
    adv = sum(1 for r in valid if float(r.get("day_chg_pct") or 0.0) > 0.0)
    dec = sum(1 for r in valid if float(r.get("day_chg_pct") or 0.0) < 0.0)
    breadth_pct = round((above_vw / float(n_tot)) * 100.0, 1) if n_tot > 0 else 50.0

    # P6.1 Rupee Volume Breadth (Vol-AD)
    adv_turn = 0.0
    tot_turn = 0.0
    chgs = []
    sec_buckets = {}
    for r in valid:
        chg = float(r.get("day_chg_pct") or 0.0)
        chgs.append(chg)
        t_val = float(r.get("turnover_cr") or 0.0)
        if t_val <= 0.0:
            t_val = max(1.0, float(r.get("rvol") or 1.0))
        tot_turn += t_val
        if chg > 0.0:
            adv_turn += t_val
        sec = str(r.get("sector") or get_stock_sector(r.get("symbol", "")))
        sec_buckets.setdefault(sec, []).append(r)

    vol_breadth_pct = round((adv_turn / max(tot_turn, EPS)) * 100.0, 1) if tot_turn > 0.0 else breadth_pct

    # P6.4 Cross-Sectional Dispersion (σ_XS)
    if len(chgs) >= 2:
        mean_c = sum(chgs) / float(len(chgs))
        var_c = sum((x - mean_c) ** 2 for x in chgs) / float(len(chgs) - 1)
        dispersion_pct = round(math.sqrt(max(var_c, 0.0)), 2)
    else:
        dispersion_pct = 0.0

    # NIFTY 50 Price, VWAP, ORB & Intraday Efficiency Ratio (ER)
    n_rec = (nifty_ctx or {}).get(target_sess) if isinstance(nifty_ctx, dict) else None
    nifty_chg_pct = 0.0
    nifty_vs_vwap = "NEUTRAL"
    nifty_orb_state = "INSIDE"
    nifty_er = 0.0
    if isinstance(n_rec, dict) and n_rec.get("bars"):
        sorted_mcs = sorted(n_rec["bars"].keys())
        last_mc = sorted_mcs[-1]
        nc = float(n_rec["bars"][last_mc])
        nvw = float((n_rec.get("vwaps") or {}).get(last_mc) or nc)
        npc = float(n_rec.get("prev_close") or n_rec.get("open") or nc)
        nifty_chg_pct = round(((nc - npc) / max(npc, EPS)) * 100.0, 2)
        nifty_vs_vwap = "ABOVE" if nc >= nvw else "BELOW"
        if n_rec.get("orb15_high", 0.0) > 0.0 and nc > n_rec["orb15_high"]:
            nifty_orb_state = "ABOVE_ORB"
        elif n_rec.get("orb15_low", 0.0) > 0.0 and nc < n_rec["orb15_low"]:
            nifty_orb_state = "BELOW_ORB"
        n_closes = [float(n_rec["bars"][m]) for m in sorted_mcs]
        nifty_er = compute_kaufman_er(n_closes, period=min(10, max(2, len(n_closes) - 1)))

    # P6.2 & P6.5 Live Sector Pack Ranking & Per-Sector #1/#2 Leaders
    sector_stats = {}
    for sec, srows in sec_buckets.items():
        if sec in ("INDEX", "OTHER") and len(srows) < 2:
            continue
        avg_chg = sum(float(x.get("day_chg_pct") or 0.0) for x in srows) / float(len(srows))
        green_pct = (sum(1 for x in srows if float(x.get("day_chg_pct") or 0.0) > 0.0) / float(len(srows))) * 100.0
        red_pct = (sum(1 for x in srows if float(x.get("day_chg_pct") or 0.0) < 0.0) / float(len(srows))) * 100.0
        med_rvol = sorted(float(x.get("rvol") or 0.0) for x in srows)[len(srows) // 2]
        long_leaders = [
            x["symbol"] for x in sorted(
                srows,
                key=lambda x: (float(x.get("day_chg_pct") or 0.0) * 0.5 + float(x.get("rvol") or 0.0) * 0.5),
                reverse=True,
            )[:2]
        ]
        short_leaders = [
            x["symbol"] for x in sorted(
                srows,
                key=lambda x: (-float(x.get("day_chg_pct") or 0.0) * 0.5 + float(x.get("rvol") or 0.0) * 0.5),
                reverse=True,
            )[:2]
        ]
        sector_stats[sec] = {
            "count": len(srows),
            "avg_chg_pct": round(avg_chg, 2),
            "green_pct": round(green_pct, 1),
            "red_pct": round(red_pct, 1),
            "med_rvol": round(med_rvol, 2),
            "long_leaders": long_leaders,
            "short_leaders": short_leaders,
        }

    ranked_secs = sorted(sector_stats.keys(), key=lambda s: sector_stats[s]["avg_chg_pct"], reverse=True)
    top_sectors = ranked_secs[:3]
    bottom_sectors = [s for s in reversed(ranked_secs) if s not in top_sectors][:3]

    adv_pct = round((adv / max(float(adv + dec), 1.0)) * 100.0, 1)
    if (
        breadth_pct >= 58.0
        and adv_pct >= 55.0
        and vol_breadth_pct >= 55.0
        and nifty_vs_vwap == "ABOVE"
        and nifty_chg_pct >= -0.05
        and (nifty_er >= 0.35 or breadth_pct >= 68.0)
    ):
        regime_bias = "BULLISH TREND"
        regime_size_mult = 1.0
    elif (
        breadth_pct <= 42.0
        and adv_pct <= 45.0
        and vol_breadth_pct <= 45.0
        and nifty_vs_vwap == "BELOW"
        and nifty_chg_pct <= 0.05
        and (nifty_er >= 0.35 or breadth_pct <= 32.0)
    ):
        regime_bias = "BEARISH TREND"
        regime_size_mult = 1.0
    elif dispersion_pct >= 1.25:
        regime_bias = "SECTOR ROTATION"
        regime_size_mult = 0.85
    else:
        regime_bias = "SELECTIVE / CHOP"
        regime_size_mult = 0.50

    return {
        "scanned_count": n_tot,
        "above_vwap_count": above_vw,
        "breadth_vwap_pct": breadth_pct,
        "vol_breadth_pct": vol_breadth_pct,
        "advances": adv,
        "declines": dec,
        "adv_pct": adv_pct,
        "dispersion_pct": dispersion_pct,
        "nifty_chg_pct": nifty_chg_pct,
        "nifty_vs_vwap": nifty_vs_vwap,
        "nifty_orb_state": nifty_orb_state,
        "nifty_er": nifty_er,
        "regime_bias": regime_bias,
        "regime_size_mult": regime_size_mult,
        "sector_stats": sector_stats,
        "top_sectors": top_sectors,
        "bottom_sectors": bottom_sectors,
    }


def fetch_live_derivatives_context(target, spot_px: float):
    """Fetch LIVE Upstox v2 Option Chain (OI Walls, PCR, Call/Put ΔOI) + Near-Month Futures OI."""
    if not target or not get_upstox_token() or spot_px <= 0.0:
        return None
    ikey = str(target.get("instrument_key") or "")
    exp = str(target.get("expiry") or "")
    fut_key = str(target.get("fut_key") or "")
    out = {
        "live": False,
        "call_wall": 0.0, "put_wall": 0.0, "pcr": 0.0,
        "ce_oi": 0.0, "pe_oi": 0.0, "ce_oi_chg": 0.0, "pe_oi_chg": 0.0,
        "fut_oi": 0.0, "fut_oi_chg_pct": 0.0, "fut_chg_pct": 0.0,
    }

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

    if fut_key:
        qs_f = urllib.parse.urlencode({"instrument_key": fut_key})
        js_f = _upstox_get_json(f"{API_HOST}/v2/market-quote/quotes?{qs_f}", timeout=10, retries=2)
        data_f = (js_f.get("data") if isinstance(js_f, dict) else None) or {}
        q = next(iter(data_f.values()), None) if isinstance(data_f, dict) else None
        if isinstance(q, dict):
            foi = float(q.get("oi") or 0.0)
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
# 3. CORE CAUSAL RVOL + GLOBAL PLAYBOOK + 4-PILLAR CONFLUENCE ENGINE
# ==============================================================================
def compute_opening_rvol(bars_1m, target_sess: str, orb_min: int = DEFAULT_ORB_MIN, lookback_days: int = 14, use_median: bool = False):
    """Exact Zarattini Opening Relative Volume over [09:15, 09:15 + orb_min)."""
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
    if use_median:
        mx_v = max(prior_vols)
        active_vols = [v for v in prior_vols if v >= 0.10 * mx_v] or prior_vols
        spv = sorted(active_vols)
        mid_i = len(spv) // 2
        med_vol = spv[mid_i] if (len(spv) % 2 == 1) else (0.5 * (spv[mid_i - 1] + spv[mid_i]))
        # Floor dormant deep-ITM/OTM option baselines (e.g. 2-lot prior days) so dust denominators never print 188x fake RVOL
        base_vol = max(med_vol, 5000.0)
    else:
        base_vol = sum(prior_vols) / float(len(prior_vols))
    return round(today_vol / max(base_vol, EPS), 2), today_vol, base_vol, len(prior_vols)


def compute_cumulative_rvol(bars_1m, target_sess: str, cutoff_min: int, lookback_days: int = 14, use_median: bool = False):
    """Strictly Causal Cumulative Session Relative Volume over [09:15, cutoff_min)."""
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
    if use_median:
        mx_v = max(prior_vols)
        active_vols = [v for v in prior_vols if v >= 0.10 * mx_v] or prior_vols
        spv = sorted(active_vols)
        mid_i = len(spv) // 2
        med_vol = spv[mid_i] if (len(spv) % 2 == 1) else (0.5 * (spv[mid_i - 1] + spv[mid_i]))
        base_vol = max(med_vol, 5000.0)
    else:
        base_vol = sum(prior_vols) / float(len(prior_vols))
    return round(today_vol / max(base_vol, EPS), 2), today_vol, base_vol, len(prior_vols)


def find_session_qualify_time(bars_1m, target_sess: str, cutoff_min: int, min_rvol: float,
                              min_slot_min: int = SESSION_OPEN_MIN + 5, lookback_days: int = 14):
    """
    Strictly causal first 5-minute bar close time (HH:MM IST & integer minutes) where cumulative
    session volume from 09:15 first crossed >= min_rvol vs the 14-day average at that exact clock slot.
    Always clamped >= min_slot_min (e.g., 09:30 for 15m ORB!).
    Returns (hhmm_str, min_int).
    """
    end_m = max(min_slot_min, min(int(cutoff_min), SESSION_CLOSE_MIN))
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
        return _fmt_min(min_slot_min), min_slot_min
    prior_sessions = sorted(s for s in by_sess_slot.keys() if s < target_sess)[-lookback_days:]
    if not prior_sessions:
        return _fmt_min(min_slot_min), min_slot_min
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
        if sl >= min_slot_min and vals and today_cum > 0.0:
            avg_h = sum(vals) / float(len(vals))
            if (today_cum / max(avg_h, EPS)) >= min_rvol:
                return _fmt_min(sl), sl
    last_sl = max(min_slot_min, all_slots[-1])
    return _fmt_min(last_sl), last_sl


def compute_exact_sl_and_targets(entry_px: float, daily_atr14: float, side: str, mode: str,
                                 orb_high: float, orb_low: float,
                                 structural_anchor: float = 0.0, strategy: str = DEFAULT_STRATEGY):
    """
    Volatility-Honest Structural Stop Loss & Targets:
      - In classic mode: exact Zarattini 0.10/0.20 * Daily ATR.
      - In hybrid/quant/profile: 0.30 * Daily ATR (bounded 0.55%..1.40% for STOCK_FNO) so normal
        1-candle NSE noise doesn't stop out winners (like MPHASIS), while honoring tighter valid
        structural anchors (Flag Swing Low/High or VWAP) inside [min_r, max_r].
      - Lot sizing scales down automatically so exact rupee risk remains strictly 1% of capital!
    """
    profs = CLASSIC_SL_PROFILES if strategy == "classic" else SL_PROFILES
    prof = profs.get(mode, profs["STOCK_FNO"])
    min_r = max(entry_px * prof["min_pct"], TICK_SIZE)
    max_r = max(entry_px * prof["max_pct"], min_r)
    atr_r = prof["atr_frac"] * max(float(daily_atr14 or 0.0), 0.0)
    risk = min(max(atr_r, min_r), max_r)
    basis = f"{int(prof['atr_frac'] * 100)}% Daily ATR"

    if structural_anchor > 0.0:
        s_edge = (structural_anchor - TICK_SIZE) if side == "LONG" else (structural_anchor + TICK_SIZE)
        s_risk = (entry_px - s_edge) if side == "LONG" else (s_edge - entry_px)
        if min_r <= s_risk <= max_r:
            risk = s_risk
            basis = "Struct/VWAP"
    elif orb_high > 0.0 and orb_low > 0.0:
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
    """Strictly causal 14-day intraday profile prior to target_sess (noise sigma + slot volume)."""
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
            noise_acc.setdefault(mc, []).append(abs(float(b["c"]) / s_open - 1.0))
            bv = float(b["v"] or 0.0)
            if bv > 0.0:
                vol_acc.setdefault(mo, []).append(bv)
    noise_sigma = {mc: (sum(vals) / float(len(vals))) for mc, vals in noise_acc.items() if vals}
    avg_vol = {mo: (sum(vals) / float(len(vals))) for mo, vals in vol_acc.items() if vals}
    return noise_sigma, avg_vol, len(prior_sessions)


def evaluate_global_4pillar_health(
    window_bars,
    eval_bar,
    side: str,
    *,
    is_pending: bool = False,
    daily_atr14: float = 0.0,
    prev_close: float = 0.0,
    prev_high: float = 0.0,
    prev_low: float = 0.0,
    noise_20: float = 0.50,
    is_nr7: bool = False,
    is_narrow_cpr: bool = False,
    is_wide_cpr: bool = False,
    has_virgin_cpr: bool = False,
    virgin_cpr_low: float = 0.0,
    virgin_cpr_high: float = 0.0,
    avwap_now: float = 0.0,
    avg_vol_by_min=None,
    nifty_sess_ctx=None,
    deriv_ctx=None,
    regime_ctx=None,
    fail_limit: int = DEFAULT_AUDIT_FAIL_LIMIT,
):
    """
    NON-CONTRADICTORY 4-PILLAR GLOBAL CONFLUENCE & HEALTH AUDIT (0..100 Score, 100% Causal):
      Eliminates ALL prior Catch-22 contradictions (no G1 vs G3 conflict, no beyond_orb bug
      on PENDING, no 3/3 VWAP failure on 3 bars, no IB==Day corruption!).

      P1 — Trend Structure, VWAP & Kaufman ER (25 pts)  [China ER + Japan/India VWAP Control]
      P2 — Institutional Flow / OI & Prior-Day AVWAP (25 pts) [Live OI/FutOI + Brian Shannon AVWAP]
      P3 — NIFTY Leadership (RRS) & F&O Regime (25 pts) [OneOption Market-First RRS + Breadth]
      P4 — Clean Fuel, Compression & Low Noise (25 pts) [Crabel NR7 + Korea Noise20 + India CPR]
    """
    sgn = 1 if side == "LONG" else -1
    day_high = max(float(b["h"]) for b in window_bars)
    day_low = min(float(b["l"]) for b in window_bars)
    day_rng = max(day_high - day_low, EPS)
    day_open = float(window_bars[0]["o"])
    cur_c = float(eval_bar["c"])
    cur_vwap = float(eval_bar["vwap"])
    m_close = int(eval_bar["min_close"])
    p_close = float(prev_close or day_open)
    atr14 = float(daily_atr14 or 0.0)
    if atr14 <= 0.0:
        atr14 = max(day_open * 0.015, day_rng)

    # ------------------------------------------------------------------
    # P1: Trend Structure, VWAP Control & China Kaufman Efficiency Ratio (25 pts)
    # ------------------------------------------------------------------
    post_open_bars = [b for b in window_bars if int(b["min_open"]) >= SESSION_OPEN_MIN + 15] or window_bars
    recent = post_open_bars[-6:]
    vw_ok = sum(1 for b in recent if ((b["c"] >= b["vwap"]) if side == "LONG" else (b["c"] <= b["vwap"])))
    # Fixed proportional threshold: 2/3, 3/4, 4/5, 4/6 all pass cleanly!
    req_vw = max(1, int(math.ceil(len(recent) * 0.65)))
    cur_vw_ok = (cur_c >= cur_vwap) if side == "LONG" else (cur_c <= cur_vwap)
    pos_range = ((cur_c - day_low) / day_rng) if side == "LONG" else ((day_high - cur_c) / day_rng)
    k_er = compute_kaufman_er([float(b["c"]) for b in window_bars], period=10)

    p1_pts = 0
    if cur_vw_ok and vw_ok >= req_vw:
        p1_pts += 12
    elif cur_vw_ok:
        p1_pts += 6
    if pos_range >= 0.60:
        p1_pts += 8
    elif pos_range >= 0.45:
        p1_pts += 4
    if k_er >= 0.40 or pos_range >= 0.78:
        p1_pts += 5
    elif k_er >= 0.28:
        p1_pts += 2
    p1_ok = (p1_pts >= 16)
    p1_val = f"VWAP {vw_ok}/{len(recent)} · Hold {pos_range*100:.0f}% · ER {k_er:.2f}"

    # ------------------------------------------------------------------
    # P2: Institutional Sponsorship (Live OI/FutOI or Clean DirVol) + Brian Shannon AVWAP (25 pts)
    # ------------------------------------------------------------------
    avwap_ok = True
    if avwap_now > 0.0:
        avwap_ok = (cur_c >= avwap_now) if side == "LONG" else (cur_c <= avwap_now)

    if isinstance(deriv_ctx, dict) and deriv_ctx.get("live"):
        pcr = float(deriv_ctx.get("pcr") or 0.0)
        ce_chg = float(deriv_ctx.get("ce_oi_chg") or 0.0)
        pe_chg = float(deriv_ctx.get("pe_oi_chg") or 0.0)
        c_wall = float(deriv_ctx.get("call_wall") or 0.0)
        p_wall = float(deriv_ctx.get("put_wall") or 0.0)
        fut_oi_pct = float(deriv_ctx.get("fut_oi_chg_pct") or 0.0)
        if side == "LONG":
            wall_or_pcr = ((c_wall > 0.0 and cur_c >= c_wall * 0.995) or (pcr >= 0.85))
            oi_flow_ok = ((pe_chg > ce_chg and pe_chg > 0.0) or (ce_chg < 0.0))
            fut_ok = (fut_oi_pct >= 1.2) or (fut_oi_pct <= -1.5 and cur_c > day_open)
            w_str = f"CW {c_wall:.0f}" if c_wall > 0 else f"PCR {pcr:.2f}"
        else:
            wall_or_pcr = ((p_wall > 0.0 and cur_c <= p_wall * 1.005) or (0.0 < pcr <= 0.85))
            oi_flow_ok = ((ce_chg > pe_chg and ce_chg > 0.0) or (pe_chg < 0.0))
            fut_ok = (fut_oi_pct >= 1.2) or (fut_oi_pct <= -1.5 and cur_c < day_open)
            w_str = f"PW {p_wall:.0f}" if p_wall > 0 else f"PCR {pcr:.2f}"
        flow_ok = (wall_or_pcr and (oi_flow_ok or fut_ok)) or (oi_flow_ok and fut_ok)
        p2_pts = (17 if flow_ok else (8 if (oi_flow_ok or fut_ok or wall_or_pcr) else 0)) + (8 if avwap_ok else 0)
        p2_val = f"PCR {pcr:.2f} · {w_str} · FutOI {fut_oi_pct:+.1f}% · AVWAP {'OK' if avwap_ok else 'X'}"
    else:
        pos_v = sum(float(b["v"] or 0.0) for b in window_bars if ((b["c"] >= b["o"]) if side == "LONG" else (b["c"] <= b["o"])))
        neg_v = sum(float(b["v"] or 0.0) for b in window_bars if ((b["c"] < b["o"]) if side == "LONG" else (b["c"] > b["o"])))
        tot_v = max(pos_v + neg_v, EPS)
        dir_vol_pct = (pos_v / tot_v) * 100.0
        # No impossible beyond_orb requirement on PENDING! Check directional alignment instead.
        dir_aligned = cur_vw_ok or ((cur_c - day_open) * sgn > 0.0)
        if neg_v <= EPS and pos_v > 0.0:
            skew_lbl = "100% DirVol"
        else:
            skew_lbl = f"{dir_vol_pct:.0f}% DirVol ({min(99.9, pos_v / max(neg_v, 1.0)):.1f}x)"
        flow_ok = (dir_vol_pct >= 55.0) and dir_aligned
        p2_pts = (17 if flow_ok else (8 if dir_vol_pct >= 48.0 else 0)) + (8 if avwap_ok else 0)
        p2_val = f"{skew_lbl} · AVWAP {'OK' if avwap_ok else 'X'}"
    p2_ok = (p2_pts >= 16)

    # ------------------------------------------------------------------
    # P3: OneOption NIFTY Relative Leadership (RRS) & 218-Stock Regime (25 pts)
    # ------------------------------------------------------------------
    stock_atr_mv = ((cur_c - day_open) * sgn) / max(atr14, EPS)
    rrs = stock_atr_mv
    if isinstance(nifty_sess_ctx, dict) and nifty_sess_ctx.get("bars"):
        n_open = float(nifty_sess_ctx.get("open") or 0.0)
        n_atr = float(nifty_sess_ctx.get("atr14") or 1.0)
        n_bars = nifty_sess_ctx["bars"]
        n_close = n_bars.get(m_close)
        if n_close is None:
            cand_n = [k for k in n_bars.keys() if k <= m_close]
            if cand_n:
                n_close = n_bars[max(cand_n)]
        if n_close is not None and n_open > 0.0:
            nifty_atr_mv = ((float(n_close) - n_open) * sgn) / max(n_atr, EPS)
            rrs = stock_atr_mv - nifty_atr_mv

    regime_aligned = True
    reg_tag = "Neutral"
    if isinstance(regime_ctx, dict):
        rb = str(regime_ctx.get("regime_bias") or "")
        if rb == "BULLISH TREND":
            regime_aligned = (side == "LONG")
            reg_tag = "Bull"
        elif rb == "BEARISH TREND":
            regime_aligned = (side == "SHORT")
            reg_tag = "Bear"
        else:
            reg_tag = "Chop"

    p3_pts = 0
    if rrs >= 0.75:
        p3_pts += 20
    elif rrs >= 0.25:
        p3_pts += 14
    elif rrs >= 0.0:
        p3_pts += 8
    if regime_aligned:
        p3_pts += 5
    p3_ok = (p3_pts >= 15)
    p3_val = f"RRS {rrs:+.2f} vs NIFTY · Regime {reg_tag}"

    # ------------------------------------------------------------------
    # P4: Clean Fuel, Korea Noise20, Crabel NR7 & India Narrow/Virgin CPR (25 pts)
    #     Hard-decoupled 1-Hr Initial Balance (IB_END_MIN = 10:15) — NEVER corrupted!
    # ------------------------------------------------------------------
    gap_atr = abs(day_open - p_close) / max(atr14, EPS)
    gap_ok = (gap_atr <= DEFAULT_MAX_GAP_ATR)
    noise_ok = (noise_20 <= DEFAULT_MAX_NOISE_20) or is_nr7 or is_narrow_cpr

    # Virgin CPR wall check: is an untouched Virgin CPR sitting directly in front of price?
    virgin_blocked = False
    if has_virgin_cpr and virgin_cpr_low > 0.0 and virgin_cpr_high > 0.0:
        if side == "LONG" and cur_c < virgin_cpr_low and (virgin_cpr_low - cur_c) <= 0.35 * atr14:
            virgin_blocked = True
        elif side == "SHORT" and cur_c > virgin_cpr_high and (cur_c - virgin_cpr_high) <= 0.35 * atr14:
            virgin_blocked = True

    clear_air = True
    if side == "LONG" and prev_high > 0.0:
        clear_air = (cur_c >= prev_high * 0.995) or (rrs >= 0.75)
    elif side == "SHORT" and prev_low > 0.0:
        clear_air = (cur_c <= prev_low * 1.005) or (rrs >= 0.75)

    p4_pts = 0
    if gap_ok:
        p4_pts += 8
    if noise_ok:
        p4_pts += 7
    if (not is_wide_cpr) and (not virgin_blocked):
        p4_pts += 5
    if clear_air or is_nr7 or is_narrow_cpr:
        p4_pts += 5
    p4_ok = (p4_pts >= 15)
    cpr_tag = "NarrowCPR" if is_narrow_cpr else ("WideCPR" if is_wide_cpr else "StdCPR")
    if is_nr7:
        cpr_tag = f"NR7+{cpr_tag}"
    if virgin_blocked:
        cpr_tag += " · VirginWall"
    p4_val = f"Gap {gap_atr:.2f}x · Noise {noise_20:.2f} · {cpr_tag}"

    total_score = p1_pts + p2_pts + p3_pts + p4_pts
    checks = [
        {"id": 1, "name": "P1 Structure/VWAP/ER", "pass": bool(p1_ok), "pts": p1_pts, "detail": p1_val},
        {"id": 2, "name": "P2 OI/Flow & AVWAP",   "pass": bool(p2_ok), "pts": p2_pts, "detail": p2_val},
        {"id": 3, "name": "P3 NIFTY RRS & Regime","pass": bool(p3_ok), "pts": p3_pts, "detail": p3_val},
        {"id": 4, "name": "P4 Noise/CPR/Fuel",    "pass": bool(p4_ok), "pts": p4_pts, "detail": p4_val},
    ]
    failed_items = [f"{c['name']} ({c['detail']})" for c in checks if not c["pass"]]
    passed_items = [f"{c['name']} ({c['detail']})" for c in checks if c["pass"]]
    failed_cnt = len(failed_items)
    passed_cnt = 4 - failed_cnt
    stall_risk = (total_score < 60) or (failed_cnt >= max(1, int(fail_limit)))

    if is_pending:
        verdict = f"READY ({total_score}/100)" if not stall_risk else f"WAIT/LOW CONV ({total_score}/100)"
    elif not stall_risk:
        verdict = f"HEALTHY TREND ({total_score}/100)"
    else:
        verdict = f"STALL RISK ({total_score}/100)"

    return {
        "evaluated": True,
        "time": eval_bar["ts_lbl"],
        "score": int(total_score),
        "failed_count": failed_cnt,
        "passed_count": passed_cnt,
        "failed_items": failed_items,
        "passed_items": passed_items,
        "checks": checks,
        "verdict": verdict,
        "stall_risk": bool(stall_risk),
        "kaufman_er": k_er,
        "rrs": round(rrs, 2),
        "pos_range_pct": round(pos_range * 100.0, 0),
    }


# ==============================================================================
# 3B. SYSTEM 7 v3 — 9-PILLAR × 5-SOLUTION (45-POINT) GLOBAL SCORECARD ENGINE
# ==============================================================================
def _build_pillar_result(pid: int, name: str, short: str, solutions, min_score: int = DEFAULT_MIN_PILLAR_SCORE):
    """Exact 5-minus-broken scoring rule: breaking 1 of 5 solutions -> score = 4/5."""
    sols = list(solutions)[:5]
    broken = [s for s in sols if not s.get("pass")]
    score = max(0, 5 - len(broken))
    return {
        "id": pid,
        "code": f"P{pid}",
        "name": name,
        "short": short,
        "score": int(score),
        "max_score": 5,
        "good": bool(score >= int(min_score)),
        "broken_count": len(broken),
        "broken_items": [f"{s['id']} {s['name']} ({s['detail']})" for s in broken],
        "solutions": sols,
    }


def evaluate_9pillar_scorecard(
    window_bars,
    eval_bar,
    side: str,
    *,
    symbol: str = "",
    sector: str = "OTHER",
    mode: str = "STOCK_FNO",
    strategy: str = DEFAULT_STRATEGY,
    state: str = "PENDING",
    playbook: str = "",
    rvol: float = 0.0,
    min_rvol: float = DEFAULT_MIN_RVOL,
    daily_atr14: float = 0.0,
    daily_atr_pct: float = 0.0,
    min_atr_pct: float = DEFAULT_MIN_ATR_PCT,
    prev_close: float = 0.0,
    prev_high: float = 0.0,
    prev_low: float = 0.0,
    orb_high: float = 0.0,
    orb_low: float = 0.0,
    orb_open: float = 0.0,
    orb_close: float = 0.0,
    orb_range: float = 0.0,
    entry_px: float = 0.0,
    entry_min: int = 0,
    spot_sl: float = 0.0,
    initial_sl: float = 0.0,
    target_1: float = 0.0,
    target_2: float = 0.0,
    risk_dist: float = 0.0,
    risk_pct: float = 0.0,
    sl_stage: str = "INIT",
    sl_basis: str = "",
    t1_booked: bool = False,
    peak_r: float = 0.0,
    mae_r: float = 0.0,
    mfe_r: float = 0.0,
    chandelier_sl: float = 0.0,
    premature_be_flag: bool = False,
    atr_5m_now: float = 0.0,
    noise_20: float = 0.50,
    is_nr7: bool = False,
    is_narrow_cpr: bool = False,
    is_wide_cpr: bool = False,
    has_virgin_cpr: bool = False,
    virgin_cpr_low: float = 0.0,
    virgin_cpr_high: float = 0.0,
    avwap_now: float = 0.0,
    avg_vol_by_min=None,
    nifty_sess_ctx=None,
    deriv_ctx=None,
    regime_ctx=None,
    strike_info=None,
    opt_quote=None,
    is_extended_open: bool = False,
    trap_flipped: bool = False,
    flip_count: int = 0,
    hist_days_rvol: int = 14,
    time_stop_min: int = DEFAULT_TIME_STOP_MIN,
    risk_pct_actual: float = 1.0,
    min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
    friction_pct: float = DEFAULT_FRICTION_PCT,
    day_1m_causal=None,
    is_option_contract: bool = False,
    opt_directional_side: str = "",
    underlying_atr_pct: float = 0.0,
    underlying_eval=None,
):
    """
    Evaluate ALL 10 Worldwide Institutional Pillars × 5 Concrete Solutions (= 50 checks).
    Strictly causal — uses only bars <= eval_bar['min_close'] and prior-day stats.
    Each pillar returns score = 5 - broken_count (0..5).
    Pillars 1..9 are strictly untouched from baseline; Pillar 10 adds Pre-Breakout
    Stealth Accumulation & Early Ignition (S10.1..S10.5).
    """
    sgn = 1 if side == "LONG" else -1
    day_high = max(float(b["h"]) for b in window_bars)
    day_low = min(float(b["l"]) for b in window_bars)
    day_rng = max(day_high - day_low, EPS)
    day_open = float(window_bars[0]["o"])
    cur_o = float(eval_bar["o"])
    cur_h = float(eval_bar["h"])
    cur_l = float(eval_bar["l"])
    cur_c = float(eval_bar["c"])
    cur_vwap = float(eval_bar["vwap"])
    m_close = int(eval_bar["min_close"])
    p_close = float(prev_close or day_open)
    atr14 = float(daily_atr14 or 0.0)
    if atr14 <= 0.0:
        atr14 = max(day_open * 0.015, day_rng)
    a5 = float(atr_5m_now or (atr14 * 0.14))
    a5 = max(a5, TICK_SIZE)
    orb_mid = 0.5 * (orb_high + orb_low) if (orb_high > 0.0 and orb_low > 0.0) else day_open

    cur_vw_ok = (cur_c >= cur_vwap) if side == "LONG" else (cur_c <= cur_vwap)
    pos_range = ((cur_c - day_low) / day_rng) if side == "LONG" else ((day_high - cur_c) / day_rng)
    k_er = compute_kaufman_er([float(b["c"]) for b in window_bars], period=10)

    # NIFTY Relative Strength (RRS): blends intraday open-to-now AND full-day prev-close-to-now ATR moves
    # so gap-and-hold leaders (e.g., +1.7% above prev_close holding near open) aren't falsely scored RRS +0.00!
    stock_open_atr = ((cur_c - day_open) * sgn) / max(atr14, EPS)
    stock_prev_atr = ((cur_c - p_close) * sgn) / max(atr14, EPS)
    rrs = round(max(stock_open_atr, 0.5 * (stock_open_atr + stock_prev_atr)), 2) if (stock_prev_atr > 0.0 and stock_open_atr >= -0.15) else round(0.5 * (stock_open_atr + stock_prev_atr), 2)
    nifty_dipped_resilient = True
    if isinstance(nifty_sess_ctx, dict) and nifty_sess_ctx.get("bars"):
        n_open = float(nifty_sess_ctx.get("open") or 0.0)
        n_pclose = float(nifty_sess_ctx.get("prev_close") or n_open)
        n_atr = float(nifty_sess_ctx.get("atr14") or 1.0)
        n_bars = nifty_sess_ctx["bars"]
        n_close = n_bars.get(m_close)
        if n_close is None:
            cand_n = [k for k in n_bars.keys() if k <= m_close]
            if cand_n:
                n_close = n_bars[max(cand_n)]
        if n_close is not None and n_open > 0.0:
            n_sgn = (-1 if opt_directional_side == "SHORT" else 1) if is_option_contract else sgn
            n_is_long = (n_sgn == 1)
            nifty_open_atr = ((float(n_close) - n_open) * n_sgn) / max(n_atr, EPS)
            nifty_prev_atr = ((float(n_close) - n_pclose) * n_sgn) / max(n_atr, EPS)
            rrs_intra = stock_open_atr - nifty_open_atr
            rrs_day = stock_prev_atr - nifty_prev_atr
            rrs = round(max(rrs_intra, 0.5 * (rrs_intra + rrs_day)) if rrs_day > 0.0 else 0.5 * (rrs_intra + rrs_day), 2)
            # Check resilience on NIFTY pullback
            prior_n = [float(n_bars[k]) for k in sorted(n_bars.keys()) if k <= m_close]
            if len(prior_n) >= 3:
                n_peak = max(prior_n) if n_is_long else min(prior_n)
                n_pull = ((n_peak - float(n_close)) / max(n_peak, EPS)) if n_is_long else ((float(n_close) - n_peak) / max(n_peak, EPS))
                if n_pull >= 0.0020:
                    nifty_dipped_resilient = cur_vw_ok and (pos_range >= 0.50)

    # Directional volume stats (shared cleanly across P1 & P3)
    pos_bars = [b for b in window_bars if ((b["c"] >= b["o"]) if side == "LONG" else (b["c"] <= b["o"]))]
    neg_bars = [b for b in window_bars if ((b["c"] < b["o"]) if side == "LONG" else (b["c"] > b["o"]))]
    pos_v = sum(float(b["v"] or 0.0) for b in pos_bars)
    neg_v = sum(float(b["v"] or 0.0) for b in neg_bars)
    tot_v = max(pos_v + neg_v, EPS)
    dir_vol_pct = (pos_v / tot_v) * 100.0
    turnover_cr = sum(float(b["c"]) * float(b["v"] or 0.0) for b in window_bars) / 1e7
    avwap_ok = True if avwap_now <= 0.0 else ((cur_c >= avwap_now) if side == "LONG" else (cur_c <= avwap_now))

    # ==========================================================================
    # PILLAR 1: Real Move Discovery vs. Fake Opening Noise (09:15–09:45) [0..5]
    # ==========================================================================
    # S1.1 Stair-Step vs Inverted-V (no blow-off adverse wick > 45% of day range + holds >= 55% of range)
    adv_wick = ((day_high - cur_c) / day_rng) if side == "LONG" else ((cur_c - day_low) / day_rng)
    s1_1 = (pos_range >= 0.55) and (adv_wick <= 0.45)
    # S1.2 Multi-Day Out-of-Balance Context (outside PDH/PDL or NR7/Narrow CPR compression breakout)
    if side == "LONG" and prev_high > 0.0:
        oob_ok = (cur_c >= prev_high * 0.996) or is_nr7 or is_narrow_cpr
    elif side == "SHORT" and prev_low > 0.0:
        oob_ok = (cur_c <= prev_low * 1.004) or is_nr7 or is_narrow_cpr
    else:
        oob_ok = True
    # S1.3 Sustained Rupee Turnover + Execution Close Strength
    bar_rng = max(cur_h - cur_l, EPS)
    close_str = ((cur_c - cur_l) / bar_rng) if side == "LONG" else ((cur_h - cur_c) / bar_rng)
    s1_3 = (dir_vol_pct >= 54.0) and (close_str >= 0.45 or pos_range >= 0.65)
    # S1.4 Futures ΔOI + Option Wall Unwinding (live derivatives OR AVWAP + RVOL institutional proxy)
    if isinstance(deriv_ctx, dict) and deriv_ctx.get("live"):
        ce_chg = float(deriv_ctx.get("ce_oi_chg") or 0.0)
        pe_chg = float(deriv_ctx.get("pe_oi_chg") or 0.0)
        fut_oi_pct = float(deriv_ctx.get("fut_oi_chg_pct") or 0.0)
        if side == "LONG":
            s1_4 = (fut_oi_pct >= 1.0) or (pe_chg > ce_chg and pe_chg > 0.0) or (ce_chg < 0.0)
        else:
            s1_4 = (fut_oi_pct >= 1.0) or (ce_chg > pe_chg and ce_chg > 0.0) or (pe_chg < 0.0)
        s1_4_det = f"FutOI {fut_oi_pct:+.1f}% · ΔCE/PE {ce_chg/1e3:+.0f}k/{pe_chg/1e3:+.0f}k"
    else:
        s1_4 = avwap_ok and (rvol >= min_rvol or dir_vol_pct >= 58.0)
        s1_4_det = f"AVWAP {'OK' if avwap_ok else 'X'} · RVOL {rvol:.1f}x"
    # S1.5 No 2B SL-Hunt Reclaim + NIFTY Decoupling
    failed_2b_against = (
        (day_high > orb_high and cur_c < orb_mid and not cur_vw_ok)
        if side == "LONG"
        else (day_low < orb_low and cur_c > orb_mid and not cur_vw_ok)
    )
    s1_5 = (not failed_2b_against) and (rrs >= 0.0)

    p1 = _build_pillar_result(1, "Real Move vs Fake Open Noise", "Open Noise", [
        {"id": "S1.1", "name": "Stair-Step vs Inverted-V", "pass": bool(s1_1), "detail": f"Hold {pos_range*100:.0f}% · Wick {adv_wick*100:.0f}%"},
        {"id": "S1.2", "name": "Multi-Day Out-of-Balance", "pass": bool(oob_ok), "detail": f"PDH/PDL {'Clear' if oob_ok else 'Inside'}"},
        {"id": "S1.3", "name": "Sustained ₹ Flow & Close", "pass": bool(s1_3), "detail": f"DirVol {dir_vol_pct:.0f}% · ₹{turnover_cr:.1f}Cr"},
        {"id": "S1.4", "name": "Fut ΔOI / Wall Unwind", "pass": bool(s1_4), "detail": s1_4_det},
        {"id": "S1.5", "name": "No 2B Trap + NIFTY Decouple", "pass": bool(s1_5), "detail": f"RRS {rrs:+.2f} · 2B {'Trap' if failed_2b_against else 'Clean'}"},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 2: Post-10:00 AM Momentum Survival ("Anti-Sobering") [0..5]
    # ==========================================================================
    # S2.1 Hard Time Stop Velocity (not flat >= time_stop_min without +0.65R expansion)
    elapsed_in_trade = (m_close - entry_min) if (entry_min > 0 and state in ("ACTIVE", "IN_TREND", "TIME_VWAP_EXIT")) else 0
    s2_1 = (state != "TIME_VWAP_EXIT") and (elapsed_in_trade < max(30, time_stop_min) or peak_r >= 0.65)
    # S2.2 VWAP Slope & Magnet Separation (VWAP sloping in trade direction, price right side)
    if len(window_bars) >= 4:
        vw_slope = (cur_vwap - float(window_bars[-4]["vwap"])) * sgn
    else:
        vw_slope = (cur_c - cur_vwap) * sgn
    s2_2 = cur_vw_ok and (vw_slope >= -0.05 * a5)
    # S2.3 Live Volume-Retention & No Barbed Wire Chop
    rec3 = window_bars[-3:]
    slot_ratios = []
    for rb in rec3:
        sv = float((avg_vol_by_min or {}).get(int(rb["min_open"])) or 0.0)
        if sv > 0.0:
            slot_ratios.append(float(rb["v"] or 0.0) / sv)
    vol_ret = (sum(slot_ratios) / float(len(slot_ratios))) if slot_ratios else (1.0 if rvol >= min_rvol else 0.6)
    s2_3 = (vol_ret >= 0.45) and (k_er >= 0.28 or pos_range >= 0.72)
    # S2.4 1-Hr IB / Daily ATR Fuel Remaining (day range <= 90% of Daily ATR unless already in profit >= 1R)
    atr_used_pct = (day_rng / max(atr14, EPS)) * 100.0
    atr_exhausted = (atr_used_pct > 105.0) and (peak_r < 1.0)
    s2_4 = (atr_used_pct <= 90.0) or (peak_r >= 1.0)
    # S2.5 Intraday U-Curve Golden-Hour Window (entry NOT initiated inside dead 11:15–13:30 midday chop)
    ref_entry_m = entry_min if entry_min > 0 else m_close
    in_midday_chop = (MIDDAY_CHOP_START_MIN <= ref_entry_m < MIDDAY_CHOP_END_MIN)
    s2_5 = not in_midday_chop
    pre_10_tag = " (Pre-10AM)" if m_close < AUDIT_START_MIN else ""

    p2 = _build_pillar_result(2, "Post-10AM Momentum Survival", "Post-10AM", [
        {"id": "S2.1", "name": "Time-Stop Velocity", "pass": bool(s2_1), "detail": f"{elapsed_in_trade}m · Peak {peak_r:+.2f}R{pre_10_tag}"},
        {"id": "S2.2", "name": "VWAP Slope & Hold", "pass": bool(s2_2), "detail": f"VWAP {'Hold' if cur_vw_ok else 'Lost'} · Slope {'+' if vw_slope >= 0 else '-'}"},
        {"id": "S2.3", "name": "Vol Retention / Anti-Chop", "pass": bool(s2_3), "detail": f"VolRet {vol_ret:.2f}x · ER {k_er:.2f}"},
        {"id": "S2.4", "name": "ATR Fuel Remaining", "pass": bool(s2_4), "detail": f"ATR Used {atr_used_pct:.0f}%{' (EXHAUSTED)' if atr_exhausted else ''}"},
        {"id": "S2.5", "name": "U-Curve Golden Window", "pass": bool(s2_5), "detail": f"{_fmt_min(ref_entry_m)} IST ({'Midday' if in_midday_chop else 'Golden'})"},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 3: Anti-Trap & Direction-Flip Integrity [0..5]
    # ==========================================================================
    # S3.1 No Failed-Auction / Point-C Reversal Against Side
    s3_1 = not failed_2b_against
    # S3.2 Overnight Inventory Cleared (gap <= 0.75x ATR & aligned with PrevClose/VWAP)
    gap_atr = abs(orb_open - p_close) / max(atr14, EPS) if orb_open > 0.0 else 0.0
    macro_align = ((cur_c >= p_close) if side == "LONG" else (cur_c <= p_close))
    s3_2 = (gap_atr <= DEFAULT_MAX_GAP_ATR) and (macro_align or trap_flipped)
    # S3.3 Shakeout vs Distribution Volume Asymmetry (avg impulse bar vol >= avg pullback bar vol)
    avg_imp_v = (pos_v / float(len(pos_bars))) if pos_bars else 0.0
    avg_pb_v = (neg_v / float(len(neg_bars))) if neg_bars else 0.0
    vol_asym = (avg_imp_v / max(avg_pb_v, 1.0)) if avg_pb_v > 0.0 else 2.0
    s3_3 = (vol_asym >= 0.95)
    # S3.4 R-Breaker / 10:00 AM Inflection Alignment (holds correct side of ORB mid & PrevClose post-09:55)
    s3_4 = ((cur_c >= orb_mid) if side == "LONG" else (cur_c <= orb_mid)) and cur_vw_ok
    # S3.5 Dynamic Direction Unlock + Max-1-Flip Anti-Whipsaw Discipline
    s3_5 = (flip_count <= 1)

    p3 = _build_pillar_result(3, "Anti-Trap & Flip Integrity", "Anti-Trap", [
        {"id": "S3.1", "name": "No Failed-Auction 2B", "pass": bool(s3_1), "detail": "Clean" if s3_1 else "Failed ORB"},
        {"id": "S3.2", "name": "Gap Inventory Cleared", "pass": bool(s3_2), "detail": f"Gap {gap_atr:.2f}x · Macro {'OK' if macro_align else 'X'}"},
        {"id": "S3.3", "name": "Impulse/Pullback Vol Ratio", "pass": bool(s3_3), "detail": f"VolAsym {min(9.9, vol_asym):.2f}x"},
        {"id": "S3.4", "name": "10AM Inflection Hold", "pass": bool(s3_4), "detail": f"{'Above' if s3_4 else 'Below'} ORB-Mid/VWAP"},
        {"id": "S3.5", "name": "Max-1-Flip Discipline", "pass": bool(s3_5), "detail": f"Flips: {flip_count}"},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 4: Entry Timing Quality (Not Too Early, Not Too Late) [0..5]
    # ==========================================================================
    ref_px = entry_px if entry_px > 0.0 else cur_c
    # S4.1 VWAP Disparity (BIAS / 이격도) Over-Extension Cap (<= 2.4x 5m-ATR, <= 1.85% from VWAP, & NOT >105% ATR exhausted!)
    vw_dist = abs(ref_px - cur_vwap)
    vw_disp_atr = vw_dist / max(a5, EPS)
    vw_disp_pct = (vw_dist / max(cur_vwap, EPS)) * 100.0
    s4_1 = (vw_disp_atr <= 2.4) and (is_option_contract or vw_disp_pct <= 1.85) and (not atr_exhausted)
    # S4.2 Tight Pre-Breakout Coil OR Confirmed VWAP Pullback (NEVER un-pulled-back WAIT VWAP FLAG or >105% ATR!)
    orb_atr_r = orb_range / max(atr14, EPS) if orb_range > 0.0 else 0.5
    s4_2 = (not atr_exhausted) and ((orb_atr_r <= 0.85) or ("PULLBACK" in playbook) or ("TRAP" in playbook))
    s4_2_det = f"ATR {atr_used_pct:.0f}% · ORB/ATR {orb_atr_r:.2f}x"
    if is_option_contract:
        opt_orb_pct = (orb_range / max(orb_low, EPS)) * 100.0 if orb_low > 0.0 else 0.0
        opt_day_chg_pct = ((cur_c - p_close) / max(p_close, EPS)) * 100.0 if p_close > 0.0 else 0.0
        if (opt_orb_pct > 22.0) or (state == "PENDING" and opt_day_chg_pct > 20.0):
            s4_2 = False
            s4_2_det = f"Option Spike Exhausted (ORB {opt_orb_pct:.0f}% · Day {opt_day_chg_pct:+.1f}%)"
    # S4.3 Confirmed Close Breakout / Retest (not blind intrabar poke)
    s4_3 = (strategy != "classic") or (pos_range >= 0.60)
    # S4.4 Tight Structural Risk Envelope (risk_pct <= 1.40% for F&O / <= 1.25% cash; 20% premium for option contracts)
    max_r_pct = 20.0 if is_option_contract else (1.40 if mode == "STOCK_FNO" else (0.85 if mode == "INDEX_OPTIONS" else 1.25))
    s4_4 = (risk_pct <= max_r_pct) and (risk_dist > 0.0)
    # S4.5 Confirmed Resumption on Right Side of VWAP (no falling-knife entry; honest pause vs VWAP label!)
    bar_dir_ok = ((cur_c >= cur_o) if side == "LONG" else (cur_c <= cur_o))
    s4_5 = cur_vw_ok and (bar_dir_ok or (state in ("ACTIVE", "IN_TREND", "TRAIL_EXIT", "EOD_EXIT")))
    s4_5_det = "Right-Side VWAP" if s4_5 else ("Below/Against VWAP" if not cur_vw_ok else "Pause Bar (No Resumption)")
    if is_option_contract and state == "PENDING":
        dist_to_trig_pct = ((entry_px - cur_c) / max(cur_c, EPS)) * 100.0 if entry_px > 0.0 else 0.0
        opt_day_pct_s45 = ((cur_c - p_close) / max(p_close, EPS)) * 100.0 if p_close > 0.0 else 0.0
        d1_tail = (day_1m_causal or [])[-2:]
        dump_1m = (
            len(d1_tail) >= 2
            and float(d1_tail[-1]["c"]) < float(d1_tail[-2]["c"])
            and orb_high > 0.0
            and cur_c < orb_high * 0.96
        )
        if p_close > 0.0 and cur_c < p_close:
            s4_5 = False
            s4_5_det = f"Below PrevClose (Day {opt_day_pct_s45:+.1f}%)"
        elif dist_to_trig_pct > 4.0:
            s4_5 = False
            s4_5_det = f"Too Far from Trig +{dist_to_trig_pct:.1f}%"
        elif dump_1m:
            s4_5 = False
            s4_5_det = "Rejecting Off ORB High"
        elif is_extended_open:
            s4_5 = False
            s4_5_det = "Wait VWAP Pullback (No Flag Yet)"

    p4 = _build_pillar_result(4, "Entry Timing Precision", "Entry Timing", [
        {"id": "S4.1", "name": "VWAP Disparity / Exhaustion", "pass": bool(s4_1), "detail": f"{vw_disp_atr:.1f}x 5mATR ({vw_disp_pct:.2f}%){' · ATR Exhausted' if atr_exhausted else ''}"},
        {"id": "S4.2", "name": "Coil / Non-Exhausted Entry", "pass": bool(s4_2), "detail": s4_2_det},
        {"id": "S4.3", "name": "Close/Retest Confirmation", "pass": bool(s4_3), "detail": f"{strategy.upper()} Confirmed"},
        {"id": "S4.4", "name": "Tight Risk Envelope", "pass": bool(s4_4), "detail": f"SL Risk {risk_pct:.2f}%"},
        {"id": "S4.5", "name": "VWAP Resumption Confirm", "pass": bool(s4_5), "detail": s4_5_det},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 5: Spot-to-Option Execution Alignment [0..5]
    # ==========================================================================
    is_opt_mode = mode in ("STOCK_FNO", "INDEX_OPTIONS")
    if is_opt_mode and isinstance(strike_info, dict):
        # S5.1 Mild-ITM (0.60-0.70Δ) Strike Selected
        _est_d = float(strike_info.get("est_delta") or 0.0)
        _mon_s = str(strike_info.get("moneyness") or "ATM")
        if is_option_contract:
            s5_1 = (_mon_s in ("ITM-1", "ITM-2")) or (0.58 <= _est_d <= 0.75)
            s5_1_det = (
                f"{_mon_s} (~{_est_d:.2f}Δ · Deep ITM)"
                if (not s5_1 and _est_d > 0.75)
                else f"{_mon_s} (~{_est_d:.2f}Δ)"
            )
        else:
            s5_1 = (_mon_s == "ITM-1") or (_est_d >= 0.60)
            s5_1_det = f"{_mon_s} (~{_est_d or 0.5:.2f}Δ)"
        # S5.2 Live Bid-Ask Spread <= 1.25% & Liquidity Guard
        if isinstance(opt_quote, dict) and float(opt_quote.get("opt_ltp") or 0.0) > 0.0:
            sp_raw = opt_quote.get("opt_spread_pct")
            has_bk = opt_quote.get("has_book", sp_raw is not None)
            if has_bk and sp_raw is not None:
                sp_p = float(sp_raw)
                s5_2 = bool(opt_quote.get("liquid_ok", sp_p <= DEFAULT_MAX_OPT_SPREAD_PCT))
                s5_2_det = f"Spr {sp_p:.2f}% · OI {int(opt_quote.get('opt_oi') or 0):,}"
            else:
                s5_2 = bool(opt_quote.get("liquid_ok", False))
                s5_2_det = f"No Depth · Vol {int(opt_quote.get('opt_vol') or 0):,} · OI {int(opt_quote.get('opt_oi') or 0):,}"
        else:
            # Historical/Replay snapshot: require genuine institutional F&O cash turnover (>= Rs. 35 Cr)
            # instead of granting an automatic RVOL bypass to illiquid mid-caps (e.g. VMM at Rs. 16 Cr)!
            min_fno_turn = 35.0 if mode == "STOCK_FNO" else 10.0
            s5_2 = (turnover_cr >= min_fno_turn)
            s5_2_det = f"Replay Proxy ₹{turnover_cr:.1f}Cr" if s5_2 else f"Low F&O Flow ₹{turnover_cr:.1f}Cr (<₹{min_fno_turn:.0f}Cr)"
        # S5.3 IV-Crush / Vertical Debit Spread Readiness
        if is_option_contract:
            elevated_iv = ((underlying_atr_pct >= 1.8) if underlying_atr_pct > 0.0 else False) or (gap_atr >= 0.55)
        else:
            elevated_iv = (daily_atr_pct >= 3.6) or (gap_atr >= 0.55)
        s5_3 = (not elevated_iv) or bool(strike_info.get("use_debit_spread"))
        s5_3_det = "Debit Spread Guard" if strike_info.get("use_debit_spread") else (f"Normal IV (ATR {(underlying_atr_pct if is_option_contract and underlying_atr_pct > 0 else daily_atr_pct):.1f}%)" if s5_3 else "High IV — Use Spread")
        # S5.4 Dealer Gamma / Call-Put Wall Clearance >= 0.5x ATR (or OI unwinding)
        if isinstance(deriv_ctx, dict) and deriv_ctx.get("live"):
            if is_option_contract:
                wall_side = (opt_directional_side or side)
                wall_px = float(deriv_ctx.get("call_wall" if wall_side == "LONG" else "put_wall") or 0.0)
                wall_oi_chg = float(deriv_ctx.get("ce_oi_chg" if wall_side == "LONG" else "pe_oi_chg") or 0.0)
                u_spot_v = float((underlying_eval or {}).get("ltp") or strike_info.get("underlying_spot") or 0.0)
                u_atr_v = max((u_spot_v * underlying_atr_pct / 100.0) if (u_spot_v > 0.0 and underlying_atr_pct > 0.0) else (u_spot_v * 0.01), EPS)
                if wall_px > 0.0 and u_spot_v > 0.0:
                    clearance = ((wall_px - u_spot_v) if wall_side == "LONG" else (u_spot_v - wall_px))
                    s5_4 = (clearance >= 0.50 * u_atr_v) or (clearance <= 0.0) or (wall_oi_chg < 0.0)
                    s5_4_det = f"Spot Wall {wall_px:.0f} (Clr {clearance/max(u_atr_v, EPS):.2f}x SpotATR)"
                else:
                    s5_4 = True
                    s5_4_det = "No Blocking Wall"
            else:
                wall_px = float(deriv_ctx.get("call_wall" if side == "LONG" else "put_wall") or 0.0)
                wall_oi_chg = float(deriv_ctx.get("ce_oi_chg" if side == "LONG" else "pe_oi_chg") or 0.0)
                if wall_px > 0.0:
                    clearance = ((wall_px - cur_c) if side == "LONG" else (cur_c - wall_px))
                    s5_4 = (clearance >= 0.50 * atr14) or (clearance <= 0.0) or (wall_oi_chg < 0.0)
                    s5_4_det = f"Wall {wall_px:.0f} (Clr {clearance/max(atr14,EPS):.2f}x ATR)"
                else:
                    s5_4 = True
                    s5_4_det = "No Blocking Wall"
        else:
            # Proxy: no Virgin CPR blocking directly ahead within 0.35x ATR
            v_blk = False
            if has_virgin_cpr and virgin_cpr_low > 0.0 and virgin_cpr_high > 0.0:
                if side == "LONG" and cur_c < virgin_cpr_low and (virgin_cpr_low - cur_c) <= 0.35 * atr14:
                    v_blk = True
                elif side == "SHORT" and cur_c > virgin_cpr_high and (cur_c - virgin_cpr_high) <= 0.35 * atr14:
                    v_blk = True
            s5_4 = not v_blk
            s5_4_det = "Clear Path" if s5_4 else "Virgin CPR Wall"
        # S5.5 Expiry-Week DTE > 5 Guard (or rolled to Next-Month; INDEX_OPTIONS requires >= 2d DTE to avoid 0-1d Gamma/Theta cliff)
        dte_val = int(strike_info.get("dte") if strike_info.get("dte") is not None else 15)
        if mode == "INDEX_OPTIONS":
            s5_5 = (dte_val >= 2) or bool(strike_info.get("rolled_next_month"))
            s5_5_det = (
                f"DTE {dte_val}d (Gamma/Theta Cliff — Use --expiry next)"
                if not s5_5
                else f"DTE {dte_val}d" + (" (Rolled)" if strike_info.get("rolled_next_month") else "")
            )
        else:
            s5_5 = (dte_val > DEFAULT_DTE_ROLL_DAYS) or bool(strike_info.get("rolled_next_month"))
            s5_5_det = f"DTE {dte_val}d" + (" (Rolled)" if strike_info.get("rolled_next_month") else "")
    else:
        # Cash Equity mode: no option Greeks decay, verify cash liquidity & clear path
        s5_1, s5_1_det = True, "Cash 1.00Δ"
        s5_2, s5_2_det = (turnover_cr >= 2.0 or rvol >= min_rvol), f"Cash Flow ₹{turnover_cr:.1f}Cr"
        s5_3, s5_3_det = True, "Zero IV Crush"
        s5_4, s5_4_det = (not is_wide_cpr), ("Clean Path" if not is_wide_cpr else "Wide CPR")
        s5_5, s5_5_det = True, "Zero Theta"

    p5 = _build_pillar_result(5, "Option Execution & Greeks", "Options/Greeks", [
        {"id": "S5.1", "name": "0.60–0.70Δ Mild-ITM", "pass": bool(s5_1), "detail": s5_1_det},
        {"id": "S5.2", "name": "Spread ≤1.25% & Liquidity", "pass": bool(s5_2), "detail": s5_2_det},
        {"id": "S5.3", "name": "IV-Crush / Debit Spread", "pass": bool(s5_3), "detail": s5_3_det},
        {"id": "S5.4", "name": "OI / Wall Clearance", "pass": bool(s5_4), "detail": s5_4_det},
        {"id": "S5.5", "name": "DTE > 5 / Next-Month Roll", "pass": bool(s5_5), "detail": s5_5_det},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 6: Market Regime & Sector Rotation Alignment [0..5]
    # ==========================================================================
    reg_bias = str((regime_ctx or {}).get("regime_bias") or "SECTOR ROTATION")
    disp_pct = float((regime_ctx or {}).get("dispersion_pct") or 1.40)
    nifty_er = float((regime_ctx or {}).get("nifty_er") or 0.40)
    sec_stats = (regime_ctx or {}).get("sector_stats") or {}
    top_secs = (regime_ctx or {}).get("top_sectors") or []
    bot_secs = (regime_ctx or {}).get("bottom_sectors") or []

    # S6.1 3-State Market Regime Alignment (consistent across all stocks: SELECTIVE/CHOP fails S6.1; S6.3 rewards RRS!)
    reg_side = (opt_directional_side or side) if is_option_contract else side
    if reg_bias == "BULLISH TREND":
        s6_1 = (reg_side == "LONG")
    elif reg_bias == "BEARISH TREND":
        s6_1 = (reg_side == "SHORT")
    elif reg_bias == "SECTOR ROTATION":
        s6_1 = True
    else:
        s6_1 = False
    # S6.2 Sector Pack-Move (Top-3 leading for LONG / Bottom-3 lagging for SHORT, or sector peers >= 55% aligned)
    s_info = sec_stats.get(sector)
    if is_option_contract and isinstance(underlying_eval, dict):
        u_sym = str(underlying_eval.get("symbol") or "INDEX")
        u_side = str(underlying_eval.get("side") or "")
        u_p10 = int(underlying_eval.get("pillars_good_10") or 0)
        u_tot50 = int(underlying_eval.get("pillar_total_50") or 0)
        u_ltp = float(underlying_eval.get("ltp") or 0.0)
        u_vw = float(underlying_eval.get("vwap") or 0.0)
        u_vw_ok = True if (u_vw <= 0.0 or u_ltp <= 0.0) else ((u_ltp >= u_vw) if reg_side == "LONG" else (u_ltp <= u_vw))
        s6_2 = (u_side == reg_side) and u_vw_ok and (u_p10 >= 7 or u_tot50 >= 38)
        if s6_2:
            s6_2_det = f"{u_sym} Spot {u_p10}/10 ({u_tot50}/50) Aligned"
        elif (u_side != reg_side) or (not u_vw_ok):
            s6_2_det = f"{u_sym} Spot Diverged vs {reg_side}"
        else:
            s6_2_det = f"{u_sym} Spot Weak {u_p10}/10 ({u_tot50}/50)"
    elif s_info and s_info.get("count", 0) >= 2:
        if side == "LONG":
            s6_2 = (sector in top_secs) or (float(s_info.get("green_pct") or 0.0) >= 55.0 and float(s_info.get("avg_chg_pct") or 0.0) >= 0.0)
            s6_2_det = f"{sector} {s_info['avg_chg_pct']:+.2f}% ({s_info['green_pct']:.0f}% Grn)"
        else:
            s6_2 = (sector in bot_secs) or (float(s_info.get("red_pct") or 0.0) >= 55.0 and float(s_info.get("avg_chg_pct") or 0.0) <= 0.0)
            s6_2_det = f"{sector} {s_info['avg_chg_pct']:+.2f}% ({s_info['red_pct']:.0f}% Red)"
    else:
        s6_2 = (rrs >= 0.25)
        s6_2_det = f"{sector} (Solo · RRS {rrs:+.2f})"
    # S6.3 Index-Pullback Decoupling (RRS >= 0.25 & resilient on NIFTY dip)
    s6_3 = (rrs >= 0.25) and nifty_dipped_resilient
    s6_3_det = f"RRS {rrs:+.2f} · Dip {'OK' if nifty_dipped_resilient else 'Weak'}"
    if is_option_contract and isinstance(regime_ctx, dict):
        _n_vs_vw = str(regime_ctx.get("nifty_vs_vwap") or "")
        _n_orb = str(regime_ctx.get("nifty_orb_state") or "")
        _br_vw = float(regime_ctx.get("breadth_vwap_pct") or 50.0)
        if reg_side == "SHORT" and _n_vs_vw == "ABOVE" and (_n_orb == "ABOVE_ORB" or _br_vw >= 65.0):
            s6_3 = False
            s6_3_det = f"Fighting NIFTY ABOVE VWAP & {_br_vw:.0f}% >VWAP"
        elif reg_side == "LONG" and _n_vs_vw == "BELOW" and (_n_orb == "BELOW_ORB" or _br_vw <= 35.0):
            s6_3 = False
            s6_3_det = f"Fighting NIFTY BELOW VWAP & {_br_vw:.0f}% >VWAP"
    # S6.4 Cross-Sectional Dispersion Active (σ_XS >= 0.90% OR clear trend ER >= 0.38)
    s6_4 = (disp_pct >= 0.90) or (nifty_er >= 0.38)
    # S6.5 Top Sector Leader (#1–#2 Only)
    if is_option_contract and isinstance(underlying_eval, dict):
        u_sym = str(underlying_eval.get("symbol") or "INDEX")
        s6_5 = bool(underlying_eval.get("is_leading_index"))
        s6_5_det = f"Lead Index ({u_sym})" if s6_5 else f"Non-Lead Index ({u_sym})"
    elif s_info and s_info.get("count", 0) >= 2:
        lead_list = s_info.get("long_leaders" if side == "LONG" else "short_leaders") or []
        s6_5 = (symbol in lead_list) or (rrs >= 0.85)
        s6_5_det = f"#{lead_list.index(symbol)+1} in {sector}" if symbol in lead_list else f"Follower in {sector}"
    else:
        s6_5 = (rvol >= min_rvol)
        s6_5_det = f"Leader ({sector})"

    p6 = _build_pillar_result(6, "Regime & Sector Rotation", "Regime/Sector", [
        {"id": "S6.1", "name": "3-State Regime Alignment", "pass": bool(s6_1), "detail": f"{reg_bias} vs {reg_side}"},
        {"id": "S6.2", "name": "Sector Pack-Move", "pass": bool(s6_2), "detail": s6_2_det},
        {"id": "S6.3", "name": "NIFTY Pullback Decoupling", "pass": bool(s6_3), "detail": s6_3_det},
        {"id": "S6.4", "name": "Dispersion / Trend Active", "pass": bool(s6_4), "detail": f"σ_XS {disp_pct:.2f}% · NIFTY ER {nifty_er:.2f}"},
        {"id": "S6.5", "name": "#1–#2 Sector Leader Only", "pass": bool(s6_5), "detail": s6_5_det},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 7: Stop-Loss & Profit-Lock Asymmetry [0..5]
    # ==========================================================================
    # S7.1 3-Stage Hybrid Exit Ladder Ready (T1 + T2 >= 2.0R defined)
    rr_t2 = (abs(target_2 - ref_px) / max(risk_dist, EPS)) if (target_2 > 0.0 and risk_dist > 0.0) else 2.2
    s7_1 = (target_1 > 0.0) and (rr_t2 >= 2.0)
    # S7.2 Spot-Structure SL + Anti-Wick Buffer (and LTP must NOT have already breached Init SL!)
    sl_breached_pending = (state == "PENDING") and (spot_sl > 0.0) and ((cur_c <= spot_sl) if side == "LONG" else (cur_c >= spot_sl))
    s7_2 = (spot_sl > 0.0) and (risk_dist >= 0.15 * atr14 or risk_pct >= 0.35) and (risk_pct <= max_r_pct) and (not sl_breached_pending)
    # S7.3 Chandelier ATR Trailing Stop / SL Integrity (NEVER pass when LTP already broke below/above SL!)
    s7_3 = (chandelier_sl > 0.0) and (not sl_breached_pending) and (((cur_c >= chandelier_sl) if side == "LONG" else (cur_c <= chandelier_sl)) or state == "PENDING")
    # S7.4 Anti-Premature-Breakeven Honored
    s7_4 = not premature_be_flag
    # S7.5 Healthy MAE / MFE Profile (entered: mae_r <= 0.85R; pending: low wick Noise20 <= 0.72)
    if state in ("ACTIVE", "IN_TREND", "TRAIL_EXIT", "EOD_EXIT", "TIME_VWAP_EXIT", "SL_HIT"):
        s7_5 = (mae_r <= 0.85) and (mfe_r >= mae_r or state == "ACTIVE")
        s7_5_det = f"MAE -{mae_r:.2f}R / MFE +{mfe_r:.2f}R"
    else:
        s7_5 = (noise_20 <= 0.72) or is_nr7 or is_narrow_cpr
        s7_5_det = f"Hist Noise20 {noise_20:.2f}"

    p7 = _build_pillar_result(7, "SL & Profit-Lock Asymmetry", "SL/Exits", [
        {"id": "S7.1", "name": "3-Stage Exit Ladder (≥2R)", "pass": bool(s7_1), "detail": f"T1/T2 ({rr_t2:.1f}R)"},
        {"id": "S7.2", "name": "Spot-Struct SL + Buffer", "pass": bool(s7_2), "detail": f"LTP Breached SL ({cur_c:.2f} vs {spot_sl:.2f})" if sl_breached_pending else f"{sl_basis or 'ATR+Buf'} ({risk_pct:.2f}%)"},
        {"id": "S7.3", "name": "Chandelier / SL Integrity", "pass": bool(s7_3), "detail": "Invalidated vs SL" if sl_breached_pending else (f"Trail {chandelier_sl:.2f}" if state != "PENDING" else "Armed Post-Entry")},
        {"id": "S7.4", "name": "Anti-Premature BE Guard", "pass": bool(s7_4), "detail": sl_stage},
        {"id": "S7.5", "name": "MAE / MFE Health", "pass": bool(s7_5), "detail": s7_5_det},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 8: Portfolio Risk, Concentration & Anti-Overtrading [0..5]
    # (Individual baseline here; refined cross-sectionally in apply_portfolio_pillar8_and_rank!)
    # ==========================================================================
    s8_4 = (0.10 <= risk_pct_actual <= 1.35)
    p8 = _build_pillar_result(8, "Portfolio & Overtrading Cap", "Portfolio Risk", [
        {"id": "S8.1", "name": "Max-1-Per-Sector Cap", "pass": True, "detail": f"Sole {sector} slot"},
        {"id": "S8.2", "name": "Heat ≤3% & Max-3 Same-Dir", "pass": True, "detail": "Slot available"},
        {"id": "S8.3", "name": "2-Loss / Drawdown Kill-Switch", "pass": True, "detail": "Session Clear"},
        {"id": "S8.4", "name": "Vol-Targeted 1R Lot Sizing", "pass": bool(s8_4), "detail": f"Risk {risk_pct_actual:.2f}%"},
        {"id": "S8.5", "name": "Top-3 Sniper Action Cap", "pass": True, "detail": "Pending rank"},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 9: Statistical Integrity & Anti-Curve-Fitting [0..5]
    # ==========================================================================
    # S9.1 Sufficient Causal Lookback (>= 10 prior NSE sessions for RVOL/ATR/Noise20)
    s9_1 = (hist_days_rvol >= 10)
    # S9.2 ±15% Parameter Plateau Stability (still passes under +15% tougher RVOL & ATR & ER floors!)
    plateau_rvol_ok = (rvol >= min_rvol * 1.15) or (mode == "INDEX_OPTIONS")
    plateau_atr_ok = (daily_atr_pct >= min_atr_pct * 1.10) or (mode == "INDEX_OPTIONS")
    s9_2 = plateau_rvol_ok and plateau_atr_ok and (k_er >= 0.30 or pos_range >= 0.65)
    # S9.3 Positive Expectancy After NSE Friction (T1 distance >= 4x realistic round-trip friction)
    t1_pct = (abs(target_1 - ref_px) / max(ref_px, EPS)) * 100.0 if (target_1 > 0.0 and ref_px > 0.0) else 0.0
    s9_3 = (t1_pct >= max(0.45, friction_pct * 4.0))
    # S9.4 Multi-Model Consensus (passes core checks under BOTH Quant & Profile lenses)
    quant_lens = (noise_20 <= DEFAULT_MAX_NOISE_20 or is_nr7) and (k_er >= 0.30) and avwap_ok
    profile_lens = (not is_wide_cpr or rvol >= 3.0) and cur_vw_ok and (gap_atr <= DEFAULT_MAX_GAP_ATR)
    s9_4 = quant_lens and profile_lens
    # S9.5 Causal Snapshot & Audit-Log Ready (strict zero-lookahead verified)
    s9_5 = (m_close >= SESSION_OPEN_MIN + 15) and (risk_dist > 0.0) and (ref_px > 0.0)

    p9 = _build_pillar_result(9, "Statistical & OOS Integrity", "Anti-Overfit", [
        {"id": "S9.1", "name": "≥10d Causal Lookback", "pass": bool(s9_1), "detail": f"{hist_days_rvol} prior sessions"},
        {"id": "S9.2", "name": "±15% Parameter Plateau", "pass": bool(s9_2), "detail": f"RVOL {rvol:.1f}x · ATR {daily_atr_pct:.1f}%"},
        {"id": "S9.3", "name": "Edge > 4x NSE Friction", "pass": bool(s9_3), "detail": f"T1 {t1_pct:.2f}% vs {friction_pct:.2f}%"},
        {"id": "S9.4", "name": "Quant+Profile Consensus", "pass": bool(s9_4), "detail": f"Q:{'OK' if quant_lens else 'X'} · P:{'OK' if profile_lens else 'X'}"},
        {"id": "S9.5", "name": "Causal Audit Ledger Ready", "pass": bool(s9_5), "detail": f"Causal @ {eval_bar['ts_lbl']}"},
    ], min_score=min_pillar_score)

    # ==========================================================================
    # PILLAR 10: Pre-Breakout Stealth Accumulation & Early Ignition [0..5]
    # Worldwide Synthesis: US/Sweden i-VCP (Minervini/Qullamägi), Japan 初動 Shodō,
    # Wyckoff/China 主力吸筹 Effort-vs-Result, Korea 체결강도 Volume Power + VPIN,
    # China 分时均线贴合蓄势 VWAP-Hugging Defense, & Rolling Beta-Residual RS Inflection.
    # Strictly causal — reads only window_bars <= eval_bar['min_close'] & day_1m_causal.
    # ==========================================================================
    # S10.1 Intraday Volatility Contraction / Micro-Base (i-VCP / Japan Shodō)
    _p10_ranges = [max(float(b["h"]) - float(b["l"]), TICK_SIZE) for b in window_bars]
    _p10_sess_rng = sum(_p10_ranges) / max(len(_p10_ranges), 1)
    _p10_rec_rngs = _p10_ranges[-3:] if len(_p10_ranges) >= 3 else _p10_ranges
    _p10_rec_rng = sum(_p10_rec_rngs) / max(len(_p10_rec_rngs), 1)
    _p10_vcp_ratio = _p10_rec_rng / max(_p10_sess_rng, EPS)
    _p10_orb_atr = (orb_range / max(atr14, EPS)) if (orb_range > 0.0 and atr14 > 0.0) else 0.50
    _p10_coiled = (_p10_vcp_ratio <= 0.78) or (_p10_orb_atr <= 0.65) or bool(is_nr7) or bool(is_narrow_cpr)
    s10_1 = (_p10_coiled and pos_range >= 0.65) or (state in ("ACTIVE", "IN_TREND") and peak_r >= 0.65 and pos_range >= 0.55)

    # S10.2 Wyckoff Absorption / Effort-vs-Result (China 主力吸筹 · Volume-Weighted CLV)
    _p10_clv_num = 0.0
    _p10_clv_den = 0.0
    _p10_vols_sorted = sorted(float(b.get("v") or 0.0) for b in window_bars)
    _p10_med_v = _p10_vols_sorted[len(_p10_vols_sorted) // 2] if _p10_vols_sorted else 0.0
    _p10_hv_tot = 0
    _p10_hv_ok = 0
    for _b in window_bars:
        _br = max(float(_b["h"]) - float(_b["l"]), EPS)
        _bv = float(_b.get("v") or 0.0)
        _clv = ((float(_b["c"]) - float(_b["l"])) / _br) if side == "LONG" else ((float(_b["h"]) - float(_b["c"])) / _br)
        _clv = max(0.0, min(1.0, _clv))
        _p10_clv_num += _clv * _bv
        _p10_clv_den += _bv
        if _bv >= _p10_med_v:
            _p10_hv_tot += 1
            _bvw_ok = (float(_b["c"]) >= float(_b["vwap"])) if side == "LONG" else (float(_b["c"]) <= float(_b["vwap"]))
            if _clv >= 0.50 or _bvw_ok:
                _p10_hv_ok += 1
    _p10_vw_clv = (_p10_clv_num / max(_p10_clv_den, EPS)) if _p10_clv_den > 0.0 else 0.50
    _p10_hv_pct = (_p10_hv_ok / max(_p10_hv_tot, 1)) if _p10_hv_tot > 0 else 0.50
    s10_2 = (_p10_vw_clv >= 0.55) and (_p10_hv_pct >= 0.60)

    # S10.3 Aggressive Execution Strength / Volume Power (Korea 체결강도 · BVC VPIN)
    _p10_src_1m = [x for x in (day_1m_causal or []) if int(x.get("min", 9999)) < m_close] if day_1m_causal else []
    _p10_flow_bars = _p10_src_1m if _p10_src_1m else window_bars
    _p10_agg_all = 0.0
    _p10_opp_all = 0.0
    for _fb in _p10_flow_bars:
        _fv = float(_fb.get("v") or 0.0)
        _fr = float(_fb["h"]) - float(_fb["l"])
        if _fr > EPS:
            _bf = max(0.0, min(1.0, (float(_fb["c"]) - float(_fb["l"])) / _fr))
        else:
            _bf = 1.0 if float(_fb["c"]) >= float(_fb["o"]) else 0.0
        _bv1 = _fv * _bf
        _sv1 = _fv * (1.0 - _bf)
        if side == "LONG":
            _p10_agg_all += _bv1
            _p10_opp_all += _sv1
        else:
            _p10_agg_all += _sv1
            _p10_opp_all += _bv1
    _p10_rec_slice = _p10_flow_bars[-5:] if len(_p10_flow_bars) >= 5 else _p10_flow_bars
    _p10_agg_rec = 0.0
    _p10_opp_rec = 0.0
    for _fb in _p10_rec_slice:
        _fv = float(_fb.get("v") or 0.0)
        _fr = float(_fb["h"]) - float(_fb["l"])
        if _fr > EPS:
            _bf = max(0.0, min(1.0, (float(_fb["c"]) - float(_fb["l"])) / _fr))
        else:
            _bf = 1.0 if float(_fb["c"]) >= float(_fb["o"]) else 0.0
        if side == "LONG":
            _p10_agg_rec += _fv * _bf
            _p10_opp_rec += _fv * (1.0 - _bf)
        else:
            _p10_agg_rec += _fv * (1.0 - _bf)
            _p10_opp_rec += _fv * _bf
    _p10_vp_all = min(999.0, (_p10_agg_all / max(_p10_opp_all, EPS)) * 100.0) if (_p10_agg_all + _p10_opp_all) > 0.0 else 100.0
    _p10_vp_rec = min(999.0, (_p10_agg_rec / max(_p10_opp_rec, EPS)) * 100.0) if (_p10_agg_rec + _p10_opp_rec) > 0.0 else 100.0
    _p10_vpin = (_p10_agg_all - _p10_opp_all) / max(_p10_agg_all + _p10_opp_all, EPS)
    s10_3 = ((_p10_vp_all >= 120.0) or (_p10_vp_rec >= 135.0)) and (_p10_vpin >= 0.08)

    # S10.4 VWAP-Hugging Cost-Basis Defense (China 分时均线贴合蓄势 · Global AMT)
    _p10_rec_w = window_bars[-6:] if len(window_bars) >= 6 else window_bars
    _p10_vw_hold = sum(
        1 for _b in _p10_rec_w
        if ((float(_b["c"]) >= float(_b["vwap"])) if side == "LONG" else (float(_b["c"]) <= float(_b["vwap"])))
    ) / max(len(_p10_rec_w), 1)
    if side == "LONG":
        _p10_max_adv = max(0.0, max((float(_b["vwap"]) - float(_b["l"])) for _b in _p10_rec_w))
    else:
        _p10_max_adv = max(0.0, max((float(_b["h"]) - float(_b["vwap"])) for _b in _p10_rec_w))
    _p10_adv_atr5 = _p10_max_adv / max(a5, EPS)
    _p10_vw_ext = ((cur_c - cur_vwap) * sgn) / max(a5, EPS)
    s10_4 = cur_vw_ok and (_p10_vw_hold >= 0.65) and (_p10_adv_atr5 <= 0.60) and (_p10_vw_ext <= 2.40 or peak_r >= 1.0)

    # S10.5 Relative Strength Inflection / Rolling Decoupling (Beta-Residual RS Acceleration)
    _p10_prev_b = window_bars[max(0, len(window_bars) - 3)]
    _p10_prev_m = int(_p10_prev_b["min_close"])
    _p10_stk_now = ((cur_c - p_close) / max(p_close, EPS)) * 100.0 * sgn
    _p10_stk_prev = ((float(_p10_prev_b["c"]) - p_close) / max(p_close, EPS)) * 100.0 * sgn
    _p10_n_now = 0.0
    _p10_n_prev = 0.0
    if isinstance(nifty_sess_ctx, dict) and nifty_sess_ctx.get("bars"):
        _p10_np = float(nifty_sess_ctx.get("prev_close") or nifty_sess_ctx.get("open") or 0.0)
        _p10_nb = nifty_sess_ctx["bars"]
        if _p10_np > 0.0:
            _k_now = [k for k in _p10_nb.keys() if k <= m_close]
            _k_prv = [k for k in _p10_nb.keys() if k <= _p10_prev_m]
            _p10_n_sgn = (-1 if opt_directional_side == "SHORT" else 1) if is_option_contract else sgn
            if _k_now:
                _p10_n_now = ((float(_p10_nb[max(_k_now)]) - _p10_np) / _p10_np) * 100.0 * _p10_n_sgn
            if _k_prv:
                _p10_n_prev = ((float(_p10_nb[max(_k_prv)]) - _p10_np) / _p10_np) * 100.0 * _p10_n_sgn
    _p10_alpha_now = _p10_stk_now - _p10_n_now
    _p10_alpha_prev = _p10_stk_prev - _p10_n_prev
    _p10_alpha_slope = _p10_alpha_now - _p10_alpha_prev
    s10_5 = (_p10_alpha_now >= 0.45) and ((_p10_alpha_slope >= -0.10) or (rrs >= 0.35 and nifty_dipped_resilient))

    p10 = _build_pillar_result(10, "Pre-Breakout Stealth Accumulation", "Coil/Ignite", [
        {"id": "S10.1", "name": "i-VCP Micro-Base & Coil", "pass": bool(s10_1), "detail": f"VCP {_p10_vcp_ratio:.2f}x · ORB/ATR {_p10_orb_atr:.2f}x · Pos {pos_range * 100:.0f}%"},
        {"id": "S10.2", "name": "Wyckoff Absorption (CLV)", "pass": bool(s10_2), "detail": f"VW-CLV {_p10_vw_clv * 100:.0f}% · HiVolAbs {_p10_hv_pct * 100:.0f}%"},
        {"id": "S10.3", "name": "Volume Power & BVC VPIN", "pass": bool(s10_3), "detail": f"VP {_p10_vp_all:.0f}% (5m {_p10_vp_rec:.0f}%) · VPIN {_p10_vpin:+.2f}"},
        {"id": "S10.4", "name": "VWAP-Hug Cost Defense", "pass": bool(s10_4), "detail": f"VW-Hold {_p10_vw_hold * 100:.0f}% · Dip {_p10_adv_atr5:.2f}x · Ext {_p10_vw_ext:.2f}x"},
        {"id": "S10.5", "name": "RS Inflection & Decoupling", "pass": bool(s10_5), "detail": f"Alpha {_p10_alpha_now:+.2f}% (Δ{_p10_alpha_slope:+.2f}%) · RRS {rrs:+.2f}"},
    ], min_score=min_pillar_score)

    # Fix A: Option strikes are derivatives of their underlying Index Spot — directional pillars (P1, P2, P3)
    # MUST NOT inflate above broken Spot directional integrity (prevents weak 5/10 BANKNIFTY Spot yielding 8/10 PEs!)
    if is_option_contract and isinstance(underlying_eval, dict):
        _u_sc = underlying_eval.get("scorecard_10p") or underlying_eval.get("scorecard_9p") or {}
        _u_pmap = {int(up["id"]): up for up in (_u_sc.get("pillars") or []) if isinstance(up, dict) and "id" in up}
        _u_sym = str(underlying_eval.get("symbol") or "INDEX")
        _u_side = str(underlying_eval.get("side") or "")
        _u_aligned = (_u_side == reg_side)
        # NSE cash index spots emit zero volume (v=0) in Upstox; NEVER inherit volume/turnover/RVOL fails from a 0-vol spot index!
        _u_has_vol = (float(underlying_eval.get("today_cum_vol") or 0.0) > 0.0) or (float(underlying_eval.get("turnover_cr") or 0.0) > 0.0)

        def _cap_opt_pillar_to_spot(opt_p, pid_num: int):
            u_p = _u_pmap.get(pid_num)
            new_sols = []
            u_sol_map = {str(us.get("id") or ""): us for us in ((u_p or {}).get("solutions") or [])}
            for osol in opt_p["solutions"]:
                ns = dict(osol)
                sid = str(ns.get("id") or "")
                if _u_aligned:
                    us = u_sol_map.get(sid)
                    if isinstance(us, dict) and (not us.get("pass")) and ns.get("pass"):
                        u_det = str(us.get("detail") or "Failed")
                        if not _u_has_vol:
                            # Skip pure volume/turnover checks from 0-volume cash indices (option contract's own volume governs!)
                            if sid in ("S1.3", "S2.3", "S3.3"):
                                new_sols.append(ns)
                                continue
                            # For S1.4 on 0-volume cash index, only inherit if Spot failed price-based AVWAP (never inherit RVOL 0.0x!)
                            if sid == "S1.4" and ("AVWAP OK" in u_det) and ("RVOL 0.0x" in u_det):
                                new_sols.append(ns)
                                continue
                        ns["pass"] = False
                        ns["detail"] = f"{_u_sym} Spot: {u_det}"
                else:
                    if sid in ("S1.5", "S2.2", "S3.4") and ns.get("pass"):
                        ns["pass"] = False
                        ns["detail"] = f"{_u_sym} Spot Opposite ({_u_side or 'NEUTRAL'})"
                new_sols.append(ns)
            return _build_pillar_result(pid_num, opt_p["name"], opt_p["short"], new_sols, min_score=min_pillar_score)

        p1 = _cap_opt_pillar_to_spot(p1, 1)
        p2 = _cap_opt_pillar_to_spot(p2, 2)
        p3 = _cap_opt_pillar_to_spot(p3, 3)

    pillars = [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10]
    return _finalize_9pillar_summary(pillars, eval_bar["ts_lbl"], state, min_pillar_score=min_pillar_score)


def _finalize_9pillar_summary(pillars, eval_time: str, state: str, min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE):
    """Aggregate exact 10-pillar scores (0..50), broken solutions, and All-10-Pillars verdict."""
    n_pillars = max(1, len(pillars))
    max_pts = n_pillars * 5
    total_50 = sum(int(p["score"]) for p in pillars)
    total_45 = sum(int(p["score"]) for p in pillars if int(p.get("id", 0)) <= 9)
    pillars_good = sum(1 for p in pillars if int(p["score"]) >= int(min_pillar_score))
    min_p = min((int(p["score"]) for p in pillars), default=0)
    all_10_good = (pillars_good == n_pillars)
    broken_pillars = [p for p in pillars if int(p["score"]) < int(min_pillar_score)]
    score_100 = int(round((total_50 / float(max_pts)) * 100.0))
    compact = " ".join(f"P{p['id']}:{p['score']}" for p in pillars)

    if all_10_good and total_50 >= 46:
        verdict = f"★ ELITE {n_pillars}/{n_pillars} ({total_50}/{max_pts})"
    elif all_10_good:
        verdict = f"✅ ALL {n_pillars} PILLARS GOOD ({total_50}/{max_pts})"
    elif pillars_good >= (n_pillars - 2):
        verdict = f"⚡ STRONG {pillars_good}/{n_pillars} ({total_50}/{max_pts})"
    else:
        verdict = f"⚠ WEAK {pillars_good}/{n_pillars} ({total_50}/{max_pts})"

    return {
        "evaluated": True,
        "time": eval_time,
        "pillars": pillars,
        "total_50": int(total_50),
        "total_45": int(total_45),
        "max_points": int(max_pts),
        "num_pillars": int(n_pillars),
        "score_100": score_100,
        "pillars_good": int(pillars_good),
        "pillars_good_10": int(pillars_good),
        "min_pillar_score": int(min_p),
        "all_10_good": bool(all_10_good),
        "all_9_good": bool(all_10_good),  # backward-compatible alias
        "compact": compact,
        "broken_pillars": [f"P{p['id']} {p['short']} ({p['score']}/5)" for p in broken_pillars],
        "verdict": verdict,
    }


def apply_portfolio_pillar8_and_rank(
    candidates,
    regime_ctx=None,
    *,
    min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
    max_same_dir: int = DEFAULT_MAX_SAME_DIR,
    max_heat_pct: float = DEFAULT_MAX_PORTFOLIO_HEAT,
    kill_switch_r: float = DEFAULT_KILL_SWITCH_R,
    session_realized_r: float = 0.0,
    session_consec_losses: int = 0,
):
    """
    Cross-Sectional Portfolio Pass (finalizes Pillar 8 across all qualified candidates):
      - S8.1 Max-1-Per-Sector Concentration Cap (sole #1 leader per NSE sector gets 5/5; duplicates lose 1 pt)
      - S8.2 Portfolio Heat <= 3.0% & Max-3 Same-Direction Slots
      - S8.3 Automated 2-Loss / Daily-Drawdown Kill Switch Check
      - S8.4 Equal-Risk 1R Sizing scaled by Regime Multiplier (1.0x Trend / 0.85x Rotation / 0.5x Chop)
      - S8.5 Top-3 Sniper Action Cap (ranks #1..#3 pass; #4+ flagged as Watchlist Overflow)
    Re-sorts so stocks GOOD across ALL 10 PILLARS (10/10, every pillar >= 4/5) lead the list!
    """
    rows = [dict(r) for r in (candidates or []) if isinstance(r, dict) and r.get("qualified")]
    if not rows:
        return []

    # Sort preliminarily: REAL OPEN POSITIONS (ACTIVE/IN_TREND) strictly before PENDING watchlist,
    # so untriggered watchlist stocks NEVER steal sector slots, heat, or Sniper slots from live trades!
    st_bucket = {"ACTIVE": 0, "IN_TREND": 0, "PENDING": 1, "TRAIL_EXIT": 2, "EOD_EXIT": 2, "TIME_VWAP_EXIT": 2, "SL_HIT": 2, "EXPIRED": 3}

    def _pre_key(x):
        sc = x.get("scorecard_10p") or x.get("scorecard_9p") or {}
        ps = sc.get("pillars") or []
        pre_pts = sum(int(p["score"]) for p in ps if p.get("id") != 8)
        pre_good = sum(1 for p in ps if p.get("id") != 8 and int(p["score"]) >= min_pillar_score)
        return (
            st_bucket.get(x.get("status"), 3),
            -pre_good,
            -pre_pts,
            -float(x.get("inst_rank_score") or 0.0),
            -float(x.get("rvol") or 0.0),
        )

    rows.sort(key=_pre_key)

    reg_mult = float((regime_ctx or {}).get("regime_size_mult") or 1.0)
    # Count closed-trade losses in current snapshot if caller didn't pass explicit session ledger
    if session_realized_r == 0.0 and session_consec_losses == 0:
        closed_rs = [float(r.get("realized_r") or 0.0) for r in rows if r.get("status") in ("SL_HIT", "TIME_VWAP_EXIT", "TRAIL_EXIT", "EOD_EXIT")]
        if closed_rs:
            session_realized_r = sum(closed_rs)
            consec = 0
            for rv in reversed(closed_rs):
                if rv < 0.0:
                    consec += 1
                else:
                    break
            session_consec_losses = consec

    kill_switch_clear = (session_realized_r > kill_switch_r) and (session_consec_losses < 2)

    used_sectors = {}
    dir_counts = {"LONG": 0, "SHORT": 0}
    open_heat_pct = 0.0
    sniper_slot = 0

    for r in rows:
        sc = r.get("scorecard_10p") or r.get("scorecard_9p")
        if not isinstance(sc, dict) or not sc.get("pillars"):
            continue
        if r.get("is_option_strike"):
            sec = f"{r.get('underlying_symbol') or 'INDEX'} {r.get('opt_type') or 'OPT'}"
            exp_dir = "LONG" if str(r.get("opt_type") or "CE") == "CE" else "SHORT"
        else:
            sec = str(r.get("sector") or get_stock_sector(r.get("symbol", "")))
            exp_dir = str(r.get("side") or "LONG")
        side = str(r.get("side") or "LONG")
        st = str(r.get("status") or "")
        is_live_open = st in ("ACTIVE", "IN_TREND")
        is_pending = (st == "PENDING")

        # S8.1 Max-1-Per-Sector (open trades claim slots first; pending only checks sector overlap)
        sec_rank = used_sectors.get(sec, 0) + 1
        used_sectors[sec] = sec_rank
        s8_1 = (sec_rank == 1) if r.get("is_option_strike") else ((sec_rank == 1) or (sec == "INDEX"))
        s8_1_det = f"#1 in {sec}" if s8_1 else f"Dup #{sec_rank} in {sec} (Correlated)"

        # S8.2 Portfolio Heat <= 3% & Max-3 Same-Direction (Signed Delta-Direction for Option Strikes: CE=LONG, PE=SHORT)
        # ONLY live open positions at INIT SL consume portfolio heat; PENDING checks available headroom without eating heat!
        trade_heat = float(r.get("actual_cap_risk_pct") or r.get("risk_pct_eff") or (DEFAULT_RISK_PCT * reg_mult))
        is_risk_free = (r.get("sl_stage") not in ("INIT", ""))
        if is_live_open:
            add_heat = 0.0 if is_risk_free else trade_heat
            s8_2 = (dir_counts[exp_dir] < max_same_dir) and ((open_heat_pct + add_heat) <= max_heat_pct + 1e-6)
            if s8_2:
                dir_counts[exp_dir] += 1
                open_heat_pct += add_heat
            s8_2_det = f"Dir {dir_counts[exp_dir]}/{max_same_dir} · Open Heat {open_heat_pct:.2f}%/{max_heat_pct:.1f}%"
        elif is_pending:
            s8_2 = (dir_counts[exp_dir] < max_same_dir) and ((open_heat_pct + trade_heat) <= max_heat_pct + 1e-6)
            s8_2_det = f"Watch Headroom · Open {open_heat_pct:.2f}%+{trade_heat:.2f}%/{max_heat_pct:.1f}%"
        else:
            s8_2 = True
            s8_2_det = "Closed / 0% Open Heat"

        # S8.3 Daily Drawdown / 2-Loss Kill Switch
        s8_3 = kill_switch_clear
        s8_3_det = "Clear" if s8_3 else f"TRIPPED (Net {session_realized_r:+.1f}R · {session_consec_losses}L)"

        # S8.4 Vol-Targeted 1R Lot Sizing + Regime Multiplier
        eff_r_pct = round(trade_heat, 2)
        s8_4 = (0.10 <= eff_r_pct <= 1.35)
        s8_4_det = f"{eff_r_pct:.2f}% Actual Risk (Regime {reg_mult:.2f}x)"

        # S8.5 Top-3 Sniper Action Cap (live open positions claim sniper slots first, then top pending fills up to 3)
        if is_live_open or is_pending:
            sniper_slot += 1
            s8_5 = (sniper_slot <= 3)
            s8_5_det = f"Sniper #{sniper_slot}/3" if s8_5 else f"Watch Overflow #{sniper_slot} (>3 Cap)"
        else:
            s8_5 = True
            s8_5_det = "Closed Ledger"

        new_p8 = _build_pillar_result(8, "Portfolio & Overtrading Cap", "Portfolio Risk", [
            {"id": "S8.1", "name": "Max-1-Per-Sector Cap", "pass": bool(s8_1), "detail": s8_1_det},
            {"id": "S8.2", "name": "Heat ≤3% & Max-3 Same-Dir", "pass": bool(s8_2), "detail": s8_2_det},
            {"id": "S8.3", "name": "2-Loss / Drawdown Kill-Switch", "pass": bool(s8_3), "detail": s8_3_det},
            {"id": "S8.4", "name": "Vol-Targeted 1R Lot Sizing", "pass": bool(s8_4), "detail": s8_4_det},
            {"id": "S8.5", "name": "Top-3 Sniper Action Cap", "pass": bool(s8_5), "detail": s8_5_det},
        ], min_score=min_pillar_score)

        pillars = [new_p8 if p.get("id") == 8 else p for p in sc["pillars"]]
        final_sc = _finalize_9pillar_summary(pillars, sc.get("time") or "", r.get("status") or "", min_pillar_score=min_pillar_score)
        r["scorecard_10p"] = final_sc
        r["scorecard_9p"] = final_sc
        r["pillar_total_50"] = final_sc["total_50"]
        r["pillar_total_45"] = final_sc["total_45"]
        r["pillars_good_10"] = final_sc["pillars_good"]
        r["pillars_good_9"] = final_sc["pillars_good"]
        r["min_pillar_score"] = final_sc["min_pillar_score"]
        r["all_10_pillars_good"] = final_sc["all_10_good"]
        r["all_9_pillars_good"] = final_sc["all_10_good"]
        r["pillar_compact"] = final_sc["compact"]
        r["pillar_verdict"] = final_sc["verdict"]
        r["inst_rank_score"] = round(
            (final_sc["total_50"] / float(max(final_sc.get("max_points") or 50, 1))) * 65.0
            + (15.0 if final_sc["all_10_good"] else 0.0)
            + min(float(r.get("rvol") or 0.0), 8.0) / 8.0 * 20.0,
            1,
        )

    # Final institutional ranking: ALL-10-PILLARS GOOD (ACTIVE/IN_TREND first, then PENDING) strictly at the top!
    rows.sort(
        key=lambda x: (
            0 if x.get("all_10_pillars_good") else 1,
            st_bucket.get(x.get("status"), 3),
            -int(x.get("pillars_good_10") or 0),
            -int(x.get("pillar_total_50") or 0),
            -float(x.get("inst_rank_score") or 0.0),
            -float(x.get("rvol") or 0.0),
        )
    )
    return rows


def append_audit_ledger(rows, ledger_path: str, snap_label: str, regime_ctx=None):
    """P9.5 Immutable Forward Audit Journal: appends every qualified signal's 10-pillar snapshot to CSV."""
    if not ledger_path or not rows:
        return False
    file_exists = os.path.exists(ledger_path) and os.path.getsize(ledger_path) > 0
    fields = [
        "snapshot", "session", "symbol", "sector", "side", "status", "playbook",
        "rvol", "entry_time", "entry_px", "spot_sl", "target_1", "target_2", "ltp",
        "move_r", "mae_r", "mfe_r", "realized_r", "exit_reason",
        "all_10_good", "pillars_good_10", "total_50", "pillar_scores",
        "regime", "opt_contract", "opt_spread_pct",
    ]
    try:
        with open(ledger_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if not file_exists:
                w.writeheader()
            for r in rows:
                oq = r.get("opt_quote") or {}
                si = r.get("strike_info") or {}
                w.writerow({
                    "snapshot": snap_label,
                    "session": r.get("session", ""),
                    "symbol": r.get("symbol", ""),
                    "sector": r.get("sector", ""),
                    "side": r.get("side", ""),
                    "status": r.get("status", ""),
                    "playbook": r.get("playbook", ""),
                    "rvol": r.get("rvol", 0.0),
                    "entry_time": r.get("entry_time", ""),
                    "entry_px": r.get("entry_px", 0.0),
                    "spot_sl": r.get("spot_sl", 0.0),
                    "target_1": r.get("target_1", 0.0),
                    "target_2": r.get("target_2", 0.0),
                    "ltp": r.get("ltp", 0.0),
                    "move_r": r.get("move_r", 0.0),
                    "mae_r": r.get("mae_r", 0.0),
                    "mfe_r": r.get("mfe_r", 0.0),
                    "realized_r": r.get("realized_r", 0.0),
                    "exit_reason": r.get("exit_reason", ""),
                    "all_10_good": r.get("all_10_pillars_good", False),
                    "pillars_good_10": r.get("pillars_good_10", 0),
                    "total_50": r.get("pillar_total_50", 0),
                    "pillar_scores": r.get("pillar_compact", ""),
                    "regime": (regime_ctx or {}).get("regime_bias", ""),
                    "opt_contract": si.get("contract", "CASH"),
                    "opt_spread_pct": oq.get("opt_spread_pct", ""),
                })
        return True
    except Exception:
        return False


def monte_carlo_permutation_stats(r_series, n_sim: int = 500, seed: int = 42):
    """P9.4 Monte Carlo Sign-Flip / Order Reshuffle Reality Check (p-value & 95th-pct worst drawdown)."""
    vals = [float(x) for x in (r_series or [])]
    if len(vals) < 5:
        return {"p_value": 1.0, "mc_dd95_r": 0.0, "n_sim": 0}
    rng = random.Random(seed)
    actual_sum = sum(vals)
    beat_cnt = 0
    dds = []
    for _ in range(max(50, int(n_sim))):
        # Sign-flip null distribution (tests whether directional edge beats random 50/50)
        sim_sum = sum(v if rng.random() >= 0.5 else -v for v in vals)
        if sim_sum >= actual_sum:
            beat_cnt += 1
        # Order reshuffle for 95th-percentile worst drawdown
        shuf = list(vals)
        rng.shuffle(shuf)
        eq = pk = mdd = 0.0
        for x in shuf:
            eq += x
            if eq > pk:
                pk = eq
            dd = pk - eq
            if dd > mdd:
                mdd = dd
        dds.append(mdd)
    dds.sort()
    dd95 = dds[min(len(dds) - 1, int(0.95 * len(dds)))]
    p_val = round((beat_cnt + 1) / float(n_sim + 1), 4)
    return {"p_value": p_val, "mc_dd95_r": round(dd95, 2), "n_sim": int(n_sim)}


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
    audit_start_min: int = SESSION_OPEN_MIN + 30,
    live_audit: bool = True,
    nifty_ctx=None,
    deriv_ctx=None,
    regime_ctx=None,
    max_reentries: int = DEFAULT_MAX_REENTRIES,
    rvol_mode: str = DEFAULT_RVOL_MODE,
    strategy: str = DEFAULT_STRATEGY,
    time_stop_min: int = DEFAULT_TIME_STOP_MIN,
    allow_trap_reversal: bool = True,
    opt_quote=None,
    min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
    friction_pct: float = DEFAULT_FRICTION_PCT,
    expiry_choice: str = "",
    option_strike_meta=None,
    underlying_eval=None,
):
    """
    Evaluate ONE symbol on ONE trading session using 100% strictly causal bars (zero lookahead!).
    Computes System 7 v3 10-Pillar × 5-Solution (50-Point) Global Scorecard + 3-Stage Hybrid Exit Ladder.
    """
    strat = (strategy or DEFAULT_STRATEGY).lower()
    is_opt_strike = isinstance(option_strike_meta, dict) and bool(option_strike_meta.get("is_option_strike"))
    is_idx = (mode == "INDEX_OPTIONS") or is_opt_strike
    sl_mode = "INDEX_OPTION_STRIKE" if is_opt_strike else mode
    sector = "INDEX" if is_opt_strike else str((target_meta or {}).get("sector") or get_stock_sector(symbol))
    profs = CLASSIC_SL_PROFILES if strat == "classic" else SL_PROFILES
    prof = profs.get(sl_mode, profs["STOCK_FNO"])
    ex_style = (exit_style or prof["default_exit"]).lower()
    eod_min = EOD_EXIT_CASH_MIN if ex_style == "eod" else EOD_EXIT_OPTIONS_MIN

    hist_1m = [b for b in bars_1m if b["sess"] <= target_sess]
    day_1m = [b for b in hist_1m if b["sess"] == target_sess]
    if not day_1m:
        return None

    bars_5m_all = resample_session_bars(hist_1m, 5)
    bars_15m_all = resample_session_bars(hist_1m, 15)
    c5_all = [b["c"] for b in bars_5m_all]
    e9_5m_all = compute_ema(c5_all, 9)
    e20_5m_all = compute_ema(c5_all, 20)
    for b5, v9, v20 in zip(bars_5m_all, e9_5m_all, e20_5m_all):
        b5["ema9"] = round(v9, 2)
        b5["ema20"] = round(v20, 2)

    day_5m = [b for b in bars_5m_all if b["sess"] == target_sess]
    if not day_5m:
        return None

    ema20_15m_vals = compute_ema([b["c"] for b in bars_15m_all], 20)
    ema20_15m_by_min = {}
    for b15, e20 in zip(bars_15m_all, ema20_15m_vals):
        if b15["sess"] == target_sess:
            ema20_15m_by_min[b15["min_close"]] = (b15["c"], round(e20, 2))

    # Causal Prior-Day Context (ATR14, Crabel Stretch/NR7, Korea Noise20, India CPR/Virgin CPR, Value Area)
    d_info = None
    if isinstance(daily_ctx, dict):
        d_info = daily_ctx.get(target_sess) or daily_ctx.get("__LATEST__")
    if not d_info:
        d_bars = derive_daily_from_intraday(hist_1m)
        d_map = compute_daily_atr_by_session(d_bars)
        d_info = d_map.get(target_sess) or d_map.get("__LATEST__") or {}

    daily_atr14 = float(d_info.get("daily_atr14") or 0.0)
    prev_close = float(d_info.get("prev_close") or day_1m[0]["o"])
    prev_high = float(d_info.get("prev_high") or 0.0)
    prev_low = float(d_info.get("prev_low") or 0.0)
    daily_atr_pct = float(d_info.get("daily_atr_pct") or ((daily_atr14 / max(prev_close, EPS)) * 100.0))
    crabel_stretch = float(d_info.get("crabel_stretch") or (daily_atr14 * 0.25))
    is_nr7 = bool(d_info.get("is_nr7") or False)
    is_idnr4 = bool(d_info.get("is_idnr4") or False)
    noise_20 = float(d_info.get("noise_20") if d_info.get("noise_20") is not None else 0.50)
    is_narrow_cpr = bool(d_info.get("is_narrow_cpr") or False)
    is_wide_cpr = bool(d_info.get("is_wide_cpr") or False)
    has_virgin_cpr = bool(d_info.get("has_virgin_cpr") or False)
    virgin_cpr_low = float(d_info.get("virgin_cpr_low") or 0.0)
    virgin_cpr_high = float(d_info.get("virgin_cpr_high") or 0.0)
    cpr_width_pct = float(d_info.get("cpr_width_pct") or 0.35)

    # Refine prior-day Value Area with true intraday volume profile if available
    va_info = compute_prior_session_value_area(hist_1m, target_sess)
    prev_val = float((va_info or {}).get("prev_val") or d_info.get("prev_val") or 0.0)
    prev_vah = float((va_info or {}).get("prev_vah") or d_info.get("prev_vah") or 0.0)

    # Brian Shannon Prior-Day Anchored VWAP (strictly causal)
    avwap_by_min = compute_prior_day_avwap_by_5m(bars_5m_all, target_sess)
    _, avg_vol_by_min, _ = _compute_hist_intraday_profiles(bars_5m_all, target_sess, lookback_days=14)
    nifty_sess_ctx = nifty_ctx.get(target_sess) if isinstance(nifty_ctx, dict) else None

    last_bar = day_5m[-1]
    ltp = float(last_bar["c"])
    vwap_now = float(last_bar["vwap"])
    day_chg_pct = round(((ltp - prev_close) / max(prev_close, EPS)) * 100.0, 2)
    turnover_cr = round(sum(float(b["c"]) * float(b["v"]) for b in day_1m) / 1e7, 2)

    # Step 1: Opening Range Formation [09:15, 09:15 + orb_min)
    open_end = SESSION_OPEN_MIN + orb_min
    orb_1m = [b for b in day_1m if SESSION_OPEN_MIN <= b["min"] < open_end]
    orb_complete = bool(orb_1m) and (day_1m[-1]["min"] >= open_end - 1)
    if not orb_complete:
        return {
            "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
            "reject_reason": f"Opening range ({orb_min}m) still forming",
            "rvol": 0.0, "daily_atr_pct": round(daily_atr_pct, 2),
            "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct, "turnover_cr": turnover_cr,
        }

    orb_open = float(orb_1m[0]["o"])
    orb_high = max(float(b["h"]) for b in orb_1m)
    orb_low = min(float(b["l"]) for b in orb_1m)
    orb_close = float(orb_1m[-1]["c"])
    orb_mid = 0.5 * (orb_high + orb_low)
    orb_range = max(orb_high - orb_low, EPS)
    if is_opt_strike and daily_atr14 <= 0.0:
        daily_atr14 = max(orb_range * 1.5, ltp * 0.15, TICK_SIZE * 4.0)
        daily_atr_pct = (daily_atr14 / max(prev_close, EPS)) * 100.0
        crabel_stretch = daily_atr14 * 0.25
    orb_body_pct = abs(orb_close - orb_open) / orb_range
    gap_atr = abs(orb_open - prev_close) / max(daily_atr14, EPS) if daily_atr14 > 0.0 else 0.0

    if is_opt_strike:
        open_rvol, today_open_vol, _, hist_days = compute_opening_rvol(hist_1m, target_sess, orb_min=orb_min, lookback_days=3, use_median=True)
        last_1m_end = int(day_1m[-1]["min"]) + 1
        cum_rvol_end = last_1m_end if live_audit else min(last_1m_end, IB_END_MIN)
        cum_rvol, today_cum_vol, _, _ = compute_cumulative_rvol(hist_1m, target_sess, cutoff_min=cum_rvol_end, lookback_days=3, use_median=True)
    else:
        open_rvol, today_open_vol, _, hist_days = compute_opening_rvol(hist_1m, target_sess, orb_min=orb_min)
        last_1m_end = int(day_1m[-1]["min"]) + 1
        cum_rvol_end = last_1m_end if live_audit else min(last_1m_end, IB_END_MIN)
        cum_rvol, today_cum_vol, _, _ = compute_cumulative_rvol(hist_1m, target_sess, cutoff_min=cum_rvol_end)

    rmode = (rvol_mode or DEFAULT_RVOL_MODE).lower()
    if rmode == "open":
        rvol = open_rvol
    elif rmode == "session":
        rvol = cum_rvol
    else:
        rvol = round(max(open_rvol, cum_rvol), 2)

    # Stock-in-Play & Global Pre-Entry Eligibility Filters
    if is_opt_strike and hist_days >= 1 and rvol < min_rvol:
        return {
            "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
            "reject_reason": f"Option Strike RVOL {rvol:.2f}x < {min_rvol:.1f}x",
            "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
            "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
            "turnover_cr": turnover_cr,
        }
    if not is_idx:
        if rvol < min_rvol:
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": f"RVOL {rvol:.2f}x < {min_rvol:.1f}x",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }
        if daily_atr_pct < min_atr_pct:
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": f"Daily ATR {daily_atr_pct:.2f}% < {min_atr_pct:.1f}%",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }
        # Global Exhaustion Gap Rejection (kills SAIL -5.1% / 1.83x ATR exhaustion traps upfront!)
        if strat != "classic" and gap_atr > DEFAULT_MAX_GAP_ATR:
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": f"Exhaustion Gap {gap_atr:.2f}x ATR > {DEFAULT_MAX_GAP_ATR:.2f}x",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }
        # Korea Quant 20-day Noise Ratio Filter (bans chronic high-wick whipsaw stocks unless NR7/Narrow CPR!)
        if strat in ("quant", "hybrid") and noise_20 > DEFAULT_MAX_NOISE_20 and (not is_nr7) and (not is_narrow_cpr):
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": f"Korea Noise20 {noise_20:.2f} > {DEFAULT_MAX_NOISE_20:.2f} (Whipsaw Stock)",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }
        # India NSE Wide-CPR Chop Guard in pure Profile mode (unless elite RVOL >= 4.0x)
        if strat == "profile" and is_wide_cpr and rvol < 4.0:
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": f"Wide CPR ({cpr_width_pct:.2f}%) rotational day",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }

    post_bars = [b for b in day_5m if int(b["min_open"]) >= open_end]
    is_doji = (orb_body_pct < 0.10 or abs(orb_close - orb_open) < TICK_SIZE)
    is_doji_open = (not is_idx) and is_doji and (open_rvol >= min_rvol)
    is_session_surge = (not is_idx) and (rmode != "open") and (cum_rvol >= min_rvol) and (open_rvol < min_rvol)
    rvol_source = "SESSION" if is_session_surge else ("SESSION" if (cum_rvol > open_rvol and rmode != "open") else "OPEN")
    eff_entry_cutoff = max(entry_cutoff_min, PULLBACK_CUTOFF_MIN) if (is_session_surge or is_doji_open) else entry_cutoff_min

    # STRICT CAUSALITY FIX #1: Qualify time clamped >= open_end, AND Session Surge entries gated >= qualify_min!
    if is_session_surge:
        qualify_time, qualify_min = find_session_qualify_time(
            hist_1m, target_sess, cum_rvol_end, min_rvol, min_slot_min=open_end
        )
    else:
        qualify_min = open_end
        qualify_time = _fmt_min(open_end)

    # Dalton Opening Type Classification
    opening_type = classify_dalton_opening_type(
        day_5m, orb_min, prev_vah, prev_val, orb_high, orb_low, orb_open, orb_close
    )

    # Initial Directional Bias (Dynamic in hybrid/profile/quant; fixed 1st-candle in classic; LONG premium for option strikes)
    if is_opt_strike:
        side = "LONG"
    elif (not is_session_surge) and (not is_doji_open):
        if is_doji:
            return {
                "symbol": symbol, "sector": sector, "session": target_sess, "qualified": False,
                "reject_reason": "Opening candle Doji",
                "rvol": rvol, "open_rvol": open_rvol, "cum_rvol": cum_rvol,
                "daily_atr_pct": round(daily_atr_pct, 2), "ltp": ltp, "vwap": vwap_now, "day_chg_pct": day_chg_pct,
                "turnover_cr": turnover_cr,
            }
        side = "LONG" if orb_close > orb_open else "SHORT"
        # Macro Alignment Fix (kills ZYDUSLIFE +1.43% above VWAP wrongly locked to BUY PE!)
        if strat != "classic":
            orb_last_5m = [b for b in day_5m if int(b["min_close"]) <= open_end]
            orb_vwap = float(orb_last_5m[-1]["vwap"]) if orb_last_5m else orb_close
            if side == "SHORT" and orb_close > prev_close and orb_close > orb_vwap:
                side = "LONG"
            elif side == "LONG" and orb_close < prev_close and orb_close < orb_vwap:
                side = "SHORT"
    else:
        # Strictly causal direction ONLY from bars AT OR AFTER qualify_min (ZERO retroactive lookback!)
        side = None
        up_trig = round_tick(orb_high + TICK_SIZE, 1)
        dn_trig = round_tick(orb_low - TICK_SIZE, -1)
        for pb in post_bars:
            if int(pb["min_close"]) < qualify_min:
                continue
            if int(pb["min_close"]) > eff_entry_cutoff:
                break
            if float(pb["h"]) >= up_trig and float(pb["c"]) > float(pb["vwap"]) and float(pb["c"]) > orb_high:
                side = "LONG"
                break
            if float(pb["l"]) <= dn_trig and float(pb["c"]) < float(pb["vwap"]) and float(pb["c"]) < orb_low:
                side = "SHORT"
                break
        if side is None:
            if ltp > vwap_now and ltp >= orb_open:
                side = "LONG"
            elif ltp < vwap_now and ltp <= orb_open:
                side = "SHORT"
            else:
                side = "LONG" if ltp >= prev_close else "SHORT"

    # Determine Playbook Mode: Coiled ORB vs Extended Opening Drive (Wait for VWAP Flag/Retest!)
    orb_atr_ratio = orb_range / max(daily_atr14, EPS) if daily_atr14 > 0.0 else 0.50
    opt_wide_orb = is_opt_strike and (orb_low > 0.0) and ((orb_range / max(orb_low, EPS)) > 0.22)
    is_extended_open = (strat in ("hybrid", "profile")) and ((orb_atr_ratio > 0.85) or opt_wide_orb)

    # Crabel Statistical Stretch Buffer (Model A & Hybrid — replaces blind 1-tick poke!)
    stretch_buf = round_tick(min(crabel_stretch * 0.25, daily_atr14 * 0.12), 1) if strat in ("quant", "hybrid") else TICK_SIZE
    stretch_buf = max(stretch_buf, TICK_SIZE)

    def _calc_trigger(for_side: str) -> float:
        return round_tick(orb_high + stretch_buf, 1) if for_side == "LONG" else round_tick(orb_low - stretch_buf, -1)

    sgn = 1 if side == "LONG" else -1
    entry_trigger = _calc_trigger(side)
    spot_sl, tgt_1_legacy, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
        entry_trigger, daily_atr14, side, sl_mode, orb_high, orb_low, strategy=strat
    )

    atr_5m_series = compute_wilder_atr(
        [b["h"] for b in day_5m], [b["l"] for b in day_5m], [b["c"] for b in day_5m], period=14
    )
    atr_5m_by_open = {b["min_open"]: a for b, a in zip(day_5m, atr_5m_series)}

    def _compute_3stage_targets(epx: float, rdist: float, for_side: str):
        """P7.1 3-Stage Hybrid Exit Ladder: T1 (+1.2R 50% + BE), T2 (+2.2R 30%), Runner 20% Chandelier."""
        if strat == "classic":
            t1_p = round_tick(epx + 2.0 * rdist, 1) if for_side == "LONG" else round_tick(epx - 2.0 * rdist, -1)
            t2_p = round_tick(epx + 3.0 * rdist, 1) if for_side == "LONG" else round_tick(epx - 3.0 * rdist, -1)
            return t1_p, t2_p
        if for_side == "LONG":
            return round_tick(epx + 1.2 * rdist, 1), round_tick(epx + 2.2 * rdist, 1)
        return round_tick(epx - 1.2 * rdist, -1), round_tick(epx - 2.2 * rdist, -1)

    tgt_1, tgt_2 = _compute_3stage_targets(entry_trigger, risk_dist, side)
    turnover_cr = round(sum(float(xb["c"]) * float(xb["v"] or 0.0) for xb in day_5m) / 1e7, 2)

    state = "PENDING"
    entry_time = ""
    entry_min = 0
    entry_px = entry_trigger
    active_sl = spot_sl
    sl_stage = "INIT"
    t1_booked = False
    t2_booked = False
    peak_r = 0.0
    mae_r = 0.0
    mfe_r = 0.0
    best_fav_px = entry_trigger
    chandelier_sl = spot_sl
    premature_be_flag = False
    flip_count = 0
    exit_time = ""
    exit_px = 0.0
    exit_reason = ""
    realized_r = 0.0
    prior_realized_r = 0.0
    reentry_count = 0
    first_sl_time = ""
    first_sl_px = 0.0
    reentry_watching = False
    trap_flipped = False
    vwap_break_streak = 0
    pullback_seen = False
    pullback_seen_min = 0
    pullback_swing = 0.0
    pullback_time = ""
    pullback_px = 0.0
    latest_ema20_15m = 0.0
    frozen_audit_bar = None
    frozen_audit_win = None

    if is_extended_open:
        playbook = "WAIT VWAP FLAG"
    elif is_session_surge:
        playbook = "SESSION SURGE"
    elif is_doji_open:
        playbook = "DOJI ORB BREAK"
    elif strat == "quant":
        playbook = "CRABEL-ER ORB"
    elif strat == "profile":
        playbook = "IB / CPR ORB"
    elif strat == "classic":
        playbook = "CLASSIC ORB"
    else:
        playbook = "COILED ORB"

    eff_cutoff_final = max(eff_entry_cutoff, PULLBACK_CUTOFF_MIN) if is_extended_open else eff_entry_cutoff

    for idx_pb, b in enumerate(post_bars):
        m_close = int(b["min_close"])
        m_open = int(b["min_open"])
        bo, bh, bl, bc, bvw, bv = float(b["o"]), float(b["h"]), float(b["l"]), float(b["c"]), float(b["vwap"]), float(b["v"] or 0.0)
        if m_close in ema20_15m_by_min:
            latest_ema20_15m = ema20_15m_by_min[m_close][1]

        causal_win = [xb for xb in day_5m if int(xb["min_close"]) <= m_close]
        k_er_now = compute_kaufman_er([float(xb["c"]) for xb in causal_win], period=10)
        avwap_cur = float(avwap_by_min.get(m_close) or 0.0)
        slot_avg_v = float((avg_vol_by_min or {}).get(m_open) or 0.0)
        vol_mult = (bv / slot_avg_v) if slot_avg_v > 0.0 else 1.5
        # Causal Daily ATR exhaustion check BEFORE triggering a fresh entry (kills chasing 125%+ ATR moves!)
        win_day_rng = max(float(xb["h"]) for xb in causal_win) - min(float(xb["l"]) for xb in causal_win)
        pre_atr_used_pct = (win_day_rng / max(daily_atr14, EPS)) * 100.0 if daily_atr14 > 0.0 else 50.0
        atr_chase_blocked = (strat != "classic") and (pre_atr_used_pct > 105.0)

        if state == "PENDING":
            # STRICT CAUSALITY: Session Surge CANNOT enter before its actual qualify_min!
            if is_session_surge and m_close < qualify_min:
                continue

            if m_close > eff_cutoff_final:
                state = "EXPIRED"
                exit_reason = f"No confirmed setup before {_fmt_min(eff_cutoff_final)} IST"
                break

            # Kakutei-Ashi (Confirmed-Close) Rule: never trigger close-confirmed breakout entries on an unclosed partial 5m bar!
            if strat != "classic" and not b.get("is_complete", True):
                continue

            triggered = False
            fill_px = entry_trigger
            struct_anchor = 0.0

            # --------------------------------------------------------------
            # PLAYBOOK C: Mark Fisher C-Point / Indian Trap Reversal (SWIGGY Pattern!)
            # If initial side failed/stalled & price VIOLENTLY reclaims opposite ORB edge + VWAP + PrevClose
            # (Long-Only Convexity Rule: disabled on option strikes so options NEVER flip to naked short-selling!)
            # --------------------------------------------------------------
            if allow_trap_reversal and (not is_opt_strike) and strat in ("hybrid", "profile") and (not trap_flipped) and (not atr_chase_blocked) and m_close <= PULLBACK_CUTOFF_MIN:
                opp_side = "SHORT" if side == "LONG" else "LONG"
                opp_trig = _calc_trigger(opp_side)
                if opp_side == "LONG":
                    trap_ok = (bc > opp_trig and bc > bvw and bc > bo and bc > prev_close and k_er_now >= 0.35 and vol_mult >= 1.25)
                else:
                    trap_ok = (bc < opp_trig and bc < bvw and bc < bo and bc < prev_close and k_er_now >= 0.35 and vol_mult >= 1.25)
                if trap_ok:
                    side = opp_side
                    sgn = 1 if side == "LONG" else -1
                    entry_trigger = opp_trig
                    trap_flipped = True
                    flip_count += 1
                    triggered = True
                    fill_px = round_tick(bc, 0)
                    struct_anchor = bvw
                    playbook = "TRAP REVERSAL (C-PT)"

            # --------------------------------------------------------------
            # PLAYBOOK B: Extended Opening Drive -> VWAP / ORB Retest Flag Continuation
            # Strictly requires a real pullback bar BEFORE a subsequent resumption bar (m_close > pullback_seen_min)!
            # --------------------------------------------------------------
            if (not triggered) and is_extended_open and (not atr_chase_blocked):
                a5 = float(atr_5m_by_open.get(m_open) or (daily_atr14 * 0.15))
                if side == "LONG":
                    if pullback_seen and m_close > pullback_seen_min and bc > bo and bc > bvw and bc >= max(orb_mid, prev_close):
                        triggered = True
                        fill_px = round_tick(bc, 0)
                        struct_anchor = min(pullback_swing or bvw, bvw)
                        playbook = "VWAP FLAG PULLBACK"
                    elif bl <= bvw + 0.35 * a5 and bc >= bvw:
                        pullback_seen = True
                        if pullback_seen_min == 0:
                            pullback_seen_min = m_close
                        pullback_swing = min(pullback_swing, bl) if pullback_swing > 0.0 else bl
                else:
                    if pullback_seen and m_close > pullback_seen_min and bc < bo and bc < bvw and bc <= min(orb_mid, prev_close):
                        triggered = True
                        fill_px = round_tick(bc, 0)
                        struct_anchor = max(pullback_swing or bvw, bvw)
                        playbook = "VWAP FLAG PULLBACK"
                    elif bh >= bvw - 0.35 * a5 and bc <= bvw:
                        pullback_seen = True
                        if pullback_seen_min == 0:
                            pullback_seen_min = m_close
                        pullback_swing = max(pullback_swing, bh) if pullback_swing > 0.0 else bh

            # --------------------------------------------------------------
            # PLAYBOOK A: Classic ORB / Crabel-ER Quant ORB / Profile Confirmed ORB
            # --------------------------------------------------------------
            if (not triggered) and (not is_extended_open) and (not atr_chase_blocked):
                if strat == "classic":
                    triggered = (
                        (bh >= entry_trigger and bc > bvw and bc > orb_mid)
                        if side == "LONG"
                        else (bl <= entry_trigger and bc < bvw and bc < orb_mid)
                    )
                    if triggered:
                        fill_px = round_tick(max(entry_trigger, bo) if (side == "LONG" and bo > entry_trigger) else (min(entry_trigger, bo) if (side == "SHORT" and bo < entry_trigger) else entry_trigger), 0)
                else:
                    # Confirmed 5m CLOSE beyond Crabel/ORB boundary + VWAP + Macro PrevClose alignment
                    avwap_aligned = True if avwap_cur <= 0.0 else ((bc >= avwap_cur) if side == "LONG" else (bc <= avwap_cur))
                    er_ok = (k_er_now >= 0.35) if strat in ("quant", "hybrid") else (k_er_now >= 0.25)
                    # Virgin CPR wall guard
                    virgin_hit = False
                    if has_virgin_cpr and virgin_cpr_low > 0.0 and virgin_cpr_high > 0.0 and strat in ("profile", "hybrid"):
                        if side == "LONG" and bc < virgin_cpr_low and (virgin_cpr_low - bc) <= 0.25 * daily_atr14:
                            virgin_hit = True
                        elif side == "SHORT" and bc > virgin_cpr_high and (bc - virgin_cpr_high) <= 0.25 * daily_atr14:
                            virgin_hit = True

                    if side == "LONG":
                        close_break = (bc >= entry_trigger and bc > bvw and bc >= prev_close and bc > bo)
                    else:
                        close_break = (bc <= entry_trigger and bc < bvw and bc <= prev_close and bc < bo)

                    if close_break and er_ok and (not virgin_hit) and (avwap_aligned or strat == "profile"):
                        triggered = True
                        fill_px = round_tick(bc, 0)
                        struct_anchor = bvw
                        if strat == "profile" and m_close > IB_END_MIN:
                            playbook = "1HR IB EXTENSION"

            if triggered:
                entry_px = fill_px
                a5_ent = float(atr_5m_by_open.get(m_open) or (daily_atr14 * 0.14))
                # P7.2 Spot-Structure SL + 0.25x 5m-ATR anti-wick buffer
                buf_anchor = (
                    (struct_anchor - 0.25 * a5_ent) if (struct_anchor > 0.0 and side == "LONG")
                    else ((struct_anchor + 0.25 * a5_ent) if (struct_anchor > 0.0 and side == "SHORT") else 0.0)
                )
                spot_sl, _, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
                    entry_px, daily_atr14, side, sl_mode, orb_high, orb_low,
                    structural_anchor=buf_anchor, strategy=strat
                )
                tgt_1, tgt_2 = _compute_3stage_targets(entry_px, risk_dist, side)
                active_sl = spot_sl
                chandelier_sl = spot_sl
                best_fav_px = entry_px
                sl_stage = "INIT"
                t1_booked = False
                t2_booked = False
                mae_r = 0.0
                mfe_r = 0.0
                entry_time = b["ts_lbl"]
                entry_min = m_close
                vwap_break_streak = 0
                state = "ACTIVE"

                # Conservative same-bar adverse check (only for classic intrabar fill; close-based enters at close)
                if strat == "classic":
                    same_bar_sl = (bl <= active_sl and bc < entry_px) if side == "LONG" else (bh >= active_sl and bc > entry_px)
                    if same_bar_sl:
                        prior_realized_r = round(prior_realized_r - 1.0, 2)
                        realized_r = prior_realized_r
                        exit_time = b["ts_lbl"]
                        exit_px = active_sl
                        exit_reason = f"SL hit ({active_sl:.2f})"
                        frozen_audit_bar, frozen_audit_win = b, causal_win
                        if reentry_count < max_reentries and m_close < entry_cutoff_min:
                            first_sl_time, first_sl_px = exit_time, exit_px
                            state = "WAIT_REENTRY"
                            continue
                        state = "SL_HIT"
                        break

        elif state == "WAIT_REENTRY":
            if m_close > entry_cutoff_min:
                state = "SL_HIT"
                exit_time = first_sl_time
                exit_px = first_sl_px
                realized_r = prior_realized_r
                exit_reason = f"SL hit ({first_sl_px:.2f}) · No reclaim before {_fmt_min(entry_cutoff_min)}"
                break
            reclaimed = (
                (bc >= entry_trigger and bc > bvw and bc > bo and k_er_now >= 0.35)
                if side == "LONG"
                else (bc <= entry_trigger and bc < bvw and bc < bo and k_er_now >= 0.35)
            )
            if reclaimed:
                reentry_count += 1
                entry_px = round_tick(bc, 0)
                a5_re = float(atr_5m_by_open.get(m_open) or (daily_atr14 * 0.14))
                buf_re = (bvw - 0.25 * a5_re) if side == "LONG" else (bvw + 0.25 * a5_re)
                spot_sl, _, risk_dist, risk_pct, sl_basis = compute_exact_sl_and_targets(
                    entry_px, daily_atr14, side, sl_mode, orb_high, orb_low, structural_anchor=buf_re, strategy=strat
                )
                tgt_1, tgt_2 = _compute_3stage_targets(entry_px, risk_dist, side)
                active_sl = spot_sl
                chandelier_sl = spot_sl
                best_fav_px = entry_px
                sl_stage = "INIT"
                t1_booked = False
                t2_booked = False
                peak_r = 0.0
                mae_r = 0.0
                mfe_r = 0.0
                vwap_break_streak = 0
                entry_time = b["ts_lbl"]
                entry_min = m_close
                exit_time = ""
                exit_px = 0.0
                exit_reason = ""
                frozen_audit_bar = None
                frozen_audit_win = None
                playbook = "RE-ENTRY (2ND)"
                state = "ACTIVE"

        elif state in ("ACTIVE", "IN_TREND"):
            # Track exact MAE & MFE (P7.5)
            adv_px_bar = bl if side == "LONG" else bh
            fav_px_bar = bh if side == "LONG" else bl
            bar_adv_r = max(0.0, ((entry_px - adv_px_bar) * sgn) / max(risk_dist, EPS))
            bar_fav_r = ((fav_px_bar - entry_px) * sgn) / max(risk_dist, EPS)
            if bar_adv_r > mae_r:
                mae_r = bar_adv_r

            # 1. CONSERVATIVE SL CHECK FIRST
            sl_hit = (bl <= active_sl) if side == "LONG" else (bh >= active_sl)
            if sl_hit:
                exit_time = b["ts_lbl"]
                exit_px = active_sl
                frozen_audit_bar, frozen_audit_win = b, causal_win
                rem_r = ((active_sl - entry_px) * sgn) / max(risk_dist, EPS)
                if t2_booked and strat != "classic":
                    realized_r = round(prior_realized_r + 0.50 * 1.2 + 0.30 * 2.2 + 0.20 * rem_r, 2)
                    state = "TRAIL_EXIT"
                    exit_reason = f"50%@1.2R + 30%@2.2R + 20%@Chandelier ({active_sl:.2f})"
                elif t1_booked:
                    t1_mult = 2.0 if strat == "classic" else 1.2
                    realized_r = round(prior_realized_r + 0.50 * t1_mult + 0.50 * rem_r, 2)
                    state = "TRAIL_EXIT"
                    exit_reason = f"50% @ +{t1_mult:.1f}R + 50% @ {sl_stage} ({active_sl:.2f})"
                elif sl_stage != "INIT":
                    realized_r = round(prior_realized_r + rem_r, 2)
                    state = "TRAIL_EXIT"
                    exit_reason = f"Protected {sl_stage} hit ({active_sl:.2f}, Peak +{peak_r:.1f}R)"
                else:
                    prior_realized_r = round(prior_realized_r - 1.0, 2)
                    realized_r = prior_realized_r
                    if reentry_count < max_reentries and m_close < entry_cutoff_min:
                        first_sl_time, first_sl_px = exit_time, exit_px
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

            # 2. Update favorable peak / MFE & Chandelier ATR trail (P7.3 & P7.5)
            if bar_fav_r > peak_r:
                peak_r = bar_fav_r
            if bar_fav_r > mfe_r:
                mfe_r = bar_fav_r
            best_fav_px = max(best_fav_px, fav_px_bar) if side == "LONG" else min(best_fav_px, fav_px_bar)
            a5_cur = float(atr_5m_by_open.get(m_open) or (daily_atr14 * 0.14))
            k_chand = 1.2 if (peak_r >= 2.5 or m_close >= MIDDAY_CHOP_END_MIN) else 1.8
            raw_chand = (best_fav_px - k_chand * a5_cur) if side == "LONG" else (best_fav_px + k_chand * a5_cur)
            chandelier_sl = (
                max(chandelier_sl, round_tick(raw_chand, -1))
                if side == "LONG"
                else min(chandelier_sl, round_tick(raw_chand, 1))
            )

            # Track consecutive closes against VWAP (Option-Buyer Theta/Stall Protection!)
            against_vwap = (bc < bvw) if side == "LONG" else (bc > bvw)
            vwap_break_streak = (vwap_break_streak + 1) if against_vwap else 0

            # 2b. P2.1 HARD TIME STOP / VWAP STALL EXIT
            if (
                strat in ("hybrid", "profile")
                and ex_style == "options"
                and time_stop_min > 0
                and (not t1_booked)
                and entry_min > 0
                and (m_close - entry_min) >= time_stop_min
                and peak_r < 0.65
                and vwap_break_streak >= 2
            ):
                exit_time = b["ts_lbl"]
                exit_px = bc
                frozen_audit_bar, frozen_audit_win = b, causal_win
                cur_r = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                realized_r = round(prior_realized_r + cur_r, 2)
                state = "TIME_VWAP_EXIT"
                exit_reason = f"Time/VWAP Stop ({m_close - entry_min}m flat, 2x VWAP break)"
                break

            if ex_style == "options":
                if strat == "classic":
                    if (not t1_booked) and peak_r >= 2.0:
                        t1_booked = True
                        active_sl = max(active_sl, entry_px) if side == "LONG" else min(active_sl, entry_px)
                        sl_stage = "BE LOCK (0R)"
                else:
                    # P7.1 + P7.4: Anti-Premature BE — book 50% at T1 (+1.2R) THEN lock BE; 30% at T2 (+2.2R); trail 20% via Chandelier!
                    if (not t1_booked) and peak_r >= 1.2:
                        t1_booked = True
                        active_sl = max(active_sl, entry_px) if side == "LONG" else min(active_sl, entry_px)
                        sl_stage = "T1 50% + BE"
                    if t1_booked and (not t2_booked) and peak_r >= 2.2:
                        t2_booked = True
                        sl_stage = "T2 30% + CHAND"
                    if t1_booked:
                        # Ratchet active_sl monotonically with Chandelier ATR once above BE
                        if side == "LONG" and chandelier_sl > active_sl:
                            active_sl = chandelier_sl
                            sl_stage = "CHANDELIER"
                        elif side == "SHORT" and chandelier_sl < active_sl:
                            active_sl = chandelier_sl
                            sl_stage = "CHANDELIER"

                if t1_booked and m_close in ema20_15m_by_min:
                    c15, e20_15 = ema20_15m_by_min[m_close]
                    ema_broke = (c15 < e20_15) if side == "LONG" else (c15 > e20_15)
                    if ema_broke:
                        exit_time = b["ts_lbl"]
                        exit_px = bc
                        frozen_audit_bar, frozen_audit_win = b, causal_win
                        rem_r = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                        if t2_booked and strat != "classic":
                            realized_r = round(prior_realized_r + 0.50 * 1.2 + 0.30 * 2.2 + 0.20 * rem_r, 2)
                            exit_reason = f"50%@1.2R + 30%@2.2R + 20% 15mEMA ({e20_15:.2f})"
                        else:
                            t1_m = 2.0 if strat == "classic" else 1.2
                            realized_r = round(prior_realized_r + 0.50 * t1_m + 0.50 * rem_r, 2)
                            exit_reason = f"50% @ +{t1_m:.1f}R + 50% 15m EMA20 exit ({e20_15:.2f})"
                        state = "TRAIL_EXIT"
                        break
            else:
                if peak_r >= 1.2 and sl_stage == "INIT":
                    active_sl = entry_px
                    sl_stage = "BE LOCK (0R)"
                if peak_r >= 1.8:
                    if side == "LONG" and chandelier_sl > active_sl:
                        active_sl = chandelier_sl
                        sl_stage = "CHANDELIER"
                    elif side == "SHORT" and chandelier_sl < active_sl:
                        active_sl = chandelier_sl
                        sl_stage = "CHANDELIER"

            # 3. Mandatory Intraday Square-Off
            if m_close >= eod_min:
                exit_time = b["ts_lbl"]
                exit_px = bc
                frozen_audit_bar, frozen_audit_win = b, causal_win
                end_r = ((bc - entry_px) * sgn) / max(risk_dist, EPS)
                if t2_booked and strat != "classic":
                    leg_r = 0.50 * 1.2 + 0.30 * 2.2 + 0.20 * end_r
                elif t1_booked:
                    t1_m = 2.0 if strat == "classic" else 1.2
                    leg_r = 0.50 * t1_m + 0.50 * end_r
                else:
                    leg_r = end_r
                realized_r = round(prior_realized_r + leg_r, 2)
                state = "EOD_EXIT"
                exit_reason = f"Intraday EOD Square-Off @ {b['ts_lbl']} IST"
                break

            # 4. SMB 2nd-Chance Pullback detection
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
                    playbook = "2ND-CHANCE PULLBACK"

            if (-0.35 <= cur_r_now <= 0.55) and (not t1_booked):
                state = "ACTIVE"
            elif pullback_time == b["ts_lbl"]:
                state = "ACTIVE"
            else:
                state = "IN_TREND"

    if state == "WAIT_REENTRY":
        reentry_watching = True
        state = "SL_HIT"
        exit_time = first_sl_time
        exit_px = first_sl_px
        realized_r = prior_realized_r
        exit_reason = f"SL hit ({first_sl_px:.2f}) · Watching 1x Re-Entry till {_fmt_min(entry_cutoff_min)}"

    # ------------------------------------------------------------------
    # SCOPED 4-PILLAR GLOBAL HEALTH AUDIT (FROZEN AT EXIT ON CLOSED TRADES!)
    # ------------------------------------------------------------------
    is_closed = state in ("TRAIL_EXIT", "EOD_EXIT", "TIME_VWAP_EXIT", "SL_HIT", "STALL_EXIT_10AM")
    audit_scope = "FROZEN" if is_closed else ("PRE_TRADE" if state == "PENDING" else ("EXPIRED" if state == "EXPIRED" else "LIVE"))

    if is_closed and frozen_audit_bar is not None and frozen_audit_win:
        eval_b = frozen_audit_bar
        eval_win = frozen_audit_win
    else:
        eval_b = day_5m[-1]
        eval_win = day_5m

    if int(eval_b["min_close"]) >= min(audit_start_min, open_end) and state != "EXPIRED":
        av_eval = float(avwap_by_min.get(int(eval_b["min_close"])) or 0.0)
        audit_res = evaluate_global_4pillar_health(
            eval_win, eval_b, side,
            is_pending=(state == "PENDING"),
            daily_atr14=daily_atr14, prev_close=prev_close,
            prev_high=prev_high, prev_low=prev_low,
            noise_20=noise_20, is_nr7=is_nr7,
            is_narrow_cpr=is_narrow_cpr, is_wide_cpr=is_wide_cpr,
            has_virgin_cpr=has_virgin_cpr, virgin_cpr_low=virgin_cpr_low, virgin_cpr_high=virgin_cpr_high,
            avwap_now=av_eval, avg_vol_by_min=avg_vol_by_min,
            nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx,
            regime_ctx=regime_ctx, fail_limit=audit_fail_limit,
        )
    else:
        audit_res = {
            "evaluated": False, "time": "", "score": 0,
            "failed_count": None, "passed_count": None,
            "failed_items": [], "passed_items": [], "checks": [],
            "verdict": "EXPIRED (NO TRIGGER)" if state == "EXPIRED" else f"WAITING {_fmt_min(audit_start_min)} IST",
            "stall_risk": False, "kaufman_er": 0.0, "rrs": 0.0, "pos_range_pct": 0.0,
        }

    # Honest NET unrealized / realized R
    cur_leg_r = round(((ltp - entry_px) * sgn) / max(risk_dist, EPS), 2) if state in ("ACTIVE", "IN_TREND") else 0.0
    cur_move_pct = round(((ltp - entry_px) * sgn / max(entry_px, EPS)) * 100.0, 2) if entry_time else 0.0
    if state in ("ACTIVE", "IN_TREND"):
        if t2_booked and strat != "classic":
            leg_blended = 0.50 * 1.2 + 0.30 * 2.2 + 0.20 * cur_leg_r
        elif t1_booked:
            t1_m = 2.0 if strat == "classic" else 1.2
            leg_blended = 0.50 * t1_m + 0.50 * cur_leg_r
        else:
            leg_blended = cur_leg_r
        blended_open_r = round(prior_realized_r + leg_blended, 2)
    else:
        blended_open_r = round(realized_r, 2)

    # P5 + P8.4: Exact ITM-1 (0.60-0.70Δ) Option Strike + DTE<=5 Roll + Debit Spread + Regime-Scaled 1R Sizing
    strike_info = None
    qty_label = ""
    risk_inr = 0
    reg_size_mult = float((regime_ctx or {}).get("regime_size_mult") or 1.0)
    eff_risk_pct = round(float(risk_pct_cap or 1.0) * reg_size_mult, 2)
    risk_budget = max(0.0, float(capital or 0.0) * (eff_risk_pct / 100.0))
    actual_cap_risk_pct = eff_risk_pct
    high_iv_mode = (daily_atr_pct >= 3.6) or (gap_atr >= 0.55)
    if is_opt_strike:
        strike_info = dict(option_strike_meta.get("preset_strike_info") or {})
        _u_atr_p = float(option_strike_meta.get("underlying_atr_pct") or 0.0)
        _opt_high_iv = ((_u_atr_p >= 1.8) if _u_atr_p > 0.0 else False) or (gap_atr >= 0.55)
        if _opt_high_iv and strike_info.get("debit_spread_contract"):
            strike_info["use_debit_spread"] = True
        lot_sz = int(strike_info.get("lot_size") or option_strike_meta.get("lot_size") or 0)
        if lot_sz > 0:
            per_lot_risk = max(1.0, risk_dist * lot_sz)
            lots = max(1, int(risk_budget // per_lot_risk)) if risk_budget > 0 else 1
            risk_inr = int(round(lots * per_lot_risk))
            actual_cap_risk_pct = round((risk_inr / max(float(capital or 1.0), EPS)) * 100.0, 2)
            qty_label = f"{lots} Lot ({lots * lot_sz} qty) · ~Rs.{risk_inr:,} ({actual_cap_risk_pct:.2f}%)"
    elif mode in ("STOCK_FNO", "INDEX_OPTIONS") and target_meta:
        strike_info = select_atm_option_strike(
            target_meta, side, entry_px,
            prefer_itm1=(strat != "classic"),
            ref_sess=target_sess,
            target_1_px=tgt_1,
            high_iv_mode=high_iv_mode,
            expiry_choice=expiry_choice,
        )
        if strike_info and strike_info["lot_size"] > 0:
            per_lot_risk = max(1.0, risk_dist * strike_info["est_delta"] * strike_info["lot_size"])
            lots = max(1, int(risk_budget // per_lot_risk)) if risk_budget > 0 else 1
            risk_inr = int(round(lots * per_lot_risk))
            actual_cap_risk_pct = round((risk_inr / max(float(capital or 1.0), EPS)) * 100.0, 2)
            qty_label = f"{lots} Lot ({lots * strike_info['lot_size']} qty) · ~Rs.{risk_inr:,} ({actual_cap_risk_pct:.2f}%)"
    else:
        shares = max(1, int(risk_budget // max(risk_dist, EPS))) if risk_budget > 0 else 1
        risk_inr = int(round(shares * risk_dist))
        actual_cap_risk_pct = round((risk_inr / max(float(capital or 1.0), EPS)) * 100.0, 2)
        qty_label = f"{shares} sh · ~Rs.{risk_inr:,} ({actual_cap_risk_pct:.2f}%)"

    # ------------------------------------------------------------------
    # SYSTEM 7 v3 — COMPLETE 10-PILLAR × 5-SOLUTION (50-POINT) SCORECARD
    # ------------------------------------------------------------------
    av_eval = float(avwap_by_min.get(int(eval_b["min_close"])) or 0.0)
    a5_eval = float(atr_5m_by_open.get(int(eval_b["min_open"])) or (daily_atr14 * 0.14))
    day_1m_eval = [x for x in day_1m if int(x["min"]) < int(eval_b["min_close"])]
    opt_dir_side = ("LONG" if str(option_strike_meta.get("opt_type") or "CE") == "CE" else "SHORT") if is_opt_strike else ""
    u_atr_pct = float(option_strike_meta.get("underlying_atr_pct") or 0.0) if is_opt_strike else 0.0
    scorecard_9p = evaluate_9pillar_scorecard(
        eval_win, eval_b, side,
        symbol=symbol, sector=sector, mode=mode, strategy=strat, state=state, playbook=playbook,
        rvol=rvol, min_rvol=min_rvol, daily_atr14=daily_atr14, daily_atr_pct=daily_atr_pct, min_atr_pct=min_atr_pct,
        prev_close=prev_close, prev_high=prev_high, prev_low=prev_low,
        orb_high=orb_high, orb_low=orb_low, orb_open=orb_open, orb_close=orb_close, orb_range=orb_range,
        entry_px=entry_px, entry_min=entry_min, spot_sl=active_sl, initial_sl=spot_sl,
        target_1=tgt_1, target_2=tgt_2, risk_dist=risk_dist, risk_pct=risk_pct,
        sl_stage=sl_stage, sl_basis=sl_basis, t1_booked=t1_booked,
        peak_r=peak_r, mae_r=mae_r, mfe_r=mfe_r, chandelier_sl=chandelier_sl,
        premature_be_flag=premature_be_flag, atr_5m_now=a5_eval,
        noise_20=noise_20, is_nr7=is_nr7, is_narrow_cpr=is_narrow_cpr, is_wide_cpr=is_wide_cpr,
        has_virgin_cpr=has_virgin_cpr, virgin_cpr_low=virgin_cpr_low, virgin_cpr_high=virgin_cpr_high,
        avwap_now=av_eval, avg_vol_by_min=avg_vol_by_min,
        nifty_sess_ctx=nifty_sess_ctx, deriv_ctx=deriv_ctx, regime_ctx=regime_ctx,
        strike_info=strike_info, opt_quote=opt_quote,
        is_extended_open=is_extended_open, trap_flipped=trap_flipped, flip_count=flip_count,
        hist_days_rvol=hist_days, time_stop_min=time_stop_min,
        risk_pct_actual=actual_cap_risk_pct, min_pillar_score=min_pillar_score, friction_pct=friction_pct,
        day_1m_causal=day_1m_eval,
        is_option_contract=is_opt_strike,
        opt_directional_side=opt_dir_side,
        underlying_atr_pct=u_atr_pct,
        underlying_eval=underlying_eval,
    )

    # Composite Institutional Quality Score (powered directly by 10-Pillar 50-Point Scorecard!)
    rvol_capped = min(rvol, 8.0) / 8.0 * 20.0
    p10_part = (float(scorecard_9p["total_50"]) / 50.0) * 65.0
    all10_bonus = 15.0 if scorecard_9p["all_10_good"] else 0.0
    inst_rank_score = round(rvol_capped + p10_part + all10_bonus, 1)

    if is_opt_strike:
        action_label = "BUY CE" if str(option_strike_meta.get("opt_type") or "CE") == "CE" else "BUY PE"
    else:
        action_label = (
            ("BUY CASH" if side == "LONG" else "SELL CASH")
            if mode == "CASH_EQUITY"
            else ("BUY CE" if side == "LONG" else "BUY PE")
        )

    # Clear, honest pending-setup diagnostics so UI never prints confusing "Buy-Close @ 3053" when LTP is 3055 or below SL!
    day_rng_final = max(float(xb["h"]) for xb in day_5m) - min(float(xb["l"]) for xb in day_5m)
    atr_used_final = round((day_rng_final / max(daily_atr14, EPS)) * 100.0, 1) if daily_atr14 > 0.0 else 0.0
    sl_breached_pending = (state == "PENDING") and (active_sl > 0.0) and ((ltp <= active_sl) if side == "LONG" else (ltp >= active_sl))
    avwap_last = float(avwap_by_min.get(int(day_5m[-1]["min_close"])) or 0.0)
    pending_gate_note = ""
    if state == "PENDING":
        past_trig = (ltp >= entry_trigger) if side == "LONG" else (ltp <= entry_trigger)
        if sl_breached_pending:
            pending_gate_note = f"LTP breached Init SL ({active_sl:.2f})"
        elif atr_used_final > 105.0:
            pending_gate_note = f"Blocked: ATR {atr_used_final:.0f}% Exhausted"
        elif is_extended_open:
            pending_gate_note = "Extended Drive · Wait VWAP Pullback"
        elif past_trig:
            gates = []
            if (side == "LONG" and ltp < prev_close) or (side == "SHORT" and ltp > prev_close):
                gates.append("PrevClose")
            if avwap_last > 0.0 and ((side == "LONG" and ltp < avwap_last) or (side == "SHORT" and ltp > avwap_last)):
                gates.append("AVWAP")
            if (side == "LONG" and ltp <= vwap_now) or (side == "SHORT" and ltp >= vwap_now):
                gates.append("VWAP")
            pending_gate_note = f"Wait 5m Close ({'/'.join(gates) if gates else 'Confirm'})"

    return {
        "symbol": symbol,
        "sector": sector,
        "session": target_sess,
        "qualified": True,
        "atr_used_pct": atr_used_final,
        "sl_breached_pending": sl_breached_pending,
        "pending_gate_note": pending_gate_note,
        "strategy": strat,
        "mode": mode,
        "side": side,
        "action_label": action_label,
        "playbook": playbook,
        "setup_kind": playbook,
        "status": state,
        "rvol": rvol,
        "open_rvol": open_rvol,
        "cum_rvol": cum_rvol,
        "rvol_source": rvol_source,
        "turnover_cr": turnover_cr,
        "is_session_surge": is_session_surge,
        "trap_flipped": trap_flipped,
        "flip_count": flip_count,
        "is_extended_open": is_extended_open,
        "opening_type": opening_type,
        "noise_20": noise_20,
        "is_nr7": is_nr7,
        "is_idnr4": is_idnr4,
        "is_narrow_cpr": is_narrow_cpr,
        "is_wide_cpr": is_wide_cpr,
        "has_virgin_cpr": has_virgin_cpr,
        "crabel_stretch": crabel_stretch,
        "kaufman_er": float(audit_res.get("kaufman_er") or 0.0),
        "rrs": float(audit_res.get("rrs") or 0.0),
        "inst_rank_score": inst_rank_score,
        "today_open_vol": int(today_open_vol),
        "today_cum_vol": int(today_cum_vol),
        "hist_days_rvol": hist_days,
        "daily_atr14": round(daily_atr14, 2),
        "daily_atr_pct": round(daily_atr_pct, 2),
        "orb_min": orb_min,
        "orb_high": round(orb_high, 2),
        "orb_low": round(orb_low, 2),
        "qualify_time": qualify_time,
        "qualify_min": qualify_min,
        "entry_trigger": entry_trigger,
        "entry_time": entry_time,
        "entry_px": round(entry_px, 2),
        "pullback_time": pullback_time,
        "pullback_px": round(pullback_px, 2),
        "spot_sl": round(active_sl, 2),
        "initial_sl": round(spot_sl, 2),
        "chandelier_sl": round(chandelier_sl, 2),
        "sl_stage": sl_stage,
        "sl_basis": sl_basis,
        "risk_dist": round(risk_dist, 2),
        "risk_pct": risk_pct,
        "risk_pct_eff": eff_risk_pct,
        "actual_cap_risk_pct": actual_cap_risk_pct,
        "target_1": round(tgt_1, 2),
        "target_2": round(tgt_2, 2),
        "t1_booked": t1_booked,
        "t2_booked": t2_booked,
        "trail_ema20_15m": round(latest_ema20_15m, 2),
        "eod_time": f"{_fmt_min(eod_min)} IST",
        "exit_style": ex_style,
        "ltp": round(ltp, 2),
        "vwap": round(vwap_now, 2),
        "avwap": round(float(avwap_by_min.get(int(day_5m[-1]["min_close"])) or 0.0), 2),
        "day_chg_pct": day_chg_pct,
        "peak_r": round(peak_r, 2),
        "mae_r": round(mae_r, 2),
        "mfe_r": round(mfe_r, 2),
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
        "opt_quote": opt_quote,
        "qty_label": qty_label,
        "risk_inr": risk_inr,
        "audit_scope": audit_scope,
        "audit_evaluated": audit_res["evaluated"],
        "audit_time": audit_res["time"],
        "audit_score": int(audit_res.get("score") or 0),
        "audit_failed_count": audit_res["failed_count"],
        "audit_passed_count": audit_res["passed_count"],
        "audit_failed_items": audit_res["failed_items"],
        "audit_passed_items": audit_res["passed_items"],
        "audit_checks": audit_res["checks"],
        "audit_verdict": audit_res["verdict"],
        "audit_stall_risk": audit_res["stall_risk"],
        # System 7 v3 — 10-Pillar × 5-Solution (50-Point) Scorecard
        "scorecard_10p": scorecard_9p,
        "scorecard_9p": scorecard_9p,
        "pillar_total_50": scorecard_9p["total_50"],
        "pillar_total_45": scorecard_9p["total_45"],
        "pillars_good_10": scorecard_9p["pillars_good"],
        "pillars_good_9": scorecard_9p["pillars_good"],
        "min_pillar_score": scorecard_9p["min_pillar_score"],
        "all_10_pillars_good": scorecard_9p["all_10_good"],
        "all_9_pillars_good": scorecard_9p["all_10_good"],
        "pillar_compact": scorecard_9p["compact"],
        "pillar_verdict": scorecard_9p["verdict"],
        # Index Option Strike Metadata (populated when evaluating individual ±5 strikes)
        "is_option_strike": is_opt_strike,
        "underlying_symbol": str(option_strike_meta.get("underlying_symbol") or "") if is_opt_strike else "",
        "underlying_spot": float(option_strike_meta.get("underlying_spot") or 0.0) if is_opt_strike else 0.0,
        "strike": float(option_strike_meta.get("strike") or 0.0) if is_opt_strike else 0.0,
        "opt_type": str(option_strike_meta.get("opt_type") or "") if is_opt_strike else "",
        "strike_offset": int(option_strike_meta.get("strike_offset") or 0) if is_opt_strike else 0,
        "moneyness": str(option_strike_meta.get("moneyness") or "") if is_opt_strike else "",
        "expiry": str((option_strike_meta or {}).get("expiry") or ((strike_info or {}).get("expiry") or "")),
        "expiry_label": str((option_strike_meta or {}).get("expiry_label") or ""),
    }


def select_top_stocks_in_play(results, top_n: int = DEFAULT_TOP_N, rvol_mode: str = DEFAULT_RVOL_MODE,
                              strategy: str = DEFAULT_STRATEGY, regime_ctx=None,
                              min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE, only_all_9: bool = False):
    """
    Institutional Top-N Selection powered by the 10-Pillar × 5-Solution Engine:
      - In 'classic' mode: pure Dual RVOL 60/40 blend (backward compatible).
      - In 'hybrid'/'quant'/'profile': Applies Portfolio Pillar-8 (Max-1-Per-Sector, Heat <=3%,
        Top-3 Sniper Cap) and promotes stocks GOOD across ALL 10 PILLARS (10/10, every pillar >= 4/5)
        strictly to the top!
    """
    quals = [r for r in (results or []) if r and r.get("qualified")]
    n = max(1, int(top_n or DEFAULT_TOP_N))
    rmode = (rvol_mode or DEFAULT_RVOL_MODE).lower()
    strat = (strategy or DEFAULT_STRATEGY).lower()

    if strat != "classic":
        quals = apply_portfolio_pillar8_and_rank(quals, regime_ctx=regime_ctx, min_pillar_score=min_pillar_score)
        if only_all_9:
            quals = [r for r in quals if r.get("all_10_pillars_good")]
        return quals[:n]

    def _rank_key(x):
        return (float(x.get("rvol") or 0.0), float(x.get("cum_rvol") or 0.0))

    if rmode == "open":
        quals.sort(key=lambda x: (_rank_key(x), float(x.get("open_rvol") or 0.0)), reverse=True)
        return quals[:n]
    if rmode == "session":
        quals.sort(key=lambda x: (_rank_key(x), float(x.get("cum_rvol") or 0.0)), reverse=True)
        return quals[:n]

    open_quota = max(1, int(math.ceil(n * 0.60)))
    by_open = sorted(quals, key=lambda x: (0 if not x.get("is_session_surge") else 1, -_rank_key(x)[0], -float(x.get("open_rvol") or 0.0)))
    by_sess = sorted(quals, key=lambda x: (-_rank_key(x)[0], -float(x.get("cum_rvol") or 0.0)))

    picked = []
    seen = set()
    for r in by_open:
        if len(picked) >= open_quota:
            break
        if r["symbol"] not in seen:
            seen.add(r["symbol"])
            picked.append(r)
    for r in by_sess:
        if len(picked) >= n:
            break
        if r["symbol"] not in seen:
            seen.add(r["symbol"])
            picked.append(r)
    for r in by_open:
        if len(picked) >= n:
            break
        if r["symbol"] not in seen:
            seen.add(r["symbol"])
            picked.append(r)

    picked.sort(key=_rank_key, reverse=True)
    return picked[:n]


def _row_uid(r) -> str:
    """Stable unique key for a stock or index option strike row."""
    if not isinstance(r, dict):
        return ""
    if r.get("is_option_strike"):
        si = r.get("strike_info") or {}
        if si.get("contract"):
            return str(si["contract"])
    return str(r.get("symbol") or "")


def build_dual_top5_lists(rows, top_k: int = DEFAULT_TOP_LIST_N):
    """
    Dual Institutional Top-K Sorting Engine (default Top 5 each):
      - List 1 ('by_pillars'): Sorted strictly by Pillars Cleared out of 10 (pillars_good_10 desc),
        tie-broken by total_50 desc, min_pillar_score desc, status priority, RVOL desc -> Top K.
      - List 2 ('by_score')  : Sorted strictly by Total Score out of 50 (pillar_total_50 desc),
        tie-broken by pillars_good_10 desc, min_pillar_score desc, status priority, RVOL desc -> Top K.
      - Intersection ('both_rows' / 'both_keys'): Exact setups that made BOTH Top-K lists!
    """
    k = max(1, int(top_k or DEFAULT_TOP_LIST_N))
    valid = [r for r in (rows or []) if isinstance(r, dict) and r.get("status")]
    st_ord = {
        "ACTIVE": 0, "IN_TREND": 1, "PENDING": 2, "TRAIL_EXIT": 3, "EOD_EXIT": 4,
        "TIME_VWAP_EXIT": 5, "STALL_EXIT_10AM": 6, "SL_HIT": 7, "EXPIRED": 8,
    }

    # Deduplicate by _row_uid keeping best-scored instance if duplicates ever appear
    dedup = {}
    for r in valid:
        uid = _row_uid(r)
        if not uid:
            continue
        prev = dedup.get(uid)
        if prev is None or (
            int(r.get("pillars_good_10") or r.get("pillars_good_9") or 0),
            int(r.get("pillar_total_50") or r.get("pillar_total_45") or 0),
        ) > (
            int(prev.get("pillars_good_10") or prev.get("pillars_good_9") or 0),
            int(prev.get("pillar_total_50") or prev.get("pillar_total_45") or 0),
        ):
            dedup[uid] = r
    pool = list(dedup.values())

    by_pillars = sorted(
        pool,
        key=lambda x: (
            -int(x.get("pillars_good_10") or x.get("pillars_good_9") or 0),
            -int(x.get("pillar_total_50") or x.get("pillar_total_45") or 0),
            -int(x.get("min_pillar_score") or 0),
            st_ord.get(x.get("status"), 9),
            -float(x.get("rvol") or 0.0),
            _row_uid(x),
        ),
    )[:k]

    by_score = sorted(
        pool,
        key=lambda x: (
            -int(x.get("pillar_total_50") or x.get("pillar_total_45") or 0),
            -int(x.get("pillars_good_10") or x.get("pillars_good_9") or 0),
            -int(x.get("min_pillar_score") or 0),
            st_ord.get(x.get("status"), 9),
            -float(x.get("rvol") or 0.0),
            _row_uid(x),
        ),
    )[:k]

    rank_pillars = {_row_uid(r): i + 1 for i, r in enumerate(by_pillars)}
    rank_score = {_row_uid(r): i + 1 for i, r in enumerate(by_score)}
    both_keys = set(rank_pillars.keys()) & set(rank_score.keys())
    both_rows = [r for r in by_pillars if _row_uid(r) in both_keys]

    combined_unique = []
    seen = set()
    for r in by_pillars + by_score:
        uid = _row_uid(r)
        if uid not in seen:
            seen.add(uid)
            combined_unique.append(r)

    return {
        "top_k": k,
        "by_pillars": by_pillars,
        "by_score": by_score,
        "rank_pillars": rank_pillars,
        "rank_score": rank_score,
        "both_keys": both_keys,
        "both_rows": both_rows,
        "combined_unique": combined_unique,
    }


# ==============================================================================
# 3B. STANDARD INSTITUTIONAL OPTIONS ARCHITECTURE (PUBLISHED LITERATURE)
#     - Black-Scholes-Merton (1973): Closed-Form Option Pricing, IV & Greeks
#     - Sheldon Natenberg (Option Volatility and Pricing): Underlying Thesis,
#       Delta-Gamma Projection & Volatility Risk Premium (IV vs RV)
#     - Lawrence G. McMillan (McMillan on Options): Underlying-Anchored SL
#     - Euan Sinclair (Volatility Trading): Opening-Bell IV Crush / VRP Guard
#     - Alexander Elder (Trading for a Living): Triple Screen (Screen 1 Tide)
# ==============================================================================
NSE_RISK_FREE_RATE = 0.065


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bsm_option_price_greeks(spot: float, strike: float, t_years: float, sigma: float,
                            opt_type: str, r: float = NSE_RISK_FREE_RATE):
    """Exact Black-Scholes-Merton (1973) European option price and Greeks (Δ, Γ, Vega/1%, Theta/day)."""
    S = max(float(spot or 0.0), EPS)
    K = max(float(strike or 0.0), EPS)
    T = max(float(t_years or 0.0), 1.0 / 3650.0)
    vol = max(float(sigma or 0.15), 0.01)
    ot = str(opt_type or "CE").upper()
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * vol * vol) * T) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    df = math.exp(-r * T)
    nd1_pdf = _norm_pdf(d1)
    if ot == "CE":
        price = S * _norm_cdf(d1) - K * df * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta_yr = -(S * nd1_pdf * vol) / (2.0 * sqrt_t) - r * K * df * _norm_cdf(d2)
    else:
        price = K * df * _norm_cdf(-d2) - S * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta_yr = -(S * nd1_pdf * vol) / (2.0 * sqrt_t) + r * K * df * _norm_cdf(-d2)
    gamma = nd1_pdf / max(S * vol * sqrt_t, EPS)
    vega_1pct = (S * nd1_pdf * sqrt_t) / 100.0
    return {
        "price": max(0.0, price),
        "delta": delta,
        "abs_delta": abs(delta),
        "gamma": gamma,
        "vega": vega_1pct,
        "theta_day": theta_yr / 365.0,
    }


def bsm_implied_vol(market_price: float, spot: float, strike: float, t_years: float,
                    opt_type: str, r: float = NSE_RISK_FREE_RATE):
    """Bracketed Black-Scholes-Merton Implied Volatility inversion (returns annualized σ or None)."""
    px = float(market_price or 0.0)
    S = float(spot or 0.0)
    K = float(strike or 0.0)
    T = max(float(t_years or 0.0), 1.0 / 3650.0)
    ot = str(opt_type or "CE").upper()
    if px <= 0.0 or S <= 0.0 or K <= 0.0:
        return None
    df = math.exp(-r * T)
    intrinsic = max(0.0, S - K * df) if ot == "CE" else max(0.0, K * df - S)
    if px <= intrinsic + 1e-4:
        return None
    lo, hi = 0.02, 3.00
    p_lo = bsm_option_price_greeks(S, K, T, lo, ot, r)["price"]
    p_hi = bsm_option_price_greeks(S, K, T, hi, ot, r)["price"]
    if px < p_lo:
        return lo
    if px > p_hi:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p_mid = bsm_option_price_greeks(S, K, T, mid, ot, r)["price"]
        if abs(p_mid - px) < 1e-5:
            return mid
        if p_mid < px:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def underlying_annualized_rv(daily_atr_pct: float) -> float:
    """Estimate underlying annualized Realized Volatility (σ_RV) from 14-day ATR% (Parkinson/Wilder relation)."""
    atr_p = max(float(daily_atr_pct or 0.0), 0.35)
    # Wilder daily true range ≈ 1.25 × close-to-close daily σ on index series
    return max(0.06, min(1.50, (atr_p / 100.0) / 1.25 * math.sqrt(252.0)))


def elder_triple_screen_allows_underlying(underlying_eval, regime_ctx=None, min_underlying_pillars: int = 7):
    """
    Alexander Elder (Trading for a Living — Triple Screen System, Ch. 43) &
    John J. Murphy (Intermarket Technical Analysis):
      - Screen 1A (Primary Market Tide): NIFTY 50 vs Session VWAP & Opening Range + Market Regime.
        Bullish Tide forbids SHORT/PE index setups; Bearish Tide forbids LONG/CE index setups.
      - Screen 1B (Underlying Institutional Qualification): Underlying Index Futures/Spot must
        itself clear >= 7/10 System 7 pillars (matching System 7's own Stand-Aside threshold).
    Returns (allowed: bool, reason: str).
    """
    if not isinstance(underlying_eval, dict) or not underlying_eval.get("status"):
        return False, "Missing Underlying Evaluation"
    u_side = str(underlying_eval.get("side") or "").upper()
    if u_side not in ("LONG", "SHORT"):
        return False, "No Directional Underlying Thesis"

    rc = regime_ctx if isinstance(regime_ctx, dict) else {}
    reg_b = str(rc.get("regime_bias") or "").upper()
    nifty_vw = str(rc.get("nifty_vs_vwap") or "").upper()
    nifty_orb = str(rc.get("nifty_orb_state") or "").upper()

    bull_tide = (reg_b == "BULLISH TREND") or (nifty_vw == "ABOVE" and nifty_orb == "ABOVE_ORB")
    bear_tide = (reg_b == "BEARISH TREND") or (nifty_vw == "BELOW" and nifty_orb == "BELOW_ORB")

    if u_side == "SHORT" and bull_tide:
        return False, "Elder Screen 1: Bullish Market Tide (NIFTY Above VWAP/ORB) forbids SHORT/PE"
    if u_side == "LONG" and bear_tide:
        return False, "Elder Screen 1: Bearish Market Tide (NIFTY Below VWAP/ORB) forbids LONG/CE"

    u_p10 = int(underlying_eval.get("pillars_good_10") or underlying_eval.get("pillars_good_9") or 0)
    if u_p10 < int(min_underlying_pillars):
        return False, f"Underlying {u_p10}/10 < {int(min_underlying_pillars)}/10 Institutional Minimum"

    return True, "Elder Screen 1 & Underlying Qualified"


def evaluate_index_option_strike(
    underlying_eval,
    option_strike_meta,
    opt_bars_1m,
    target_sess: str,
    *,
    deriv_ctx=None,
    regime_ctx=None,
    opt_quote=None,
    capital: float = DEFAULT_CAPITAL,
    risk_pct_cap: float = DEFAULT_RISK_PCT,
    min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
):
    """
    Standard Textbook Underlying-Driven Option Strike Evaluator:
      - Sheldon Natenberg (Option Volatility and Pricing) & Lawrence G. McMillan (McMillan on Options):
        Market-structure & directional Pillars (P1, P2, P3, P4, P6, P9, P10) are defined STRICTLY
        on the Underlying Index Futures/Spot (zero option-premium chart distortion!).
      - Black-Scholes-Merton (1973) & Euan Sinclair (Volatility Trading):
        Pillar 5 evaluates exact BSM Delta, Option Microstructure Liquidity/Spread, Volatility Risk
        Premium (BSM IV vs Underlying RV — Opening-Bell IV Crush Guard), Spot OI Walls, and DTE.
      - Lawrence G. McMillan (Stop on the Underlying, Not Arbitrary % on Option Premium):
        Pillar 7 anchors structural Entry, SL, T1, T2 on the Underlying Futures/Spot and projects
        theoretical Option Premium levels via Natenberg's Delta-Gamma Taylor Expansion.
    """
    if not isinstance(underlying_eval, dict) or not isinstance(option_strike_meta, dict):
        return None
    u_sc = underlying_eval.get("scorecard_10p") or underlying_eval.get("scorecard_9p") or {}
    u_pillars_raw = u_sc.get("pillars") or []
    if len(u_pillars_raw) < 9:
        return None

    # Extract option contract's session price, volume & rupee turnover (strictly causal for target_sess)
    day_opt = [b for b in (opt_bars_1m or []) if b.get("sess") == target_sess]
    prior_opt = [b for b in (opt_bars_1m or []) if str(b.get("sess") or "") < str(target_sess)]
    if not day_opt and not (isinstance(opt_quote, dict) and float(opt_quote.get("opt_ltp") or 0.0) > 0.0):
        return None

    opt_ltp = float(day_opt[-1]["c"]) if day_opt else 0.0
    if isinstance(opt_quote, dict) and float(opt_quote.get("opt_ltp") or 0.0) > 0.0:
        opt_ltp = float(opt_quote["opt_ltp"])
    if opt_ltp <= 0.0:
        return None

    prev_opt_c = float(prior_opt[-1]["c"]) if prior_opt else (float(day_opt[0]["o"]) if day_opt else opt_ltp)
    opt_day_chg_pct = round(((opt_ltp - prev_opt_c) / max(prev_opt_c, EPS)) * 100.0, 2) if prev_opt_c > 0.0 else 0.0
    opt_cum_vol = sum(float(b.get("v") or 0.0) for b in day_opt)
    opt_turn_cr = round(sum(float(b["c"]) * float(b.get("v") or 0.0) for b in day_opt) / 1e7, 2)
    if isinstance(opt_quote, dict) and float(opt_quote.get("opt_vol") or 0.0) > opt_cum_vol:
        opt_cum_vol = float(opt_quote["opt_vol"])
        opt_turn_cr = max(opt_turn_cr, round((opt_ltp * opt_cum_vol) / 1e7, 2))

    # Natenberg Liquidity Guard (strictly fail-closed on illiquid strikes)
    has_live_q = isinstance(opt_quote, dict) and float(opt_quote.get("opt_ltp") or 0.0) > 0.0
    if has_live_q and not bool(opt_quote.get("liquid_ok", False)):
        return None
    if (not has_live_q) and opt_turn_cr < 1.0:
        return None

    strike_info = dict(option_strike_meta.get("preset_strike_info") or {})
    usym = str(option_strike_meta.get("underlying_symbol") or underlying_eval.get("symbol") or "INDEX")
    otype = str(option_strike_meta.get("opt_type") or strike_info.get("opt_type") or "CE").upper()
    k_val = float(option_strike_meta.get("strike") or strike_info.get("strike") or 0.0)
    dte_val = int(option_strike_meta.get("dte") if option_strike_meta.get("dte") is not None else (strike_info.get("dte") or 7))
    lot_sz = int(strike_info.get("lot_size") or option_strike_meta.get("lot_size") or 0)
    u_spot_px = float(option_strike_meta.get("underlying_spot") or underlying_eval.get("spot_ref_px") or underlying_eval.get("ltp") or 0.0)
    u_ltp = float(underlying_eval.get("ltp") or u_spot_px)
    u_atr_pct = float(underlying_eval.get("daily_atr_pct") or option_strike_meta.get("underlying_atr_pct") or 1.0)
    u_atr14 = float(underlying_eval.get("daily_atr14") or (u_ltp * u_atr_pct / 100.0))

    # Black-Scholes-Merton (1973) Exact Implied Volatility, Realized Volatility & Greeks
    t_years = max(float(dte_val), 0.5) / 365.0
    rv_ann = underlying_annualized_rv(u_atr_pct)
    iv_ann = bsm_implied_vol(opt_ltp, u_spot_px, k_val, t_years, otype, r=NSE_RISK_FREE_RATE)
    iv_for_greeks = iv_ann if iv_ann is not None else max(rv_ann, 0.14)
    greeks = bsm_option_price_greeks(u_spot_px, k_val, t_years, iv_for_greeks, otype, r=NSE_RISK_FREE_RATE)
    bsm_delta = float(greeks["delta"])  # signed (+CE, -PE)
    bsm_abs_delta = float(greeks["abs_delta"])
    bsm_gamma = float(greeks["gamma"])
    bsm_vega = float(greeks["vega"])
    bsm_theta = float(greeks["theta_day"])
    vrp_ratio = (iv_ann / max(rv_ann, EPS)) if iv_ann is not None else 1.0

    # Update strike_info with exact BSM Greeks & VRP Debit Spread trigger (Natenberg / Sinclair)
    strike_info["est_delta"] = round(bsm_abs_delta, 2)
    strike_info["bsm_delta"] = round(bsm_delta, 3)
    strike_info["bsm_gamma"] = round(bsm_gamma, 6)
    strike_info["bsm_vega"] = round(bsm_vega, 2)
    strike_info["bsm_theta_day"] = round(bsm_theta, 2)
    strike_info["bsm_iv_pct"] = round(iv_ann * 100.0, 1) if iv_ann is not None else None
    strike_info["underlying_rv_pct"] = round(rv_ann * 100.0, 1)
    strike_info["vrp_ratio"] = round(vrp_ratio, 2)
    elevated_iv = (iv_ann is not None and vrp_ratio > 1.25) or (u_atr_pct >= 1.8)
    if elevated_iv and strike_info.get("debit_spread_contract"):
        strike_info["use_debit_spread"] = True

    # McMillan Underlying-Anchored Structural Levels projected to Option Premium via Delta-Gamma
    u_entry = float(underlying_eval.get("entry_px") or underlying_eval.get("entry_trigger") or u_ltp)
    u_sl = float(underlying_eval.get("spot_sl") or underlying_eval.get("initial_sl") or u_ltp)
    u_t1 = float(underlying_eval.get("target_1") or u_entry)
    u_t2 = float(underlying_eval.get("target_2") or u_t1)

    def _project_opt_px(base_opt: float, d_spot: float) -> float:
        return round(max(0.05, base_opt + bsm_delta * d_spot + 0.5 * bsm_gamma * d_spot * d_spot), 2)

    u_state = str(underlying_eval.get("status") or "PENDING")
    if u_state == "PENDING":
        opt_entry_px = _project_opt_px(opt_ltp, u_entry - u_ltp)
    else:
        opt_entry_px = round(opt_ltp, 2)
    opt_sl_px = _project_opt_px(opt_entry_px, u_sl - u_entry)
    if opt_sl_px >= opt_entry_px:
        opt_sl_px = round(max(0.05, opt_entry_px - max(0.05, abs(u_entry - u_sl) * max(bsm_abs_delta, 0.15))), 2)
    opt_t1_px = max(round(opt_entry_px + 0.05, 2), _project_opt_px(opt_entry_px, u_t1 - u_entry))
    opt_t2_px = max(round(opt_t1_px + 0.05, 2), _project_opt_px(opt_entry_px, u_t2 - u_entry))
    opt_risk_dist = max(round(opt_entry_px - opt_sl_px, 2), 0.05)
    opt_risk_pct = round((opt_risk_dist / max(opt_entry_px, EPS)) * 100.0, 2)

    # Regime-scaled 1R position sizing in option lots
    reg_size_mult = float((regime_ctx or {}).get("regime_size_mult") or 1.0)
    eff_risk_pct = round(float(risk_pct_cap or 1.0) * reg_size_mult, 2)
    risk_budget = max(0.0, float(capital or 0.0) * (eff_risk_pct / 100.0))
    actual_cap_risk_pct = eff_risk_pct
    risk_inr = 0
    qty_label = ""
    if lot_sz > 0:
        per_lot_risk = max(1.0, opt_risk_dist * lot_sz)
        lots = max(1, int(risk_budget // per_lot_risk)) if risk_budget > 0 else 1
        risk_inr = int(round(lots * per_lot_risk))
        actual_cap_risk_pct = round((risk_inr / max(float(capital or 1.0), EPS)) * 100.0, 2)
        qty_label = f"{lots} Lot ({lots * lot_sz} qty) · ~Rs.{risk_inr:,} ({actual_cap_risk_pct:.2f}%)"

    # ------------------------------------------------------------------
    # BUILD 10-PILLAR SCORECARD:
    #   P1, P2, P3, P4, P6, P9, P10 -> Inherited verbatim from Underlying
    #   P5 -> Exact BSM Greeks, Liquidity, VRP IV-Crush, Spot OI Wall, DTE
    #   P7 -> McMillan Underlying-Anchored SL & Delta-Gamma R:R
    #   P8 -> Baseline (finalized cross-sectionally in apply_portfolio_pillar8_and_rank)
    # ------------------------------------------------------------------
    u_pmap = {int(p["id"]): p for p in u_pillars_raw if isinstance(p, dict) and "id" in p}

    def _clone_pillar(pid: int):
        src = u_pmap[pid]
        return _build_pillar_result(
            pid, src["name"], src["short"],
            [dict(s) for s in (src.get("solutions") or [])],
            min_score=min_pillar_score,
        )

    p1 = _clone_pillar(1)
    p2 = _clone_pillar(2)
    p3 = _clone_pillar(3)
    p4 = _clone_pillar(4)
    p6 = _clone_pillar(6)
    p9 = _clone_pillar(9)
    p10 = _clone_pillar(10) if 10 in u_pmap else None

    # PILLAR 5: Black-Scholes-Merton & Natenberg/Sinclair Option Execution [0..5]
    mon_s = str(strike_info.get("moneyness") or "ATM")
    s5_1 = (0.52 <= bsm_abs_delta <= 0.75)
    if bsm_abs_delta > 0.75:
        s5_1_det = f"{mon_s} (BSM {bsm_abs_delta:.2f}Δ · Deep ITM)"
    elif bsm_abs_delta < 0.52:
        s5_1_det = f"{mon_s} (BSM {bsm_abs_delta:.2f}Δ · High Theta)"
    else:
        s5_1_det = f"{mon_s} (BSM {bsm_abs_delta:.2f}Δ)"

    if has_live_q:
        sp_raw = opt_quote.get("opt_spread_pct")
        if opt_quote.get("has_book", sp_raw is not None) and sp_raw is not None:
            s5_2 = bool(opt_quote.get("liquid_ok", float(sp_raw) <= DEFAULT_MAX_OPT_SPREAD_PCT))
            s5_2_det = f"Spr {float(sp_raw):.2f}% · OI {int(opt_quote.get('opt_oi') or 0):,}"
        else:
            s5_2 = bool(opt_quote.get("liquid_ok", False))
            s5_2_det = f"No Depth · Vol {int(opt_quote.get('opt_vol') or 0):,} · OI {int(opt_quote.get('opt_oi') or 0):,}"
    else:
        s5_2 = (opt_turn_cr >= 10.0)
        s5_2_det = f"Opt Flow ₹{opt_turn_cr:.1f}Cr" if s5_2 else f"Thin Opt Flow ₹{opt_turn_cr:.1f}Cr (<₹10Cr)"

    s5_3 = (not elevated_iv) or bool(strike_info.get("use_debit_spread"))
    if iv_ann is not None:
        iv_lbl = f"IV {iv_ann*100:.1f}% vs RV {rv_ann*100:.1f}% ({vrp_ratio:.2f}x)"
        s5_3_det = f"Spread Guard · {iv_lbl}" if strike_info.get("use_debit_spread") else (iv_lbl if s5_3 else f"IV Crush Risk · {iv_lbl}")
    else:
        s5_3_det = "Debit Spread Guard" if strike_info.get("use_debit_spread") else f"Intrinsic / RV {rv_ann*100:.1f}%"

    wall_side = "LONG" if otype == "CE" else "SHORT"
    if isinstance(deriv_ctx, dict) and deriv_ctx.get("live"):
        wall_px = float(deriv_ctx.get("call_wall" if wall_side == "LONG" else "put_wall") or 0.0)
        wall_oi_chg = float(deriv_ctx.get("ce_oi_chg" if wall_side == "LONG" else "pe_oi_chg") or 0.0)
        if wall_px > 0.0 and u_spot_px > 0.0:
            clearance = (wall_px - u_spot_px) if wall_side == "LONG" else (u_spot_px - wall_px)
            s5_4 = (clearance >= 0.50 * max(u_atr14, EPS)) or (clearance <= 0.0) or (wall_oi_chg < 0.0)
            s5_4_det = f"Spot Wall {wall_px:.0f} (Clr {clearance/max(u_atr14, EPS):.2f}x SpotATR)"
        else:
            s5_4, s5_4_det = True, "No Blocking OI Wall"
    else:
        u_p5 = u_pmap.get(5) or {}
        u_s54 = next((s for s in (u_p5.get("solutions") or []) if s.get("id") == "S5.4"), None)
        s5_4 = bool(u_s54.get("pass", True)) if isinstance(u_s54, dict) else True
        s5_4_det = str(u_s54.get("detail") or "Clear Path") if isinstance(u_s54, dict) else "Clear Path"

    s5_5 = (dte_val >= 2) or bool(strike_info.get("rolled_next_month"))
    s5_5_det = (
        f"DTE {dte_val}d (Gamma/Theta Cliff — Use --expiry next)"
        if not s5_5
        else f"DTE {dte_val}d · Θ {bsm_theta:+.1f}/d"
    )

    p5 = _build_pillar_result(5, "Option Execution & Greeks", "Options/Greeks", [
        {"id": "S5.1", "name": "BSM 0.55–0.75Δ Mild-ITM", "pass": bool(s5_1), "detail": s5_1_det},
        {"id": "S5.2", "name": "Spread ≤1.25% & Liquidity", "pass": bool(s5_2), "detail": s5_2_det},
        {"id": "S5.3", "name": "Natenberg/Sinclair IV vs RV", "pass": bool(s5_3), "detail": s5_3_det},
        {"id": "S5.4", "name": "Spot OI / Wall Clearance", "pass": bool(s5_4), "detail": s5_4_det},
        {"id": "S5.5", "name": "DTE ≥ 2d Theta/Gamma Guard", "pass": bool(s5_5), "detail": s5_5_det},
    ], min_score=min_pillar_score)

    # PILLAR 7: McMillan Underlying-Anchored Structural SL (inherited P7 + Δ-Γ Option SL)
    u_p7_sols = [dict(s) for s in ((u_pmap.get(7) or {}).get("solutions") or [])]
    for sol in u_p7_sols:
        if sol.get("id") == "S7.2":
            sol["detail"] = f"{usym} SL {u_sl:.1f} → Opt ~{opt_sl_px:.2f} (BSM Δ-Γ)"
    p7 = _build_pillar_result(7, "SL & Profit-Lock Asymmetry", "SL/Exits", u_p7_sols, min_score=min_pillar_score)

    # PILLAR 8: Portfolio Baseline (refined cross-sectionally in apply_portfolio_pillar8_and_rank)
    s8_4 = (0.10 <= actual_cap_risk_pct <= 1.35)
    p8 = _build_pillar_result(8, "Portfolio & Overtrading Cap", "Portfolio Risk", [
        {"id": "S8.1", "name": "Max-1-Per-Sector Cap", "pass": True, "detail": f"Sole {usym} {otype} slot"},
        {"id": "S8.2", "name": "Heat ≤3% & Max-3 Same-Dir", "pass": True, "detail": "Slot available"},
        {"id": "S8.3", "name": "2-Loss / Drawdown Kill-Switch", "pass": True, "detail": "Session Clear"},
        {"id": "S8.4", "name": "Vol-Targeted 1R Lot Sizing", "pass": bool(s8_4), "detail": f"Risk {actual_cap_risk_pct:.2f}%"},
        {"id": "S8.5", "name": "Top-3 Sniper Action Cap", "pass": True, "detail": "Pending rank"},
    ], min_score=min_pillar_score)

    pillars = [p1, p2, p3, p4, p5, p6, p7, p8, p9] + ([p10] if p10 is not None else [])
    eval_time = str(u_sc.get("time") or underlying_eval.get("qualify_time") or "")
    sc10 = _finalize_9pillar_summary(pillars, eval_time, u_state, min_pillar_score=min_pillar_score)

    rvol_u = float(underlying_eval.get("rvol") or 0.0)
    rvol_capped = min(rvol_u, 8.0) / 8.0 * 20.0
    p10_part = (float(sc10["total_50"]) / 50.0) * 65.0
    all10_bonus = 15.0 if sc10["all_10_good"] else 0.0
    inst_rank_score = round(rvol_capped + p10_part + all10_bonus, 1)

    out_row = dict(underlying_eval)
    out_row.update({
        "symbol": str(option_strike_meta.get("symbol") or f"{usym} {int(k_val)} {otype}"),
        "sector": "INDEX",
        "qualified": True,
        "side": "LONG",  # Option buyer is always long the CE or PE premium
        "action_label": f"BUY {otype}",
        "ltp": round(opt_ltp, 2),
        "day_chg_pct": opt_day_chg_pct,
        "turnover_cr": opt_turn_cr,
        "today_cum_vol": int(opt_cum_vol),
        "entry_trigger": opt_entry_px,
        "entry_px": opt_entry_px,
        "spot_sl": opt_sl_px,
        "initial_sl": opt_sl_px,
        "target_1": opt_t1_px,
        "target_2": opt_t2_px,
        "sl_basis": f"{usym} SL {u_sl:.1f} (McMillan Δ-Γ)",
        "risk_dist": opt_risk_dist,
        "risk_pct": opt_risk_pct,
        "risk_pct_eff": eff_risk_pct,
        "actual_cap_risk_pct": actual_cap_risk_pct,
        "risk_inr": risk_inr,
        "qty_label": qty_label,
        "strike_info": strike_info,
        "opt_quote": opt_quote,
        "inst_rank_score": inst_rank_score,
        "scorecard_10p": sc10,
        "scorecard_9p": sc10,
        "pillar_total_50": sc10["total_50"],
        "pillar_total_45": sc10["total_45"],
        "pillars_good_10": sc10["pillars_good"],
        "pillars_good_9": sc10["pillars_good"],
        "min_pillar_score": sc10["min_pillar_score"],
        "all_10_pillars_good": sc10["all_10_good"],
        "all_9_pillars_good": sc10["all_10_good"],
        "pillar_compact": sc10["compact"],
        "pillar_verdict": sc10["verdict"],
        "is_option_strike": True,
        "underlying_symbol": usym,
        "underlying_spot": round(u_spot_px, 2),
        "underlying_sl": round(u_sl, 2),
        "underlying_entry": round(u_entry, 2),
        "strike": k_val,
        "opt_type": otype,
        "strike_offset": int(option_strike_meta.get("strike_offset") or 0),
        "moneyness": mon_s,
        "expiry": str(option_strike_meta.get("expiry") or strike_info.get("expiry") or ""),
        "expiry_label": str(option_strike_meta.get("expiry_label") or strike_info.get("expiry_label") or ""),
        "bsm_iv_pct": strike_info.get("bsm_iv_pct"),
        "underlying_rv_pct": strike_info.get("underlying_rv_pct"),
        "vrp_ratio": strike_info.get("vrp_ratio"),
    })
    return out_row


# ==============================================================================
# 4. BACKTEST METRICS, NSE FRICTION, MONTE CARLO & MODEL COMPARISON ENGINE
# ==============================================================================
def summarize_backtest(trades, mode: str, orb_min: int, exit_style: str, days_cnt: int,
                       strategy: str = DEFAULT_STRATEGY, friction_pct: float = DEFAULT_FRICTION_PCT):
    closed = [t for t in trades if t.get("status") in ("SL_HIT", "TRAIL_EXIT", "EOD_EXIT", "TIME_VWAP_EXIT", "STALL_EXIT_10AM")]
    n = len(closed)
    if n == 0:
        return {
            "strategy": strategy, "orb_min": orb_min,
            "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
            "total_r": 0.0, "net_friction_r": 0.0, "avg_r": 0.0, "profit_factor": 0.0,
            "max_dd_r": 0.0, "sharpe": 0.0, "mc_p_value": 1.0, "mc_dd95_r": 0.0,
            "all9_trades": 0, "all9_win_rate": 0.0, "all9_total_r": 0.0,
            "text": f"Backtest [{strategy.upper()} | {mode} | {orb_min}m ORB | {exit_style.upper()}]: 0 closed trades over {days_cnt} sessions.",
        }
    rs = [float(t["realized_r"]) for t in closed]
    # P9.3 Net R after realistic NSE friction (slippage + STT/GST/brokerage expressed in R)
    net_rs = []
    for t in closed:
        rp = max(float(t.get("risk_pct") or 0.8), 0.20)
        fric_r = float(friction_pct) / rp
        net_rs.append(round(float(t["realized_r"]) - fric_r, 3))

    wins = [x for x in rs if x > 0.0]
    losses = [x for x in rs if x < 0.0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = round(gross_win / max(gross_loss, EPS), 2) if gross_loss > 0 else 99.0
    total_r = round(sum(rs), 2)
    net_friction_r = round(sum(net_rs), 2)
    avg_r = round(total_r / n, 3)
    wr = round((len(wins) / n) * 100.0, 1)

    eq = peak_eq = max_dd = 0.0
    for x in rs:
        eq += x
        if eq > peak_eq:
            peak_eq = eq
        dd = peak_eq - eq
        if dd > max_dd:
            max_dd = dd

    by_day = {}
    for t in closed:
        by_day[t["session"]] = by_day.get(t["session"], 0.0) + float(t["realized_r"])
    day_rs = list(by_day.values())
    mean_d = sum(day_rs) / max(len(day_rs), 1)
    var_d = sum((x - mean_d) ** 2 for x in day_rs) / max(len(day_rs) - 1, 1)
    std_d = math.sqrt(var_d) if var_d > 0 else 0.0
    sharpe = round((mean_d / std_d) * math.sqrt(252.0), 2) if std_d > 0 else 0.0

    # P7.5 Median MAE / MFE & P9.4 Monte Carlo Permutation Reality Check
    maes = sorted(float(t.get("mae_r") or 0.0) for t in closed)
    mfes = sorted(float(t.get("mfe_r") or 0.0) for t in closed)
    med_mae = maes[len(maes) // 2] if maes else 0.0
    med_mfe = mfes[len(mfes) // 2] if mfes else 0.0
    mc = monte_carlo_permutation_stats(net_rs, n_sim=400)

    # All-10-Pillars Subset Performance
    all10_closed = [t for t in closed if t.get("all_10_pillars_good", t.get("all_9_pillars_good"))]
    a10_n = len(all10_closed)
    a10_wr = round((sum(1 for t in all10_closed if float(t["realized_r"]) > 0.0) / max(a10_n, 1)) * 100.0, 1) if a10_n else 0.0
    a10_r = round(sum(float(t["realized_r"]) for t in all10_closed), 2) if a10_n else 0.0

    txt = (
        f"SYSTEM 7 v3 BACKTEST [{strategy.upper()} | {mode} | {orb_min}m ORB | {exit_style.upper()} | {days_cnt} sessions]\n"
        f"Trades: {n} | Wins: {len(wins)} ({wr:.1f}%) | Losses: {len(losses)} | "
        f"Gross: {total_r:+.2f}R | Net After NSE Friction ({friction_pct:.2f}%): {net_friction_r:+.2f}R | "
        f"PF: {pf:.2f} | Max DD: -{max_dd:.2f}R | Sharpe: {sharpe:.2f}\n"
        f"All-10-Pillars Elite Subset: {a10_n} trades ({a10_wr:.1f}% Win, {a10_r:+.2f}R) | "
        f"Med MAE: -{med_mae:.2f}R · Med MFE: +{med_mfe:.2f}R | MC p-val: {mc['p_value']:.3f} · MC 95% DD: -{mc['mc_dd95_r']:.2f}R"
    )
    return {
        "strategy": strategy, "orb_min": orb_min,
        "trades": n, "wins": len(wins), "losses": len(losses), "win_rate": wr,
        "total_r": total_r, "net_friction_r": net_friction_r, "avg_r": avg_r, "profit_factor": pf,
        "max_dd_r": round(max_dd, 2), "sharpe": sharpe,
        "med_mae_r": round(med_mae, 2), "med_mfe_r": round(med_mfe, 2),
        "mc_p_value": mc["p_value"], "mc_dd95_r": mc["mc_dd95_r"],
        "all10_trades": a10_n, "all10_win_rate": a10_wr, "all10_total_r": a10_r,
        "all9_trades": a10_n, "all9_win_rate": a10_wr, "all9_total_r": a10_r,
        "text": txt,
    }


def compare_models_on_bundles(bundles, all_sessions, nifty_ctx, mode: str, exit_style: str,
                              capital: float, risk_pct: float, min_rvol: float, min_atr_pct: float,
                              top_n: int, rvol_mode: str, max_reentries: int, time_stop_min: int,
                              min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
                              only_all_9: bool = False,
                              friction_pct: float = DEFAULT_FRICTION_PCT):
    """
    Model C — Head-to-Head Multi-Model Empirical Benchmark (with NSE Friction & All-10-Pillars Subset):
      1. classic (5m Zarattini ORB baseline)
      2. quant   (Model A: Crabel Stretch/NR7 + Korea Noise20 + China Kaufman ER + AVWAP)
      3. profile (Model B: India Narrow/Virgin CPR + 1-Hr IB + Retest/Flag + Fisher Trap)
      4. hybrid  (System 7 v3: All 10 Pillars × 5 Solutions = 50-Point Global Engine)
    """
    specs = [
        ("classic", 5,  "Classic 5m Zarattini ORB"),
        ("quant",   15, "Model A: Quant (Crabel+Noise20+ER+AVWAP)"),
        ("profile", 15, "Model B: Profile (CPR+IB+Retest+Trap)"),
        ("hybrid",  15, "System 7 v3: 10-Pillar × 5-Sol (50-Pt)"),
    ]
    rows = []
    best_row = None
    for strat, ob_m, label in specs:
        ex_st = exit_style or (CLASSIC_SL_PROFILES if strat == "classic" else SL_PROFILES)[mode]["default_exit"]
        trades = []
        for sess in all_sessions:
            day_all = []
            day_quals = []
            for sym, (_, b1m, dctx, tmeta) in bundles.items():
                ev = evaluate_symbol_session(
                    sym, b1m, sess, mode=mode, orb_min=ob_m, exit_style=ex_st,
                    daily_ctx=dctx, target_meta=tmeta, capital=capital, risk_pct_cap=risk_pct,
                    min_rvol=min_rvol, min_atr_pct=min_atr_pct, live_audit=False,
                    nifty_ctx=nifty_ctx, max_reentries=max_reentries, rvol_mode=rvol_mode,
                    strategy=strat, time_stop_min=time_stop_min,
                    min_pillar_score=min_pillar_score, friction_pct=friction_pct,
                )
                if ev:
                    day_all.append(ev)
                    if ev.get("qualified"):
                        day_quals.append(ev)
            day_regime = compute_market_regime(day_all, nifty_ctx, sess)
            top_day = select_top_stocks_in_play(
                day_quals, top_n=top_n, rvol_mode=rvol_mode, strategy=strat,
                regime_ctx=day_regime, min_pillar_score=min_pillar_score, only_all_9=only_all_9,
            )
            trades.extend(top_day)
        bt = summarize_backtest(trades, mode, ob_m, ex_st, len(all_sessions), strategy=strat, friction_pct=friction_pct)
        bt["label"] = label
        rows.append(bt)
        if best_row is None or (bt["net_friction_r"], bt["profit_factor"], bt["sharpe"]) > (best_row["net_friction_r"], best_row["profit_factor"], best_row["sharpe"]):
            best_row = bt

    lines = [
        f"HEAD-TO-HEAD GLOBAL MODEL BENCHMARK [{mode} | {len(all_sessions)} NSE Sessions | Friction {friction_pct:.2f}%]",
        f"{'MODEL':<42} {'TRD':>4} {'WIN%':>6} {'GROSS R':>8} {'NET R':>8} {'PF':>6} {'DD':>7} {'SHARPE':>6} {'10/10 R':>8}",
        "-" * 105,
    ]
    for r in rows:
        crown = " ★" if best_row and r["strategy"] == best_row["strategy"] else ""
        lines.append(
            f"{r['label']:<42} {r['trades']:>4} {r['win_rate']:>5.1f}% {r['total_r']:>+8.2f} "
            f"{r['net_friction_r']:>+8.2f} {r['profit_factor']:>6.2f} {-r['max_dd_r']:>7.2f} "
            f"{r['sharpe']:>6.2f} {r.get('all10_total_r', 0.0):>+8.2f}{crown}"
        )
    return {"rows": rows, "winner": best_row, "text": "\n".join(lines)}


# ==============================================================================
# 5. CONSOLE OUTPUT + 10-PILLAR MOBILE-RESPONSIVE HTML REPORT + GMAIL SMTP ALERTS
# ==============================================================================
def _fmt_offset_tag(r) -> str:
    """Format ±strike step distance from ATM for index option strikes."""
    if not r.get("is_option_strike"):
        return ""
    off = int(r.get("strike_offset") or 0)
    off_s = "ATM" if off == 0 else (f"+{off}" if off > 0 else f"{off}")
    mon = str(r.get("moneyness") or "")
    return f"{mon} ({off_s} step)" if mon else f"{off_s} step"


def print_console_report(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int,
                         exit_style: str, strategy: str = DEFAULT_STRATEGY, regime_ctx=None,
                         compare_res=None, min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
                         top_list_n: int = DEFAULT_TOP_LIST_N, strike_rows=None, expiry_meta=None):
    valid_sel = [r for r in (selected or []) if isinstance(r, dict) and r.get("status")]
    valid_strikes = [r for r in (strike_rows or []) if isinstance(r, dict) and r.get("status")]
    k = max(1, int(top_list_n or DEFAULT_TOP_LIST_N))
    is_idx_mode = (mode == "INDEX_OPTIONS")
    use_strike_lists = is_idx_mode and (strike_rows is not None)
    primary_pool = valid_strikes if use_strike_lists else valid_sel
    dual = build_dual_top5_lists(primary_pool, top_k=k)
    all10_list = [r for r in primary_pool if r.get("all_10_pillars_good", r.get("all_9_pillars_good"))]

    print("\n" + "=" * 158)
    print(f" SYSTEM 7 v3 [{strategy.upper()}] — 10-PILLAR × 5-SOLUTION (50-PT) GLOBAL ENGINE [{mode}] | {snap_label} | {orb_min}m ORB | Exit: {exit_style.upper()}")
    if isinstance(regime_ctx, dict):
        top_s = ", ".join(regime_ctx.get("top_sectors") or []) or "--"
        bot_s = ", ".join(regime_ctx.get("bottom_sectors") or []) or "--"
        adv_n = int(regime_ctx.get("advances") or 0)
        dec_n = int(regime_ctx.get("declines") or 0)
        adv_p = float(regime_ctx.get("adv_pct", (adv_n / max(1, adv_n + dec_n)) * 100.0))
        print(
            f" MARKET REGIME: {regime_ctx['regime_bias']} ({regime_ctx.get('regime_size_mult', 1.0):.2f}x Size) | "
            f"NIFTY: {regime_ctx['nifty_chg_pct']:+.2f}% ({regime_ctx['nifty_vs_vwap']} VWAP · ER {regime_ctx.get('nifty_er', 0):.2f} · {regime_ctx['nifty_orb_state']}) | "
            f"Breadth: {regime_ctx['breadth_vwap_pct']:.1f}% >VWAP · Adv {adv_n}/Dec {dec_n} ({adv_p:.1f}%) · VolBrd {regime_ctx.get('vol_breadth_pct', 50):.1f}% · σ_XS {regime_ctx.get('dispersion_pct', 0):.2f}%"
        )
        print(f" SECTOR ROTATION: Leaders [{top_s}]  |  Laggards [{bot_s}]")
    if isinstance(expiry_meta, dict) and expiry_meta.get("choice"):
        exp_sum = expiry_meta.get("summary") or expiry_meta.get("choice")
        avail_s = ", ".join((expiry_meta.get("available_expiries") or [])[:6]) or "--"
        sw = int(expiry_meta.get("strike_steps") or DEFAULT_INDEX_STRIKE_WINDOW)
        st_cnt = int(expiry_meta.get("strikes_evaluated") or len(valid_strikes))
        st_qual = int(expiry_meta.get("strikes_qualified") if expiry_meta.get("strikes_qualified") is not None else len(valid_strikes))
        st_info = f"{st_qual} qualified of {st_cnt} evaluated" if st_cnt > 0 else f"{st_cnt} strikes evaluated"
        print(f" EXPIRY CHOICE: --expiry {expiry_meta['choice']} -> {exp_sum} | Strike Window: Strictly ±{sw} strikes from Index Spot ({st_info})")
        print(f" AVAILABLE EXPIRIES: {avail_s}")
    print(
        f" Scanned: {total_scanned} NSE symbols | Dual Top-{k} Lists: List 1 (Pillars /10) & List 2 (Score /50) | "
        f"★ Passed BOTH Lists: {len(dual['both_rows'])} | ★ All-10-Good (≥{min_pillar_score}/5): {len(all10_list)}"
    )
    print("=" * 158)
    if compare_res and compare_res.get("text"):
        print(compare_res["text"])
        print("=" * 158)

    # In INDEX_OPTIONS mode, first print the compact Underlying Index overview!
    if is_idx_mode and valid_sel:
        print(" UNDERLYING INDEX OVERVIEW (SPOT CONTEXT)")
        print("-" * 158)
        for r in valid_sel:
            p10_ok = int(r.get("pillars_good_10") or 0)
            p10_tot = int(r.get("pillar_total_50") or 0)
            si = r.get("strike_info") or {}
            print(
                f"  {r['symbol']:<12} Spot {r['ltp']:>9.2f} ({r['day_chg_pct']:+.2f}%) | ORB {r['orb_low']:.2f}-{r['orb_high']:.2f} | "
                f"{r['action_label']:<7} [{r['status']:<10}] | Index 10P: {p10_ok}/10 ({p10_tot}/50) | Ref ITM-1: {si.get('contract', '--')}"
            )
        print("=" * 158)

    if is_idx_mode:
        best_idx_p10 = max((int(r.get("pillars_good_10") or 0) for r in valid_sel), default=0)
        best_str_p10 = max((int(r.get("pillars_good_10") or 0) for r in primary_pool), default=0)
        if not primary_pool or best_idx_p10 < 7 or best_str_p10 < 8:
            reg_b_c = str((regime_ctx or {}).get("regime_bias") or "SELECTIVE / CHOP")
            tail_c = "0 Qualified Strikes — Stay Cash" if not primary_pool else "Watchlist Only"
            print(
                f" ⛔ STAND ASIDE — NO HIGH-CONVICTION INDEX TRADE | Best Index Spot: {best_idx_p10}/10 · "
                f"Best Strike: {best_str_p10}/10 · Regime: {reg_b_c} ({tail_c})"
            )
            print("=" * 158)

    if not primary_pool:
        empty_c_msg = (
            "  NO INDEX OPTION STRIKES QUALIFIED UNDER ELDER SCREEN-1 (MARKET TIDE) & UNDERLYING ≥ 7/10 — STAY CASH."
            if use_strike_lists
            else "  NO QUALIFYING INSTITUTIONAL SETUPS IN THIS SNAPSHOT — STAY CASH."
        )
        print(empty_c_msg)
        print("=" * 158)
        return

    if dual["both_rows"]:
        b_lbl = "STRIKES" if use_strike_lists else "STOCKS"
        b_txt = ", ".join(
            f"{r['symbol']} ({int(r.get('pillars_good_10') or 0)}/10 · {int(r.get('pillar_total_50') or 0)}/50 · "
            f"#P{dual['rank_pillars'].get(_row_uid(r), '-')} / #S{dual['rank_score'].get(_row_uid(r), '-')})"
            for r in dual["both_rows"]
        )
        print(f" ★ {b_lbl} PASSING BOTH TOP-{k} LISTS ({len(dual['both_rows'])}): {b_txt}")
        print("=" * 158)

    def _print_ranked_list(list_title: str, rows_list, sort_tag: str):
        print(f"\n {list_title} (Top {len(rows_list)} of {len(primary_pool)})")
        print("-" * 158)
        hdr = f"{'RK':<3} {'BOTH':<4} {'SYMBOL / CONTRACT':<22} {'TAG/SEC':<14} {'RVOL':>5} {'ACTION':<7} {'STATUS':<11} {'ENTRY':>8} {'LTP':>8} {'SL':>8} {'PILLARS':<8} {'SCORE':<7} {'STRIKE / EXPIRY / QTY'}"
        print(hdr)
        print("-" * 158)
        for idx_i, r in enumerate(rows_list, 1):
            uid = _row_uid(r)
            in_both = "★YES" if uid in dual["both_keys"] else " -- "
            rvol_tag = "S" if r.get("rvol_source") == "SESSION" else "O"
            p10_ok = int(r.get("pillars_good_10") or 0)
            p10_tot = int(r.get("pillar_total_50") or 0)
            sec_str = (_fmt_offset_tag(r) if r.get("is_option_strike") else str(r.get("sector") or "OTHER"))[:14]
            stk = r["strike_info"]["contract"] if r.get("strike_info") else "CASH"
            oq = r.get("opt_quote")
            if isinstance(oq, dict) and oq.get("opt_ltp", 0) > 0:
                fb = " [USE FUT/CASH]" if oq.get("fallback_vehicle") else ""
                sp_s = f"Spr {float(oq['opt_spread_pct']):.2f}%" if oq.get("opt_spread_pct") is not None else "No Depth"
                stk += f" [₹{oq['opt_ltp']:.1f} · {sp_s}{fb}]"
            elif r.get("strike_info"):
                stk += " [Replay Proxy]"
            print(
                f"#{idx_i:<2} {in_both:<4} {str(r['symbol'])[:22]:<22} {sec_str:<14} {r['rvol']:>4.1f}{rvol_tag} "
                f"{r['action_label']:<7} {r['status']:<11} {r['entry_px']:>8.2f} {r['ltp']:>8.2f} {r['spot_sl']:>8.2f} "
                f"{p10_ok:>2}/10    {p10_tot:>2}/50   {stk} | {r['qty_label']}"
            )
            sc10 = r.get("scorecard_10p") or r.get("scorecard_9p") or {}
            if sc10.get("pillars"):
                broken_all = []
                for p in sc10["pillars"]:
                    for b in (p.get("broken_items") or []):
                        broken_all.append(f"P{p['id']}:{b}")
                brk_txt = " | ".join(broken_all[:5]) + (f" (+{len(broken_all) - 5} more)" if len(broken_all) > 5 else "") if broken_all else "ALL 50 SOLUTIONS INTACT"
                other_rk = f"Score #{dual['rank_score'][uid]}" if (sort_tag == "pillars" and uid in dual["rank_score"]) else (
                    f"Pillars #{dual['rank_pillars'][uid]}" if (sort_tag == "score" and uid in dual["rank_pillars"]) else "Single-List"
                )
                print(f"    -> [{other_rk}] {sc10.get('compact', '')} | T1 {r.get('target_1', 0):.2f} · T2 {r.get('target_2', 0):.2f}")
                print(f"       Broken: {brk_txt}")
        print("=" * 158)

    entity_lbl = "INDEX OPTION STRIKES (±5 OF SPOT)" if use_strike_lists else "STOCKS"
    _print_ranked_list(f"LIST 1 — TOP {k} {entity_lbl} BY PILLARS CLEARED (OUT OF 10)", dual["by_pillars"], "pillars")
    _print_ranked_list(f"LIST 2 — TOP {k} {entity_lbl} BY TOTAL SCORE (OUT OF 50)", dual["by_score"], "score")


def build_html_report(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int,
                      exit_style: str, backtest_text: str = "", strategy: str = DEFAULT_STRATEGY,
                      regime_ctx=None, compare_res=None, min_pillar_score: int = DEFAULT_MIN_PILLAR_SCORE,
                      top_list_n: int = DEFAULT_TOP_LIST_N, strike_rows=None, expiry_meta=None) -> str:
    """
    100% Mobile-Compatible, Gmail-Safe (Android/iOS/Web), Outlook-Safe & PDF Print-Proof
    Institutional 10-Pillar Dual Top-5 Report:
      - Zero CSS Grid & Zero Flexbox (pure nested HTML tables with fluid 100% widths).
      - Always presents TWO cleanly separated Top-5 lists:
          1) LIST 1: Top 5 by Pillars Cleared (out of 10)
          2) LIST 2: Top 5 by Total Score (out of 50)
        plus a gold ★ PASSED BOTH TOP-5 LISTS banner & card badges!
      - In INDEX_OPTIONS mode: displays Underlying Index Overview + Expiry Selector Banner +
        strictly ±5 Index Option Strikes passing BOTH lists, List 1 (Top 5 by Pillars/10),
        and List 2 (Top 5 by Score/50).
    """
    valid_sel = [r for r in (selected or []) if isinstance(r, dict) and r.get("status")]
    valid_strikes = [r for r in (strike_rows or []) if isinstance(r, dict) and r.get("status")]
    k = max(1, int(top_list_n or DEFAULT_TOP_LIST_N))
    is_idx_mode = (mode == "INDEX_OPTIONS")
    use_strike_lists = is_idx_mode and (strike_rows is not None)
    primary_pool = valid_strikes if use_strike_lists else valid_sel
    dual = build_dual_top5_lists(primary_pool, top_k=k)

    all10_cnt = sum(1 for r in primary_pool if r.get("all_10_pillars_good", r.get("all_9_pillars_good")))
    both_cnt = len(dual["both_rows"])
    act_cnt = sum(1 for r in primary_pool if r["status"] == "ACTIVE")
    trd_cnt = sum(1 for r in primary_pool if r["status"] == "IN_TREND")
    pnd_cnt = sum(1 for r in primary_pool if r["status"] == "PENDING")
    win_cnt = sum(1 for r in primary_pool if r["status"] in ("TRAIL_EXIT", "EOD_EXIT", "TIME_VWAP_EXIT") and float(r.get("realized_r") or 0.0) >= 0)
    sl_cnt = sum(1 for r in primary_pool if r["status"] == "SL_HIT")

    badge_base = (
        "display:inline-block;max-width:100%;box-sizing:border-box;padding:3px 7px;"
        "border-radius:4px;font-weight:700;font-size:10.5px;line-height:1.25;"
        "white-space:normal;word-wrap:break-word;overflow-wrap:break-word;"
    )

    def _status_block(r):
        st = r["status"]
        pb = html_lib.escape(str(r.get("playbook") or "ORB"))
        if st == "ACTIVE":
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#064e3b;color:#fbbf24;border:1px solid #10b981;'>★ ACTIVE — ENTER</span>"
                f"<div style='font-size:10.5px;color:#34d399;margin-top:3px;font-weight:600;line-height:1.25;'>{pb}</div>"
            )
        if st == "IN_TREND":
            note = "50% @ T1 +1.2R · SL at BE" if r.get("t1_booked") else ("SL Locked at BE" if r.get("sl_stage") != "INIT" else "Holding · Trail to T1")
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#0c4a6e;color:#7dd3fc;border:1px solid #0ea5e9;'>🔥 IN TREND — HOLD</span>"
                f"<div style='font-size:10.5px;color:#bae6fd;margin-top:3px;line-height:1.25;'>{pb} · {html_lib.escape(note)}</div>"
            )
        if st == "PENDING":
            if r.get("sl_breached_pending"):
                return (
                    f"<span class='s7-badge' style='{badge_base}background-color:#450a0a;color:#fca5a5;border:1px solid #dc2626;'>⚠ SL BREACHED</span>"
                    f"<div style='font-size:10px;color:#fca5a5;margin-top:3px;line-height:1.25;'>{html_lib.escape(r.get('pending_gate_note') or 'Invalidated vs Init SL')}</div>"
                )
            ord_t = "Buy-Close" if r["side"] == "LONG" else "Sell-Close"
            sub_note = r.get("pending_gate_note") or f"{ord_t} @ <b>{r['entry_trigger']:.2f}</b>"
            sub_html = sub_note if "<b>" in sub_note else html_lib.escape(sub_note)
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#1e3a8a;color:#bfdbfe;border:1px solid #3b82f6;'>⏳ {pb}</span>"
                f"<div style='font-size:10.2px;color:#93c5fd;margin-top:3px;line-height:1.25;'>{sub_html}</div>"
            )
        if st in ("TIME_VWAP_EXIT", "STALL_EXIT_10AM"):
            lbl = "⏱ 10AM STALL EXIT" if st == "STALL_EXIT_10AM" else "⏱ THETA/VWAP EXIT"
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#78350f;color:#fde68a;border:1px solid #d97706;'>{lbl}</span>"
                f"<div style='font-size:10.2px;color:#fed7aa;margin-top:3px;line-height:1.25;'>@ {r['exit_px']:.2f} · {html_lib.escape(r['exit_reason'])}</div>"
            )
        if st in ("TRAIL_EXIT", "EOD_EXIT"):
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#064e3b;color:#6ee7b7;border:1px solid #10b981;'>✅ {st.replace('_', ' ')}</span>"
                f"<div style='font-size:10.2px;color:#a7f3d0;margin-top:3px;line-height:1.25;'>@ {r['exit_px']:.2f} · {html_lib.escape(r['exit_reason'])}</div>"
            )
        if st == "SL_HIT":
            return (
                f"<span class='s7-badge' style='{badge_base}background-color:#450a0a;color:#fca5a5;border:1px solid #dc2626;'>⛔ SL HIT</span>"
                f"<div style='font-size:10.2px;color:#fca5a5;margin-top:3px;line-height:1.25;'>@ {r['exit_px']:.2f} ({r['realized_r']:+.1f}R) · {html_lib.escape(r['exit_reason'])}</div>"
            )
        return (
            f"<span class='s7-badge' style='{badge_base}background-color:#1e293b;color:#cbd5e1;border:1px solid #475569;'>⌛ EXPIRED</span>"
            f"<div style='font-size:10.2px;color:#94a3b8;margin-top:3px;line-height:1.25;'>{html_lib.escape(r['exit_reason'])}</div>"
        )

    def _ten_pillar_block(r):
        sc = r.get("scorecard_10p") or r.get("scorecard_9p") or {}
        pillars = sc.get("pillars") or []
        if not pillars:
            return (
                "<div style='font-size:10.5px;color:#94a3b8;margin-top:6px;'>No 10-Pillar scorecard</div>",
                "",
            )
        n_pil = int(sc.get("num_pillars") or len(pillars))
        max_pts = int(sc.get("max_points") or (n_pil * 5))
        tot = int(sc.get("total_50") if "total_50" in sc else sc.get("total_45", 0))
        ok_n = int(sc.get("pillars_good") or 0)
        all_ok = bool(sc.get("all_10_good", sc.get("all_9_good")))
        verdict = html_lib.escape(str(sc.get("verdict") or f"{ok_n}/{n_pil} ({tot}/{max_pts})"))
        if all_ok:
            h_bg, h_fg, h_brd = "#064e3b", "#fbbf24", "#10b981"
        elif ok_n >= (n_pil - 2):
            h_bg, h_fg, h_brd = "#1e3a8a", "#bfdbfe", "#3b82f6"
        else:
            h_bg, h_fg, h_brd = "#450a0a", "#fca5a5", "#dc2626"

        verdict_pill = (
            f"<div style='margin-top:4px;'>"
            f"<span class='s7-badge' style='display:inline-block;padding:2px 7px;border-radius:4px;"
            f"background-color:{h_bg};color:{h_fg};border:1px solid {h_brd};font-weight:700;font-size:10px;line-height:1.25;'>"
            f"{verdict}</span>"
            f"<span style='font-size:9.8px;color:#cbd5e1;margin-left:5px;white-space:nowrap;'>Min&nbsp;P:&nbsp;<b>{int(sc.get('min_pillar_score') or 0)}/5</b></span>"
            f"</div>"
        )

        chip_labels = {
            1: "Open", 2: "Post10", 3: "NoTrap", 4: "Timing", 5: "Option",
            6: "Regime", 7: "SL/Ext", 8: "Portf", 9: "OOS", 10: "Coil",
        }
        chip_tds = []
        broken_notes = []
        for p in pillars:
            ps = int(p.get("score") or 0)
            pid = int(p.get("id") or 0)
            lbl = html_lib.escape(chip_labels.get(pid, f"P{pid}"))
            if ps == 5:
                c_bg, c_fg, c_brd, c_cls = "#052e16", "#86efac", "#16a34a", "s7-chip-ok"
            elif ps >= min_pillar_score:
                c_bg, c_fg, c_brd, c_cls = "#172554", "#fbbf24", "#d97706", "s7-chip-warn"
            else:
                c_bg, c_fg, c_brd, c_cls = "#450a0a", "#fca5a5", "#dc2626", "s7-chip-fail"
            chip_tds.append(
                f"<td width='20%' align='center' valign='middle' bgcolor='{c_bg}' class='{c_cls}' "
                f"style='width:20%;background-color:{c_bg};border:1px solid {c_brd};border-radius:5px;"
                f"padding:4px 2px;color:{c_fg};text-align:center;line-height:1.2;' "
                f"title='{html_lib.escape(str(p.get('name') or ''))}'>"
                f"<div style='font-size:8.6px;font-weight:600;opacity:0.92;white-space:nowrap;overflow:hidden;'>P{pid} {lbl}</div>"
                f"<div style='font-size:11px;font-weight:800;margin-top:1px;white-space:nowrap;'>{ps}/5</div>"
                f"</td>"
            )
            for bi in (p.get("broken_items") or []):
                broken_notes.append(f"P{pid}·{bi}")

        cols_per_row = 5
        grid_rows = []
        for idx in range(0, len(chip_tds), cols_per_row):
            row_cells = chip_tds[idx:idx + cols_per_row]
            while len(row_cells) < cols_per_row:
                row_cells.append("<td width='20%'></td>")
            grid_rows.append(f"<tr>{''.join(row_cells)}</tr>")

        grid_html = (
            f"<table width='100%' cellpadding='0' cellspacing='3' border='0' "
            f"style='width:100%;border-collapse:separate;border-spacing:3px;table-layout:fixed;margin-top:4px;'>"
            f"{''.join(grid_rows)}</table>"
        )

        if broken_notes:
            shown = broken_notes[:8]
            extra = f" (+{len(broken_notes) - 8} more)" if len(broken_notes) > 8 else ""
            brk_items = "".join(
                f"<div class='s7-brk' style='font-size:10.3px;color:#fca5a5;margin-top:3px;line-height:1.35;word-wrap:break-word;overflow-wrap:break-word;'>✗ {html_lib.escape(b)}</div>"
                for b in shown
            ) + (f"<div style='font-size:9.8px;color:#94a3b8;margin-top:2px;'>{html_lib.escape(extra)}</div>" if extra else "")
            brk_html = (
                f"<div class='s7-brk-box' style='margin-top:6px;padding:6px 8px;background-color:#170d12;border:1px solid #450a0a;border-radius:6px;'>"
                f"{brk_items}</div>"
            )
        else:
            brk_html = (
                f"<div class='s7-ok' style='margin-top:6px;padding:6px 8px;background-color:#052e16;border:1px solid #16a34a;"
                f"border-radius:6px;font-size:10.5px;color:#86efac;font-weight:700;'>✓ All {max_pts} Global Solutions Intact (0 Broken)</div>"
            )

        return f"{grid_html}{brk_html}", verdict_pill

    def _render_stock_card(r, rank_num: int, sort_kind: str):
        uid = _row_uid(r)
        in_both = uid in dual["both_keys"]
        is_elite = bool(r.get("all_10_pillars_good", r.get("all_9_pillars_good")))
        card_bg = "#071a14" if (is_elite or in_both) else "#0f172a"
        card_brd = "#fbbf24" if in_both else ("#10b981" if is_elite else "#24344d")
        cell_bg = "#0a221b" if (is_elite or in_both) else "#111c2e"
        cell_brd = "#14532d" if (is_elite or in_both) else "#1e293b"

        is_opt_s = bool(r.get("is_option_strike"))
        is_ce_or_long = (r.get("opt_type") == "CE") if is_opt_s else (r["side"] == "LONG")
        dir_c = "#34d399" if is_ce_or_long else "#f87171"
        dir_bg = "#052e16" if is_ce_or_long else "#450a0a"
        mv_c = "#34d399" if float(r.get("move_r") or 0.0) >= 0 else "#f87171"
        sl_c = "#34d399" if r.get("sl_stage") != "INIT" else "#fbbf24"
        rv_col = "#c084fc" if r.get("is_session_surge") else "#38bdf8"
        open_rv = float(r.get("open_rvol", r["rvol"]) or 0.0)
        cum_rv = float(r.get("cum_rvol", r["rvol"]) or 0.0)
        sec_lbl = html_lib.escape(_fmt_offset_tag(r) if is_opt_s else str(r.get("sector") or "OTHER"))

        p10_ok = int(r.get("pillars_good_10") or r.get("pillars_good_9") or 0)
        p10_tot = int(r.get("pillar_total_50") or r.get("pillar_total_45") or 0)
        rk_p = dual["rank_pillars"].get(uid)
        rk_s = dual["rank_score"].get(uid)

        # Rank & Sort-Key Ribbon (makes List 1 vs List 2 & Both-List overlap unmistakable at a glance!)
        primary_metric = (
            f"<b>#{rank_num}</b> · <b style='color:#fbbf24;'>{p10_ok}/10 Pillars</b> ({p10_tot}/50)"
            if sort_kind == "pillars"
            else f"<b>#{rank_num}</b> · <b style='color:#38bdf8;'>{p10_tot}/50 Score</b> ({p10_ok}/10)"
        )
        both_badge = (
            f"<span class='s7-badge' style='display:inline-block;padding:2px 6px;border-radius:4px;"
            f"background-color:#78350f;color:#fef08a;border:1px solid #f59e0b;font-weight:800;font-size:9.5px;margin-left:5px;'>"
            f"★ BOTH LISTS (#{rk_p} P · #{rk_s} S)</span>"
            if in_both
            else ""
        )

        tags = []
        if is_opt_s:
            tags.append(f"Spot {r.get('underlying_symbol', '')} {float(r.get('underlying_spot') or 0):.1f}")
            if r.get("expiry_label"):
                tags.append(str(r["expiry_label"]))
            if r.get("bsm_iv_pct") is not None and r.get("underlying_rv_pct") is not None:
                tags.append(f"BSM IV {float(r['bsm_iv_pct']):.1f}% vs RV {float(r['underlying_rv_pct']):.1f}%")
        else:
            if r.get("is_nr7"):
                tags.append("NR7")
            if r.get("is_narrow_cpr"):
                tags.append("NarrowCPR")
        tags.append(f"N20:{r.get('noise_20', 0):.2f}")
        tags.append(str(r.get("opening_type") or "").replace("OPEN_", ""))
        tag_line = " · ".join(t for t in tags if t)

        qt = html_lib.escape(str(r.get("qualify_time") or "--"))
        q_lbl = "Sess" if r.get("is_session_surge") else "Open"
        et = html_lib.escape(str(r.get("entry_time") or ""))
        xt = html_lib.escape(str(r.get("exit_time") or ""))
        if et:
            e_tag = "Flip" if r.get("trap_flipped") else ("Re-Ent" if r.get("reentry_count", 0) > 0 else "Ent")
            ent_time_html = f"<span style='color:#34d399;font-weight:700;'>{e_tag}: {et}</span>"
        else:
            ent_time_html = "<span style='color:#94a3b8;'>Ent: --</span>"
        xt_html = f" · <span style='color:#f87171;'>Exit: {xt}</span>" if xt else ""

        si = r.get("strike_info") or {}
        stk_name = si.get("contract") or "CASH / FUT"
        dte_val = si.get("dte")
        mon_tag = f"{si.get('moneyness')} ({si.get('est_delta', 0.64):.2f}Δ)" if si.get("moneyness") else ""
        dte_tag = f" · {dte_val}d DTE" if dte_val is not None else ""
        roll_tag = " [ROLLED]" if (si.get("rolled_next_month") and not is_opt_s) else ""
        meta_strike = (mon_tag + dte_tag + roll_tag).lstrip(" ·")

        spread_hint = ""
        if si.get("use_debit_spread") and si.get("debit_spread_contract"):
            spread_hint = f"<div style='font-size:9.8px;color:#c084fc;margin-top:2px;line-height:1.25;word-wrap:break-word;'>High-IV {html_lib.escape(si['debit_spread_contract'])}</div>"

        oq = r.get("opt_quote")
        if isinstance(oq, dict) and oq.get("opt_ltp", 0) > 0:
            is_liq = oq.get("liquid_ok") if "liquid_ok" in oq else oq.get("liquid", (oq.get("opt_spread_pct") is not None and float(oq.get("opt_spread_pct")) <= DEFAULT_MAX_OPT_SPREAD_PCT))
            sp_col = "#34d399" if is_liq else "#f87171"
            fb_txt = f" · <b>{html_lib.escape(oq['fallback_vehicle'])}</b>" if oq.get("fallback_vehicle") else ""
            sp_disp = f"Spr {float(oq['opt_spread_pct']):.2f}%" if oq.get("opt_spread_pct") is not None else "No Depth"
            oq_line = f"<div style='font-size:9.8px;color:{sp_col};margin-top:2px;line-height:1.25;'>Opt ₹{oq['opt_ltp']:.2f} · {sp_disp} · OI {oq['opt_oi']:,}{fb_txt}</div>"
        elif si.get("contract"):
            oq_line = "<div style='font-size:9.4px;color:#94a3b8;margin-top:2px;font-style:italic;'>Replay / Offline · Turnover Proxy</div>"
        else:
            oq_line = ""

        is_pending = (r["status"] == "PENDING")
        if is_pending:
            dist_trig_pct = ((r["entry_px"] - r["ltp"]) / max(r["ltp"], EPS)) * 100.0 * (1 if r["side"] == "LONG" else -1)
            trig_sub_txt = (
                "Wait VWAP Pullback"
                if r.get("is_extended_open")
                else ("Crossed Trig" if dist_trig_pct <= 0 else f"To Trig {dist_trig_pct:+.2f}%")
            )
            excr_html = (
                f"<div style='font-size:10.8px;font-weight:700;color:{'#34d399' if r['day_chg_pct'] >= 0 else '#f87171'};margin-top:3px;'>Day {r['day_chg_pct']:+.2f}%</div>"
                f"<div style='font-size:9.8px;color:#94a3b8;margin-top:1px;'>{trig_sub_txt}</div>"
            )
            ent_lbl = "Trig"
        else:
            excr_html = (
                f"<div style='font-size:10.8px;font-weight:700;color:{mv_c};margin-top:3px;'>{r['move_r']:+.2f}R ({r['day_chg_pct']:+.2f}%)</div>"
                f"<div style='font-size:9.8px;color:#94a3b8;margin-top:1px;'>MAE -{r.get('mae_r', 0):.1f}R · MFE +{r.get('mfe_r', 0):.1f}R</div>"
            )
            ent_lbl = "Ent"

        sl_basis_short = (
            str(r.get("sl_basis") or "")
            .replace("30% Daily ATR", "30% ATR")
            .replace("20% Daily ATR", "20% ATR")
            .replace("10% Daily ATR", "10% ATR")
            .replace("Struct/VWAP", "VWAP/Struct")
        )
        chand_line = (
            f"<div style='font-size:10px;color:#cbd5e1;margin-top:2px;'>Chand: <b>{r.get('chandelier_sl', 0):.2f}</b> · 50/30/20%</div>"
            if (not is_pending and r.get("chandelier_sl", 0) > 0)
            else "<div style='font-size:9.8px;color:#94a3b8;margin-top:2px;'>Trail: Post-Entry · 50/30/20%</div>"
        )
        strike_box_lbl = "Option Strike · Expiry &amp; Qty" if is_opt_s else "ITM-1 Strike &amp; Qty"
        sl_box_lbl = "Option Premium SL" if is_opt_s else "Anti-Wick Stop-Loss"

        pillar_body_html, verdict_pill = _ten_pillar_block(r)

        return (
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='{card_bg}' class='s7-stock-card' "
            f"style='width:100%;margin-top:10px;background-color:{card_bg};border:1px solid {card_brd};border-radius:10px;"
            f"border-collapse:separate;page-break-inside:avoid;break-inside:avoid;'>"
            f"<tr><td style='padding:11px 12px;'>"
            # Rank / Dual-List Strip
            f"<div style='font-size:10.5px;color:#e2e8f0;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid #1e293b;line-height:1.4;'>"
            f"{primary_metric}{both_badge}"
            f"</div>"
            # 1) CARD HEADER
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' style='width:100%;border-collapse:collapse;'>"
            f"<tr>"
            f"<td class='s7-stack' width='58%' valign='top' align='left' style='vertical-align:top;padding:0 6px 6px 0;'>"
            f"<div style='line-height:1.35;'>"
            f"<span class='s7-gold' style='font-weight:800;color:#fbbf24;font-size:15px;letter-spacing:0.2px;'>{html_lib.escape(r['symbol'])}</span>&nbsp;"
            f"<span class='s7-sec' style='display:inline-block;padding:1px 5px;border-radius:3px;background-color:#1e293b;color:#cbd5e1;font-size:9px;font-weight:700;border:1px solid #334155;vertical-align:middle;'>{sec_lbl}</span>&nbsp;"
            f"<span class='s7-dir-pill' style='display:inline-block;padding:1px 6px;border-radius:3px;background-color:{dir_bg};color:{dir_c};font-size:9.5px;font-weight:800;border:1px solid {dir_c};vertical-align:middle;'>{html_lib.escape(r['action_label'])}</span>"
            f"</div>"
            f"<div style='font-size:10.8px;color:#e2e8f0;margin-top:4px;line-height:1.35;'>"
            f"RVOL <b style='color:{rv_col};font-size:12px;'>{r['rvol']:.1f}x</b> "
            f"<span style='color:#94a3b8;font-size:10px;'>(O:{open_rv:.1f} · S:{cum_rv:.1f})</span> &nbsp;|&nbsp; "
            f"ORB <b>{r['orb_low']:.2f}–{r['orb_high']:.2f}</b>"
            f"</div>"
            f"<div style='font-size:9.8px;color:#7dd3fc;margin-top:2px;line-height:1.3;'>{html_lib.escape(tag_line)}</div>"
            f"</td>"
            f"<td class='s7-stack s7-stack-right' width='42%' valign='top' align='right' style='vertical-align:top;padding:0 0 6px 0;text-align:right;'>"
            f"{_status_block(r)}"
            f"{verdict_pill}"
            f"</td>"
            f"</tr></table>"
            # 2) 2x2 FLUID EXECUTION GRID
            f"<table width='100%' cellpadding='0' cellspacing='4' border='0' "
            f"style='width:100%;border-collapse:separate;border-spacing:4px;table-layout:fixed;margin-top:4px;'>"
            f"<tr>"
            f"<td width='50%' valign='top' bgcolor='{cell_bg}' class='s7-cell' "
            f"style='width:50%;background-color:{cell_bg};border:1px solid {cell_brd};border-radius:6px;padding:7px 8px;vertical-align:top;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<div style='font-size:8.8px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;'>{strike_box_lbl}</div>"
            f"<div class='s7-strong' style='font-size:11.5px;font-weight:700;color:#f8fafc;margin-top:2px;line-height:1.25;'>{html_lib.escape(stk_name)}</div>"
            f"<div style='font-size:9.8px;color:#cbd5e1;font-weight:600;margin-top:1px;line-height:1.25;'>{html_lib.escape(meta_strike)}</div>"
            f"{oq_line}{spread_hint}"
            f"<div style='font-size:9.8px;color:#cbd5e1;margin-top:2px;line-height:1.25;'>{html_lib.escape(r['qty_label'])}</div>"
            f"</td>"
            f"<td width='50%' valign='top' bgcolor='{cell_bg}' class='s7-cell' "
            f"style='width:50%;background-color:{cell_bg};border:1px solid {cell_brd};border-radius:6px;padding:7px 8px;vertical-align:top;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<div style='font-size:8.8px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;'>Timing · Trig / LTP</div>"
            f"<div style='font-size:10px;color:#cbd5e1;margin-top:2px;line-height:1.3;'>"
            f"<b class='s7-gold' style='color:#fbbf24;'>Q: {qt}</b> ({q_lbl}) · {ent_time_html}{xt_html}</div>"
            f"<div style='font-size:11.2px;color:#cbd5e1;margin-top:3px;line-height:1.3;'>"
            f"{ent_lbl} <b class='s7-strong' style='color:#f8fafc;'>{r['entry_px']:.2f}</b> &nbsp;·&nbsp; "
            f"LTP <b class='s7-strong' style='color:#f8fafc;'>{r['ltp']:.2f}</b></div>"
            f"{excr_html}"
            f"</td>"
            f"</tr>"
            f"<tr>"
            f"<td width='50%' valign='top' bgcolor='{cell_bg}' class='s7-cell' "
            f"style='width:50%;background-color:{cell_bg};border:1px solid {cell_brd};border-radius:6px;padding:7px 8px;vertical-align:top;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<div style='font-size:8.8px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;'>{sl_box_lbl}</div>"
            f"<div style='margin-top:2px;line-height:1.3;'>"
            f"<b style='color:{'#f87171' if r.get('sl_breached_pending') else sl_c};font-size:12.5px;'>{r['spot_sl']:.2f}</b> "
            f"<span style='font-size:9.8px;color:#cbd5e1;font-weight:600;'>({'BREACHED' if r.get('sl_breached_pending') else html_lib.escape(r['sl_stage'])})</span>"
            f"</div>"
            f"<div style='font-size:9.8px;color:#94a3b8;margin-top:1px;line-height:1.25;'>Risk {r['risk_pct']:.2f}% · {html_lib.escape(sl_basis_short)}</div>"
            f"</td>"
            f"<td width='50%' valign='top' bgcolor='{cell_bg}' class='s7-cell' "
            f"style='width:50%;background-color:{cell_bg};border:1px solid {cell_brd};border-radius:6px;padding:7px 8px;vertical-align:top;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<div style='font-size:8.8px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;'>3-Stage Exit Ladder</div>"
            f"<div style='margin-top:2px;line-height:1.3;font-size:11.5px;'>"
            f"<b style='color:#34d399;'>T1 {r['target_1']:.2f}</b> &nbsp;·&nbsp; <b style='color:#38bdf8;'>T2 {r.get('target_2', 0):.2f}</b>"
            f"</div>"
            f"{chand_line}"
            f"</td>"
            f"</tr></table>"
            # 3) 10-PILLAR × 5-SOLUTION MATRIX (5x2) + FULL-WIDTH BROKEN SOLUTIONS
            f"<div style='font-size:9px;color:#94a3b8;font-weight:700;text-transform:uppercase;letter-spacing:0.4px;margin-top:7px;'>10-Pillar × 5-Solution Scorecard (0–50)</div>"
            f"{pillar_body_html}"
            f"</td></tr></table>"
        )

    def _render_ranked_section(title: str, subtitle: str, rows, sort_kind: str, accent: str, empty_msg: str, highlight_border: str = "#334155"):
        if not rows:
            return (
                f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0f172a' "
                f"class='s7-card' style='width:100%;margin-top:14px;background-color:#0f172a;border:1px solid {highlight_border};border-radius:8px;border-collapse:separate;'>"
                f"<tr><td style='padding:11px 13px;'>"
                f"<div style='font-size:12.5px;font-weight:700;color:{accent};line-height:1.3;'>{title} (0)</div>"
                f"<div style='font-size:10.5px;color:#94a3b8;margin-top:4px;line-height:1.35;'>{html_lib.escape(empty_msg)}</div>"
                f"</td></tr></table>"
            )
        cards_html = "".join(_render_stock_card(r, idx_i, sort_kind) for idx_i, r in enumerate(rows, 1))
        return (
            f"<div style='margin-top:16px;'>"
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' style='width:100%;border-collapse:collapse;'>"
            f"<tr><td style='padding:0 2px 2px 2px;'>"
            f"<div style='font-size:13px;font-weight:800;color:{accent};line-height:1.3;'>{title} ({len(rows)})</div>"
            f"<div style='font-size:10.5px;color:#94a3b8;margin-top:2px;line-height:1.35;'>{html_lib.escape(subtitle)}</div>"
            f"</td></tr></table>"
            f"{cards_html}"
            f"</div>"
        )

    # Market Regime & Sector Rotation Banner
    regime_bar = ""
    if isinstance(regime_ctx, dict):
        rb = regime_ctx["regime_bias"]
        rb_col = "#34d399" if "BULL" in rb else ("#f87171" if "BEAR" in rb else ("#38bdf8" if "ROTATION" in rb else "#fbbf24"))
        top_s = ", ".join(regime_ctx.get("top_sectors") or []) or "--"
        bot_s = ", ".join(regime_ctx.get("bottom_sectors") or []) or "--"
        adv_n = int(regime_ctx.get("advances") or 0)
        dec_n = int(regime_ctx.get("declines") or 0)
        adv_p = float(regime_ctx.get("adv_pct", (adv_n / max(1, adv_n + dec_n)) * 100.0))
        regime_bar = (
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0f172a' class='s7-subcard' "
            f"style='width:100%;margin-top:8px;background-color:#0f172a;border:1px solid #1e293b;border-radius:6px;border-collapse:separate;'>"
            f"<tr><td style='padding:9px 11px;font-size:11px;color:#e2e8f0;line-height:1.5;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<b style='color:{rb_col};'>REGIME: {html_lib.escape(rb)} ({regime_ctx.get('regime_size_mult', 1.0):.2f}x Size)</b> &nbsp;|&nbsp; "
            f"NIFTY 50: <b>{regime_ctx['nifty_chg_pct']:+.2f}%</b> ({html_lib.escape(regime_ctx['nifty_vs_vwap'])} VWAP · ER <b>{regime_ctx.get('nifty_er', 0):.2f}</b> · {html_lib.escape(regime_ctx['nifty_orb_state'])})<br/>"
            f"Breadth: <b>{regime_ctx['breadth_vwap_pct']:.1f}% &gt;VWAP</b> · Vol-Breadth <b>{regime_ctx.get('vol_breadth_pct', 50):.1f}%</b> · Dispersion σ<sub>XS</sub> <b>{regime_ctx.get('dispersion_pct', 0):.2f}%</b> · "
            f"Adv <b style='color:#34d399;'>{adv_n}</b> / Dec <b style='color:#f87171;'>{dec_n}</b> (<b>{adv_p:.1f}%</b>)"
            f"<div style='margin-top:4px;font-size:10.5px;color:#cbd5e1;'>"
            f"Leaders: <b style='color:#34d399;'>{html_lib.escape(top_s)}</b> &nbsp;|&nbsp; "
            f"Laggards: <b style='color:#f87171;'>{html_lib.escape(bot_s)}</b>"
            f"</div></td></tr></table>"
        )

    # Expiry & ±5 Strike Window Banner (shown in INDEX_OPTIONS or whenever custom --expiry is passed)
    expiry_bar = ""
    if isinstance(expiry_meta, dict) and (is_idx_mode or str(expiry_meta.get("choice") or "current").lower() not in ("", "current", "near", "0")):
        sw = int(expiry_meta.get("strike_steps") or DEFAULT_INDEX_STRIKE_WINDOW)
        exp_sum = html_lib.escape(str(expiry_meta.get("summary") or expiry_meta.get("choice") or "current"))
        avail_exps = ", ".join((expiry_meta.get("available_expiries") or [])[:6]) or "--"
        st_eval = int(expiry_meta.get("strikes_evaluated") or len(valid_strikes))
        st_qual = int(expiry_meta.get("strikes_qualified") if expiry_meta.get("strikes_qualified") is not None else len(valid_strikes))
        st_desc = f"{st_qual} qualified of {st_eval} evaluated" if st_eval > 0 else f"{st_eval} strikes evaluated"
        strike_win_html = (
            f" &nbsp;|&nbsp; Strike Window: <b style='color:#fbbf24;'>Strictly ±{sw} Strikes</b> around Index Spot ({st_desc})"
            if is_idx_mode else ""
        )
        expiry_bar = (
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0c1b2e' class='s7-subcard' "
            f"style='width:100%;margin-top:8px;background-color:#0c1b2e;border:1px solid #0284c7;border-radius:6px;border-collapse:separate;'>"
            f"<tr><td style='padding:8px 11px;font-size:10.5px;color:#e0f2fe;line-height:1.45;word-wrap:break-word;overflow-wrap:break-word;'>"
            f"<b style='color:#38bdf8;'>EXPIRY SELECTION:</b> <b>{exp_sum}</b>"
            f"{strike_win_html}<br/>"
            f"<span style='font-size:9.8px;color:#93c5fd;'>Upcoming Expiries: {html_lib.escape(avail_exps)} · Use <code>--expiry current|next|next2|monthly|YYYY-MM-DD</code></span>"
            f"</td></tr></table>"
        )

    # Underlying Index Overview Table (for INDEX_OPTIONS mode)
    idx_overview_html = ""
    if is_idx_mode and valid_sel:
        idx_trs = []
        for r in valid_sel:
            p10_ok = int(r.get("pillars_good_10") or 0)
            p10_tot = int(r.get("pillar_total_50") or 0)
            chg_c = "#34d399" if float(r.get("day_chg_pct") or 0) >= 0 else "#f87171"
            idx_trs.append(
                f"<tr style='border-bottom:1px solid #1e293b;'>"
                f"<td style='padding:7px 6px;font-weight:800;color:#fbbf24;'>{html_lib.escape(r['symbol'])}</td>"
                f"<td style='padding:7px 4px;text-align:right;font-weight:700;color:#f8fafc;white-space:nowrap;'>{r['ltp']:.1f}</td>"
                f"<td style='padding:7px 4px;text-align:right;font-weight:700;color:{chg_c};white-space:nowrap;'>{r['day_chg_pct']:+.2f}%</td>"
                f"<td style='padding:7px 4px;text-align:center;color:#cbd5e1;white-space:nowrap;'>{html_lib.escape(r['action_label'])}</td>"
                f"<td style='padding:7px 6px;text-align:right;font-weight:700;color:#7dd3fc;white-space:nowrap;'>{p10_ok}/10 ({p10_tot}/50)</td>"
                f"</tr>"
            )
        idx_overview_html = (
            f"<div style='margin-top:14px;border:1px solid #334155;border-radius:8px;overflow:hidden;page-break-inside:avoid;break-inside:avoid;'>"
            f"<div style='background-color:#111827;padding:8px 10px;font-size:11.5px;font-weight:800;color:#38bdf8;'>UNDERLYING INDEX SPOT OVERVIEW ({len(valid_sel)})</div>"
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0f172a' class='s7-tbl' style='width:100%;border-collapse:collapse;font-size:10.5px;background-color:#0f172a;color:#e2e8f0;'>"
            f"<thead><tr bgcolor='#111827' style='background-color:#111827;color:#cbd5e1;font-size:9.2px;text-transform:uppercase;border-bottom:1px solid #334155;'>"
            f"<th style='padding:6px;text-align:left;'>Index</th><th style='padding:6px 4px;text-align:right;'>Spot</th>"
            f"<th style='padding:6px 4px;text-align:right;'>Day %</th><th style='padding:6px 4px;text-align:center;'>Bias</th>"
            f"<th style='padding:6px;text-align:right;'>10-Pillar</th></tr></thead>"
            f"<tbody>{''.join(idx_trs)}</tbody></table></div>"
        )

    # ★ Stand-Aside Guard Banner (when ALL underlying indices or strikes are weak in INDEX_OPTIONS mode)
    no_trade_banner = ""
    weak_idx_regime = False
    if is_idx_mode:
        best_idx_p10 = max((int(r.get("pillars_good_10") or 0) for r in valid_sel), default=0)
        best_str_p10 = max((int(r.get("pillars_good_10") or 0) for r in primary_pool), default=0)
        if not primary_pool or best_idx_p10 < 7 or best_str_p10 < 8:
            weak_idx_regime = True
            reg_b_h = html_lib.escape(str((regime_ctx or {}).get("regime_bias") or "SELECTIVE / CHOP"))
            sa_note = (
                "0 underlying indices passed Elder Screen-1 (Market Tide) &amp; ≥ 7/10 Institutional Underlying Qualification — <b>Stay Cash / Stand Aside</b>."
                if not primary_pool
                else "Rankings below are <b>Watchlist-Only</b> until an underlying Index clears ≥ 7/10 and a strike confirms breakout."
            )
            no_trade_banner = (
                f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#3b0a0a' class='s7-card' "
                f"style='width:100%;margin-top:14px;background-color:#3b0a0a;border:1px solid #ef4444;border-radius:10px;border-collapse:separate;page-break-inside:avoid;break-inside:avoid;'>"
                f"<tr><td style='padding:10px 12px;font-size:11px;color:#fecaca;line-height:1.45;'>"
                f"<b style='color:#f87171;font-size:12px;'>⛔ STAND ASIDE — NO HIGH-CONVICTION INDEX TRADE</b><br/>"
                f"Best Underlying Index: <b>{best_idx_p10}/10</b> (need ≥ 7/10) &nbsp;·&nbsp; "
                f"Best Option Strike: <b>{best_str_p10}/10</b> (need ≥ 8/10) &nbsp;·&nbsp; Regime: <b>{reg_b_h}</b>.<br/>"
                f"<span style='color:#fca5a5;font-size:10px;'>{sa_note}</span>"
                f"</td></tr></table>"
            )

    # ★ PASSED BOTH TOP-5 LISTS Executive Callout Banner
    entity_plural = "INDEX OPTION STRIKES (±5 OF SPOT)" if use_strike_lists else "STOCKS"
    if dual["both_rows"]:
        both_rows_html = []
        b_card_bg = "#111827" if weak_idx_regime else "#071a14"
        b_card_brd = "#64748b" if weak_idx_regime else "#f59e0b"
        b_row_bg = "#0f172a" if weak_idx_regime else "#062318"
        b_row_brd = "#334155" if weak_idx_regime else "#16a34a"
        b_sub_txt = (
            "⚠ Watchlist Only — Ranked in both Top-5 lists, but NO strike clears high-conviction threshold yet"
            if weak_idx_regime
            else f"Qualified in Top {k} by Pillars Cleared (/10) AND Top {k} by Total Score (/50) simultaneously"
        )
        for br in dual["both_rows"]:
            buid = _row_uid(br)
            bp_ok = int(br.get("pillars_good_10") or 0)
            bp_tot = int(br.get("pillar_total_50") or 0)
            br_p = dual["rank_pillars"].get(buid, "-")
            br_s = dual["rank_score"].get(buid, "-")
            b_tag = f" · {_fmt_offset_tag(br)}" if br.get("is_option_strike") else f" · {br.get('sector', '')}"
            both_rows_html.append(
                f"<div style='margin-top:5px;padding:6px 8px;background-color:{b_row_bg};border:1px solid {b_row_brd};border-radius:6px;font-size:10.8px;line-height:1.35;'>"
                f"<b class='s7-gold' style='color:#fbbf24;'>★ {html_lib.escape(br['symbol'])}</b> "
                f"<span style='color:#86efac;font-weight:700;'>{html_lib.escape(br['action_label'])}</span>"
                f"<span style='color:#94a3b8;font-size:9.8px;'>{html_lib.escape(b_tag)}</span><br/>"
                f"<span style='color:#e2e8f0;'>List 1 (Pillars): <b>#{br_p} ({bp_ok}/10)</b> &nbsp;·&nbsp; "
                f"List 2 (Score): <b>#{br_s} ({bp_tot}/50)</b> &nbsp;·&nbsp; Status: <b>{html_lib.escape(br['status'])}</b></span>"
                f"</div>"
            )
        both_banner = (
            f"{no_trade_banner}"
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='{b_card_bg}' class='s7-card' "
            f"style='width:100%;margin-top:14px;background-color:{b_card_bg};border:1px solid {b_card_brd};border-radius:10px;border-collapse:separate;page-break-inside:avoid;break-inside:avoid;'>"
            f"<tr><td style='padding:11px 13px;'>"
            f"<div class='s7-gold' style='font-size:12.8px;font-weight:800;color:#fbbf24;line-height:1.3;'>"
            f"★ {entity_plural} PASSING BOTH TOP-{k} LISTS ({len(dual['both_rows'])})"
            f"</div>"
            f"<div style='font-size:10.2px;color:{'#fde68a' if weak_idx_regime else '#a7f3d0'};margin-top:2px;line-height:1.35;'>"
            f"{b_sub_txt}"
            f"</div>"
            f"{''.join(both_rows_html)}"
            f"</td></tr></table>"
        )
    else:
        empty_both_tail = (
            "0 strikes qualified under Elder Screen-1 (Market Tide) &amp; Natenberg/McMillan underlying-driven rules — stay cash."
            if (use_strike_lists and not primary_pool)
            else "Inspect List 1 &amp; List 2 below."
        )
        both_banner = (
            f"{no_trade_banner}"
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0f172a' class='s7-card' "
            f"style='width:100%;margin-top:14px;background-color:#0f172a;border:1px solid #334155;border-radius:8px;border-collapse:separate;'>"
            f"<tr><td style='padding:10px 12px;font-size:10.8px;color:#94a3b8;'>"
            f"<b style='color:#fbbf24;'>★ {entity_plural} PASSING BOTH TOP-{k} LISTS (0)</b> — {empty_both_tail}"
            f"</td></tr></table>"
        )

    # Head-to-Head Model Comparison
    cmp_block = ""
    if isinstance(compare_res, dict) and compare_res.get("rows"):
        win_strat = (compare_res.get("winner") or {}).get("strategy")
        c_rows = []
        for r in compare_res["rows"]:
            is_w = (r["strategy"] == win_strat)
            bg = "#064e3b" if is_w else "#0f172a"
            c_rows.append(
                f"<tr bgcolor='{bg}' style='background-color:{bg};border-bottom:1px solid #1e293b;'>"
                f"<td style='padding:7px 6px;font-weight:700;color:{'#fbbf24' if is_w else '#e2e8f0'};word-wrap:break-word;'>{html_lib.escape(r['label'])}{' ★' if is_w else ''}</td>"
                f"<td style='padding:7px 4px;text-align:right;white-space:nowrap;'>{r['trades']} ({r['win_rate']:.0f}%)</td>"
                f"<td style='padding:7px 4px;text-align:right;font-weight:700;white-space:nowrap;color:{'#34d399' if r.get('net_friction_r', 0) >= 0 else '#f87171'};'>{r.get('net_friction_r', r['total_r']):+.1f}R</td>"
                f"<td style='padding:7px 4px;text-align:right;white-space:nowrap;'>PF {r['profit_factor']:.2f}</td>"
                f"<td style='padding:7px 6px;text-align:right;color:#fbbf24;font-weight:700;white-space:nowrap;'>{r.get('all10_total_r', r.get('all9_total_r', 0.0)):+.1f}R</td>"
                f"</tr>"
            )
        cmp_block = (
            f"<div style='margin-top:14px;border:1px solid #10b981;border-radius:8px;overflow:hidden;'>"
            f"<div style='background-color:#111827;padding:8px 10px;font-size:11.5px;font-weight:700;color:#fbbf24;'>★ HEAD-TO-HEAD MODEL BENCHMARK (NET OF NSE FRICTION)</div>"
            f"<table width='100%' cellpadding='0' cellspacing='0' border='0' bgcolor='#0b111b' class='s7-tbl' style='width:100%;border-collapse:collapse;font-size:10.5px;background-color:#0b111b;color:#e2e8f0;'>"
            f"<thead><tr bgcolor='#111827' style='background-color:#111827;color:#cbd5e1;font-size:9.2px;text-transform:uppercase;border-bottom:1px solid #334155;'>"
            f"<th style='padding:7px 6px;text-align:left;'>Model</th><th style='padding:7px 4px;text-align:right;'>Trd (Win)</th>"
            f"<th style='padding:7px 4px;text-align:right;'>Net R</th><th style='padding:7px 4px;text-align:right;'>PF</th>"
            f"<th style='padding:7px 6px;text-align:right;'>10/10 R</th></tr></thead>"
            f"<tbody>{''.join(c_rows)}</tbody></table></div>"
        )

    bt_bar = (
        f"<pre class='s7-subcard' style='margin-top:10px;padding:10px 12px;background-color:#0f172a;border:1px solid #334155;border-radius:8px;color:#86efac;font-size:10.8px;white-space:pre-wrap;word-wrap:break-word;'>{html_lib.escape(backtest_text)}</pre>"
        if backtest_text
        else ""
    )

    empty_l1 = (
        "No index option strikes qualified under Elder Screen-1 (Market Tide) & Natenberg/McMillan underlying-driven rules — stay cash."
        if use_strike_lists
        else "No qualifying setups in this snapshot for List 1."
    )
    empty_l2 = (
        "No index option strikes qualified under Elder Screen-1 (Market Tide) & Natenberg/McMillan underlying-driven rules — stay cash."
        if use_strike_lists
        else "No qualifying setups in this snapshot for List 2."
    )
    list1_html = _render_ranked_section(
        f"LIST 1 — TOP {k} {entity_plural} BY PILLARS CLEARED (OUT OF 10)",
        f"Sorted strictly by count of Pillars passing ≥ {min_pillar_score}/5 (10/10 → 9/10 → ...), tie-broken by Total Score /50",
        dual["by_pillars"], "pillars", "#fbbf24",
        empty_l1,
        highlight_border="#10b981",
    )
    list2_html = _render_ranked_section(
        f"LIST 2 — TOP {k} {entity_plural} BY TOTAL SCORE (OUT OF 50)",
        "Sorted strictly by total points out of 50 (50/50 → 49/50 → ...), tie-broken by Pillars Cleared /10",
        dual["by_score"], "score", "#38bdf8",
        empty_l2,
        highlight_border="#0284c7",
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<meta name="x-apple-disable-message-reformatting"/>
<title>System 7 v3 — 10-Pillar Dual Top-{k} Engine ({html_lib.escape(mode)})</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:0; -webkit-text-size-adjust:100%; -ms-text-size-adjust:100%; }}
  @media only screen and (max-width: 600px) {{
    .s7-wrap {{ padding: 6px !important; }}
    .s7-stack {{ display: block !important; width: 100% !important; padding-right: 0 !important; }}
    .s7-stack-right {{ text-align: left !important; padding-top: 4px !important; }}
    .s7-hdr-badge-td {{ text-align: left !important; padding-top: 8px !important; }}
    .s7-title {{ font-size: 14px !important; }}
  }}
  @media print {{
    body {{ background:#ffffff !important; color:#0f172a !important; padding:6px !important; }}
    .s7-stock-card {{ break-inside:avoid !important; page-break-inside:avoid !important; background:#ffffff !important; border-color:#94a3b8 !important; }}
    .s7-card, .s7-subcard, .s7-cell, .s7-tbl, .s7-tbl tr, .s7-tbl thead tr {{ background:#ffffff !important; color:#0f172a !important; border-color:#cbd5e1 !important; }}
    .s7-brk-box {{ background:#fef2f2 !important; border-color:#fca5a5 !important; }}
    .s7-card td, .s7-subcard td, .s7-stock-card td, .s7-card div, .s7-subcard div, .s7-stock-card div, .s7-cell div {{ color:#1e293b !important; }}
    .s7-stock-card span {{ color:#334155 !important; }}
    .s7-card b, .s7-subcard b, .s7-stock-card b, .s7-strong {{ color:#0f172a !important; }}
    .s7-gold {{ color:#92400e !important; }}
    .s7-sec {{ background:#f1f5f9 !important; color:#1e293b !important; border-color:#94a3b8 !important; }}
    .s7-dir-pill {{ background:#f1f5f9 !important; color:#0f172a !important; border-color:#475569 !important; }}
    .s7-badge {{ background:#f8fafc !important; color:#0f172a !important; border-color:#475569 !important; }}
    .s7-chip-ok, .s7-chip-ok div {{ background:#dcfce7 !important; color:#14532d !important; border-color:#86efac !important; }}
    .s7-chip-warn, .s7-chip-warn div {{ background:#fef3c7 !important; color:#78350f !important; border-color:#fcd34d !important; }}
    .s7-chip-fail, .s7-chip-fail div {{ background:#fee2e2 !important; color:#7f1d1d !important; border-color:#fca5a5 !important; }}
    .s7-brk {{ color:#b91c1c !important; }}
    .s7-ok {{ background:#dcfce7 !important; color:#14532d !important; border-color:#86efac !important; }}
  }}
</style>
</head>
<body bgcolor="#0b111b" style="margin:0;padding:0;background-color:#0b111b;color:#e2e8f0;font-family:Inter,system-ui,-apple-system,Segoe UI,Arial,sans-serif;">
  <div class="s7-wrap" style="max-width:820px;width:100%;box-sizing:border-box;margin:0 auto;padding:10px;">
    <table width="100%" cellpadding="0" cellspacing="0" border='0' bgcolor="#111827" class="s7-card" style="width:100%;background-color:#111827;border:1px solid {'#ef4444' if weak_idx_regime else '#10b981'};border-radius:10px;border-collapse:separate;">
      <tr><td style="padding:13px 14px;">
        <table width="100%" cellpadding="0" cellspacing="0" border="0" style="width:100%;border-collapse:collapse;">
          <tr>
            <td class="s7-stack" align="left" style="vertical-align:middle;padding-right:10px;">
              <div class="s7-gold s7-title" style="font-size:15px;font-weight:800;color:#fbbf24;line-height:1.3;">★ SYSTEM 7 v3 [{html_lib.escape(strategy.upper())}] — 10-PILLAR DUAL TOP-{k} ENGINE [{html_lib.escape(mode)}]</div>
            </td>
            <td class="s7-stack s7-hdr-badge-td" align="right" style="vertical-align:middle;white-space:nowrap;">
              <span class="s7-badge" style="display:inline-block;padding:4px 10px;border-radius:6px;background-color:{'#7f1d1d' if weak_idx_regime else '#064e3b'};border:1px solid {'#ef4444' if weak_idx_regime else '#10b981'};color:{'#fecaca' if weak_idx_regime else '#fbbf24'};font-weight:700;font-size:11px;white-space:nowrap;">
                {('⛔ STAND ASIDE · WATCHLIST ONLY' if weak_idx_regime else f'★ BOTH LISTS: {both_cnt} · 10/10: {all10_cnt}')}
              </span>
            </td>
          </tr>
        </table>
        <div style="font-size:11.2px;color:#cbd5e1;margin-top:7px;line-height:1.5;">
          Snapshot: <b class="s7-strong" style="color:#f8fafc;">{html_lib.escape(snap_label)}</b> · Scanned: <b class="s7-strong" style="color:#f8fafc;">{total_scanned}</b> NSE symbols<br/>
          Active: <b style="color:#34d399;">{act_cnt}</b> · In-Trend: <b style="color:#38bdf8;">{trd_cnt}</b> ·
          Watchlist: <b style="color:#60a5fa;">{pnd_cnt}</b> · Profit/Time Exits: <b style="color:#34d399;">{win_cnt}</b> ·
          SL Hit: <b style="color:#f87171;">{sl_cnt}</b>
        </div>
        {regime_bar}
        {expiry_bar}
        <table width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#0b111b" class="s7-subcard" style="width:100%;margin-top:8px;background-color:#0b111b;border:1px solid #1e293b;border-radius:6px;border-collapse:separate;">
          <tr><td style="padding:8px 10px;font-size:10px;color:#cbd5e1;line-height:1.5;">
            <b class="s7-gold" style="color:#fbbf24;">DUAL TOP-{k} RANKING:</b>
            <b>List 1</b> ranks Top {k} strictly by <b>Pillars Cleared (out of 10, ≥ {min_pillar_score}/5)</b> ·
            <b>List 2</b> ranks Top {k} strictly by <b>Total Score (out of 50)</b> ·
            Items qualifying in both earn <b style="color:#fbbf24;">★ BOTH LISTS</b>.<br/>
            <b>P1</b> Open Noise · <b>P2</b> Post-10AM · <b>P3</b> Trap/Flip · <b>P4</b> Entry Timing · <b>P5</b> Option Fit ·
            <b>P6</b> Regime/Sector · <b>P7</b> SL/3-Stage · <b>P8</b> Portfolio/Heat · <b>P9</b> Anti-Overfit · <b style="color:#34d399;">P10</b> Stealth Coil/Ignition
          </td></tr>
        </table>
      </td></tr>
    </table>
    {cmp_block}
    {bt_bar}
    {idx_overview_html}
    {both_banner}
    {list1_html}
    {list2_html}
  </div>
</body>
</html>"""


def send_rvol_email(selected, total_scanned: int, mode: str, snap_label: str, orb_min: int,
                    exit_style: str, html_doc: str, always_send: bool = False,
                    strategy: str = DEFAULT_STRATEGY, regime_ctx=None,
                    top_list_n: int = DEFAULT_TOP_LIST_N, strike_rows=None, expiry_meta=None) -> bool:
    valid_sel = [r for r in (selected or []) if isinstance(r, dict) and r.get("status")]
    valid_strikes = [r for r in (strike_rows or []) if isinstance(r, dict) and r.get("status")]
    k = max(1, int(top_list_n or DEFAULT_TOP_LIST_N))
    use_strike_lists = (mode == "INDEX_OPTIONS") and (strike_rows is not None)
    primary_pool = valid_strikes if use_strike_lists else valid_sel
    dual = build_dual_top5_lists(primary_pool, top_k=k)
    act_or_pnd = [r for r in primary_pool if r["status"] in ("ACTIVE", "PENDING", "IN_TREND", "TIME_VWAP_EXIT")]
    if (not always_send) and not act_or_pnd:
        print("[System 7 Email] Skipped: 0 active/pending setups.")
        return False
    sender = (os.environ.get(ENV_SENDER_EMAIL) or "").strip()
    pwd = (os.environ.get(ENV_SENDER_PASSWORD) or "").strip()
    rcpt_raw = (os.environ.get(ENV_RECIPIENT_EMAIL) or "").strip()
    if not (sender and pwd and rcpt_raw):
        print("[System 7 Email] SMTP env vars not set; saved HTML report locally.")
        return False

    rcpts = [x.strip() for x in re.split(r"[,;]+", rcpt_raw) if x.strip()]
    all10_n = sum(1 for r in primary_pool if r.get("all_10_pillars_good", r.get("all_9_pillars_good")))
    both_n = len(dual["both_rows"])
    act_n = sum(1 for r in primary_pool if r["status"] == "ACTIVE")
    trd_n = sum(1 for r in primary_pool if r["status"] == "IN_TREND")
    pnd_n = sum(1 for r in primary_pool if r["status"] == "PENDING")
    reg_s = (regime_ctx or {}).get("regime_bias", "LIVE")
    exp_tag = f" | Exp:{expiry_meta['summary']}" if (isinstance(expiry_meta, dict) and expiry_meta.get("summary") and mode == "INDEX_OPTIONS") else ""
    best_idx_p10 = max((int(r.get("pillars_good_10") or 0) for r in valid_sel), default=0)
    best_str_p10 = max((int(r.get("pillars_good_10") or 0) for r in primary_pool), default=0)
    weak_idx_subj = (mode == "INDEX_OPTIONS") and (best_idx_p10 < 7 or best_str_p10 < 8)
    subj_lead = (
        f"⛔ STAND ASIDE (WEAK · Spot {best_idx_p10}/10 · Strike {best_str_p10}/10)"
        if weak_idx_subj
        else f"★ {both_n} Both-Lists · {all10_n} All-10"
    )
    msg = EmailMessage()
    msg["Subject"] = (
        f"[System7 v3 {strategy.upper()} {mode}] [{snap_label}] {subj_lead}{exp_tag} | {reg_s} | {act_n} Act · {trd_n} Trd · {pnd_n} Watch"
    )
    msg["From"] = sender
    msg["To"] = ", ".join(rcpts)
    lines = [
        f"System 7 v3 [{strategy.upper()}] 10-Pillar Dual Top-{k} Engine [{mode}] @ {snap_label} | Regime: {reg_s}",
        f"PASSED BOTH TOP-{k} LISTS={both_n} | ALL-10-GOOD={all10_n} | Active={act_n} | In-Trend={trd_n} | Watchlist={pnd_n}",
    ]
    if isinstance(expiry_meta, dict) and expiry_meta.get("summary"):
        lines.append(f"Expiry Selection: {expiry_meta['summary']} | Strike Window: Strictly ±{int(expiry_meta.get('strike_steps') or DEFAULT_INDEX_STRIKE_WINDOW)}")
    if dual["both_rows"]:
        lines.append("")
        lines.append(f"★ PASSED BOTH TOP-{k} LISTS:")
        for br in dual["both_rows"]:
            buid = _row_uid(br)
            lines.append(
                f"  ★ {br['symbol']} {br['action_label']} | Pillars #{dual['rank_pillars'].get(buid)} ({br.get('pillars_good_10', 0)}/10) "
                f"| Score #{dual['rank_score'].get(buid)} ({br.get('pillar_total_50', 0)}/50) | [{br['status']}]"
            )

    def _append_plain_list(title: str, rows_l):
        lines.append("")
        lines.append(title)
        for idx_i, r in enumerate(rows_l, 1):
            uid = _row_uid(r)
            stk = r["strike_info"]["contract"] if r.get("strike_info") else "CASH"
            b_flag = "★BOTH " if uid in dual["both_keys"] else ""
            lines.append(
                f"  #{idx_i} {b_flag}{r['symbol']} ({r['rvol']:.1f}x) {r['action_label']} | "
                f"Pillars {r.get('pillars_good_10', 0)}/10 · Score {r.get('pillar_total_50', 0)}/50 | "
                f"[{r['status']}] {stk} | Ent {r['entry_px']:.2f} | LTP {r['ltp']:.2f} | SL {r['spot_sl']:.2f}"
            )

    _append_plain_list(f"LIST 1 — TOP {k} BY PILLARS CLEARED (OUT OF 10):", dual["by_pillars"])
    _append_plain_list(f"LIST 2 — TOP {k} BY TOTAL SCORE (OUT OF 50):", dual["by_score"])

    msg.set_content("\n".join(lines))
    msg.add_alternative(html_doc, subtype="html")
    msg.add_attachment(
        html_doc.encode("utf-8"), maintype="text", subtype="html",
        filename=f"System7_v3_{strategy}_{mode}.html",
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
# 6. LIVE SCANNER, HISTORICAL BACKTEST, MODEL BENCHMARK & WATCH DAEMON
# ==============================================================================
def _fetch_symbol_bundle(target, from_1m: date, to_d: date, include_intraday: bool, cutoff_dt):
    """
    Fetch 1m + Daily OHLCV bundle for a target.
    Brian Shannon (Anchored VWAP) / CME & NSE Institutional Desk Standard:
      - Cash indices emit zero exchange volume (v=0). For kind=='INDEX' targets with a
        front-month Index Futures key ('fut_key'), fetch real tick-by-tick Volume, VWAP,
        RVOL, VPIN, Absorption & ORB from the Front-Month Index Futures contract, while
        capturing Cash Index Spot LTP ('spot_ref_px') for exact ±5 ATM strike centering.
      - Falls back cleanly to Cash Index Spot if Futures bars are unavailable.
    """
    t_out = dict(target)
    use_key = str(t_out.get("instrument_key") or "")
    used_fut = False
    if str(t_out.get("kind") or "") == "INDEX" and t_out.get("fut_key"):
        fut_k = str(t_out["fut_key"])
        b1m_f = fetch_upstox_candles(
            fut_k, "1minute", from_1m, to_d,
            include_intraday=include_intraday, cutoff_dt=cutoff_dt,
        )
        if len(b1m_f) >= 20:
            use_key = fut_k
            b1m = b1m_f
            used_fut = True
            t_out["data_source"] = "INDEX_FUTURES"
            # Capture Cash Index Spot close on target day for exact ATM option strike centering
            spot_1m = fetch_upstox_candles(
                str(t_out.get("instrument_key") or ""), "1minute", to_d - timedelta(days=3), to_d,
                include_intraday=include_intraday, cutoff_dt=cutoff_dt,
            )
            if spot_1m:
                t_out["spot_ref_px"] = float(spot_1m[-1]["c"])
        else:
            b1m = fetch_upstox_candles(
                use_key, "1minute", from_1m, to_d,
                include_intraday=include_intraday, cutoff_dt=cutoff_dt,
            )
            t_out["data_source"] = "INDEX_SPOT"
    else:
        b1m = fetch_upstox_candles(
            use_key, "1minute", from_1m, to_d,
            include_intraday=include_intraday, cutoff_dt=cutoff_dt,
        )
    min_bars = 5 if t_out.get("is_option_strike") else 20
    if len(b1m) < min_bars:
        return None
    if t_out.get("is_option_strike"):
        # Option strikes inherit all daily/structural indicators from Underlying (Natenberg/McMillan)
        return t_out["symbol"], b1m, None, t_out
    from_d_daily = from_1m - timedelta(days=45)  # >= 25 trading days for Korea 20d Noise Ratio & ATR14
    bdaily = fetch_upstox_candles(
        use_key, "day", from_d_daily, to_d, include_intraday=False,
    )
    if (not bdaily) and used_fut:
        bdaily = fetch_upstox_candles(
            str(t_out.get("instrument_key") or ""), "day", from_d_daily, to_d, include_intraday=False,
        )
    daily_ctx = compute_daily_atr_by_session(bdaily) if bdaily else None
    return t_out["symbol"], b1m, daily_ctx, t_out


INDEX_BREADTH_BELLWETHERS = (
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN",
    "AXISBANK", "KOTAKBANK", "LT", "BHARTIARTL", "ITC", "M&M",
)


def _fetch_index_breadth_rows(stock_targets, from_1m: date, to_d: date, used_sess_ref: str,
                              include_intraday: bool, cutoff_dt, max_workers: int = 8):
    """Fetch a fast 12-stock NIFTY/BANKNIFTY bellwether basket for real NSE breadth in INDEX_OPTIONS mode."""
    want = set(INDEX_BREADTH_BELLWETHERS)
    picked = [t for t in (stock_targets or []) if str(t.get("symbol") or "").upper() in want]
    if not picked:
        return []

    def _one_bw(t):
        b1m = fetch_upstox_candles(
            t["instrument_key"], "1minute", from_1m, to_d,
            include_intraday=include_intraday, cutoff_dt=cutoff_dt,
        )
        if not b1m:
            return None
        if cutoff_dt is not None:
            cut_m = cutoff_dt.hour * 60 + cutoff_dt.minute
            b1m = [b for b in b1m if (b["sess"] < used_sess_ref) or (b["sess"] == used_sess_ref and int(b["min"]) <= cut_m)]
        day_b = [b for b in b1m if b["sess"] == used_sess_ref]
        if not day_b:
            return None
        prior_b = [b for b in b1m if b["sess"] < used_sess_ref]
        prev_c = float(prior_b[-1]["c"]) if prior_b else float(day_b[0]["o"])
        ltp = float(day_b[-1]["c"])
        pv = sum(((float(b["h"]) + float(b["l"]) + float(b["c"])) / 3.0) * float(b["v"] or 0.0) for b in day_b)
        tv = sum(float(b["v"] or 0.0) for b in day_b)
        vwap = (pv / tv) if tv > 0.0 else ltp
        turn_cr = sum(float(b["c"]) * float(b["v"] or 0.0) for b in day_b) / 1e7
        chg_pct = ((ltp - prev_c) / max(prev_c, EPS)) * 100.0 if prev_c > 0.0 else 0.0
        sym = str(t.get("symbol") or "")
        return {
            "symbol": sym,
            "sector": str(t.get("sector") or get_stock_sector(sym)),
            "ltp": round(ltp, 2),
            "vwap": round(vwap, 2),
            "day_chg_pct": round(chg_pct, 2),
            "turnover_cr": round(turn_cr, 2),
            "rvol": 1.0,
        }

    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(picked))) as ex_bw:
        for row in ex_bw.map(_one_bw, picked):
            if row:
                out.append(row)
    return out


def run_live_scan(args):
    if not get_upstox_token():
        print(f"[System 7] [ERROR] Set {ENV_UPSTOX_TOKEN} (or {ENV_FALLBACK_TOKEN}) before running live scan.")
        sys.exit(1)

    start_min = _parse_hhmm_min(getattr(args, "start_time", DEFAULT_START_TIME), AUDIT_START_MIN)
    audit_start_min = _parse_hhmm_min(getattr(args, "audit_start", DEFAULT_AUDIT_START), SESSION_OPEN_MIN + 30)
    min_p_score = int(getattr(args, "min_pillar_score", DEFAULT_MIN_PILLAR_SCORE))
    only_all_9 = bool(getattr(args, "only_all_9", False))
    friction_pct = float(getattr(args, "friction_pct", DEFAULT_FRICTION_PCT))
    top_list_n = max(1, int(getattr(args, "top_list_n", DEFAULT_TOP_LIST_N) or DEFAULT_TOP_LIST_N))
    expiry_choice = str(getattr(args, "expiry", DEFAULT_EXPIRY_CHOICE) or DEFAULT_EXPIRY_CHOICE).strip()
    strike_steps = max(1, min(DEFAULT_INDEX_STRIKE_WINDOW, int(getattr(args, "strike_steps", DEFAULT_INDEX_STRIKE_WINDOW) or DEFAULT_INDEX_STRIKE_WINDOW)))
    idx_filter_raw = str(getattr(args, "index_symbol", "") or "").strip().upper()

    now_ist = datetime.now(IST)
    if (not args.date) and (not args.time) and (not getattr(args, "allow_before_10", False)):
        if now_ist.weekday() < 5 and SESSION_OPEN_MIN <= (now_ist.hour * 60 + now_ist.minute) < start_min:
            wait_sec = max(1, (start_min - (now_ist.hour * 60 + now_ist.minute)) * 60 - now_ist.second)
            print(f"[System 7] Waiting until {_fmt_min(start_min)} IST ({wait_sec}s)...", flush=True)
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
    if args.mode == "INDEX_OPTIONS" and idx_filter_raw:
        want_syms = {s.strip() for s in re.split(r"[,;]+", idx_filter_raw) if s.strip()}
        filtered = [t for t in targets if str(t.get("symbol") or "").upper() in want_syms]
        if filtered:
            targets = filtered
    if args.max_stocks > 0:
        targets = targets[:args.max_stocks]

    from_1m = target_d - timedelta(days=24)
    inc_intra = (target_d >= now_ist.date())
    print(f"[System 7 v3 | {args.strategy.upper()}] Fetching Upstox 1m + Daily data for {len(targets)} NSE symbols + NIFTY 50...", flush=True)

    nifty_ctx = {}
    try:
        nb1m = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "1minute", from_1m, target_d, include_intraday=inc_intra, cutoff_dt=cutoff_dt)
        ndaily = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "day", from_1m - timedelta(days=45), target_d, include_intraday=False)
        nifty_ctx = build_nifty_benchmark_ctx(nb1m, compute_daily_atr_by_session(ndaily) if ndaily else None)
    except Exception:
        nifty_ctx = {}

    results = []
    bundle_by_sym = {}
    used_sess_ref = target_d.strftime("%Y-%m-%d")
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
                used_sess_ref = use_sess
                ev = evaluate_symbol_session(
                    sym, b1m, use_sess, mode=args.mode, orb_min=args.orb_min,
                    exit_style=args.exit_style, daily_ctx=dctx, target_meta=tmeta,
                    capital=args.capital, risk_pct_cap=args.risk_pct,
                    min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                    audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                    audit_start_min=audit_start_min, nifty_ctx=nifty_ctx,
                    max_reentries=args.max_reentries, rvol_mode=args.rvol_mode,
                    strategy=args.strategy, time_stop_min=args.time_stop_min,
                    allow_trap_reversal=args.allow_trap_reversal,
                    min_pillar_score=min_p_score, friction_pct=friction_pct,
                    expiry_choice=expiry_choice,
                )
                if ev:
                    if tmeta.get("spot_ref_px"):
                        ev["spot_ref_px"] = float(tmeta["spot_ref_px"])
                    if tmeta.get("data_source"):
                        ev["data_source"] = str(tmeta["data_source"])
                    results.append(ev)
                    if ev.get("qualified"):
                        bundle_by_sym[sym] = (b1m, dctx, tmeta, use_sess)
            except Exception:
                continue

    # Compute live F&O Breadth, Rupee-Vol Breadth, Dispersion σ_XS & Sector Pack Ranking!
    regime_source = results
    if args.mode == "INDEX_OPTIONS" and univ.get("stocks"):
        try:
            bw_rows = _fetch_index_breadth_rows(
                univ["stocks"], from_1m, target_d, used_sess_ref, inc_intra, cutoff_dt,
                max_workers=min(args.workers, 12),
            )
            if len(bw_rows) >= 4:
                regime_source = bw_rows
        except Exception:
            regime_source = results
    regime_ctx = compute_market_regime(regime_source, nifty_ctx, used_sess_ref)
    print(
        f"[System 7 v3] Scanned {len(results)}/{len(targets)} symbols in {time.time() - t0:.1f}s | "
        f"Regime: {regime_ctx['regime_bias']} ({regime_ctx['breadth_vwap_pct']:.1f}% >VWAP · σ_XS {regime_ctx['dispersion_pct']:.2f}%).",
        flush=True,
    )

    # First pass selects a wide pool covering BOTH Top-5 lists (by Pillars /10 AND by Score /50) for live enrichment!
    pre_pool_n = max(args.top_n, top_list_n * 3, 15) if args.strategy != "classic" else args.top_n
    selected = select_top_stocks_in_play(
        results, top_n=pre_pool_n, rvol_mode=args.rvol_mode, strategy=args.strategy,
        regime_ctx=regime_ctx, min_pillar_score=min_p_score, only_all_9=False,
    )
    if args.strategy != "classic":
        qual_all = [r for r in results if r and r.get("qualified")]
        pre_dual = build_dual_top5_lists(qual_all, top_k=top_list_n * 2)
        seen_pre = {_row_uid(r) for r in selected}
        for cand in pre_dual["combined_unique"]:
            uid = _row_uid(cand)
            if uid not in seen_pre and len(selected) < max(20, pre_pool_n):
                seen_pre.add(uid)
                selected.append(cand)

    is_live_now = inc_intra and (target_d == now_ist.date()) and (not args.time)
    idx_deriv_by_sym = {}

    # Enrich shortlist with LIVE Upstox Option Chain OI + Futures OI + Live Option Spread BEFORE final 10-Pillar scoring!
    if selected:
        def _enrich_one(row):
            sym = row["symbol"]
            tup = bundle_by_sym.get(sym)
            if not tup:
                return row
            b1m, dctx, tmeta, use_sess = tup
            deriv = fetch_live_derivatives_context(tmeta, float(row.get("ltp") or 0.0)) if is_live_now else None
            if deriv and args.mode == "INDEX_OPTIONS":
                idx_deriv_by_sym[sym] = deriv
            oq = None
            if is_live_now and row.get("strike_info") and row["strike_info"].get("opt_key"):
                oq = fetch_live_option_quote(row["strike_info"]["opt_key"])
            updated = evaluate_symbol_session(
                sym, b1m, use_sess, mode=args.mode, orb_min=args.orb_min,
                exit_style=args.exit_style, daily_ctx=dctx, target_meta=tmeta,
                capital=args.capital, risk_pct_cap=args.risk_pct,
                min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                audit_start_min=audit_start_min, nifty_ctx=nifty_ctx,
                deriv_ctx=deriv, regime_ctx=regime_ctx, opt_quote=oq,
                max_reentries=args.max_reentries, rvol_mode=args.rvol_mode,
                strategy=args.strategy, time_stop_min=args.time_stop_min,
                allow_trap_reversal=args.allow_trap_reversal,
                min_pillar_score=min_p_score, friction_pct=friction_pct,
                expiry_choice=expiry_choice,
            )
            out_row = updated or row
            if tmeta.get("spot_ref_px"):
                out_row["spot_ref_px"] = float(tmeta["spot_ref_px"])
            if tmeta.get("data_source"):
                out_row["data_source"] = str(tmeta["data_source"])
            if oq and not out_row.get("opt_quote"):
                out_row["opt_quote"] = oq
            return out_row

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(selected))) as ex_d:
            selected = list(ex_d.map(_enrich_one, selected))

        # Final Cross-Sectional Portfolio Pass (Pillar 8 + exact All-10-Pillars ranking & optional --only-all-10 filter)
        if args.strategy != "classic":
            selected = apply_portfolio_pillar8_and_rank(
                selected, regime_ctx=regime_ctx, min_pillar_score=min_p_score,
            )
            if only_all_9:
                selected = [r for r in selected if r.get("all_10_pillars_good", r.get("all_9_pillars_good"))]
        keep_n = max(args.top_n, top_list_n * 2)
        selected = selected[:keep_n]

    # ------------------------------------------------------------------
    # INDEX_OPTIONS: Scan strictly ±5 Strikes Up/Down from Index Spot
    # for the user-selected --expiry, then rank in BOTH Top-5 Lists!
    # ------------------------------------------------------------------
    strike_rows = []
    expiry_meta = None
    if args.mode == "INDEX_OPTIONS":
        strike_targets = []
        exp_summaries = []
        all_avail_exps = []
        idx_candidates = selected if selected else [r for r in results if r and float(r.get("ltp") or 0.0) > 0.0]
        # Rank leading directional indices for S6.5 (requires >= 0.25% move + VWAP alignment)
        lead_long_syms = {
            ir["symbol"] for ir in sorted(
                [x for x in idx_candidates if float(x.get("day_chg_pct") or 0.0) >= 0.25 and (float(x.get("vwap") or 0.0) <= 0.0 or float(x.get("ltp") or 0.0) >= float(x.get("vwap") or 0.0))],
                key=lambda x: float(x.get("day_chg_pct") or 0.0),
                reverse=True,
            )[:2]
        }
        lead_short_syms = {
            ir["symbol"] for ir in sorted(
                [x for x in idx_candidates if float(x.get("day_chg_pct") or 0.0) <= -0.25 and (float(x.get("vwap") or 0.0) <= 0.0 or float(x.get("ltp") or 0.0) <= float(x.get("vwap") or 0.0))],
                key=lambda x: float(x.get("day_chg_pct") or 0.0),
            )[:2]
        }
        idx_eval_by_sym = {}
        for ir in idx_candidates:
            isym_k = str(ir.get("symbol") or "")
            iside_k = str(ir.get("side") or "")
            ir["is_leading_index"] = (
                (isym_k in lead_long_syms and iside_k == "LONG")
                or (isym_k in lead_short_syms and iside_k == "SHORT")
            )
            idx_eval_by_sym[isym_k] = ir

        target_by_sym = {t["symbol"]: t for t in targets}
        for ir in idx_candidates:
            isym = ir.get("symbol")
            tmeta = target_by_sym.get(isym)
            spot_v = float(ir.get("spot_ref_px") or ir.get("ltp") or 0.0)
            if not tmeta or spot_v <= 0.0:
                continue
            # Always resolve expiry metadata for transparent display even if Elder Screen 1 stands aside
            e_info_meta = resolve_expiry_for_target(tmeta, expiry_choice=expiry_choice, ref_sess=used_sess_ref)
            if e_info_meta:
                exp_summaries.append(f"{isym}: {e_info_meta['expiry_label']} ({e_info_meta['dte']}d DTE)")
                for ae in (e_info_meta.get("all_expiries") or []):
                    if ae not in all_avail_exps:
                        all_avail_exps.append(ae)

            # Alexander Elder (Trading for a Living — Triple Screen System, Screen 1: Market Tide)
            # + System 7 Institutional Underlying Qualification (>= 7/10 pillars)
            screen1_ok, screen1_why = elder_triple_screen_allows_underlying(ir, regime_ctx=regime_ctx, min_underlying_pillars=7)
            if not screen1_ok:
                print(f"[System 7 v3 | Elder Screen 1] Skipping {isym} options: {screen1_why}", flush=True)
                continue

            # McMillan / Natenberg: generate ±5 strikes strictly in the Underlying's directional side
            s_targs, _ = build_index_option_strike_targets(
                tmeta, spot_px=spot_v, expiry_choice=expiry_choice,
                max_steps=strike_steps, ref_sess=used_sess_ref,
                underlying_atr_pct=float(ir.get("daily_atr_pct") or 0.0),
                allowed_side=str(ir.get("side") or ""),
            )
            strike_targets.extend(s_targs)

        raw_strike_eval_cnt = len(strike_targets)
        if strike_targets:
            print(
                f"[System 7 v3 | INDEX STRIKES] Evaluating {len(strike_targets)} directional option strikes "
                f"(Natenberg/McMillan Underlying-Driven + BSM Greeks | strictly ±{strike_steps} steps | --expiry {expiry_choice})...",
                flush=True,
            )
            strike_bundles = {}
            opt_from_1m = target_d - timedelta(days=5)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(strike_targets)))) as ex_s:
                futs_s = [ex_s.submit(_fetch_symbol_bundle, st, opt_from_1m, target_d, inc_intra, cutoff_dt) for st in strike_targets]
                for fs in concurrent.futures.as_completed(futs_s):
                    try:
                        sres = fs.result()
                        if not sres:
                            continue
                        ssym, sb1m, _sdctx, smeta = sres
                        sess_av = sorted({b["sess"] for b in sb1m})
                        # Never fall back to yesterday's session when a strike has no bars today
                        s_use_sess = used_sess_ref
                        if s_use_sess not in sess_av:
                            continue
                        if cutoff_dt is not None:
                            cut_m = cutoff_dt.hour * 60 + cutoff_dt.minute
                            sb1m = [b for b in sb1m if (b["sess"] < s_use_sess) or (b["sess"] == s_use_sess and int(b["min"]) <= cut_m)]
                        if len([b for b in sb1m if b["sess"] == s_use_sess]) < 1:
                            continue
                        usym = str(smeta.get("underlying_symbol") or "")
                        uev = idx_eval_by_sym.get(usym)
                        sev = evaluate_index_option_strike(
                            uev, smeta, sb1m, s_use_sess,
                            deriv_ctx=idx_deriv_by_sym.get(usym),
                            regime_ctx=regime_ctx,
                            capital=args.capital,
                            risk_pct_cap=args.risk_pct,
                            min_pillar_score=min_p_score,
                        )
                        if sev and sev.get("qualified"):
                            strike_rows.append(sev)
                            strike_bundles[_row_uid(sev)] = (sb1m, smeta, s_use_sess)
                    except Exception:
                        continue

            # Enrich top strike candidates with LIVE Upstox option bid-ask spread & OI when running live
            if strike_rows and is_live_now:
                pre_s_dual = build_dual_top5_lists(strike_rows, top_k=top_list_n * 2)
                enrich_uids = {_row_uid(x) for x in pre_s_dual["combined_unique"]}

                def _enrich_strike(srow):
                    suid = _row_uid(srow)
                    if suid not in enrich_uids:
                        return srow
                    stup = strike_bundles.get(suid)
                    if not stup:
                        return srow
                    sb1m, smeta, s_use_sess = stup
                    okey = str((srow.get("strike_info") or {}).get("opt_key") or smeta.get("instrument_key") or "")
                    oq = fetch_live_option_quote(okey) if okey else None
                    if not oq:
                        return srow
                    usym = str(smeta.get("underlying_symbol") or "")
                    return evaluate_index_option_strike(
                        idx_eval_by_sym.get(usym), smeta, sb1m, s_use_sess,
                        deriv_ctx=idx_deriv_by_sym.get(usym),
                        regime_ctx=regime_ctx,
                        opt_quote=oq,
                        capital=args.capital,
                        risk_pct_cap=args.risk_pct,
                        min_pillar_score=min_p_score,
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, max(1, len(enrich_uids)))) as ex_sq:
                    enriched = list(ex_sq.map(_enrich_strike, strike_rows))
                strike_rows = [r for r in enriched if isinstance(r, dict) and r.get("qualified")]

            if strike_rows and args.strategy != "classic":
                strike_rows = apply_portfolio_pillar8_and_rank(
                    strike_rows, regime_ctx=regime_ctx, min_pillar_score=min_p_score,
                )
                if only_all_9:
                    strike_rows = [r for r in strike_rows if r.get("all_10_pillars_good", r.get("all_9_pillars_good"))]

        expiry_meta = {
            "choice": expiry_choice,
            "summary": " | ".join(exp_summaries) if exp_summaries else expiry_choice,
            "available_expiries": sorted(all_avail_exps),
            "strike_steps": strike_steps,
            "strikes_evaluated": raw_strike_eval_cnt,
            "strikes_qualified": len(strike_rows),
        }
    elif expiry_choice.lower() not in ("", "current", "near", "0"):
        sample_exps = sorted({e for t in targets[:5] for e in (t.get("all_expiries") or [])})
        expiry_meta = {
            "choice": expiry_choice,
            "summary": expiry_choice,
            "available_expiries": sample_exps,
            "strike_steps": strike_steps,
            "strikes_evaluated": 0,
            "strikes_qualified": 0,
        }

    profs = CLASSIC_SL_PROFILES if args.strategy == "classic" else SL_PROFILES
    ex_style = args.exit_style or profs[args.mode]["default_exit"]
    print_console_report(
        selected, len(results), args.mode, snap_label, args.orb_min, ex_style,
        strategy=args.strategy, regime_ctx=regime_ctx, min_pillar_score=min_p_score,
        top_list_n=top_list_n, strike_rows=strike_rows, expiry_meta=expiry_meta,
    )

    audit_log_path = getattr(args, "audit_log", "")
    ledger_pool = strike_rows if (args.mode == "INDEX_OPTIONS" and strike_rows is not None) else selected
    if audit_log_path and ledger_pool:
        dual_led = build_dual_top5_lists(ledger_pool, top_k=top_list_n)
        if append_audit_ledger(dual_led["combined_unique"], audit_log_path, snap_label, regime_ctx=regime_ctx):
            print(f"[System 7 v3] P9.5 Audit Ledger appended -> {audit_log_path}")

    html_doc = build_html_report(
        selected, len(results), args.mode, snap_label, args.orb_min, ex_style,
        strategy=args.strategy, regime_ctx=regime_ctx, min_pillar_score=min_p_score,
        top_list_n=top_list_n, strike_rows=strike_rows, expiry_meta=expiry_meta,
    )
    out_path = args.html_out or f"System7_v3_{args.strategy}_{args.mode}.html"
    if args.save_html:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        print(f"[System 7 v3] HTML report saved -> {out_path}")
    if args.send_email:
        send_rvol_email(
            selected, len(results), args.mode, snap_label, args.orb_min, ex_style, html_doc,
            always_send=args.email_always_send, strategy=args.strategy, regime_ctx=regime_ctx,
            top_list_n=top_list_n, strike_rows=strike_rows, expiry_meta=expiry_meta,
        )
    return strike_rows if (args.mode == "INDEX_OPTIONS" and strike_rows) else selected


def run_backtest(args):
    if not get_upstox_token():
        print(f"[System 7] [ERROR] Set {ENV_UPSTOX_TOKEN} (or {ENV_FALLBACK_TOKEN}) before running backtest.")
        sys.exit(1)

    min_p_score = int(getattr(args, "min_pillar_score", DEFAULT_MIN_PILLAR_SCORE))
    only_all_9 = bool(getattr(args, "only_all_9", False))
    friction_pct = float(getattr(args, "friction_pct", DEFAULT_FRICTION_PCT))
    top_list_n = max(1, int(getattr(args, "top_list_n", DEFAULT_TOP_LIST_N) or DEFAULT_TOP_LIST_N))
    expiry_choice = str(getattr(args, "expiry", DEFAULT_EXPIRY_CHOICE) or DEFAULT_EXPIRY_CHOICE).strip()

    now_d = datetime.now(IST).date()
    to_d = datetime.strptime(args.to_date, "%Y-%m-%d").date() if args.to_date else now_d
    from_d = datetime.strptime(args.from_date, "%Y-%m-%d").date() if args.from_date else (to_d - timedelta(days=max(1, args.days)))
    fetch_from = from_d - timedelta(days=24)

    univ = load_nse_universe(ref_date=to_d)
    targets = univ["indices"] if args.mode == "INDEX_OPTIONS" else univ["stocks"]
    if args.max_stocks > 0:
        targets = targets[:args.max_stocks]

    print(f"[System 7 v3 BT] Loading Upstox 1m + Daily history for {len(targets)} NSE symbols + NIFTY 50 ({from_d}..{to_d})...", flush=True)
    nifty_ctx = {}
    try:
        nb1m = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "1minute", fetch_from, to_d, include_intraday=False)
        ndaily = fetch_upstox_candles(FNO_INDEX_NAMES["NIFTY"], "day", fetch_from - timedelta(days=45), to_d, include_intraday=False)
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

    compare_res = None
    if getattr(args, "compare_models", False):
        compare_res = compare_models_on_bundles(
            bundles, all_sessions, nifty_ctx, args.mode, args.exit_style,
            args.capital, args.risk_pct, args.min_rvol, args.min_atr_pct,
            args.top_n, args.rvol_mode, args.max_reentries, args.time_stop_min,
            min_pillar_score=min_p_score, only_all_9=only_all_9, friction_pct=friction_pct,
        )
        print("\n" + compare_res["text"])

    profs = CLASSIC_SL_PROFILES if args.strategy == "classic" else SL_PROFILES
    ex_style = args.exit_style or profs[args.mode]["default_exit"]
    all_trades = []
    last_selected = []
    last_regime = None
    for sess in all_sessions:
        day_all = []
        day_quals = []
        for sym, (_, b1m, dctx, tmeta) in bundles.items():
            ev = evaluate_symbol_session(
                sym, b1m, sess, mode=args.mode, orb_min=args.orb_min,
                exit_style=ex_style, daily_ctx=dctx, target_meta=tmeta,
                capital=args.capital, risk_pct_cap=args.risk_pct,
                min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                live_audit=False, nifty_ctx=nifty_ctx, max_reentries=args.max_reentries,
                rvol_mode=args.rvol_mode, strategy=args.strategy,
                time_stop_min=args.time_stop_min, allow_trap_reversal=args.allow_trap_reversal,
                min_pillar_score=min_p_score, friction_pct=friction_pct,
                expiry_choice=expiry_choice,
            )
            if ev:
                day_all.append(ev)
                if ev.get("qualified"):
                    day_quals.append(ev)
        last_regime = compute_market_regime(day_all, nifty_ctx, sess)
        day_quals_reg = []
        for q in day_quals:
            tup = bundles.get(q["symbol"])
            if tup and args.strategy != "classic":
                _, b1m, dctx, tmeta = tup
                ev2 = evaluate_symbol_session(
                    q["symbol"], b1m, sess, mode=args.mode, orb_min=args.orb_min,
                    exit_style=ex_style, daily_ctx=dctx, target_meta=tmeta,
                    capital=args.capital, risk_pct_cap=args.risk_pct,
                    min_rvol=args.min_rvol, min_atr_pct=args.min_atr_pct,
                    audit_action=args.audit_action, audit_fail_limit=args.audit_fail_limit,
                    live_audit=False, nifty_ctx=nifty_ctx, regime_ctx=last_regime,
                    max_reentries=args.max_reentries, rvol_mode=args.rvol_mode,
                    strategy=args.strategy, time_stop_min=args.time_stop_min,
                    allow_trap_reversal=args.allow_trap_reversal,
                    min_pillar_score=min_p_score, friction_pct=friction_pct,
                    expiry_choice=expiry_choice,
                )
                day_quals_reg.append(ev2 or q)
            else:
                day_quals_reg.append(q)
        top_day = select_top_stocks_in_play(
            day_quals_reg, top_n=max(args.top_n, top_list_n * 2), rvol_mode=args.rvol_mode, strategy=args.strategy,
            regime_ctx=last_regime, min_pillar_score=min_p_score, only_all_9=only_all_9,
        )
        all_trades.extend(top_day)
        last_selected = top_day

    bt = summarize_backtest(
        all_trades, args.mode, args.orb_min, ex_style, len(all_sessions),
        strategy=args.strategy, friction_pct=friction_pct,
    )
    print("\n" + bt["text"])
    audit_log_path = getattr(args, "audit_log", "")
    if audit_log_path and all_trades:
        if append_audit_ledger(all_trades, audit_log_path, f"BT {f_str}..{t_str}", regime_ctx=last_regime):
            print(f"[System 7 v3 BT] P9.5 Audit Ledger appended -> {audit_log_path}")

    snap_lbl = f"BT {f_str}..{t_str}"
    html_doc = build_html_report(
        last_selected, len(bundles), args.mode, snap_lbl, args.orb_min, ex_style,
        backtest_text=bt["text"], strategy=args.strategy, regime_ctx=last_regime,
        compare_res=compare_res, min_pillar_score=min_p_score, top_list_n=top_list_n,
    )
    out_path = args.html_out or f"System7_v3_BT_{args.strategy}_{args.mode}.html"
    if args.save_html:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        print(f"[System 7 v3 BT] HTML report saved -> {out_path}")
    return bt, all_trades, compare_res


def run_watch(args):
    iv = max(30, int(args.poll_interval or 180))
    start_min = _parse_hhmm_min(getattr(args, "start_time", DEFAULT_START_TIME), AUDIT_START_MIN)
    print(f"[System 7 v3 WATCH] Starts at {_fmt_min(start_min)} IST | Polling every {iv}s [{args.strategy.upper()} | {args.mode} | {args.orb_min}m]...", flush=True)
    try:
        while True:
            now_ist = datetime.now(IST)
            m = now_ist.hour * 60 + now_ist.minute
            if now_ist.weekday() >= 5 or m < start_min:
                time.sleep(min(iv, 30))
                continue
            if m > SESSION_CLOSE_MIN + 5:
                print("[System 7 v3 WATCH] Market closed. Exiting cleanly.")
                break
            try:
                run_live_scan(args)
            except Exception as e:
                print(f"[System 7 v3 WATCH] [warn] Poll error: {e}", flush=True)
            time.sleep(iv)
    except KeyboardInterrupt:
        print("\n[System 7 v3 WATCH] Stopped by user.")


def main():
    p = argparse.ArgumentParser(
        description="System 7 v3 — 10-Pillar × 5-Solution (50-Point) Global Intraday Institutional Engine"
    )
    p.add_argument("--strategy", default=DEFAULT_STRATEGY, choices=VALID_STRATEGIES,
                   help="Global strategy engine: 'hybrid' (default, all 10 pillars), 'quant' (Model A), 'profile' (Model B), or 'classic' (Zarattini 5m)")
    p.add_argument("--mode", default="STOCK_FNO", choices=VALID_MODES, help="Trading mode (default: STOCK_FNO)")
    p.add_argument("--orb-min", type=int, default=DEFAULT_ORB_MIN, choices=[5, 15], help="Opening Range minutes: 15 (default) or 5")
    p.add_argument("--exit-style", default="", choices=["", "options", "eod"], help="Exit style: 'options' or 'eod'")
    p.add_argument("--min-pillar-score", type=int, default=DEFAULT_MIN_PILLAR_SCORE, choices=[3, 4, 5],
                   help="Minimum score out of 5 required per pillar to count as GOOD (default: 4 -> allows at most 1 broken solution)")
    p.add_argument("--only-all-10", "--only-all-9", dest="only_all_9", action="store_true", default=False,
                   help="Strictly return ONLY stocks/strikes that pass ALL 10 pillars (score >= --min-pillar-score on every pillar 1..10)")
    p.add_argument("--top-list-n", type=int, default=DEFAULT_TOP_LIST_N,
                   help="Top N items shown in EACH sorted list: List 1 (by Pillars /10) and List 2 (by Score /50) (default: 5)")
    p.add_argument("--expiry", default=DEFAULT_EXPIRY_CHOICE,
                   help="Option expiry choice: 'current' (default), 'next', 'next2', 0/1/2..., 'monthly', or 'YYYY-MM-DD'")
    p.add_argument("--strike-steps", type=int, default=DEFAULT_INDEX_STRIKE_WINDOW,
                   help="Max strikes above & below Index spot in INDEX_OPTIONS mode (strictly capped <= 5; default: 5)")
    p.add_argument("--index-symbol", default="",
                   help="Optional comma-separated index filter in INDEX_OPTIONS mode (e.g., NIFTY or NIFTY,BANKNIFTY; default: all)")
    p.add_argument("--friction-pct", type=float, default=DEFAULT_FRICTION_PCT,
                   help="Round-trip NSE slippage + STT/GST/brokerage friction %% for P9.3 net expectancy (default: 0.12)")
    p.add_argument("--audit-log", default="",
                   help="Optional CSV path for P9.5 Immutable Forward Audit Journal (appends every signal's 10-pillar snapshot)")
    p.add_argument("--start-time", default=DEFAULT_START_TIME, help="Live scanner start HH:MM IST (default: 10:00)")
    p.add_argument("--audit-start", default=DEFAULT_AUDIT_START, help="Health evaluation start HH:MM IST (default: 09:45)")
    p.add_argument("--allow-before-10", action="store_true", default=False, help="Run live scan immediately even before --start-time")
    p.add_argument("--audit-action", default="report", choices=VALID_AUDIT_ACTIONS, help="Action on Stall Risk: report (default), exit_10, tight_sl")
    p.add_argument("--audit-fail-limit", type=int, default=DEFAULT_AUDIT_FAIL_LIMIT, choices=[1, 2, 3, 4],
                   help="Failed-pillar count out of 4 that triggers legacy STALL RISK flag (default: 2)")
    p.add_argument("--time-stop-min", type=int, default=DEFAULT_TIME_STOP_MIN,
                   help="Options Theta/VWAP stall exit minutes (default: 45; 0 to disable)")
    p.add_argument("--no-trap-reversal", dest="allow_trap_reversal", action="store_false", default=True,
                   help="Disable Mark Fisher C-Point / Indian SL-Hunting Trap Reversal flips")
    p.add_argument("--min-rvol", type=float, default=DEFAULT_MIN_RVOL, help="Minimum Relative Volume multiple (default: 2.0)")
    p.add_argument("--rvol-mode", default=DEFAULT_RVOL_MODE, choices=VALID_RVOL_MODES, help="RVOL mode: both (default), open, session")
    p.add_argument("--min-atr-pct", type=float, default=DEFAULT_MIN_ATR_PCT, help="Minimum 14-day Daily ATR %% (default: 1.2)")
    p.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="Shortlist pool size before Dual Top-5 ranking (default: 10)")
    p.add_argument("--max-reentries", type=int, default=DEFAULT_MAX_REENTRIES, choices=[0, 1], help="Max causal re-entries (default: 1)")
    p.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help="Trading capital in INR (default: 500000)")
    p.add_argument("--risk-pct", type=float, default=DEFAULT_RISK_PCT, help="Exact %% account risk per trade (default: 1.0)")
    p.add_argument("--max-stocks", type=int, default=0, help="Limit scanned stocks (0 = ALL active NSE F&O)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel Upstox fetch workers (default: 12)")
    p.add_argument("--date", default="", help="Point-in-time snapshot date YYYY-MM-DD (IST)")
    p.add_argument("--time", default="", help="Point-in-time snapshot cutoff HH:MM (IST)")
    p.add_argument("--backtest", action="store_true", help="Run multi-day Upstox historical backtest")
    p.add_argument("--compare-models", action="store_true", default=False,
                   help="Model C: Head-to-head benchmark of Classic vs Quant (A) vs Profile (B) vs System 7 v3 Hybrid")
    p.add_argument("--from", dest="from_date", default="", help="Backtest start YYYY-MM-DD")
    p.add_argument("--to", dest="to_date", default="", help="Backtest end YYYY-MM-DD")
    p.add_argument("--days", type=int, default=10, help="Backtest lookback days (default: 10)")
    p.add_argument("--watch", action="store_true", help="Run live polling loop")
    p.add_argument("--poll-interval", type=int, default=180, help="Seconds between polls in --watch mode")
    p.add_argument("--send-email", dest="send_email", action="store_true", default=True)
    p.add_argument("--no-send-email", "--no-email", dest="send_email", action="store_false")
    p.add_argument("--email-always-send", action="store_true", default=False)
    p.add_argument("--save-html", dest="save_html", action="store_true", default=True)
    p.add_argument("--no-save-html", dest="save_html", action="store_false")
    p.add_argument("--html-out", default="", help="Custom HTML report output path")

    args, unknown = p.parse_known_args()
    if unknown:
        print(f"[System 7 v3] [info] Ignoring extra compatibility args: {' '.join(unknown)}", flush=True)

    if args.backtest or args.compare_models:
        run_backtest(args)
    elif args.watch:
        run_watch(args)
    else:
        run_live_scan(args)


if __name__ == "__main__":
    main()
