#!/usr/bin/env python3
"""
================================================================================
SYSTEM 5.0 — ASIT BARAN PATI TMV 15-INDICATOR SPIDER DASHBOARD & RANKDELTA ENGINE
================================================================================
Built completely from scratch replicating Asit Baran Pati's complete multi-timeframe
Spider Software / Fox Trader / RankDelta trading methodology:

  1. COMPLETE 15-INDICATOR BULL/BEAR MATRIX (-15 to +15 per timeframe):
     [TREND — 5 Indicators]
       1.  EMA 8/21 Stack               (Short-term momentum structure)
       2.  EMA 55/89 Crossover          (Institutional trend baseline)
       3.  Triple Supertrend Confluence (ST 10/3 + ST 14/2 + ST 21/1)
       4.  Williams Alligator           (Jaw 13 / Teeth 8 / Lips 5 — chop detector)
       5.  Parabolic SAR                (Wilder dynamic trend dots)
     [MOMENTUM — 5 Indicators]
       6.  MACD (12, 26, 9)             (Line vs Signal + Histogram expansion)
       7.  RSI (11 & 14)                (Customized 11-period + 14 confirmation)
       8.  ADX / DMI (14)               (Trend strength >= 20 + +DI/-DI dominance)
       9.  Elder's Impulse System (EIS) (EMA13 slope + MACD-Hist slope: Green/Blue/Red)
       10. Stochastic (14, 3, 3)        (%K vs %D momentum zone)
     [VOLUME & ORDER FLOW — 3 Indicators]
       11. OBV + EMA(10)/EMA(20)        (Cumulative OBV smoothed by 10 & 20 EMA)
       12. Session VWAP                 (Institutional intraday value line)
       13. Volume Breakout / CMF(20)    (Institutional volume participation & money flow)
     [VOLATILITY & PRICE STRUCTURE — 2 Indicators]
       14. Bollinger vs Keltner (BB/KC) (Volatility squeeze release & directional band)
       15. Renko + Williams Fractals    (ATR-scaled Renko brick + 5-bar supply/demand break)

  2. MULTI-TIMEFRAME (MTF) TMV RANKING MATRIX (6 Hierarchical Timeframes):
     - Pilot / Scalping TFs:     5m, 15m, 30m
     - Execution / Anchor TF:    75m (exact 5-bar NSE session block; or 60m)
     - Strategic / Big Picture:  180m (3-Hour), 1D (Daily)
     - Weighted MTF Composite Rank scaled -100 to +100:
         * Execution TF (75m/60m) >= 50% (+8/15) confirms directional bias
         * Entry Sweet Spot:  50 <= |MTF_Rank| < 75  (50-59 PRIME, 60-74 SUPER)
         * Extreme Pilot:     5m/15m in +12..+15 (CALL) or -12..-15 (PUT)
         * Overheated Zone:   |MTF_Rank| >= 75 -> BOOK PROFIT / TIGHTEN TRAIL
                              (NEVER initiate fresh trades when overheated, and NEVER
                               blindly counter-short an overheated market!)

  3. RANKDELTA DERIVATIVES, VOLATILITY & MARKET BREADTH ENGINE:
     - Black-Scholes Greeks (Delta, Gamma, Theta, Vega, IV)
     - IV Percentile (IVP) & IV Rank (IVR) -> IV-adaptive Strike Selection:
         * Low/Fair IV (IVP <= 55): ATM strike (Delta ~0.50) for Gamma acceleration
         * High IV (IVP > 55):      ITM strike (Delta 0.62-0.75) to shield Vega/Theta
     - Open Interest (OI) Buildup Quadrant (LB / SB / SC / LU) & PCR Sentiment
     - NSE Sectoral Heatmap & Advance/Decline Breadth Sync

  4. SYSTEMATIC OPTION-BUYER RISK & EXIT DISCIPLINE:
     - Underlying-Structure Stop-Loss (Supertrend / Renko / ATR — never random option ticks)
     - Quick Disqualification Rule ("Don't Stay Put for Long" theta protection)
     - Overheated (>= 75) + Elder Impulse (EIS) Exit & Stepped Profit-Lock Ratchet
     - Anti-Revenge Trading Guard (strict daily consecutive-loss lock & cooldown)

  5. SPIDER-SOFTWARE-STYLE INTERACTIVE HTML DASHBOARD + CONSOLE MATRIX + EMAIL + BACKTEST:
     - Generates full interactive Spider-IRIS-style dark heatmap HTML dashboard
     - 100% Upstox v2 API live snapshot & historical backtest engine (zero hardcoded lists)
     - Configurable Zero-Empty-Email protection (--email-always-send override supported)
================================================================================
"""

import os
import sys
import re
import csv
import io
import html
import math
import json
import gzip
import time
import random
import argparse
import threading
import traceback
import urllib.parse
import urllib.request
import urllib.error
import smtplib
import concurrent.futures
import warnings
from email.message import EmailMessage
from datetime import datetime, date, timedelta, timezone, time as dtime

import numpy as np
import pandas as pd

try:
    import requests
    from requests.adapters import HTTPAdapter
except ImportError:
    requests = None
    HTTPAdapter = None

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. GLOBAL CONFIGURATION & ASIT BARAN PATI TMV PARAMETERS
# ==============================================================================
IST = timezone(timedelta(hours=5, minutes=30))
SESSION_OPEN_MIN = 9 * 60 + 15       # 09:15 IST
SESSION_CLOSE_MIN = 15 * 60 + 30     # 15:30 IST
EPS = 1e-9

# --- Environment Variables (compatible with System4.py Upstox + Gmail setup) ---
ENV_UPSTOX_TOKEN = "UPSTOX_ACCESS_TOKEN"
ENV_FALLBACK_TOKEN = "ACCESS_TOKEN"
ENV_SENDER_EMAIL = "SENDER_EMAIL"
ENV_SENDER_PASSWORD = "SENDER_PASSWORD"
ENV_RECIPIENT_EMAIL = "RECIPIENT_EMAIL"
ENV_SMTP_SERVER = "SMTP_SERVER"
ENV_SMTP_PORT = "SMTP_PORT"

API_HOST = "https://api.upstox.com"
MASTER_BASE_URL = "https://assets.upstox.com/market-quote/instruments/exchange"
DEFAULT_SMTP_SERVER = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587
SMTP_SSL_PORT = 465

# --- Default Execution Profile ---
TRADING_MODE = "STOCK_FNO"  # INDEX_OPTIONS | STOCK_FNO | CASH_EQUITY | SWING_FNO | SWING_INDEX
HTML_DASHBOARD_PATH = "System5_Spider_Dashboard.html"
SEND_EMAIL_ALERTS = True
ZERO_EMPTY_EMAIL_GUARD = True
WORKERS = 12
RISK_FREE_RATE = 0.065

# --- Asit Baran Pati 15-Indicator Canonical Registry ---
INDICATOR_SPECS = [
    # (key, short_label, pillar, description)
    ("EMA8_21",       "EMA 8/21",   "TREND",      "Short-term 8/21 EMA trend stack & slope"),
    ("EMA55_89",      "EMA 55/89",  "TREND",      "Institutional 55/89 EMA structural trend"),
    ("ST_3X",         "ST 3x",      "TREND",      "Triple Supertrend confluence (10/3, 14/2, 21/1)"),
    ("ALLIGATOR",     "Alligator",  "TREND",      "Williams Alligator (13/8/5) awake vs sleeping chop"),
    ("PSAR",          "PSAR",       "TREND",      "Parabolic SAR (0.02/0.20) trend dots"),
    ("MACD",          "MACD",       "MOMENTUM",   "MACD (12,26,9) line vs signal & histogram"),
    ("RSI",           "RSI 11/14",  "MOMENTUM",   "Custom 11-period RSI + 14-period confirmation"),
    ("ADX_DMI",       "ADX/DMI",    "MOMENTUM",   "ADX >= 20 trend strength + +DI/-DI dominance"),
    ("EIS",           "Elder EIS",  "MOMENTUM",   "Elder Impulse System (EMA13 + MACD-Hist slope)"),
    ("STOCH",         "Stoch",      "MOMENTUM",   "Stochastic (14,3,3) %K vs %D directional zone"),
    ("OBV_EMA",       "OBV 10/20",  "VOLUME",     "Cumulative OBV vs EMA(10) & EMA(20) (Pati Core)"),
    ("VWAP",          "VWAP",       "VOLUME",     "Session VWAP institutional fair-value bias"),
    ("VOL_FLOW",      "Vol/CMF",    "VOLUME",     "Volume expansion (>1.2x SMA20) + CMF(20) flow"),
    ("BB_KC",         "BB/KC Sqz",  "VOLATILITY", "Bollinger(20,2) vs Keltner(20,1.5) expansion"),
    ("RENKO_FRACTAL", "Renko/Frc",  "VOLATILITY", "ATR-Renko brick + Williams 5-bar Fractal break"),
]
INDICATOR_KEYS = [s[0] for s in INDICATOR_SPECS]
MAX_TF_RANK = 15  # -15 to +15 per timeframe

# --- Multi-Timeframe (MTF) TMV Matrix Weights (sum = 100.0) ---
MTF_WEIGHTS_INTRADAY = {
    "5m":   12.0,
    "15m":  18.0,
    "30m":  20.0,
    "75m":  25.0,  # Execution / Anchor TF (exact 5 bars/day on NSE 09:15-15:30)
    "180m": 15.0,  # 3-Hour Big-Picture TF
    "1D":   10.0,  # Daily Strategic TF
}
MTF_WEIGHTS_SWING = {
    "60m":  20.0,  # Pilot TF (1-Hour)
    "180m": 25.0,  # 3-Hour Intermediate TF
    "1D":   35.0,  # Execution / Anchor TF (Daily)
    "1W":   20.0,  # Weekly Big-Picture Strategic TF
}

# --- Asit Baran Pati Exact Scoring & Decision Thresholds ---
TMV_ENTRY_MIN_SCORE = 50.0        # Pati's "50" threshold for valid trend entry
TMV_STRONG_SCORE = 60.0           # Strong conviction zone (55-60+)
TMV_OVERHEATED_SCORE = 75.0       # Pati's "75" Overheated Zone -> book profit / trail tight
TMV_MAX_FRESH_ENTRY_SCORE = 78.0  # Do NOT chase fresh entries when already deeply overheated
TMV_EXEC_TF_MIN_RANK = 6          # Execution TF (75m) minimum directional rank (>= +6/15, i.e., >= 40% net; 8+ ideal)
TMV_PILOT_MIN_RANK_INTRADAY = 9   # Pilot TF (5m) minimum directional alignment (+9..+15)
TMV_PILOT_EXTREME_RANK = 12       # Pati's "+12 to +15" / "-12 to -15" extreme buy zone
TMV_CHOP_DEADBAND = 5             # |Net Rank| <= 5 = sideways chop (strictly no-trade)
TMV_MAX_CHOP_IDX = 57.5           # Choppiness Index guard to reinforce Alligator/ADX anti-chop
TMV_MIN_ADX_ENTRY = 18.0          # Minimum ADX for non-choppy directional trend

# --- Volatility (IVP / IVR) & Strike Selection Rules ---
IVP_ATM_MAX = 55.0                # IVP <= 55 -> ATM strike (Delta ~0.50) for Gamma expansion
IVP_HIGH_SHIFT_ITM = 55.0         # IVP > 55  -> ITM strike (Delta 0.62-0.75) to reduce Vega/Theta risk
IVP_EXTREME_AVOID = 85.0          # IVP > 85  -> Extreme IV Crush risk warning

# --- Mode-Aware Systematic Risk, Quick-Disqualification & Trailing Rules ---
MODE_RISK_PROFILES = {
    "INDEX_OPTIONS": {
        "swing_mode": False, "base_tf": "5m", "mid_tf": "15m", "top_tf": "30m", "exec_tf": "75m",
        "min_mtf": 50.0, "min_pilot": 9, "min_mid": 6, "min_top": 3, "min_exec": 6,
        "max_chop": 57.5, "min_adx": 18.0, "max_dist_e21": 2.2,
        "req_renko": True, "req_e55_89": False,
        "sl_atr_mult": 1.15, "hard_cap_atr": 2.10, "trail_atr_mult": 1.55,
        "trail_activate_r": 2.75, "hot_trail_scale": 0.75, "hot_arm_r": 2.00, "hot_rev_min_r": 1.60,
        "profit_locks": [(1.25, 0.25), (2.25, 1.20), (3.50, 2.35), (5.00, 3.80), (7.50, 6.00)],
        "quick_disq_bars": 6, "quick_disq_min_r": 0.45, "max_consec_losses": 2, "cooldown_bars": 4,
        "warmup_bars": 3, "last_entry_min": 14 * 60 + 45, "min_open_move_pct": 0.20,
    },
    "STOCK_FNO": {
        "swing_mode": False, "base_tf": "5m", "mid_tf": "15m", "top_tf": "30m", "exec_tf": "75m",
        "min_mtf": 50.0, "min_pilot": 9, "min_mid": 6, "min_top": 3, "min_exec": 6,
        "max_chop": 57.5, "min_adx": 18.0, "max_dist_e21": 2.2,
        "req_renko": True, "req_e55_89": False,
        "sl_atr_mult": 1.15, "hard_cap_atr": 2.10, "trail_atr_mult": 1.55,
        "trail_activate_r": 2.75, "hot_trail_scale": 0.75, "hot_arm_r": 2.00, "hot_rev_min_r": 1.60,
        "profit_locks": [(1.25, 0.25), (2.25, 1.20), (3.50, 2.35), (5.00, 3.80), (7.50, 6.00)],
        "quick_disq_bars": 6, "quick_disq_min_r": 0.45, "max_consec_losses": 1, "cooldown_bars": 5,
        "warmup_bars": 3, "last_entry_min": 14 * 60 + 40, "min_open_move_pct": 0.40,
    },
    "CASH_EQUITY": {
        "swing_mode": False, "base_tf": "5m", "mid_tf": "15m", "top_tf": "30m", "exec_tf": "75m",
        "min_mtf": 50.0, "min_pilot": 9, "min_mid": 6, "min_top": 3, "min_exec": 6,
        "max_chop": 57.5, "min_adx": 18.0, "max_dist_e21": 2.2,
        "req_renko": True, "req_e55_89": False,
        "sl_atr_mult": 1.20, "hard_cap_atr": 2.20, "trail_atr_mult": 1.60,
        "trail_activate_r": 2.90, "hot_trail_scale": 0.75, "hot_arm_r": 2.00, "hot_rev_min_r": 1.60,
        "profit_locks": [(1.30, 0.30), (2.40, 1.30), (3.75, 2.55), (5.50, 4.15)],
        "quick_disq_bars": 8, "quick_disq_min_r": 0.40, "max_consec_losses": 1, "cooldown_bars": 5,
        "warmup_bars": 3, "last_entry_min": 14 * 60 + 35, "min_open_move_pct": 0.40,
    },
    "SWING_FNO": {
        "swing_mode": True, "base_tf": "60m", "mid_tf": "180m", "top_tf": "1W", "exec_tf": "1D",
        "min_mtf": 55.0, "min_pilot": 9, "min_mid": 6, "min_top": 2, "min_exec": 8,
        "max_chop": 56.0, "min_adx": 19.0, "max_dist_e21": 2.0,
        "req_renko": False, "req_e55_89": True,
        "sl_atr_mult": 1.70, "hard_cap_atr": 2.50, "trail_atr_mult": 2.10,
        "trail_activate_r": 3.20, "hot_trail_scale": 0.75, "hot_arm_r": 2.50, "hot_rev_min_r": 2.60,
        "profit_locks": [(2.00, 0.50), (3.50, 2.00), (5.50, 4.00), (8.50, 6.80)],
        "quick_disq_bars": 14, "quick_disq_min_r": 0.35, "max_consec_losses": 2, "cooldown_bars": 6,
        "warmup_bars": 0, "last_entry_min": 15 * 60 + 15, "min_open_move_pct": 0.0,
    },
    "SWING_INDEX": {
        "swing_mode": True, "base_tf": "60m", "mid_tf": "180m", "top_tf": "1W", "exec_tf": "1D",
        "min_mtf": 55.0, "min_pilot": 9, "min_mid": 6, "min_top": 2, "min_exec": 8,
        "max_chop": 56.0, "min_adx": 19.0, "max_dist_e21": 2.0,
        "req_renko": False, "req_e55_89": True,
        "sl_atr_mult": 1.70, "hard_cap_atr": 2.50, "trail_atr_mult": 2.10,
        "trail_activate_r": 3.20, "hot_trail_scale": 0.75, "hot_arm_r": 2.50, "hot_rev_min_r": 2.60,
        "profit_locks": [(2.00, 0.50), (3.50, 2.00), (5.50, 4.00), (8.50, 6.80)],
        "quick_disq_bars": 14, "quick_disq_min_r": 0.35, "max_consec_losses": 2, "cooldown_bars": 6,
        "warmup_bars": 0, "last_entry_min": 15 * 60 + 15, "min_open_move_pct": 0.0,
    },
}

# --- Live Dynamic NSE Discovery Endpoints (ZERO static hardcoded F&O / Sector / Expiry lists!) ---
NIFTYINDICES_BASE_URL = "https://www.niftyindices.com"
NIFTYINDICES_PORTAL_URL = f"{NIFTYINDICES_BASE_URL}/indices/equity/sectoral-indices"
NIFTYINDICES_TOTAL_MKT_CSV = f"{NIFTYINDICES_BASE_URL}/IndexConstituent/ind_niftytotalmarket_list.csv"
NIFTYINDICES_500_CSV = f"{NIFTYINDICES_BASE_URL}/IndexConstituent/ind_nifty500list.csv"

# Algorithmic keyword filter to exclude debt/bond/inverse/leveraged/factor-only indices from live NSE_INDEX feed
NON_SECTOR_THEMATIC_INDEX_KEYWORDS = (
    "BHARATBOND", "GS ", "G-SEC", "1D RATE", "VIX", "1X INV", "2X LEV", "DIV POINT",
    " USD", "SHARIAH", "ALPHA", "VALUE", "QLTY", "QUALTY", "LOWVOL", "LOW VOL",
    "MOMENTM", "MOMNTM", "EQL", " EW", "HIGHBETA", "LIQ ", "FLEXICAP", "AQL",
    "MQ", "ESG", "TOP 10", "TOP 15", "TOP 20", "CORP MAATR", "DIV OPPS", "CONGLOMERATE",
    "TR ", "PR ", "GROWSECT", "TATA 25",
)

# ==============================================================================
# 1. LOW-LEVEL VECTORIZED MATH & INDICATOR PRIMITIVES (PURE NUMPY, FAST & CAUSAL)
# ==============================================================================
def _ewm_arr(arr, alpha):
    a = np.asarray(arr, dtype=float)
    n = len(a)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return out
    prev = float("nan")
    for i in range(n):
        v = float(a[i])
        if not math.isfinite(v):
            out[i] = prev
            continue
        if not math.isfinite(prev):
            prev = v
        else:
            prev = alpha * v + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _ema(arr, span):
    return _ewm_arr(arr, 2.0 / (float(span) + 1.0))


def _smma(arr, period):
    """Wilder's Smoothed Moving Average (used in Alligator, RSI, ATR, ADX)."""
    return _ewm_arr(arr, 1.0 / float(period))


def _sma(arr, period):
    a = np.asarray(arr, dtype=float)
    n = len(a)
    out = np.full(n, np.nan, dtype=float)
    p = int(period)
    if n == 0 or p <= 0:
        return out
    s = 0.0
    cnt = 0
    for i in range(n):
        v = float(a[i])
        if math.isfinite(v):
            s += v
            cnt += 1
        if i >= p:
            old = float(a[i - p])
            if math.isfinite(old):
                s -= old
                cnt -= 1
        if cnt >= min(p, i + 1) and i >= min(p - 1, 2):
            out[i] = s / max(cnt, 1)
    return out


def _rolling_std(arr, period):
    a = np.asarray(arr, dtype=float)
    n = len(a)
    out = np.full(n, np.nan, dtype=float)
    p = int(period)
    if n == 0 or p <= 1:
        return out
    for i in range(n):
        st = max(0, i - p + 1)
        if i - st + 1 < min(p, 3):
            continue
        w = a[st:i + 1]
        mu = float(np.mean(w))
        var = float(np.mean((w - mu) ** 2))
        out[i] = math.sqrt(max(0.0, var))
    return out


def _true_range(high, low, close, sess_starts=None, ignore_gaps=False):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    tr = np.zeros(n, dtype=float)
    if n == 0:
        return tr
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        if ignore_gaps and sess_starts is not None and bool(sess_starts[i]):
            tr[i] = h[i] - l[i]
        else:
            pc = c[i - 1]
            tr[i] = max(h[i] - l[i], abs(h[i] - pc), abs(l[i] - pc))
    return tr


def _compute_atr(high, low, close, period=14, sess_starts=None, ignore_gaps=True):
    tr = _true_range(high, low, close, sess_starts=sess_starts, ignore_gaps=ignore_gaps)
    return _smma(tr, period)


def _compute_supertrend(high, low, close, period=10, mult=3.0, sess_starts=None):
    """Exact causal Supertrend returning (trend_dir [+1/-1], st_line)."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    atr = _compute_atr(h, l, c, period=period, sess_starts=sess_starts, ignore_gaps=False)
    hl2 = 0.5 * (h + l)
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    final_u = np.zeros(n, dtype=float)
    final_l = np.zeros(n, dtype=float)
    st_dir = np.zeros(n, dtype=int)
    st_line = np.zeros(n, dtype=float)
    if n == 0:
        return st_dir, st_line

    final_u[0] = upper[0]
    final_l[0] = lower[0]
    st_dir[0] = 1
    st_line[0] = final_l[0]
    for i in range(1, n):
        fu = upper[i] if (upper[i] < final_u[i - 1] or c[i - 1] > final_u[i - 1]) else final_u[i - 1]
        fl = lower[i] if (lower[i] > final_l[i - 1] or c[i - 1] < final_l[i - 1]) else final_l[i - 1]
        final_u[i] = fu
        final_l[i] = fl
        prev_d = st_dir[i - 1]
        if prev_d == 1:
            if c[i] < fl:
                st_dir[i] = -1
                st_line[i] = fu
            else:
                st_dir[i] = 1
                st_line[i] = fl
        else:
            if c[i] > fu:
                st_dir[i] = 1
                st_line[i] = fl
            else:
                st_dir[i] = -1
                st_line[i] = fu
    return st_dir, st_line


def _compute_psar(high, low, close, af_start=0.02, af_step=0.02, af_max=0.20):
    """Exact Wilder Parabolic SAR returning (dir [+1/-1], sar_line)."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    sar = np.zeros(n, dtype=float)
    pdir = np.ones(n, dtype=int)
    if n < 2:
        return pdir, sar

    bull = c[1] >= c[0]
    pdir[0] = 1 if bull else -1
    sar[0] = l[0] if bull else h[0]
    ep = h[0] if bull else l[0]
    af = af_start

    for i in range(1, n):
        prev_sar = sar[i - 1]
        nxt = prev_sar + af * (ep - prev_sar)
        if bull:
            if i >= 2:
                nxt = min(nxt, l[i - 1], l[i - 2])
            else:
                nxt = min(nxt, l[i - 1])
            if l[i] < nxt:
                bull = False
                nxt = ep
                ep = l[i]
                af = af_start
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + af_step, af_max)
        else:
            if i >= 2:
                nxt = max(nxt, h[i - 1], h[i - 2])
            else:
                nxt = max(nxt, h[i - 1])
            if h[i] > nxt:
                bull = True
                nxt = ep
                ep = h[i]
                af = af_start
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + af_step, af_max)
        sar[i] = nxt
        pdir[i] = 1 if bull else -1
    return pdir, sar


def _compute_adx_dmi(high, low, close, period=14, sess_starts=None):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    up = np.zeros(n, dtype=float)
    dn = np.zeros(n, dtype=float)
    for i in range(1, n):
        up[i] = h[i] - h[i - 1]
        dn[i] = l[i - 1] - l[i]
    plus_dm = np.where((up > dn) & (up > 0.0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    tr = _true_range(h, l, c, sess_starts=sess_starts, ignore_gaps=False)
    atr = _smma(tr, period)
    pdi = 100.0 * (_smma(plus_dm, period) / (atr + EPS))
    mdi = 100.0 * (_smma(minus_dm, period) / (atr + EPS))
    dx = 100.0 * np.abs(pdi - mdi) / (pdi + mdi + EPS)
    adx = _smma(dx, period)
    return adx, pdi, mdi


def _compute_rsi(close, period=14):
    c = np.asarray(close, dtype=float)
    n = len(c)
    d = np.zeros(n, dtype=float)
    for i in range(1, n):
        d[i] = c[i] - c[i - 1]
    gain = _smma(np.where(d > 0.0, d, 0.0), period)
    loss = _smma(np.where(d < 0.0, -d, 0.0), period)
    rs = gain / (loss + EPS)
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_stochastic(high, low, close, k_period=14, smooth_k=3, smooth_d=3):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    raw_k = np.full(n, 50.0, dtype=float)
    for i in range(n):
        st = max(0, i - k_period + 1)
        hh = float(np.max(h[st:i + 1]))
        ll = float(np.min(l[st:i + 1]))
        raw_k[i] = 100.0 * (c[i] - ll) / max(hh - ll, EPS)
    k_line = _sma(raw_k, smooth_k)
    d_line = _sma(k_line, smooth_d)
    return k_line, d_line


def _compute_chop_index(high, low, close, period=14):
    """Choppiness Index (100*log10(sum(TR)/(HH-LL))/log10(N)): >61.8 pure chop, <50 clean trend."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    tr = _true_range(h, l, c, ignore_gaps=False)
    chop = np.full(n, 50.0, dtype=float)
    log_p = math.log10(float(period))
    for i in range(period, n):
        s_tr = float(np.sum(tr[i - period + 1:i + 1]))
        hh = float(np.max(h[i - period + 1:i + 1]))
        ll = float(np.min(l[i - period + 1:i + 1]))
        rng = max(hh - ll, EPS)
        ratio = max(s_tr / rng, 1.0)
        chop[i] = min(100.0, max(0.0, 100.0 * math.log10(ratio) / log_p))
    return chop


def _compute_session_vwap(high, low, close, vol, sess_starts):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    v = np.asarray(vol, dtype=float)
    n = len(c)
    vwap = np.zeros(n, dtype=float)
    cum_pv = 0.0
    cum_v = 0.0
    for i in range(n):
        if sess_starts is not None and bool(sess_starts[i]):
            cum_pv = 0.0
            cum_v = 0.0
        tp = (h[i] + l[i] + c[i]) / 3.0
        vi = v[i] if v[i] > 0.0 else 1.0
        cum_pv += tp * vi
        cum_v += vi
        vwap[i] = cum_pv / max(cum_v, EPS)
    return vwap


def _compute_renko_and_fractals(high, low, close, atr_arr):
    """
    Asit Baran Pati's Renko & Williams Fractals noise-filter engine:
      - ATR-adaptive Renko brick (brick_size = 0.55 * ATR(14)) -> dir [+1/-1] + brick_close
      - Causal 5-bar Williams Fractals (confirmed 2 bars after pivot so ZERO lookahead!)
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    n = len(c)
    renko_dir = np.zeros(n, dtype=int)
    renko_lvl = np.zeros(n, dtype=float)
    last_up_frac = np.full(n, np.nan, dtype=float)
    last_dn_frac = np.full(n, np.nan, dtype=float)
    if n == 0:
        return renko_dir, renko_lvl, last_up_frac, last_dn_frac

    cur_lvl = float(c[0])
    cur_dir = 0
    up_f = float("nan")
    dn_f = float("nan")

    for i in range(n):
        brick = max(float(atr_arr[i]) * 0.55 if math.isfinite(float(atr_arr[i])) else c[i] * 0.002, c[i] * 0.0005, 1e-4)
        diff = float(c[i]) - cur_lvl
        if cur_dir >= 0:
            if diff >= brick:
                steps = int(diff // brick)
                cur_lvl += steps * brick
                cur_dir = 1
            elif diff <= -2.0 * brick:
                steps = int(abs(diff) // brick) - 1
                cur_lvl -= max(1, steps) * brick
                cur_dir = -1
        else:
            if diff <= -brick:
                steps = int(abs(diff) // brick)
                cur_lvl -= steps * brick
                cur_dir = -1
            elif diff >= 2.0 * brick:
                steps = int(diff // brick) - 1
                cur_lvl += max(1, steps) * brick
                cur_dir = 1
        renko_dir[i] = cur_dir
        renko_lvl[i] = cur_lvl

        # Strictly causal Williams 5-bar fractal: bar (i-2) is confirmed only at bar i!
        if i >= 4:
            p = i - 2
            if h[p] > h[p - 2] and h[p] > h[p - 1] and h[p] >= h[p + 1] and h[p] >= h[p + 2]:
                up_f = float(h[p])
            if l[p] < l[p - 2] and l[p] < l[p - 1] and l[p] <= l[p + 1] and l[p] <= l[p + 2]:
                dn_f = float(l[p])
        last_up_frac[i] = up_f
        last_dn_frac[i] = dn_f
    return renko_dir, renko_lvl, last_up_frac, last_dn_frac


# ==============================================================================
# 2. CORE ENGINE: ASIT BARAN PATI'S 15-INDICATOR SCORING MATRIX (-15 TO +15)
# ==============================================================================
def compute_15_indicator_matrix(df):
    """
    Evaluate ALL 15 of Asit Baran Pati's Spider Software TMV indicators causally
    for every bar in `df` (DataFrame with Open, High, Low, Close, Volume, SessId).

    Returns dict containing:
      - 'scores':     dict[ind_key -> np.ndarray of {-1, 0, +1}]
      - 'bull_rank':  np.ndarray (0..15)
      - 'bear_rank':  np.ndarray (0..15)
      - 'net_rank':   np.ndarray (-15..+15)
      - 'pct_rank':   np.ndarray (-100..+100)
      - 'adx', 'chop', 'atr', 'st_line', 'st_dir', 'eis', 'obv', 'obv_ema10', 'obv_ema20',
        'vwap', 'ema8', 'ema21', 'ema55', 'ema89', 'rsi11', 'macd_hist', 'renko_dir', 'renko_lvl'
    """
    o = df["Open"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float)
    v = df["Volume"].values.astype(float) if "Volume" in df.columns else np.ones(len(c), dtype=float)
    sid = df["SessId"].values if "SessId" in df.columns else np.zeros(len(c), dtype=int)
    n = len(c)

    sess_starts = np.zeros(n, dtype=bool)
    if n > 0:
        sess_starts[0] = True
        for i in range(1, n):
            sess_starts[i] = (sid[i] != sid[i - 1])

    # Detect real exchange volume vs zero-volume spot indices (NEVER fabricate fake OBV/VWAP/CMF on spot indices!)
    has_real_volume = bool(n > 0 and float(np.sum(v)) > 0.0)
    eff_v = v.copy() if has_real_volume else np.zeros(n, dtype=float)

    # --- Precompute core series ---
    ema8 = _ema(c, 8)
    ema13 = _ema(c, 13)
    ema21 = _ema(c, 21)
    ema55 = _ema(c, 55)
    ema89 = _ema(c, 89)

    st1_d, st1_l = _compute_supertrend(h, l, c, 10, 3.0, sess_starts)
    st2_d, _     = _compute_supertrend(h, l, c, 14, 2.0, sess_starts)
    st3_d, _     = _compute_supertrend(h, l, c, 21, 1.0, sess_starts)

    hl2 = 0.5 * (h + l)
    jaw_raw = _smma(hl2, 13)
    teeth_raw = _smma(hl2, 8)
    lips_raw = _smma(hl2, 5)
    # Causal Bill Williams shifts (past values projected forward to bar i)
    jaw = np.array([jaw_raw[max(0, i - 8)] for i in range(n)], dtype=float)
    teeth = np.array([teeth_raw[max(0, i - 5)] for i in range(n)], dtype=float)
    lips = np.array([lips_raw[max(0, i - 3)] for i in range(n)], dtype=float)

    psar_d, psar_l = _compute_psar(h, l, c)

    macd_line = _ema(c, 12) - _ema(c, 26)
    macd_sig = _ema(macd_line, 9)
    macd_hist = macd_line - macd_sig

    rsi11 = _compute_rsi(c, 11)
    rsi14 = _compute_rsi(c, 14)
    rsi11_ema = _ema(rsi11, 5)

    adx, pdi, mdi = _compute_adx_dmi(h, l, c, 14, sess_starts)
    stoch_k, stoch_d = _compute_stochastic(h, l, c, 14, 3, 3)

    # Pati's Core OBV + EMA(10) / EMA(20)
    obv = np.zeros(n, dtype=float)
    for i in range(1, n):
        if c[i] > c[i - 1]:
            obv[i] = obv[i - 1] + eff_v[i]
        elif c[i] < c[i - 1]:
            obv[i] = obv[i - 1] - eff_v[i]
        else:
            obv[i] = obv[i - 1]
    obv_ema10 = _ema(obv, 10)
    obv_ema20 = _ema(obv, 20)

    vwap = _compute_session_vwap(h, l, c, eff_v, sess_starts)

    # Chaikin Money Flow (20) + Relative Volume
    mfm = ((c - l) - (h - c)) / np.maximum(h - l, EPS)
    mfv = mfm * eff_v
    cmf = np.zeros(n, dtype=float)
    vol_sma20 = _sma(eff_v, 20)
    for i in range(n):
        st = max(0, i - 19)
        cmf[i] = float(np.sum(mfv[st:i + 1])) / max(float(np.sum(eff_v[st:i + 1])), EPS)

    # Bollinger Band (20, 2.0) vs Keltner Channel (20, 1.5)
    bb_mid = _sma(c, 20)
    bb_std = _rolling_std(c, 20)
    bb_up = bb_mid + 2.0 * bb_std
    bb_lo = bb_mid - 2.0 * bb_std
    atr14 = _compute_atr(h, l, c, 14, sess_starts, ignore_gaps=True)
    kc_mid = _ema(c, 20)
    kc_up = kc_mid + 1.5 * atr14
    kc_lo = kc_mid - 1.5 * atr14

    # Renko + Williams Fractals
    renko_d, renko_l, up_frac, dn_frac = _compute_renko_and_fractals(h, l, c, atr14)
    chop = _compute_chop_index(h, l, c, 14)

    # --- Evaluate all 15 indicators strictly into {-1, 0, +1} ---
    sc = {k: np.zeros(n, dtype=int) for k in INDICATOR_KEYS}
    eis_arr = np.zeros(n, dtype=int)

    for i in range(n):
        ip = max(0, i - 1)
        ip2 = max(0, i - 2)

        # 1. EMA 8/21 Stack
        if c[i] > ema8[i] and ema8[i] > ema21[i] and ema21[i] >= ema21[ip2]:
            sc["EMA8_21"][i] = 1
        elif c[i] < ema8[i] and ema8[i] < ema21[i] and ema21[i] <= ema21[ip2]:
            sc["EMA8_21"][i] = -1

        # 2. EMA 55/89 Institutional Trend
        if c[i] > ema55[i] and ema55[i] >= ema89[i] * 0.9995:
            sc["EMA55_89"][i] = 1
        elif c[i] < ema55[i] and ema55[i] <= ema89[i] * 1.0005:
            sc["EMA55_89"][i] = -1

        # 3. Triple Supertrend Confluence (10/3, 14/2, 21/1)
        st_sum = int(st1_d[i]) + int(st2_d[i]) + int(st3_d[i])
        if st_sum >= 2 and st1_d[i] == 1:
            sc["ST_3X"][i] = 1
        elif st_sum <= -2 and st1_d[i] == -1:
            sc["ST_3X"][i] = -1

        # 4. Williams Alligator (Awake & Aligned)
        if c[i] > lips[i] and lips[i] > teeth[i] and teeth[i] > jaw[i]:
            sc["ALLIGATOR"][i] = 1
        elif c[i] < lips[i] and lips[i] < teeth[i] and teeth[i] < jaw[i]:
            sc["ALLIGATOR"][i] = -1

        # 5. Parabolic SAR
        sc["PSAR"][i] = int(psar_d[i])

        # 6. MACD (12, 26, 9)
        if macd_line[i] > macd_sig[i] and (macd_hist[i] > 0.0 and macd_hist[i] >= macd_hist[ip] * 0.85):
            sc["MACD"][i] = 1
        elif macd_line[i] < macd_sig[i] and (macd_hist[i] < 0.0 and macd_hist[i] <= macd_hist[ip] * 0.85):
            sc["MACD"][i] = -1

        # 7. RSI (11 & 14)
        if rsi11[i] >= 55.0 and rsi14[i] >= 52.0 and rsi11[i] >= rsi11_ema[i] - 0.5:
            sc["RSI"][i] = 1
        elif rsi11[i] <= 45.0 and rsi14[i] <= 48.0 and rsi11[i] <= rsi11_ema[i] + 0.5:
            sc["RSI"][i] = -1

        # 8. ADX / DMI (14) — strict ADX >= 20 trend strength gate (matches Spider tooltip & header!)
        if adx[i] >= 20.0 and pdi[i] > mdi[i]:
            sc["ADX_DMI"][i] = 1
        elif adx[i] >= 20.0 and mdi[i] > pdi[i]:
            sc["ADX_DMI"][i] = -1

        # 9. Elder's Impulse System (EIS: Green = +1, Red = -1, Blue = 0)
        e13_up = ema13[i] > ema13[ip]
        e13_dn = ema13[i] < ema13[ip]
        mh_up = macd_hist[i] > macd_hist[ip]
        mh_dn = macd_hist[i] < macd_hist[ip]
        if e13_up and mh_up:
            eis_arr[i] = 1
        elif e13_dn and mh_dn:
            eis_arr[i] = -1
        else:
            eis_arr[i] = 0
        sc["EIS"][i] = eis_arr[i]

        # 10. Stochastic (14, 3, 3)
        if math.isfinite(stoch_k[i]) and math.isfinite(stoch_d[i]):
            if stoch_k[i] > stoch_d[i] and stoch_k[i] >= 50.0:
                sc["STOCH"][i] = 1
            elif stoch_k[i] < stoch_d[i] and stoch_k[i] <= 50.0:
                sc["STOCH"][i] = -1

        # 11-13. Volume-based indicators: ONLY score when real exchange volume exists (0/N/A on zero-volume spot indices!)
        if has_real_volume:
            # 11. OBV + EMA(10)/EMA(20) (Asit Baran Pati's hallmark cumulative volume engine!)
            if obv[i] > obv_ema10[i] and obv_ema10[i] >= obv_ema20[i]:
                sc["OBV_EMA"][i] = 1
            elif obv[i] < obv_ema10[i] and obv_ema10[i] <= obv_ema20[i]:
                sc["OBV_EMA"][i] = -1

            # 12. Session VWAP
            if c[i] > vwap[i] and vwap[i] >= vwap[ip] * 0.9999:
                sc["VWAP"][i] = 1
            elif c[i] < vwap[i] and vwap[i] <= vwap[ip] * 1.0001:
                sc["VWAP"][i] = -1

            # 13. Institutional Volume Breakout / CMF(20)
            v_exp = math.isfinite(vol_sma20[i]) and vol_sma20[i] > 0.0 and eff_v[i] >= 1.15 * vol_sma20[i]
            if (cmf[i] >= 0.05 and c[i] >= o[i]) or (v_exp and c[i] > o[i] and cmf[i] > 0.0):
                sc["VOL_FLOW"][i] = 1
            elif (cmf[i] <= -0.05 and c[i] <= o[i]) or (v_exp and c[i] < o[i] and cmf[i] < 0.0):
                sc["VOL_FLOW"][i] = -1

        # 14. Bollinger Band vs Keltner Squeeze/Expansion
        if math.isfinite(bb_up[i]) and math.isfinite(kc_up[i]):
            if c[i] > bb_mid[i] and (bb_up[i] > kc_up[i] or c[i] > bb_up[i]):
                sc["BB_KC"][i] = 1
            elif c[i] < bb_mid[i] and (bb_lo[i] < kc_lo[i] or c[i] < bb_lo[i]):
                sc["BB_KC"][i] = -1

        # 15. Renko Brick + Williams 5-bar Fractal Structure
        if renko_d[i] == 1 and (not math.isfinite(up_frac[i]) or c[i] >= up_frac[i] * 0.9985):
            sc["RENKO_FRACTAL"][i] = 1
        elif renko_d[i] == -1 and (not math.isfinite(dn_frac[i]) or c[i] <= dn_frac[i] * 1.0015):
            sc["RENKO_FRACTAL"][i] = -1

    bull_rank = np.zeros(n, dtype=int)
    bear_rank = np.zeros(n, dtype=int)
    for k in INDICATOR_KEYS:
        arr = sc[k]
        for i in range(n):
            if arr[i] == 1:
                bull_rank[i] += 1
            elif arr[i] == -1:
                bear_rank[i] += 1
    active_ind_count = MAX_TF_RANK if has_real_volume else (MAX_TF_RANK - 3)
    net_rank = bull_rank - bear_rank
    pct_rank = (net_rank.astype(float) / float(active_ind_count)) * 100.0

    return {
        "scores": sc,
        "has_volume": has_real_volume,
        "active_ind_count": active_ind_count,
        "bull_rank": bull_rank,
        "bear_rank": bear_rank,
        "net_rank": net_rank,
        "pct_rank": pct_rank,
        "adx": adx,
        "pdi": pdi,
        "mdi": mdi,
        "chop": chop,
        "atr": atr14,
        "st_dir": st1_d,
        "st_line": st1_l,
        "eis": eis_arr,
        "obv": obv,
        "obv_ema10": obv_ema10,
        "obv_ema20": obv_ema20,
        "vwap": vwap,
        "ema8": ema8,
        "ema21": ema21,
        "ema55": ema55,
        "ema89": ema89,
        "rsi11": rsi11,
        "macd_hist": macd_hist,
        "renko_dir": renko_d,
        "renko_lvl": renko_l,
        "bb_up": bb_up,
        "bb_lo": bb_lo,
        "kc_up": kc_up,
        "kc_lo": kc_lo,
    }


# ==============================================================================
# 3. MULTI-TIMEFRAME (MTF) RESAMPLER & CAUSAL TMV ALIGNMENT ENGINE
# ==============================================================================
def resample_ohlcv_nse(df, tf_label):
    """
    Resample intraday NSE OHLCV DataFrame strictly aligned to NSE 09:15 IST session open.
    Supported tf_label: '5m', '15m', '30m', '60m', '75m', '180m', '1D'.
    Returns DataFrame with canonical bar OpenDt ('Datetime') AND CloseDt ('CloseDt')
    so higher-TF joins are 100% CAUSAL (zero future bar leakage!).
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()
    dts = list(df["Datetime"])
    o = df["Open"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float)
    v = df["Volume"].values.astype(float) if "Volume" in df.columns else np.zeros(len(c), dtype=float)
    oi = df["OI"].values.astype(float) if "OI" in df.columns else np.zeros(len(c), dtype=float)

    tf_mins_map = {"5m": 5, "15m": 15, "30m": 30, "60m": 60, "75m": 75, "180m": 180, "1D": 375, "1W": 1875}
    tf_m = tf_mins_map.get(tf_label, 5)

    buckets = {}
    order = []
    for i, dt in enumerate(dts):
        day_d = dt.date()
        m_day = dt.hour * 60 + dt.minute
        if tf_label == "1W":
            iso = day_d.isocalendar()
            key = (iso[0], iso[1])
            mon_d = day_d - timedelta(days=day_d.weekday())
            fri_d = mon_d + timedelta(days=4)
            b_open_dt = datetime(mon_d.year, mon_d.month, mon_d.day, 9, 15)
            b_close_dt = datetime(fri_d.year, fri_d.month, fri_d.day, 15, 30)
        elif tf_label == "1D":
            key = (day_d, 0)
            b_open_dt = datetime(day_d.year, day_d.month, day_d.day, 9, 15)
            b_close_dt = datetime(day_d.year, day_d.month, day_d.day, 15, 30)
        else:
            b_idx = max(0, (m_day - SESSION_OPEN_MIN) // tf_m)
            key = (day_d, b_idx)
            om = SESSION_OPEN_MIN + b_idx * tf_m
            cm = min(SESSION_CLOSE_MIN, om + tf_m)
            b_open_dt = datetime(day_d.year, day_d.month, day_d.day, om // 60, om % 60)
            b_close_dt = datetime(day_d.year, day_d.month, day_d.day, cm // 60, cm % 60)
        if key not in buckets:
            buckets[key] = [b_open_dt, b_close_dt, day_d, o[i], h[i], l[i], c[i], v[i], oi[i]]
            order.append(key)
        else:
            rec = buckets[key]
            if h[i] > rec[4]: rec[4] = h[i]
            if l[i] < rec[5]: rec[5] = l[i]
            rec[6] = c[i]
            rec[7] += v[i]
            rec[8] = oi[i]

    out_dt, out_cdt, out_s, out_sid, out_min = [], [], [], [], []
    out_o, out_h, out_l, out_c, out_v, out_oi = [], [], [], [], [], []
    sess_ids = {}
    for k in order:
        b_od, b_cd, day_d, bo, bh, bl, bc, bv, boi = buckets[k]
        s_str = day_d.strftime("%Y-%m-%d")
        if s_str not in sess_ids:
            sess_ids[s_str] = len(sess_ids)
        out_dt.append(b_od)
        out_cdt.append(b_cd)
        out_s.append(s_str)
        out_sid.append(sess_ids[s_str])
        out_min.append(b_od.hour * 60 + b_od.minute)
        out_o.append(bo); out_h.append(bh); out_l.append(bl); out_c.append(bc)
        out_v.append(bv); out_oi.append(boi)

    return pd.DataFrame({
        "Datetime": out_dt, "CloseDt": out_cdt, "Session": out_s, "SessId": out_sid, "Min": out_min,
        "Open": out_o, "High": out_h, "Low": out_l, "Close": out_c, "Volume": out_v, "OI": out_oi,
    })


def build_mtf_tmv_dashboard_series(base_df, swing_mode=False, hist_daily_df=None):
    """
    Build Asit Baran Pati's COMPLETE Multi-Timeframe TMV Ranking Matrix causally
    projected onto every bar of `base_df` (5m for Intraday, 60m for Swing).

    At every base bar `t` (closing at `t_close`), each higher TF uses ONLY bars
    completed on or before `t_close` (or live evolving current bar's causal close),
    ensuring ZERO lookahead bias while matching Spider Software's real-time MTF grid!
    """
    weights = MTF_WEIGHTS_SWING if swing_mode else MTF_WEIGHTS_INTRADAY
    tfs = list(weights.keys())
    base_tf = "60m" if swing_mode else "5m"

    base_res = resample_ohlcv_nse(base_df, base_tf)
    n = len(base_res)
    if n < 25:
        return None

    base_mat = compute_15_indicator_matrix(base_res)
    base_close_dts = list(base_res["CloseDt"])

    tf_aligned_net = {}
    tf_aligned_pct = {}
    tf_latest_mat = {}

    for tf in tfs:
        if tf == base_tf:
            tf_aligned_net[tf] = base_mat["net_rank"].copy()
            tf_aligned_pct[tf] = base_mat["pct_rank"].copy()
            tf_latest_mat[tf] = base_mat
            continue
        htf_df = resample_ohlcv_nse(base_df, tf)
        if len(htf_df) < 5:
            tf_aligned_net[tf] = base_mat["net_rank"].copy()
            tf_aligned_pct[tf] = base_mat["pct_rank"].copy()
            tf_latest_mat[tf] = base_mat
            continue
        htf_mat = compute_15_indicator_matrix(htf_df)
        tf_latest_mat[tf] = htf_mat
        h_cdts = list(htf_df["CloseDt"])
        h_net = htf_mat["net_rank"]
        h_pct = htf_mat["pct_rank"]

        aligned_n = np.zeros(n, dtype=int)
        aligned_p = np.zeros(n, dtype=float)
        hi_ptr = -1
        for i in range(n):
            b_cdt = base_close_dts[i]
            while hi_ptr + 1 < len(h_cdts) and h_cdts[hi_ptr + 1] <= b_cdt:
                hi_ptr += 1
            if hi_ptr >= 0:
                aligned_n[i] = int(h_net[hi_ptr])
                aligned_p[i] = float(h_pct[hi_ptr])
            else:
                aligned_n[i] = int(base_mat["net_rank"][i])
                aligned_p[i] = float(base_mat["pct_rank"][i])
        tf_aligned_net[tf] = aligned_n
        tf_aligned_pct[tf] = aligned_p

    # Composite Weighted MTF Score (-100 to +100)
    mtf_score = np.zeros(n, dtype=float)
    w_sum = sum(weights.values())
    for tf, w in weights.items():
        mtf_score = mtf_score + (w / w_sum) * tf_aligned_pct[tf]

    # Rolling 1-Year Historical Volatility & IVP / IVR (prefers full 1Y daily history; falls back to intraday 30m windows if short!)
    daily_df = hist_daily_df if (hist_daily_df is not None and len(hist_daily_df) >= 45) else resample_ohlcv_nse(base_df, "1D")
    fallback_30m = None if (daily_df is not None and len(daily_df) >= 45) else resample_ohlcv_nse(base_df, "30m")
    ivp, ivr, hv_curr = compute_ivp_ivr_from_daily(daily_df, fallback_intraday_df=fallback_30m)

    # OI Buildup Quadrant (LB / SB / SC / LU): both 1-bar and institutional Session-cumulative OI
    oi_quads = compute_oi_quadrants(base_res)
    sess_oi_quads = compute_session_oi_quadrants(base_res)

    return {
        "df": base_res,
        "base_tf": base_tf,
        "exec_tf": "1D" if swing_mode else "75m",
        "swing_mode": swing_mode,
        "tfs": tfs,
        "weights": weights,
        "base_mat": base_mat,
        "tf_net": tf_aligned_net,
        "tf_pct": tf_aligned_pct,
        "tf_latest_mat": tf_latest_mat,
        "mtf_score": mtf_score,
        "ivp": ivp,
        "ivr": ivr,
        "hv_curr": hv_curr,
        "oi_quads": oi_quads,
        "sess_oi_quads": sess_oi_quads,
    }


# ==============================================================================
# 4. RANKDELTA DERIVATIVES ENGINE: BLACK-SCHOLES GREEKS, IVP/IVR & OI BUILDUP
# ==============================================================================
def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_greeks(spot, strike, t_years, iv, is_call, r=RISK_FREE_RATE):
    """Exact Black-Scholes option price + Delta, Gamma, Theta(daily), Vega(1%)."""
    T = max(float(t_years), 1e-5)
    sig = max(float(iv), 0.05)
    S = max(float(spot), 1e-3)
    K = max(float(strike), 1e-3)
    sqT = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / (sig * sqT)
    d2 = d1 - sig * sqT
    pdf_d1 = _norm_pdf(d1)
    if is_call:
        price = max(0.05, S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2))
        delta = _norm_cdf(d1)
        theta = (-(S * pdf_d1 * sig) / (2.0 * sqT) - r * K * math.exp(-r * T) * _norm_cdf(d2)) / 365.0
    else:
        price = max(0.05, K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1))
        delta = _norm_cdf(d1) - 1.0
        theta = (-(S * pdf_d1 * sig) / (2.0 * sqT) + r * K * math.exp(-r * T) * _norm_cdf(-d2)) / 365.0
    gamma = pdf_d1 / (S * sig * sqT)
    vega = (S * pdf_d1 * sqT) / 100.0
    return {
        "price": round(price, 2),
        "delta": round(delta, 3),
        "abs_delta": round(abs(delta), 3),
        "gamma": round(gamma, 5),
        "theta": round(theta, 2),
        "vega": round(vega, 2),
        "iv_pct": round(sig * 100.0, 1),
    }


def compute_ivp_ivr_from_daily(daily_df, hv_win=20, fallback_intraday_df=None):
    """
    Compute smooth IV Percentile (IVP: 0..100), IV Rank (IVR: 0..100), and true realized HV
    from a full 1-year daily lookback (~230+ rolling observations, eliminating 8-step quantization
    and artificial 10% HV clamping!). Falls back to rolling 30m intraday realized vol if daily
    history has fewer than 40 sessions.
    """
    def _calc_hvs(close_arr, win, bars_per_year):
        rets = [math.log(close_arr[i] / max(close_arr[i - 1], EPS)) for i in range(1, len(close_arr)) if close_arr[i] > 0 and close_arr[i - 1] > 0]
        if len(rets) < win + 2:
            return []
        out = []
        for i in range(win - 1, len(rets)):
            w = rets[i - win + 1:i + 1]
            mu = sum(w) / len(w)
            var = sum((x - mu) ** 2 for x in w) / max(len(w) - 1, 1)
            out.append(math.sqrt(max(var, 1e-12) * bars_per_year))
        return out

    hvs = []
    if daily_df is not None and len(daily_df) >= 40:
        c = daily_df["Close"].values.astype(float)
        hvs = _calc_hvs(c, min(hv_win, max(10, len(c) // 5)), 252.0)

    if len(hvs) < 25 and fallback_intraday_df is not None and len(fallback_intraday_df) >= 50:
        c30 = fallback_intraday_df["Close"].values.astype(float)
        # 13 bars of 30m per NSE session * 252 sessions = 3276 bars/year
        hvs_30 = _calc_hvs(c30, 26, 252.0 * 13.0)
        if len(hvs_30) > len(hvs):
            hvs = hvs_30

    if not hvs and daily_df is not None and len(daily_df) >= 12:
        c = daily_df["Close"].values.astype(float)
        hvs = _calc_hvs(c, 8, 252.0)

    if not hvs:
        return 50.0, 50.0, 0.16

    curr = hvs[-1]
    lo, hi = min(hvs), max(hvs)
    ivr = ((curr - lo) / max(hi - lo, EPS)) * 100.0 if hi > lo else 50.0
    # Strict percentile rank (mid-rank for ties -> smooth 0..100)
    below = sum(1 for x in hvs if x < curr)
    equal = sum(1 for x in hvs if x == curr)
    ivp = ((below + 0.5 * equal) / len(hvs)) * 100.0
    return round(ivp, 1), round(ivr, 1), max(0.03, min(1.50, curr))


def compute_oi_quadrants(df):
    """
    Spider Software Price vs OI Quadrant classification:
      - LB (Long Buildup):     Price Up   + OI Up   (Institutional buying — BEST for CE)
      - SB (Short Buildup):    Price Down + OI Up   (Institutional selling — BEST for PE)
      - SC (Short Covering):   Price Up   + OI Down (Rally on shedding OI — caution!)
      - LU (Long Unwinding):   Price Down + OI Down (Drop on profit-booking)
      - NA:                    OI unavailable (e.g. spot index / cash equity)
    """
    c = df["Close"].values.astype(float)
    oi = df["OI"].values.astype(float) if "OI" in df.columns else np.zeros(len(c), dtype=float)
    n = len(c)
    quads = ["NA"] * n
    if n < 2 or float(np.max(oi)) <= 0.0:
        return quads
    for i in range(1, n):
        dp = c[i] - c[i - 1]
        do = oi[i] - oi[i - 1]
        if dp >= 0 and do > 0:
            quads[i] = "LB"
        elif dp < 0 and do > 0:
            quads[i] = "SB"
        elif dp >= 0 and do <= 0:
            quads[i] = "SC"
        else:
            quads[i] = "LU"
    return quads


def compute_session_oi_quadrants(df):
    """
    Institutional Session-Cumulative Price vs OI Quadrant (Spider Software / NSE Day Buildup):
      - Compares Close[i] vs prior session close (or session open)
      - Compares OI[i] vs prior session close OI (or session open OI; rolling 6-bar fallback if unchanged)
      - Prevents noisy 1-bar 5-minute upticks on a -2% falling stock from falsely flickering to LB/SC!
    """
    c = df["Close"].values.astype(float)
    o = df["Open"].values.astype(float) if "Open" in df.columns else c
    oi = df["OI"].values.astype(float) if "OI" in df.columns else np.zeros(len(c), dtype=float)
    n = len(c)
    quads = ["NA"] * n
    if n < 2 or float(np.max(oi)) <= 0.0:
        return quads

    sessions = list(df["Session"]) if "Session" in df.columns else ["S0"] * n
    sess_start = 0
    for i in range(n):
        if i > 0 and sessions[i] != sessions[i - 1]:
            sess_start = i
        ref_p = c[sess_start - 1] if sess_start > 0 else o[sess_start]
        if sess_start > 0 and oi[sess_start - 1] > 0.0:
            ref_oi = oi[sess_start - 1]
        else:
            ref_oi = oi[sess_start]
        dp = c[i] - ref_p
        do = oi[i] - ref_oi
        if abs(do) <= EPS and i >= 6:
            do = oi[i] - oi[i - 6]
        if dp >= 0 and do > 0:
            quads[i] = "LB"
        elif dp < 0 and do > 0:
            quads[i] = "SB"
        elif dp >= 0 and do <= 0:
            quads[i] = "SC"
        else:
            quads[i] = "LU"
    return quads


def _fmt_expiry_label(expiry_date):
    """Format YYYY-MM-DD expiry unambiguously with year (e.g. '29-Dec-26')."""
    if not expiry_date:
        return ""
    s = str(expiry_date)[:10]
    try:
        return datetime.strptime(s, "%Y-%m-%d").strftime("%d-%b-%y")
    except Exception:
        return s


def recommend_rankdelta_strike(
    symbol, spot_px, direction, ivp, hv_curr, step=None, dte_days=None,
    strikes=None, expiry_date="", lot_size=None, has_fno=True,
    kind="STOCK", state_code="", ref_date=None
):
    """
    Asit Baran Pati's IV-Adaptive RankDelta Strike Selector (100% Live Dynamic Strikes & Expiries):
      - IVP <= 55 (Fair/Cheap IV): Select exact live ATM strike (|Delta| ~0.50) for Gamma surge
      - IVP >  55 (Expensive IV):  Shift 1 live strike ITM (|Delta| ~0.62-0.75) to shield Vega/Theta
      - IVP >  85 (Extreme IV):    Flag IV-Crush Risk!
      - Never recommends active strikes on CHOP / NEUTRAL rows or non-F&O instruments.
      - Includes full expiry year (DD-Mon-YY) and signed Delta (+ for CE, - for PE).
    """
    if not has_fno:
        is_idx = (str(kind).upper() == "INDEX")
        return {
            "contract": "SPOT INDEX (Non-F&O)" if is_idx else "CASH EQUITY",
            "strike": 0,
            "opt_type": "SPOT" if is_idx else "EQ",
            "expiry": "",
            "dte_days": 0,
            "lot_size": 0,
            "moneyness": "Index Benchmark" if is_idx else "Cash Delivery / Intraday",
            "iv_tag": "INDEX-SPOT" if is_idx else "CASH-EQ",
            "price": round(float(spot_px), 2),
            "delta": 1.0 if direction == "BULL" else -1.0,
            "abs_delta": 1.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "iv_pct": round(float(hv_curr) * 100.0, 1),
            "suppressed": False,
        }

    # Suppress active CE/PE strike recommendations on CHOP / NEUTRAL signals!
    if state_code in ("CHOP", "NEUTRAL"):
        return {
            "contract": "NO TRADE (CHOP/NEUTRAL)",
            "strike": 0,
            "opt_type": "NONE",
            "expiry": expiry_date or "",
            "dte_days": round(float(dte_days or 0.0), 1),
            "lot_size": int(lot_size or 0),
            "moneyness": "Wait |MTF|>=50 & ADX>=20",
            "iv_tag": "NO-SIGNAL",
            "price": 0.0,
            "delta": 0.0,
            "abs_delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "iv_pct": round(float(hv_curr) * 100.0, 1),
            "suppressed": True,
        }

    is_call = (direction == "BULL")
    opt_type = "CE" if is_call else "PE"
    spot_f = float(spot_px)

    # 1. Snap strictly to live exchange strike list when available (zero fabricated strikes!)
    live_strikes = sorted(float(s) for s in (strikes or []) if float(s) > 0)
    if live_strikes:
        atm_idx = min(range(len(live_strikes)), key=lambda idx: abs(live_strikes[idx] - spot_f))
        if ivp > IVP_HIGH_SHIFT_ITM:
            itm_idx = max(0, atm_idx - 1) if is_call else min(len(live_strikes) - 1, atm_idx + 1)
            strike = live_strikes[itm_idx]
            moneyness = "ITM-1 (IV Shield)"
        else:
            strike = live_strikes[atm_idx]
            moneyness = "ATM (Gamma Zone)"
    else:
        eff_step = float(step) if (step and float(step) > 0) else max(5.0, round(spot_f * 0.01 / 5.0) * 5.0)
        atm = round(spot_f / eff_step) * eff_step
        if ivp > IVP_HIGH_SHIFT_ITM:
            strike = max(eff_step, atm - eff_step) if is_call else (atm + eff_step)
            moneyness = "ITM-1 (IV Shield)"
        else:
            strike = atm
            moneyness = "ATM (Gamma Zone)"

    # 2. Compute live calendar DTE directly from exchange expiry date
    calc_dte = dte_days
    if expiry_date:
        try:
            exp_d = datetime.strptime(str(expiry_date)[:10], "%Y-%m-%d").date()
            base_d = ref_date or datetime.now(IST).date()
            calc_dte = max(0.4, float((exp_d - base_d).days))
        except Exception:
            pass
    if calc_dte is None or float(calc_dte) <= 0:
        calc_dte = 1.0

    greeks = bs_greeks(spot_f, strike, max(0.4, float(calc_dte)) / 365.0, hv_curr, is_call)
    iv_tag = "CRUSH-RISK" if ivp > IVP_EXTREME_AVOID else ("HIGH-IV->ITM" if ivp > IVP_HIGH_SHIFT_ITM else "PRIME-IV->ATM")
    strike_str = f"{int(strike)}" if abs(strike - round(strike)) < 1e-6 else f"{strike:g}"
    exp_lbl = _fmt_expiry_label(expiry_date)
    exp_part = f" {exp_lbl}" if exp_lbl else ""
    return {
        "contract": f"{symbol} {strike_str} {opt_type}{exp_part}",
        "strike": int(strike) if abs(strike - round(strike)) < 1e-6 else round(strike, 2),
        "opt_type": opt_type,
        "expiry": expiry_date or "",
        "dte_days": round(float(calc_dte), 1),
        "lot_size": int(lot_size or 0),
        "moneyness": moneyness,
        "iv_tag": iv_tag,
        "suppressed": False,
        **greeks,
    }


# ==============================================================================
# 5. ASIT BARAN PATI SIGNAL, ENTRY, EXIT & ANTI-CHOP ENGINE (INTRADAY & SWING)
# ==============================================================================
def classify_tmv_state(mtf_score, pilot_rank, exec_rank, chop_val, adx_val, eis_val, base_tf="5m", exec_tf="75m", active_ind_count=MAX_TF_RANK):
    """
    Classify the current bar into Pati's exact, mutually-consistent Spider Dashboard status badge:
      - Strict ADX >= 20 & CHOP <= 57.5 required for OVERHEATED / EXTREME / PRIME labels
      - CHOP / AVOID strictly reserved for high CHOP (>57.5) or weak ADX (<18)
      - Distinct NEUTRAL / RANGE state for non-choppy |MTF| <= 25
      - Distinct PULLBACK / BOUNCE when higher TFs trend but pilot TF (5m) or EIS opposes
      - Distinct BULL/BEAR WATCH when |MTF| >= 50 but pilot/exec TF hasn't aligned yet (never 'WAIT >=50'!)
    """
    # Scale pilot/exec thresholds proportionally when spot index has 12 active non-volume indicators
    scale = float(active_ind_count) / float(MAX_TF_RANK)
    p_min = max(6, int(round(TMV_PILOT_MIN_RANK_INTRADAY * scale)))
    p_ext = max(9, int(round(TMV_PILOT_EXTREME_RANK * scale)))
    e_min = max(4, int(round(TMV_EXEC_TF_MIN_RANK * scale)))

    # 1. True Chop / Weak-Trend Gate (consistent across ALL rows!)
    if chop_val > TMV_MAX_CHOP_IDX or adx_val < TMV_MIN_ADX_ENTRY:
        return "CHOP / AVOID", "CHOP"

    # 2. Directional Trend States (require ADX >= 20.0 & aligned pilot TF!)
    if adx_val >= 20.0:
        if mtf_score >= TMV_OVERHEATED_SCORE and pilot_rank >= p_min and exec_rank >= e_min:
            return "OVERHEATED BULL (BOOK)", "OVERHEATED_BULL"
        if mtf_score <= -TMV_OVERHEATED_SCORE and pilot_rank <= -p_min and exec_rank <= -e_min:
            return "OVERHEATED BEAR (BOOK)", "OVERHEATED_BEAR"
        if mtf_score >= TMV_STRONG_SCORE and pilot_rank >= p_ext and exec_rank >= e_min:
            return f"EXTREME BULL (+{p_ext}..+{active_ind_count})", "SUPER_BULL"
        if mtf_score <= -TMV_STRONG_SCORE and pilot_rank <= -p_ext and exec_rank <= -e_min:
            return f"EXTREME BEAR (-{p_ext}..-{active_ind_count})", "SUPER_BEAR"
        if mtf_score >= TMV_ENTRY_MIN_SCORE and pilot_rank >= p_min and exec_rank >= e_min:
            return "PRIME BULL (BUY CE)", "PRIME_BULL"
        if mtf_score <= -TMV_ENTRY_MIN_SCORE and pilot_rank <= -p_min and exec_rank <= -e_min:
            return "PRIME BEAR (BUY PE)", "PRIME_BEAR"

    # 3. Opposing Pilot-TF / EIS Pullback or Bounce (prevents MILD BULL while 5m is negative & RED EIS!)
    if mtf_score > 25.0 and (pilot_rank < 0 or eis_val < 0):
        return f"BULL PULLBACK ({base_tf} OPP)", "PULLBACK"
    if mtf_score < -25.0 and (pilot_rank > 0 or eis_val > 0):
        return f"BEAR BOUNCE ({base_tf} OPP)", "PULLBACK"

    # 4. Already past ±50 MTF but awaiting ADX>=20 or 5m/75m alignment (never says 'WAIT >=50'!)
    if mtf_score >= TMV_ENTRY_MIN_SCORE:
        reason = "ADX<20" if adx_val < 20.0 else f"{base_tf}/{exec_tf} SYNC"
        return f"BULL WATCH ({reason})", "WATCH_BULL"
    if mtf_score <= -TMV_ENTRY_MIN_SCORE:
        reason = "ADX<20" if adx_val < 20.0 else f"{base_tf}/{exec_tf} SYNC"
        return f"BEAR WATCH ({reason})", "WATCH_BEAR"

    # 5. Mild Directional Zone (strictly 25 < |MTF| < 50)
    if mtf_score > 25.0:
        return "MILD BULL (WAIT >=50)", "WAIT"
    if mtf_score < -25.0:
        return "MILD BEAR (WAIT <=-50)", "WAIT"

    # 6. Non-choppy Neutral / Range (distinct state_code from CHOP!)
    return "NEUTRAL / RANGE", "NEUTRAL"


def evaluate_pati_trade_lifecycle(mtf_pkg, mode="STOCK_FNO", target_session=None, market_sync_by_dt=None):
    """
    Execute Asit Baran Pati's COMPLETE systematic entry & exit engine on `mtf_pkg`:
      ENTRY RULES (ALL MUST CONVERGE — ZERO HALF-KNOWLEDGE):
        1. MTF TMV Composite Score in Entry Zone: 50 <= |MTF_Score| <= 78 (not overheated!)
        2. Execution TF (75m Intraday / 1D Swing) confirmed in trade direction (>= +6 / <= -6)
        3. Pilot TF (5m Intraday / 60m Swing) strong alignment (>= +9 / <= -9 of 15)
        4. OBV + EMA(10)/EMA(20) aligned with trade direction (institutional volume!)
        5. Elder's Impulse System (EIS) directional (+1 Green for Bull, -1 Red for Bear)
        6. Anti-Chop Guard: ADX >= 18, CHOP <= 57.5, Alligator not opposing, outside 15m ORB (Intraday)
        7. Freshness Guard: Distance from EMA21 <= 2.2 ATR (never chase parabolic tops!)
        8. Market/Sector Breadth Sync (optional NIFTY directional alignment when supplied)

      EXIT RULES (PATI'S SYSTEMATIC DISCIPLINE):
        1. Underlying-Structure Stop Loss (tighter of Fixed ATR SL or Supertrend/Renko reversal)
        2. Quick Disqualification Rule ("Don't Stay Put for Long" theta shield: if after
           quick_disq_bars max_r < quick_disq_min_r and EIS turns non-directional -> cut early!)
        3. Overheated Zone Exit (|MTF_Score| >= 75 + EIS fades or Pilot Rank drops >= 4 pts -> book!)
        4. Stepped Profit-Lock Ratchet + Smooth Trailing Stop on runners
        5. Anti-Revenge Guard: halt re-entry after max_consec_losses in a session
    """
    prof = MODE_RISK_PROFILES.get(mode, MODE_RISK_PROFILES["STOCK_FNO"])
    swing_mode = bool(prof["swing_mode"])
    df = mtf_pkg["df"]
    mat = mtf_pkg["base_mat"]
    sc = mat["scores"]
    n = len(df)
    if n < 30:
        return [], None

    dts = list(df["Datetime"])
    sessions = list(df["Session"])
    mins = df["Min"].values
    o = df["Open"].values.astype(float)
    h = df["High"].values.astype(float)
    l = df["Low"].values.astype(float)
    c = df["Close"].values.astype(float)

    mtf_score = mtf_pkg["mtf_score"]
    pilot_net = mtf_pkg["tf_net"][prof["base_tf"]]
    mid_net = mtf_pkg["tf_net"][prof["mid_tf"]]
    top_net = mtf_pkg["tf_net"][prof["top_tf"]]
    exec_net = mtf_pkg["tf_net"][prof["exec_tf"]]
    atr_arr = mat["atr"]
    chop_arr = mat["chop"]
    adx_arr = mat["adx"]
    eis_arr = mat["eis"]
    ema8_arr = mat["ema8"]
    ema21_arr = mat["ema21"]
    st_dir = mat["st_dir"]
    st_line = mat["st_line"]
    renko_dir = mat["renko_dir"]

    # Determine scan range
    if target_session is not None and not swing_mode:
        day_idxs = [k for k, s in enumerate(sessions) if s == target_session]
        if len(day_idxs) < 8:
            return [], None
        scan_start = day_idxs[0]
        scan_end = day_idxs[-1] + 1
    else:
        scan_start = max(25, 0)
        scan_end = n

    # Session Opening Range (15m = first 3 bars of 5m) & Session Open lookup
    sess_open = {}
    sess_orh = {}
    sess_orl = {}
    sess_cnt = {}
    for k in range(n):
        s = sessions[k]
        if s not in sess_open:
            sess_open[s] = o[k]
            sess_orh[s] = h[k]
            sess_orl[s] = l[k]
            sess_cnt[s] = 1
        else:
            sess_cnt[s] += 1
            if sess_cnt[s] <= max(1, prof["warmup_bars"]):
                sess_orh[s] = max(sess_orh[s], h[k])
                sess_orl[s] = min(sess_orl[s], l[k])

    trades = []
    active_trade = None
    i = scan_start + (prof["warmup_bars"] if not swing_mode else 0)
    consec_losses_by_sess = {}

    def _active_lock_floor(max_r_val):
        trig, flr = None, None
        for t_r, f_r in prof["profit_locks"]:
            if max_r_val >= t_r:
                trig, flr = t_r, f_r
        return trig, flr

    min_mtf = prof["min_mtf"]
    min_pilot = prof["min_pilot"]
    min_mid = prof["min_mid"]
    min_top = prof["min_top"]
    min_exec = prof["min_exec"]
    max_chop = prof["max_chop"]
    min_adx = prof["min_adx"]
    max_dist_e21 = prof["max_dist_e21"]
    req_renko = prof["req_renko"]
    req_e55 = prof["req_e55_89"]

    while i < scan_end:
        s_cur = sessions[i]
        # Reset intraday session bounds if scanning multi-day intraday
        if not swing_mode and consec_losses_by_sess.get(s_cur, 0) >= prof["max_consec_losses"]:
            i += 1
            continue

        # Time-of-day filter (Intraday)
        if not swing_mode:
            if mins[i] < SESSION_OPEN_MIN + prof["warmup_bars"] * 5 or mins[i] > prof["last_entry_min"]:
                i += 1
                continue

        ms = float(mtf_score[i])
        pr = int(pilot_net[i])
        mr_tf = int(mid_net[i])
        tr_tf = int(top_net[i])
        er = int(exec_net[i])
        ch = float(chop_arr[i])
        ax = float(adx_arr[i])
        ei = int(eis_arr[i])
        atr_i = float(atr_arr[i]) if math.isfinite(float(atr_arr[i])) else c[i] * 0.005
        atr_i = max(atr_i, c[i] * 0.0015)

        has_vol = bool(mat.get("has_volume", True))
        vol_scale = float(mat.get("active_ind_count", MAX_TF_RANK)) / float(MAX_TF_RANK)
        eff_min_pilot = max(6, int(round(min_pilot * vol_scale)))
        eff_min_mid = max(4, int(round(min_mid * vol_scale)))
        eff_min_top = max(2, int(round(min_top * vol_scale)))
        eff_min_exec = max(4, int(round(min_exec * vol_scale)))

        direction = None
        if (min_mtf <= ms <= TMV_MAX_FRESH_ENTRY_SCORE
                and pr >= eff_min_pilot
                and mr_tf >= eff_min_mid
                and tr_tf >= eff_min_top
                and er >= eff_min_exec
                and ei == 1
                and ((not has_vol) or sc["OBV_EMA"][i] == 1)
                and sc["ST_3X"][i] == 1
                and ((not has_vol) or sc["VWAP"][i] >= (0 if swing_mode else 1))
                and (not req_renko or sc["RENKO_FRACTAL"][i] == 1)
                and (not req_e55 or sc["EMA55_89"][i] == 1)):
            direction = "BULL"
        elif (-TMV_MAX_FRESH_ENTRY_SCORE <= ms <= -min_mtf
                and pr <= -eff_min_pilot
                and mr_tf <= -eff_min_mid
                and tr_tf <= -eff_min_top
                and er <= -eff_min_exec
                and ei == -1
                and ((not has_vol) or sc["OBV_EMA"][i] == -1)
                and sc["ST_3X"][i] == -1
                and ((not has_vol) or sc["VWAP"][i] <= (0 if swing_mode else -1))
                and (not req_renko or sc["RENKO_FRACTAL"][i] == -1)
                and (not req_e55 or sc["EMA55_89"][i] == -1)):
            direction = "BEAR"

        if direction is None:
            i += 1
            continue

        # Anti-Chop, Freshness, Candle Conviction & ORB Gates
        is_b = (direction == "BULL")
        if ch > max_chop or ax < min_adx:
            i += 1
            continue
        # Reject opposing Alligator
        if (is_b and sc["ALLIGATOR"][i] < 0) or ((not is_b) and sc["ALLIGATOR"][i] > 0):
            i += 1
            continue
        # Candle Close Conviction (CLV >= 0.55)
        rng = max(h[i] - l[i], EPS)
        clv = (c[i] - l[i]) / rng if is_b else (h[i] - c[i]) / rng
        if clv < 0.55 or (is_b and c[i] <= o[i]) or ((not is_b) and c[i] >= o[i]):
            i += 1
            continue
        # Freshness anti-chase (never enter parabolic stretch beyond max_dist_e21 ATR from EMA21)
        dist_e21 = (c[i] - ema21_arr[i]) if is_b else (ema21_arr[i] - c[i])
        if dist_e21 > max_dist_e21 * atr_i:
            i += 1
            continue
        # Mandatory Intraday 15m ORB + Real Session Expansion
        if not swing_mode:
            if is_b and c[i] <= sess_orh[s_cur]:
                i += 1
                continue
            if (not is_b) and c[i] >= sess_orl[s_cur]:
                i += 1
                continue
            op_s = sess_open[s_cur]
            mv_pct = ((c[i] - op_s) / max(op_s, EPS)) * (100.0 if is_b else -100.0)
            if mv_pct < prof["min_open_move_pct"]:
                i += 1
                continue
        # Optional NIFTY / Market Breadth Sync
        if market_sync_by_dt is not None:
            m_dir = market_sync_by_dt.get(dts[i])
            if m_dir is not None and m_dir != direction:
                i += 1
                continue

        # --- TRADE ENTRY TRIGGERED ---
        entry_px = float(c[i])
        entry_dt = dts[i]
        entry_idx = i
        eff_atr = max(atr_i, entry_px * (0.0025 if not swing_mode else 0.006))
        peak_px = entry_px
        overheated_seen = False

        # Underlying-structure initial SL
        init_sl_dist = prof["sl_atr_mult"] * eff_atr
        init_sl = (entry_px - init_sl_dist) if is_b else (entry_px + init_sl_dist)

        exit_idx = None
        exit_px = entry_px
        exit_reason = "OPEN"
        min_fav_r = 0.0
        max_fav_r = 0.0

        j = i + 1
        while j < scan_end:
            # Intraday EOD square-off at session boundary
            if (not swing_mode) and sessions[j] != s_cur:
                exit_idx = j - 1
                exit_px = float(c[j - 1])
                exit_reason = "EOD_SQUARE_OFF"
                break

            ev = float(c[j])
            lo_j = float(l[j])
            hi_j = float(h[j])
            op_j = float(o[j])

            cur_r = ((ev - entry_px) / eff_atr) if is_b else ((entry_px - ev) / eff_atr)
            bar_adv_r = ((lo_j - entry_px) / eff_atr) if is_b else ((entry_px - hi_j) / eff_atr)
            bar_fav_r = ((hi_j - entry_px) / eff_atr) if is_b else ((entry_px - lo_j) / eff_atr)
            if bar_adv_r < min_fav_r:
                min_fav_r = bar_adv_r
            if bar_fav_r > max_fav_r:
                max_fav_r = bar_fav_r

            prior_max_r = ((peak_px - entry_px) / eff_atr) if is_b else ((entry_px - peak_px) / eff_atr)
            pl_trig, pl_floor = _active_lock_floor(prior_max_r)

            # Pati's Overheated Zone (>= 75): tighten trailing stop to harvest big runs without dumping early!
            ms_j = float(mtf_score[j])
            if (is_b and ms_j >= TMV_OVERHEATED_SCORE) or ((not is_b) and ms_j <= -TMV_OVERHEATED_SCORE):
                overheated_seen = True
            eff_trail_mult = (
                prof["trail_atr_mult"] * prof["hot_trail_scale"]
                if (overheated_seen and prior_max_r >= 1.50)
                else prof["trail_atr_mult"]
            )
            trail_armed = (prior_max_r >= prof["trail_activate_r"]) or (overheated_seen and prior_max_r >= prof["hot_arm_r"])

            if is_b:
                trail_px = max(init_sl, peak_px - eff_trail_mult * eff_atr) if trail_armed else init_sl
                lock_px = (entry_px + pl_floor * eff_atr) if pl_trig is not None else -1e18
                active_sl = max(trail_px, lock_px)
                hard_px = entry_px - prof["hard_cap_atr"] * eff_atr
                if pl_trig is not None and lock_px > entry_px and (lo_j <= active_sl or ev <= active_sl):
                    exit_idx = j
                    exit_px = op_j if op_j <= active_sl else active_sl
                    exit_reason = f"Profit Lock (+{pl_trig:g}R->+{pl_floor:g}R)"
                    break
                if lo_j <= hard_px:
                    exit_idx = j
                    exit_px = op_j if op_j <= hard_px else hard_px
                    exit_reason = f"Hard Cap SL (-{prof['hard_cap_atr']:g}R)"
                    break
                if ev <= active_sl:
                    exit_idx = j
                    exit_px = ev
                    exit_reason = "Pati Overheated Tight Trail" if (trail_armed and overheated_seen) else ("Trailing SL" if trail_armed else "Underlying SL")
                    break
            else:
                trail_px = min(init_sl, peak_px + eff_trail_mult * eff_atr) if trail_armed else init_sl
                lock_px = (entry_px - pl_floor * eff_atr) if pl_trig is not None else 1e18
                active_sl = min(trail_px, lock_px)
                hard_px = entry_px + prof["hard_cap_atr"] * eff_atr
                if pl_trig is not None and lock_px < entry_px and (hi_j >= active_sl or ev >= active_sl):
                    exit_idx = j
                    exit_px = op_j if op_j >= active_sl else active_sl
                    exit_reason = f"Profit Lock (+{pl_trig:g}R->+{pl_floor:g}R)"
                    break
                if hi_j >= hard_px:
                    exit_idx = j
                    exit_px = op_j if op_j >= hard_px else hard_px
                    exit_reason = f"Hard Cap SL (-{prof['hard_cap_atr']:g}R)"
                    break
                if ev >= active_sl:
                    exit_idx = j
                    exit_px = ev
                    exit_reason = "Pati Overheated Tight Trail" if (trail_armed and overheated_seen) else ("Trailing SL" if trail_armed else "Underlying SL")
                    break

            # Pati Overheated (>= 75) + TRUE Momentum Reversal (opposing EIS + Close breaks EMA8)
            if overheated_seen and cur_r >= prof["hot_rev_min_r"]:
                eis_opp = (is_b and eis_arr[j] == -1) or ((not is_b) and eis_arr[j] == 1)
                e8_brk = (is_b and ev < ema8_arr[j]) or ((not is_b) and ev > ema8_arr[j])
                if eis_opp and e8_brk:
                    exit_idx = j
                    exit_px = ev
                    exit_reason = "Pati Overheated (>=75) + EIS Reversal"
                    break

            # Pati's Quick-Disqualification Theta Rule ("Don't stay put for long")
            bars_held = j - entry_idx
            if bars_held >= prof["quick_disq_bars"] and prior_max_r < prof["quick_disq_min_r"]:
                eis_lost = (is_b and eis_arr[j] < 0) or ((not is_b) and eis_arr[j] > 0)
                st_flipped = (is_b and st_dir[j] == -1) or ((not is_b) and st_dir[j] == 1)
                if (eis_lost and cur_r <= -0.25) or st_flipped:
                    exit_idx = j
                    exit_px = ev
                    exit_reason = "Quick Disqualification (Theta Shield)"
                    break

            # Update causal peak AFTER checking exits on bar j
            if is_b and ev > peak_px:
                peak_px = ev
            elif (not is_b) and ev < peak_px:
                peak_px = ev
            j += 1

        if exit_idx is None:
            # Still open at end of scan window
            exit_idx = scan_end - 1
            exit_px = float(c[exit_idx])
            exit_reason = "ACTIVE_HOLD" if (swing_mode or target_session is not None) else "EOD_HOLD"

        entry_px_r = round(entry_px, 2)
        exit_px_r = round(exit_px, 2)
        r_mult = ((exit_px_r - entry_px_r) / eff_atr) if is_b else ((entry_px_r - exit_px_r) / eff_atr)
        t_rec = {
            "session": s_cur,
            "direction": direction,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "entry_dt": entry_dt,
            "exit_dt": dts[exit_idx],
            "entry_px": entry_px_r,
            "exit_px": exit_px_r,
            "sl_px": round(init_sl, 2),
            "target_px": round(entry_px_r + (2.5 * eff_atr if is_b else -2.5 * eff_atr), 2),
            "eff_atr": round(eff_atr, 3),
            "r_mult": round(r_mult, 2),
            "mae_r": round(min_fav_r, 2),
            "mfe_r": round(max_fav_r, 2),
            "entry_mtf": round(ms, 1),
            "entry_pilot": pr,
            "entry_exec": er,
            "exit_reason": exit_reason,
            "morning": entry_dt.hour < 12,
        }
        trades.append(t_rec)
        if exit_reason == "ACTIVE_HOLD":
            active_trade = t_rec
            break

        if r_mult < 0.0:
            consec_losses_by_sess[s_cur] = consec_losses_by_sess.get(s_cur, 0) + 1
            i = exit_idx + 1 + prof["cooldown_bars"]
        else:
            consec_losses_by_sess[s_cur] = 0
            i = exit_idx + 1

    return trades, active_trade


# ==============================================================================
# 6. SNAPSHOT BUILDER FOR SPIDER DASHBOARD ROWS & MARKET BREADTH
# ==============================================================================
def _format_display_label(text):
    """Normalize inconsistent NSE index / sector casing (e.g. 'NIFTY HEALTHCARE' -> 'Nifty Healthcare')."""
    s = re.sub(r"\s+", " ", str(text or "").strip())
    if not s:
        return "NSE"
    acronyms = {
        "IT", "PSU", "PVT", "FMCG", "EV", "MNC", "CPSE", "PSE", "IPO", "FPI",
        "SME", "BFSI", "NBFC", "NSE", "F&O", "BF", "MS", "AI", "EV", "ETF",
        "REITS", "MKT", "MFG", "HLTH", "FIN", "SERV", "TELCM", "CONSR", "DURBL",
    }
    words = []
    for w in s.split(" "):
        up = w.upper()
        if up == "NIFTY":
            words.append("Nifty")
        elif up in acronyms:
            words.append("REITs" if up == "REITS" else up)
        elif re.match(r"^NIFTY\d+$", up):
            words.append("Nifty" + up[5:])
        elif w.isupper() or w.islower():
            words.append(w.capitalize())
        else:
            words.append(w)
    return " ".join(words)


def build_dashboard_row(
    symbol, mtf_pkg, mode="STOCK_FNO", step=None, sector="NSE",
    category="STOCK_FNO", strikes=None, expiry_date="", dte_days=None,
    lot_size=None, has_fno=True, kind="STOCK", ref_date=None
):
    """Extract live/latest Spider Software Dashboard row with all 15 indicators + 6 TFs + live RankDelta Greeks."""
    df = mtf_pkg["df"]
    mat = mtf_pkg["base_mat"]
    last = len(df) - 1
    if last < 5:
        return None

    c_last = float(df["Close"].values[last])
    sessions = list(df["Session"])
    cur_s = sessions[last]
    day_idxs = [k for k, s in enumerate(sessions) if s == cur_s]
    day_open = float(df["Open"].values[day_idxs[0]]) if day_idxs else c_last
    prev_close = float(df["Close"].values[day_idxs[0] - 1]) if (day_idxs and day_idxs[0] > 0) else day_open
    day_chg_pct = round(((c_last - prev_close) / max(prev_close, EPS)) * 100.0, 2)

    mtf_val = round(float(mtf_pkg["mtf_score"][last]), 1)
    pilot_net = int(mtf_pkg["tf_net"][mtf_pkg["base_tf"]][last])
    exec_net = int(mtf_pkg["tf_net"][mtf_pkg["exec_tf"]][last])
    bull_r = int(mat["bull_rank"][last])
    bear_r = int(mat["bear_rank"][last])
    has_vol = bool(mat.get("has_volume", True))
    active_ind_cnt = int(mat.get("active_ind_count", MAX_TF_RANK))
    chop_v = round(float(mat["chop"][last]), 1)
    adx_v = round(float(mat["adx"][last]), 1)
    atr_v = round(float(mat["atr"][last]), 2)
    eis_v = int(mat["eis"][last])
    eis_lbl = "GREEN" if eis_v == 1 else ("RED" if eis_v == -1 else "BLUE")
    rsi11_v = round(float(mat["rsi11"][last]), 1)

    badge, state_code = classify_tmv_state(
        mtf_val, pilot_net, exec_net, chop_v, adx_v, eis_v,
        base_tf=mtf_pkg["base_tf"], exec_tf=mtf_pkg["exec_tf"], active_ind_count=active_ind_cnt,
    )
    if not has_fno:
        if str(kind).upper() == "INDEX":
            badge = badge.replace("(BUY CE)", "(SPOT INDEX)").replace("(BUY PE)", "(SPOT INDEX)")
        else:
            badge = badge.replace("(BUY CE)", "(BUY CASH)").replace("(BUY PE)", "(SHORT CASH)")
    dir_bias = "BULL" if mtf_val >= 0 else "BEAR"

    ind_map = {k: int(mat["scores"][k][last]) for k in INDICATOR_KEYS}
    tf_grid = {tf: int(mtf_pkg["tf_net"][tf][last]) for tf in mtf_pkg["tfs"]}

    strike_rec = recommend_rankdelta_strike(
        symbol, c_last, dir_bias, mtf_pkg["ivp"], mtf_pkg["hv_curr"],
        step=step, dte_days=dte_days, strikes=strikes, expiry_date=expiry_date,
        lot_size=lot_size, has_fno=has_fno, kind=kind, state_code=state_code, ref_date=ref_date,
    )

    trades, active_t = evaluate_pati_trade_lifecycle(
        mtf_pkg, mode=mode, target_session=cur_s if not mtf_pkg["swing_mode"] else None
    )

    ts_raw = df["Datetime"].values[last]
    ts_str = ts_raw.strftime("%Y-%m-%d %H:%M") if hasattr(ts_raw, "strftime") else str(ts_raw)[:16].replace("T", " ")

    # Compact causal bar-by-bar session snapshots for A+ Eligible -> Instant Skip timeline tracking
    swing_m = bool(mtf_pkg["swing_mode"])
    bar_idxs = list(range(max(0, len(df) - 35), len(df))) if swing_m else (day_idxs if day_idxs else [last])
    close_arr = df["Close"].values
    dts_col = df["CloseDt"].values if "CloseDt" in df.columns else df["Datetime"].values
    core_ind_keys = ("OBV_EMA", "VWAP", "ST_3X", "ALLIGATOR", "EMA8_21", "MACD")
    session_bars = []
    for k in bar_idxs:
        c_k = float(close_arr[k])
        if swing_m:
            sk = sessions[k]
            # Use prior session close when available for swing bar Day%
            prev_k = k - 1
            while prev_k > 0 and sessions[prev_k] == sk:
                prev_k -= 1
            ref_pc = float(close_arr[prev_k]) if prev_k >= 0 and sessions[prev_k] != sk else prev_close
        else:
            ref_pc = prev_close
        chg_k = round(((c_k - ref_pc) / max(ref_pc, EPS)) * 100.0, 2)
        mtf_k = round(float(mtf_pkg["mtf_score"][k]), 1)
        pilot_k = int(mtf_pkg["tf_net"][mtf_pkg["base_tf"]][k])
        exec_k = int(mtf_pkg["tf_net"][mtf_pkg["exec_tf"]][k])
        chop_k = round(float(mat["chop"][k]), 1)
        adx_k = round(float(mat["adx"][k]), 1)
        eis_kv = int(mat["eis"][k])
        eis_kl = "GREEN" if eis_kv == 1 else ("RED" if eis_kv == -1 else "BLUE")
        _, sc_k = classify_tmv_state(
            mtf_k, pilot_k, exec_k, chop_k, adx_k, eis_kv,
            base_tf=mtf_pkg["base_tf"], exec_tf=mtf_pkg["exec_tf"], active_ind_count=active_ind_cnt,
        )
        cdt_k = dts_col[k]
        if hasattr(cdt_k, "strftime"):
            t_key = cdt_k.strftime("%Y-%m-%d %H:%M")
            t_lbl = cdt_k.strftime("%m-%d %H:%M") if swing_m else cdt_k.strftime("%H:%M")
        else:
            s_dt = str(cdt_k)[:16].replace("T", " ")
            t_key = s_dt
            t_lbl = s_dt[5:16] if swing_m else s_dt[11:16]
        sess_oi_arr = mtf_pkg.get("sess_oi_quads") or mtf_pkg["oi_quads"]
        session_bars.append({
            "ts_key": t_key,
            "ts_lbl": t_lbl,
            "ltp": round(c_k, 2),
            "day_chg_pct": chg_k,
            "mtf_score": mtf_k,
            "state_code": sc_k,
            "tf_grid": {tf: int(mtf_pkg["tf_net"][tf][k]) for tf in mtf_pkg["tfs"]},
            "eis": eis_kl,
            "adx": adx_k,
            "chop": chop_k,
            "oi_quad": mtf_pkg["oi_quads"][k],
            "sess_oi_quad": sess_oi_arr[k],
            "indicators": {ik: int(mat["scores"][ik][k]) for ik in core_ind_keys},
        })

    sess_oi_last = (mtf_pkg.get("sess_oi_quads") or mtf_pkg["oi_quads"])[last]
    return {
        "symbol": symbol,
        "kind": str(kind).upper(),
        "sector": _format_display_label(sector or "NSE"),
        "category": category,
        "has_fno": bool(has_fno),
        "has_volume": has_vol,
        "active_ind_count": active_ind_cnt,
        "base_tf": mtf_pkg["base_tf"],
        "expiry": expiry_date or "",
        "lot_size": int(lot_size or 0),
        "ltp": round(c_last, 2),
        "day_chg_pct": day_chg_pct,
        "mtf_score": mtf_val,
        "bull_rank": bull_r,
        "bear_rank": bear_r,
        "net_rank": pilot_net,
        "exec_rank": exec_net,
        "tf_grid": tf_grid,
        "indicators": ind_map,
        "adx": adx_v,
        "chop": chop_v,
        "atr": atr_v,
        "rsi11": rsi11_v,
        "eis": eis_lbl,
        "obv_state": ("N/A" if not has_vol else ("BULL" if ind_map["OBV_EMA"] == 1 else ("BEAR" if ind_map["OBV_EMA"] == -1 else "FLAT"))),
        "renko_state": "UP" if mat["renko_dir"][last] == 1 else ("DN" if mat["renko_dir"][last] == -1 else "FLAT"),
        "oi_quad": mtf_pkg["oi_quads"][last],
        "sess_oi_quad": sess_oi_last,
        "ivp": mtf_pkg["ivp"],
        "ivr": mtf_pkg["ivr"],
        "strike_rec": strike_rec,
        "badge": badge,
        "state_code": state_code,
        "active_trade": active_t,
        "session_trades": trades,
        "session_bars": session_bars,
        "_strike_ctx": {
            "step": step,
            "strikes": strikes,
            "expiry_date": expiry_date,
            "dte_days": dte_days,
            "lot_size": lot_size,
            "hv_curr": mtf_pkg["hv_curr"],
            "ref_date": ref_date,
        },
        "timestamp": ts_str,
    }


# ==============================================================================
# 7. LIVE DYNAMIC NSE DISCOVERY ENGINE + UPSTOX v2 API CONNECTOR (ZERO HARDCODING)
# ==============================================================================
def get_upstox_token():
    return (os.environ.get(ENV_UPSTOX_TOKEN) or os.environ.get(ENV_FALLBACK_TOKEN) or "").strip()


_LIVE_UNIVERSE_CACHE = None
_LIVE_UNIVERSE_LOCK = threading.Lock()
_UPSTOX_SESSION_LOCAL = threading.local()


def _get_upstox_http():
    """Thread-local pooled requests.Session for HTTP / Upstox v2 API."""
    if requests is None:
        return None
    sess = getattr(_UPSTOX_SESSION_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        if HTTPAdapter is not None:
            ad = HTTPAdapter(pool_connections=16, pool_maxsize=24)
            sess.mount("https://", ad)
            sess.mount("http://", ad)
        _UPSTOX_SESSION_LOCAL.sess = sess
    return sess


def _http_get_bytes(url, timeout=25, retries=2):
    """Resilient HTTP GET returning bytes with polite retry on transient 429/5xx."""
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "*/*",
    }
    last_err = None
    for attempt in range(retries + 1):
        try:
            sess = _get_upstox_http()
            if sess is not None:
                r = sess.get(url, headers=headers, timeout=timeout)
                if r.status_code == 200:
                    return r.content
                if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.45 * (attempt + 1) + random.uniform(0.05, 0.25))
                    continue
                last_err = RuntimeError(f"HTTP {r.status_code}")
                break
            else:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.45 * (attempt + 1) + random.uniform(0.05, 0.25))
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


def _fetch_live_niftyindices_categories():
    """
    Dynamically fetch live official Broad, Sectoral, and Thematic index slugs
    directly from www.niftyindices.com (zero static hardcoded index lists!).
    """
    broad_slugs, sectoral_slugs, thematic_slugs = [], [], []
    try:
        raw = _http_get_bytes(NIFTYINDICES_PORTAL_URL, timeout=15, retries=1)
        page = raw.decode("utf-8", errors="ignore")
        sectoral_slugs = sorted(set(re.findall(r"/indices/equity/sectoral-indices/([a-z0-9\-]+)", page, re.I)))
        thematic_slugs = sorted(set(re.findall(r"/indices/equity/thematic-indices/([a-z0-9\-]+)", page, re.I)))
        broad_slugs = sorted(set(re.findall(r"/indices/equity/broad-based-indices/([a-z0-9\-]+)", page, re.I)))
    except Exception:
        pass
    return broad_slugs, sectoral_slugs, thematic_slugs


def _fetch_live_stock_industries():
    """
    Dynamically fetch live official NSE stock -> Industry/Sector classification
    from Nifty Total Market (750+ stocks) with Nifty 500 fallback (zero hardcoding!).
    """
    stock_sector = {}
    for csv_url in (NIFTYINDICES_TOTAL_MKT_CSV, NIFTYINDICES_500_CSV):
        try:
            txt = _http_get_bytes(csv_url, timeout=15, retries=1).decode("utf-8", errors="ignore")
            reader = csv.DictReader(io.StringIO(txt))
            for row in reader:
                sym = str(row.get("Symbol") or "").strip().upper()
                ind = str(row.get("Industry") or "").strip()
                if sym and ind and sym not in stock_sector:
                    stock_sector[sym] = ind
            if len(stock_sector) >= 400:
                break
        except Exception:
            continue
    return stock_sector


def _classify_live_index_category(trading_symbol, name, broad_slugs, sectoral_slugs, thematic_slugs, is_fno_idx=False):
    """
    Algorithmically match a live NSE_INDEX record against the live official
    NiftyIndices portal slugs into BROAD / SECTORAL / THEMATIC / OTHER.
    Explicitly prevents pure broad-market size indices (MULTICAP, MIDSMALL 50 50,
    SMLCAP 250, MIDCAP, SMALLCAP, LARGEMID, MICROCAP, TOTAL MKT) from being
    misclassified as SECTORAL or THEMATIC!
    """
    up_full = f"{trading_symbol} {name}".upper()
    sector_or_theme_hints = (
        "BANK", "FIN", "IT ", " IT", "TELCM", "TELECOM", "AUTO", "PHARMA", "HEALTH", "HLTH",
        "METAL", "FMCG", "REALTY", "MEDIA", "OIL", "CHEM", "CEMENT", "CONSR", "CONSUM",
        "DEFENCE", "TOURISM", "ENERGY", "INFRA", "PSE", "CPSE", "MNC", "DIGITAL", "INTERNET",
        "MFG", "EV", "MOBILITY", "HOUSING", "RURAL", "RAILWAY", "IPO", "COMMOD", "SERV",
        "LOGIS", "WAVES", "CAPITAL MKT", "REITS", "HOSPITAL", "INSUR", "POWER",
    )
    size_broad_hints = (
        "MULTICAP", "MIDSMALL", "MIDSML", "SMLCAP", "SMALLCAP", "MIDCAP", "LARGECAP",
        "LARGEMID", "MICROCAP", "TOTAL MKT", "NEXT 50", "FPI 150", "NIFTY 50", "MID SELECT",
    )
    has_sec_theme = any(h in up_full for h in sector_or_theme_hints)
    if (not has_sec_theme) and any(b in up_full for b in size_broad_hints):
        return "BROAD"

    stop = {"nifty", "index", "india", "and", "the", "50", "100", "200", "500"}

    def _toks(s):
        cleaned = re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()
        return [w for w in cleaned.split() if w and w not in stop]

    cand_texts = [t for t in (str(name or ""), str(trading_symbol or "")) if t.strip()]
    best_cat, best_sc = ("BROAD" if is_fno_idx else "OTHER"), 0.0

    slug_groups = [
        ("SECTORAL", sectoral_slugs),
        ("THEMATIC", thematic_slugs),
        ("BROAD", broad_slugs),
    ]
    for txt in cand_texts:
        toks = _toks(txt)
        if not toks:
            continue
        for cat, slugs in slug_groups:
            for sl in slugs:
                st = _toks(sl)
                if not st:
                    continue
                hit = 0
                for t in toks:
                    if t in st or any(
                        (len(t) >= 2 and len(w) >= 2 and (w.startswith(t[:4]) or t.startswith(w[:4])))
                        for w in st
                    ):
                        hit += 1
                sc = hit / max(len(toks), len(st), 1)
                if sc > best_sc:
                    best_sc = sc
                    best_cat = cat

    if best_sc >= 0.45:
        return best_cat
    # Graceful semantic fallback only if niftyindices portal is unreachable
    if any(k in up_full for k in ("BANK", "FIN", "IT", "AUTO", "PHARMA", "HEALTH", "HLTH", "METAL", "FMCG", "REALTY", "MEDIA", "OIL", "CHEM", "CEMENT", "CONSR", "TELECOM", "TELCM", "HOSPITAL", "INSUR", "NBFC", "POWER", "RETAIL", "CAPITAL GOODS", "CONSTRUCTION")):
        return "SECTORAL"
    if any(k in up_full for k in ("DEFENCE", "TOURISM", "ENERGY", "INFRA", "PSE", "CPSE", "MNC", "DIGITAL", "INTERNET", "MFG", "EV", "MOBILITY", "HOUSING", "RURAL", "RAILWAY", "IPO", "CONSUM", "COMMOD", "SERV", "LOGIS", "WAVES", "CAPITAL MKT")):
        return "THEMATIC"
    return "BROAD" if is_fno_idx else "OTHER"


def load_live_nse_universe(force_refresh=False):
    """
    100% Live Dynamic NSE Universe Discovery Engine (Upstox Exchange Master + NiftyIndices):
      1. Downloads public NSE Exchange Instrument Master (NSE.json.gz) -> extracts ALL:
           - Active NSE F&O Equity Stocks (~218+ stocks, dynamically updated every series!)
           - Active NSE F&O Indices (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50, etc.)
           - Live Expiry Dates (nearest weekly/monthly & monthly list) + exact live Calendar DTE
           - Live Option Strike Lists, Strike Step Intervals & Lot Sizes
           - Live NSE_EQ & Near-Month NSE_FO FUT instrument keys
           - All live NSE_INDEX entries (Broad, Sectoral, Thematic)
      2. Queries official www.niftyindices.com live portal -> dynamically tags every live
         NSE_INDEX as BROAD, SECTORAL, or THEMATIC.
      3. Queries official Nifty Total Market CSV -> dynamically maps every NSE stock to its
         official live NSE Industry/Sector.
      4. Gracefully degrades if any single public feed has a transient hiccup (never crashes).
    """
    global _LIVE_UNIVERSE_CACHE
    with _LIVE_UNIVERSE_LOCK:
        if _LIVE_UNIVERSE_CACHE is not None and not force_refresh:
            return _LIVE_UNIVERSE_CACHE

        today_ist = datetime.now(IST).date()
        today_ms = int(datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)

        # Fetch all 3 live public feeds in parallel for speed (~1.0s total!)
        master_items = []
        broad_slugs, sectoral_slugs, thematic_slugs = [], [], []
        stock_to_sector = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_master = ex.submit(_http_get_bytes, f"{MASTER_BASE_URL}/NSE.json.gz", 35, 2)
            f_portal = ex.submit(_fetch_live_niftyindices_categories)
            f_indcsv = ex.submit(_fetch_live_stock_industries)

            try:
                raw_gz = f_master.result()
                if raw_gz:
                    master_items = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
            except Exception as e:
                print(f"[System 5.0] [warn] NSE instrument master fetch failed ({e}); using Nifty Total Market live fallback.")

            try:
                broad_slugs, sectoral_slugs, thematic_slugs = f_portal.result()
            except Exception:
                pass

            try:
                stock_to_sector = f_indcsv.result()
            except Exception:
                pass

        eq_by_sym = {}
        fut_cands = {}
        opt_strikes = {}
        opt_expiries = {}
        monthly_expiries = {}
        lot_sizes = {}
        fno_index_map = {}   # underlying_symbol -> underlying_key (e.g. NIFTY -> NSE_INDEX|Nifty 50)
        fno_equity_set = set()
        raw_indices = {}     # instrument_key -> {instrument_key, trading_symbol, name}

        for it in master_items:
            seg = it.get("segment")
            itype = it.get("instrument_type")
            ikey = it.get("instrument_key")
            if not ikey:
                continue

            if seg == "NSE_INDEX":
                tsym = str(it.get("trading_symbol") or it.get("name") or "").strip().upper()
                nm = str(it.get("name") or tsym).strip()
                if tsym:
                    raw_indices[ikey] = {"instrument_key": ikey, "trading_symbol": tsym, "name": nm}
            elif seg == "NSE_EQ" and itype == "EQ":
                tsym = str(it.get("trading_symbol") or "").strip().upper()
                if tsym:
                    eq_by_sym[tsym] = ikey
            elif seg == "NSE_FO":
                usym = str(it.get("underlying_symbol") or it.get("name") or "").strip().upper()
                utype = str(it.get("underlying_type") or "").strip().upper()
                ukey = str(it.get("underlying_key") or "").strip()
                exp_ms = it.get("expiry")
                if not usym or not isinstance(exp_ms, (int, float)) or exp_ms < today_ms:
                    continue
                ls = it.get("lot_size")
                if ls and int(ls) > 0 and usym not in lot_sizes:
                    lot_sizes[usym] = int(ls)
                if utype == "INDEX" and ukey:
                    fno_index_map[usym] = ukey
                elif utype == "EQUITY":
                    fno_equity_set.add(usym)

                if itype == "FUT":
                    fut_cands.setdefault(usym, []).append((int(exp_ms), ikey))
                elif itype in ("CE", "PE"):
                    exp_dt = datetime.fromtimestamp(exp_ms / 1000.0, tz=IST).strftime("%Y-%m-%d")
                    opt_expiries.setdefault(usym, set()).add(exp_dt)
                    if not bool(it.get("weekly")):
                        monthly_expiries.setdefault(usym, set()).add(exp_dt)
                    sp = it.get("strike_price")
                    if sp is not None and float(sp) > 0:
                        opt_strikes.setdefault(usym, set()).add(float(sp))

        # Near-month FUT map
        fut_by_sym = {}
        for sym, lst in fut_cands.items():
            lst.sort(key=lambda x: x[0])
            fut_by_sym[sym] = lst[0][1]

        # Sorted live expiries, live DTEs, live strikes, and live strike steps
        sorted_expiries = {k: sorted(v) for k, v in opt_expiries.items()}
        sorted_monthly = {k: sorted(v) for k, v in monthly_expiries.items()}
        sorted_strikes = {k: sorted(v) for k, v in opt_strikes.items()}
        opt_steps = {}
        opt_dte = {}
        for sym, slist in sorted_strikes.items():
            diffs = [round(slist[k + 1] - slist[k], 2) for k in range(len(slist) - 1) if slist[k + 1] > slist[k]]
            if diffs:
                opt_steps[sym] = min(diffs)
        for sym, elist in sorted_expiries.items():
            if elist:
                try:
                    d_diff = (datetime.strptime(elist[0], "%Y-%m-%d").date() - today_ist).days
                    opt_dte[sym] = max(0.4, float(d_diff))
                except Exception:
                    opt_dte[sym] = 1.0

        # If NSE.json.gz was unreachable, fall back gracefully to live Nifty Total Market symbols
        fno_stocks = sorted(s for s in fno_equity_set if s not in fno_index_map)
        if not fno_stocks and stock_to_sector:
            fno_stocks = sorted(stock_to_sector.keys())

        # Reverse lookup from NSE_INDEX instrument_key -> F&O underlying symbol (e.g. NSE_INDEX|Nifty 50 -> NIFTY)
        ikey_to_fno_sym = {ukey: usym for usym, ukey in fno_index_map.items()}

        # Build live categorized index catalog (BROAD / SECTORAL / THEMATIC)
        broad_indices = []
        sectoral_indices = []
        thematic_indices = []
        seen_idx_names = set()

        for ikey, rec in sorted(raw_indices.items(), key=lambda kv: kv[1]["trading_symbol"]):
            tsym = rec["trading_symbol"]
            nm = rec["name"]
            fno_sym = ikey_to_fno_sym.get(ikey, "")
            is_fno_idx = bool(fno_sym)
            # Exclude debt/bond/factor/leveraged noise unless it's an active F&O index
            up_check = f"{tsym} {nm}".upper()
            if (not is_fno_idx) and any(kw in up_check for kw in NON_SECTOR_THEMATIC_INDEX_KEYWORDS):
                continue

            cat = _classify_live_index_category(tsym, nm, broad_slugs, sectoral_slugs, thematic_slugs, is_fno_idx=is_fno_idx)
            if cat == "OTHER":
                continue

            display_sym = fno_sym if is_fno_idx else tsym
            if display_sym in seen_idx_names:
                continue
            seen_idx_names.add(display_sym)

            entry = {
                "symbol": display_sym,
                "trading_symbol": tsym,
                "name": nm,
                "instrument_key": ikey,
                "fno_symbol": fno_sym,
                "has_fno": is_fno_idx,
                "category": cat,
            }
            if cat == "SECTORAL":
                sectoral_indices.append(entry)
            elif cat == "THEMATIC":
                thematic_indices.append(entry)
            else:
                broad_indices.append(entry)

        # Ensure primary F&O indices appear first in broad_indices even if NSE.json.gz failed
        if not broad_indices:
            broad_indices = [
                {"symbol": "NIFTY", "trading_symbol": "NIFTY 50", "name": "Nifty 50", "instrument_key": "NSE_INDEX|Nifty 50",
                 "fno_symbol": "NIFTY", "has_fno": True, "category": "BROAD"},
                {"symbol": "BANKNIFTY", "trading_symbol": "NIFTY BANK", "name": "Nifty Bank", "instrument_key": "NSE_INDEX|Nifty Bank",
                 "fno_symbol": "BANKNIFTY", "has_fno": True, "category": "BROAD"},
            ]
        else:
            broad_indices.sort(key=lambda x: (not x["has_fno"], x["symbol"] != "NIFTY", x["symbol"] != "BANKNIFTY", x["symbol"]))

        _LIVE_UNIVERSE_CACHE = {
            "eq_by_sym": eq_by_sym,
            "fut_by_sym": fut_by_sym,
            "opt_expiries": sorted_expiries,
            "monthly_expiries": sorted_monthly,
            "opt_dte": opt_dte,
            "opt_strikes": sorted_strikes,
            "opt_steps": opt_steps,
            "lot_sizes": lot_sizes,
            "fno_symbols": sorted(set(fno_stocks) | set(fno_index_map.keys())),
            "fno_stocks": fno_stocks,
            "fno_index_map": fno_index_map,
            "broad_indices": broad_indices,
            "sectoral_indices": sectoral_indices,
            "thematic_indices": thematic_indices,
            "stock_to_sector": stock_to_sector,
        }
        return _LIVE_UNIVERSE_CACHE


# Backward-compatible alias
load_upstox_nse_master = load_live_nse_universe


def _pick_live_expiry(universe, fno_sym, expiry_type="nearest", expiry_override="", ref_date=None):
    """Select exact live expiry date & DTE for an F&O symbol (zero hardcoded dates/DTEs!)."""
    if not fno_sym:
        return "", 0.0
    exps = universe["opt_expiries"].get(fno_sym) or []
    m_exps = universe["monthly_expiries"].get(fno_sym) or []
    ref_d = ref_date or datetime.now(IST).date()

    # Filter expiries on or after ref_d when available
    exps_ok = [e for e in exps if e >= ref_d.strftime("%Y-%m-%d")] or exps
    m_exps_ok = [e for e in m_exps if e >= ref_d.strftime("%Y-%m-%d")] or m_exps

    ov = str(expiry_override or "").strip().upper()
    exp_str = ""
    if ov:
        if ov in ("CURRENT", "NEAREST", "WEEKLY"):
            exp_str = exps_ok[0] if exps_ok else ""
        elif ov in ("NEXT", "NEXT1"):
            exp_str = exps_ok[1] if len(exps_ok) > 1 else (exps_ok[0] if exps_ok else "")
        elif ov == "NEXT2":
            exp_str = exps_ok[2] if len(exps_ok) > 2 else (exps_ok[-1] if exps_ok else "")
        elif ov == "MONTHLY":
            exp_str = m_exps_ok[0] if m_exps_ok else (exps_ok[0] if exps_ok else "")
        elif ov == "NEXT_MONTHLY":
            exp_str = m_exps_ok[1] if len(m_exps_ok) > 1 else (m_exps_ok[-1] if m_exps_ok else (exps_ok[-1] if exps_ok else ""))
        elif re.match(r"^\d{4}-\d{2}-\d{2}$", ov):
            exp_str = ov if ov in exps else (exps_ok[0] if exps_ok else ov)
        else:
            exp_str = exps_ok[0] if exps_ok else ""
    elif expiry_type == "monthly" and m_exps_ok:
        exp_str = m_exps_ok[0]
    elif exps_ok:
        exp_str = exps_ok[0]
    else:
        return "", 0.0

    if not exp_str:
        return "", 0.0
    try:
        d_diff = (datetime.strptime(exp_str, "%Y-%m-%d").date() - ref_d).days
        return exp_str, max(0.4, float(d_diff))
    except Exception:
        return exp_str, universe["opt_dte"].get(fno_sym, 1.0)


# --- Thread-Safe Upstox v2 Rate Limiter & Resilient JSON Client ---
_UPSTOX_RATE_LOCK = threading.Lock()
_UPSTOX_NEXT_TS = 0.0
_UPSTOX_MIN_INTERVAL = 0.055  # ~18 req/s polite pacing well within Upstox v2 limits
_UPSTOX_AUTH_WARNED = False


def _upstox_pace():
    global _UPSTOX_NEXT_TS
    with _UPSTOX_RATE_LOCK:
        now = time.monotonic()
        wait = max(0.0, _UPSTOX_NEXT_TS - now)
        _UPSTOX_NEXT_TS = max(now, _UPSTOX_NEXT_TS) + _UPSTOX_MIN_INTERVAL
    if wait > 0:
        time.sleep(wait)


def _upstox_cooldown(seconds=1.5):
    global _UPSTOX_NEXT_TS
    with _UPSTOX_RATE_LOCK:
        now = time.monotonic()
        _UPSTOX_NEXT_TS = max(_UPSTOX_NEXT_TS, now + seconds)


def _upstox_api_get_json(url, params=None, timeout=20, retries=3):
    """
    Resilient Upstox v2 API GET returning parsed JSON dict.
    Handles polite rate-limiting, automatic retry on HTTP 429/5xx, and works with or without requests.
    """
    global _UPSTOX_AUTH_WARNED
    tok = get_upstox_token()
    if not tok:
        return None
    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    sess = _get_upstox_http()

    for attempt in range(retries + 1):
        _upstox_pace()
        try:
            if sess is not None:
                r = sess.get(url, headers=headers, params=params, timeout=timeout)
                if r.status_code == 200:
                    return r.json()
                if r.status_code == 401:
                    if not _UPSTOX_AUTH_WARNED:
                        _UPSTOX_AUTH_WARNED = True
                        print("[System 5.0] [ERROR] Upstox API returned HTTP 401 Unauthorized — please refresh UPSTOX_ACCESS_TOKEN.", flush=True)
                    return None
                if r.status_code in (400, 404):
                    return None
                if r.status_code == 429:
                    _upstox_cooldown(1.2 * (attempt + 1))
                    if attempt < retries:
                        continue
                    return None
                if r.status_code in (500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.45 * (attempt + 1))
                    continue
                return None
            else:
                full_url = url
                if params:
                    full_url = f"{url}?{urllib.parse.urlencode(params)}"
                req = urllib.request.Request(full_url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 401:
                if not _UPSTOX_AUTH_WARNED:
                    _UPSTOX_AUTH_WARNED = True
                    print("[System 5.0] [ERROR] Upstox API returned HTTP 401 Unauthorized — please refresh UPSTOX_ACCESS_TOKEN.", flush=True)
                return None
            if e.code in (400, 404):
                return None
            if e.code == 429:
                _upstox_cooldown(1.2 * (attempt + 1))
                if attempt < retries:
                    continue
                return None
            if e.code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(0.45 * (attempt + 1))
                continue
            return None
        except Exception:
            if attempt < retries:
                time.sleep(0.35 * (attempt + 1))
                continue
            return None
    return None


def fetch_upstox_option_chain_metrics(underlying_key, expiry_date, spot_px, direction, ivp_fallback):
    """
    Query Upstox v2 Live Option Chain (/v2/option/chain) to extract:
      - Total Put-Call Ratio (PCR = Sum(PE OI) / Sum(CE OI))
      - Nearest ATM / ITM live Option IV, Delta, Gamma, Theta, Vega, LTP & OI
    Gracefully returns None if unavailable (caller falls back to Black-Scholes RankDelta).
    """
    if not underlying_key or not expiry_date:
        return None
    payload = _upstox_api_get_json(
        f"{API_HOST}/v2/option/chain",
        params={"instrument_key": underlying_key, "expiry_date": expiry_date},
        timeout=14,
        retries=2,
    )
    chain = (payload or {}).get("data") or []
    if not chain:
        return None

    tot_ce_oi = 0.0
    tot_pe_oi = 0.0
    side_key = "call_options" if direction == "BULL" else "put_options"
    best_opt = None
    best_dist = 1e18
    want_itm = (ivp_fallback > IVP_HIGH_SHIFT_ITM)

    for row in chain:
        ce = (row.get("call_options") or {}).get("market_data") or {}
        pe = (row.get("put_options") or {}).get("market_data") or {}
        tot_ce_oi += float(ce.get("oi") or 0.0)
        tot_pe_oi += float(pe.get("oi") or 0.0)

        strike = float(row.get("strike_price") or 0.0)
        if strike <= 0:
            continue
        target_k = spot_px * (0.992 if (want_itm and direction == "BULL") else (1.008 if (want_itm and direction == "BEAR") else 1.0))
        dist = abs(strike - target_k)
        side_node = row.get(side_key) or {}
        md = side_node.get("market_data") or {}
        gk = side_node.get("option_greeks") or {}
        if dist < best_dist and float(md.get("ltp") or 0.0) > 0:
            best_dist = dist
            best_opt = {
                "strike": int(strike) if abs(strike - round(strike)) < 1e-6 else round(strike, 2),
                "ltp": round(float(md.get("ltp") or 0.0), 2),
                "oi": int(float(md.get("oi") or 0.0)),
                "prev_oi": int(float(md.get("prev_oi") or 0.0)),
                "iv_pct": round(float(gk.get("iv") or 0.0), 1),
                "delta": round(float(gk.get("delta") or 0.0), 3),
                "abs_delta": round(abs(float(gk.get("delta") or 0.0)), 3),
                "gamma": round(float(gk.get("gamma") or 0.0), 5),
                "theta": round(float(gk.get("theta") or 0.0), 2),
                "vega": round(float(gk.get("vega") or 0.0), 2),
            }

    pcr = round(tot_pe_oi / max(tot_ce_oi, 1.0), 2) if tot_ce_oi > 0 else None
    return {"pcr": pcr, "best_opt": best_opt, "tot_ce_oi": tot_ce_oi, "tot_pe_oi": tot_pe_oi}


def fetch_upstox_candles(instrument_key, interval="1minute", from_date=None, to_date=None, include_intraday=True, cutoff_dt=None):
    """
    Fetch live + historical OHLCV+OI candles strictly from Upstox v2 API using UPSTOX_ACCESS_TOKEN.
    Automatically chunks date ranges within Upstox v2 limits (28d for 1minute, 90d for 30minute, 365d for day)
    and slices strictly to <= cutoff_dt when a --date / --time snapshot is requested.
    """
    if not instrument_key or not get_upstox_token():
        return pd.DataFrame()
    enc_key = urllib.parse.quote(instrument_key, safe="")
    today_d = datetime.now(IST).date()
    to_d = to_date or today_d
    is_daily = (interval == "day")
    from_d = from_date or (to_d - timedelta(days=365 if is_daily else 25))
    all_raw = []

    chunk_days = 365 if is_daily else (28 if interval == "1minute" else 90)
    cur_end = to_d
    while cur_end >= from_d:
        cur_start = max(from_d, cur_end - timedelta(days=chunk_days))
        url_h = f"{API_HOST}/v2/historical-candle/{enc_key}/{interval}/{cur_end.strftime('%Y-%m-%d')}/{cur_start.strftime('%Y-%m-%d')}"
        js = _upstox_api_get_json(url_h, timeout=20, retries=3)
        if isinstance(js, dict):
            all_raw.extend((js.get("data") or {}).get("candles") or [])
        cur_end = cur_start - timedelta(days=1)

    if include_intraday and (not is_daily) and to_d >= today_d:
        url_i = f"{API_HOST}/v2/historical-candle/intraday/{enc_key}/{interval}"
        js2 = _upstox_api_get_json(url_i, timeout=16, retries=2)
        if isinstance(js2, dict):
            all_raw.extend((js2.get("data") or {}).get("candles") or [])

    if not all_raw:
        return pd.DataFrame()

    parsed = {}
    for row in all_raw:
        if len(row) < 6:
            continue
        ts_str = str(row[0])
        try:
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(IST).replace(tzinfo=None)
        except Exception:
            continue
        if is_daily:
            if dt.date() > to_d:
                continue
        else:
            if cutoff_dt is not None and dt > cutoff_dt:
                continue
            m_day = dt.hour * 60 + dt.minute
            if m_day < SESSION_OPEN_MIN or m_day > SESSION_CLOSE_MIN:
                continue
        oi_v = float(row[6]) if len(row) >= 7 and row[6] is not None else 0.0
        parsed[dt] = (float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5] or 0.0), oi_v)

    if not parsed:
        return pd.DataFrame()

    sorted_dts = sorted(parsed.keys())
    sess_map = {}
    out_rows = []
    for dt in sorted_dts:
        bo, bh, bl, bc, bv, boi = parsed[dt]
        s_str = dt.strftime("%Y-%m-%d")
        if s_str not in sess_map:
            sess_map[s_str] = len(sess_map)
        out_rows.append((dt, s_str, sess_map[s_str], dt.hour * 60 + dt.minute, bo, bh, bl, bc, bv, boi))
    cols = ["Datetime", "Session", "SessId", "Min", "Open", "High", "Low", "Close", "Volume", "OI"]
    return pd.DataFrame({c: [r[idx] for r in out_rows] for idx, c in enumerate(cols)})


def _fetch_upstox_target_candles(target, interval, from_d, to_d, include_intraday=True, cutoff_dt=None, fetch_daily_iv=False):
    """
    Fetch Upstox candles for a target:
      - If a FUT instrument has sparse history, fall back cleanly to its NSE_EQ underlying_key.
      - For F&O indices (NIFTY/BANKNIFTY/FINNIFTY/MIDCPNIFTY/NIFTYNXT50), merge near-month FUT OI
        by timestamp onto spot index candles so live OI buildup (LB/SB/SC/LU) is populated!
      - When fetch_daily_iv=True, also fetch 1-year daily candles on underlying_key for true
        252-day IVP/IVR (eliminating 8-step quantization).
    Returns (df, hist_daily_df).
    """
    df = fetch_upstox_candles(
        target["instrument_key"], interval=interval, from_date=from_d, to_date=to_d,
        include_intraday=include_intraday, cutoff_dt=cutoff_dt,
    )
    if (df is None or len(df) < 40) and target.get("underlying_key") and target["underlying_key"] != target["instrument_key"]:
        df_eq = fetch_upstox_candles(
            target["underlying_key"], interval=interval, from_date=from_d, to_date=to_d,
            include_intraday=include_intraday, cutoff_dt=cutoff_dt,
        )
        if df_eq is not None and len(df_eq) > (len(df) if df is not None else 0):
            df = df_eq

    # Merge near-month FUT OI onto F&O Index spot candles (spot indices have 0 OI on NSE_INDEX)
    fut_k = target.get("fut_key") or ""
    if df is not None and len(df) >= 20 and target.get("kind") == "INDEX" and fut_k and fut_k != target["instrument_key"]:
        try:
            df_fut = fetch_upstox_candles(
                fut_k, interval=interval, from_date=from_d, to_date=to_d,
                include_intraday=include_intraday, cutoff_dt=cutoff_dt,
            )
            if df_fut is not None and len(df_fut) >= 10 and "OI" in df_fut.columns:
                oi_lookup = dict(zip(df_fut["Datetime"].tolist(), df_fut["OI"].tolist()))
                merged_oi = []
                last_oi = 0.0
                for dt_val in df["Datetime"].tolist():
                    v_oi = float(oi_lookup.get(dt_val, 0.0) or 0.0)
                    if v_oi > 0:
                        last_oi = v_oi
                    merged_oi.append(v_oi if v_oi > 0 else last_oi)
                if max(merged_oi or [0.0]) > 0:
                    df = df.copy()
                    df["OI"] = merged_oi
        except Exception:
            pass

    hist_daily_df = None
    if fetch_daily_iv and df is not None and len(df) >= 30:
        d_key = target.get("underlying_key") or target["instrument_key"]
        try:
            hist_daily_df = fetch_upstox_candles(
                d_key, interval="day", from_date=to_d - timedelta(days=365), to_date=to_d,
                include_intraday=False, cutoff_dt=None,
            )
        except Exception:
            hist_daily_df = None

    return df, hist_daily_df


# ==============================================================================
# 8. SPIDER-SOFTWARE-STYLE CONSOLE MATRIX & INTERACTIVE HTML DASHBOARD
# ==============================================================================
# ==============================================================================
# 8B. A+ HIGH-CONVICTION CONFLUENCE FILTER (STOCK_FNO, INDEX_OPTIONS, CASH_EQUITY)
# ==============================================================================
_INDUSTRY_TO_SECTOR_INDICES = {
    "metals & mining": ("NIFTY METAL", "NIFTY COMMODITIES"),
    "financial services": ("FINNIFTY", "NIFTY FIN SERVICE", "BANKNIFTY", "NIFTY PVT BANK", "NIFTY PSU BANK"),
    "information technology": ("NIFTY IT",),
    "automobile and auto components": ("NIFTY AUTO", "NIFTY MOBILITY"),
    "healthcare": ("NIFTY PHARMA", "NIFTY HEALTHCARE", "NIFTY500 HEALTH"),
    "fast moving consumer goods": ("NIFTY FMCG", "NIFTY CONSUMPTION"),
    "oil gas & consumable fuels": ("NIFTY OIL AND GAS", "NIFTY ENERGY"),
    "oil, gas & consumable fuels": ("NIFTY OIL AND GAS", "NIFTY ENERGY"),
    "power": ("NIFTY ENERGY", "NIFTY INFRA"),
    "consumer durables": ("NIFTY CONSR DURBL", "NIFTY CONSUMPTION"),
    "consumer services": ("NIFTY CONSUMPTION", "NIFTY NEW CONSUMP"),
    "realty": ("NIFTY REALTY", "NIFTY COREHOUSING"),
    "construction materials": ("NIFTY CEMENT", "NIFTY INFRA"),
    "construction": ("NIFTY INFRA", "NIFTY RAILWAYSPSU"),
    "capital goods": ("NIFTY INFRA", "NIFTY CAPITAL MKT", "NIFTY IND DEFENCE"),
    "telecommunication": ("NIFTY INFRA", "NIFTY SERV SECTOR"),
    "media entertainment & publication": ("NIFTY MEDIA",),
    "media, entertainment & publication": ("NIFTY MEDIA",),
    "chemicals": ("NIFTY CHEMICALS", "NIFTY COMMODITIES"),
    "services": ("NIFTY SERV SECTOR", "NIFTY TRANS LOGIS"),
    "textiles": ("NIFTY CONSUMPTION",),
}


def _resolve_sector_mtf(r, idx_mtf_map, peer_mtf_map):
    """Resolve the best live Sectoral/Thematic index MTF (or peer-group avg MTF) for a stock row."""
    sec_raw = str(r.get("sector") or "").strip().lower()
    if not sec_raw or sec_raw == "nse":
        return None, ""

    # 1. Match explicit NSE industry -> Sectoral/Thematic index map
    for ind_key, cand_indices in _INDUSTRY_TO_SECTOR_INDICES.items():
        if ind_key in sec_raw or sec_raw in ind_key:
            matched = [(sym, idx_mtf_map[sym]) for sym in cand_indices if sym in idx_mtf_map]
            if matched:
                # Pick the primary matching index (first available in priority order)
                best_sym, best_val = matched[0]
                return best_val, f"{best_sym} ({best_val:+.1f})"

    # 2. Fuzzy token match against any live Sectoral/Thematic index name
    sec_tokens = [tok for tok in re.split(r"[^a-z0-9]+", sec_raw) if len(tok) >= 4 and tok not in ("nifty", "index", "india", "sector")]
    for idx_sym, idx_val in idx_mtf_map.items():
        idx_l = idx_sym.lower()
        if any(tok in idx_l for tok in sec_tokens):
            return idx_val, f"{idx_sym} ({idx_val:+.1f})"

    # 3. Fallback to average MTF of same-industry peers if >= 3 peers exist
    peers = peer_mtf_map.get(sec_raw) or []
    if len(peers) >= 3:
        avg_v = round(sum(peers) / len(peers), 1)
        return avg_v, f"Peers ({avg_v:+.1f})"

    return None, ""


def _compute_aplus_trade_plan(entry_px, atr_v, side, mode):
    """
    Compute realistic, broker-executable structural Spot SL + Target 1 (1.5R) + Target 2 (2.5R).
    Prevents tiny 1x 5m-ATR stop losses (like 0.17%) from getting wicked out on normal noise.
    Returns (spot_sl, target_1, target_2, risk_dist).
    """
    ep = float(entry_px or 0.0)
    av = float(atr_v or 0.0)
    if mode == "SWING_INDEX":
        min_pct, max_pct, mult = 0.0080, 0.0300, 2.0
    elif mode == "SWING_FNO":
        min_pct, max_pct, mult = 0.0120, 0.0450, 2.2
    elif mode == "INDEX_OPTIONS":
        min_pct, max_pct, mult = 0.0030, 0.0120, 2.0
    else:
        min_pct, max_pct, mult = 0.0065, 0.0240, 2.2

    raw_risk = max(mult * av, ep * min_pct)
    risk = min(raw_risk, ep * max_pct) if ep > 0 else max(raw_risk, 0.05)
    risk = max(risk, 0.05)
    if side == "BULL":
        return round(ep - risk, 2), round(ep + 1.5 * risk, 2), round(ep + 2.5 * risk, 2), risk
    return round(ep + risk, 2), round(ep - 1.5 * risk, 2), round(ep - 2.5 * risk, 2), risk


def _aplus_day_chg_bounds(mode):
    if mode in ("SWING_FNO", "SWING_INDEX"):
        return 0.20, 5.00
    if mode == "INDEX_OPTIONS":
        return 0.15, 1.80
    return 0.30, 2.80


def _evaluate_aplus_bar(
    r, bar, mode, side, adv=0, dec=0, nifty_mtf=None, sec_mtf=None, sec_ref="", check_suppressed=True
):
    """
    Evaluate all 9 A+ FRESH ENTRY pillars for a single causal bar snapshot ('BULL' or 'BEAR').
    Uses institutional Session OI buildup (eliminating 1-bar flicker) and true Elder EIS rules
    (opposite EIS forbidden; BLUE breather permitted when 5m & 15m confirm strong momentum).
    Returns (passed: bool, fails: list[str], score: float).
    """
    is_cash_mode = (mode == "CASH_EQUITY")
    is_idx_mode = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    is_swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    sgn = 1 if side == "BULL" else -1
    fails = []

    sc = str(bar.get("state_code") or "").upper()
    mtf_v = float(bar.get("mtf_score") or 0.0)
    abs_mtf = abs(mtf_v)

    valid_states = ("PRIME_BULL", "SUPER_BULL") if side == "BULL" else ("PRIME_BEAR", "SUPER_BEAR")
    if sc not in valid_states:
        if sc in ("OVERHEATED_BULL", "OVERHEATED_BEAR"):
            fails.append(f"OVERHEATED ({mtf_v:+.1f})")
        elif sc == "CHOP":
            fails.append("CHOP/AVOID")
        elif sc == "NEUTRAL":
            fails.append("NEUTRAL/RANGE")
        elif sc == "PULLBACK":
            fails.append("PULLBACK/BOUNCE")
        else:
            fails.append(f"State={sc}")

    # MTF Fresh Entry Sweet Spot (50.0 <= |MTF| <= 75.0 — aligned with Spider TMV_OVERHEATED_SCORE)
    if (side == "BULL" and not (50.0 <= mtf_v <= 75.0)) or (side == "BEAR" and not (-75.0 <= mtf_v <= -50.0)):
        if not any(f.startswith("OVERHEATED") for f in fails):
            fails.append(f"MTF {mtf_v:+.1f} out of ±50..±75")

    # All Timeframes Same Sign + Higher-TF directional
    tf_grid = bar.get("tf_grid") or {}
    if tf_grid:
        if side == "BULL":
            opp_tfs = [tf for tf, val in tf_grid.items() if int(val) < 0]
        else:
            opp_tfs = [tf for tf, val in tf_grid.items() if int(val) > 0]
        if opp_tfs:
            fails.append(f"TF opp({','.join(opp_tfs)})")
        big_tf = "1W" if is_swing_mode else "180m"
        if big_tf in tf_grid:
            bv = int(tf_grid[big_tf])
            if (side == "BULL" and bv <= 0) or (side == "BEAR" and bv >= 0):
                fails.append(f"{big_tf}={bv:+d}")

    # Elder's Impulse System (True Elder Rule: opposite EIS forbidden; BLUE allowed when 5m & 15m strongly confirm)
    eis = str(bar.get("eis") or "BLUE").upper()
    req_eis = "GREEN" if side == "BULL" else "RED"
    opp_eis = "RED" if side == "BULL" else "GREEN"
    eis_bonus = 0.0
    if eis == opp_eis:
        fails.append(f"EIS={eis} (opp)")
    elif eis == req_eis:
        eis_bonus = 6.0
    else:
        # BLUE breather: permit ONLY when pilot TF & next TF strongly confirm direction
        p_tf = "60m" if is_swing_mode else "5m"
        n_tf = "1D" if is_swing_mode else "15m"
        p_val = int(tf_grid.get(p_tf, 0)) * sgn
        n_val = int(tf_grid.get(n_tf, 0)) * sgn
        if not (p_val >= 8 and n_val >= 6):
            fails.append(f"EIS=BLUE ({p_tf}:{int(tf_grid.get(p_tf, 0)):+d}/{n_tf}:{int(tf_grid.get(n_tf, 0)):+d})")

    # ADX & Choppiness Trend-Quality Gate
    adx_v = float(bar.get("adx") or 0.0)
    chop_v = float(bar.get("chop") or 100.0)
    if adx_v < 20.0 or adx_v > 55.0:
        fails.append(f"ADX={adx_v:.1f}")
    if chop_v > 52.0:
        fails.append(f"CHOP={chop_v:.1f}")

    # Intraday / Swing Freshness Guard (don't chase late parabolic spikes)
    chg_v = float(bar.get("day_chg_pct") or 0.0)
    min_chg, max_chg = _aplus_day_chg_bounds(mode)
    signed_chg = chg_v * sgn
    if signed_chg < min_chg or signed_chg > max_chg:
        fails.append(f"Day%={chg_v:+.2f}%")

    # Core Indicator Confirmation
    inds = bar.get("indicators") or {}
    if bool(r.get("has_volume", True)):
        core_req = ("OBV_EMA", "VWAP", "ST_3X", "ALLIGATOR")
    else:
        core_req = ("ST_3X", "ALLIGATOR", "EMA8_21", "MACD")
    bad_inds = [k for k in core_req if int(inds.get(k, 0)) != sgn]
    if bad_inds:
        fails.append(f"Ind({','.join(bad_inds)})")

    # Institutional Derivatives Gate (F&O & Index Options ONLY — skipped in CASH_EQUITY)
    oi_bonus = 0.0
    if not is_cash_mode:
        # Prefer Session-cumulative OI quadrant to avoid 1-bar 5m noise!
        oi_q = str(bar.get("sess_oi_quad") or bar.get("oi_quad") or "NA").upper()
        pref_oi = "LB" if side == "BULL" else "SB"
        ok_ois = ("LB", "SC") if side == "BULL" else ("SB", "LU")
        if is_idx_mode:
            if oi_q not in ok_ois and not (oi_q == "NA" and r.get("pcr") is not None):
                fails.append(f"OI={oi_q}")
            elif oi_q == pref_oi:
                oi_bonus = 5.0
        else:
            if oi_q not in ok_ois:
                fails.append(f"OI={oi_q}")
            elif oi_q == pref_oi:
                oi_bonus = 5.0

        pcr_v = r.get("pcr")
        if pcr_v is not None:
            pcr_f = float(pcr_v)
            if side == "BULL" and pcr_f < 0.75:
                fails.append(f"PCR={pcr_f:.2f}")
            elif side == "BEAR" and pcr_f > 0.85:
                fails.append(f"PCR={pcr_f:.2f}")

        ivp_v = float(r.get("ivp") or 0.0)
        if ivp_v > 78.0:
            fails.append(f"IVP={ivp_v:.0f}")

        if check_suppressed:
            sr = r.get("strike_rec") or {}
            if sr.get("suppressed"):
                fails.append("Strike suppressed")

    # Market Breadth & Sector Tailwind Gate
    breadth_total = adv + dec
    if breadth_total >= 10:
        if side == "BULL" and dec >= 1.8 * max(1, adv):
            fails.append(f"Breadth {adv}A/{dec}D")
        elif side == "BEAR" and adv >= 1.8 * max(1, dec):
            fails.append(f"Breadth {adv}A/{dec}D")

    if (not is_idx_mode) and (nifty_mtf is not None):
        if side == "BULL" and nifty_mtf <= -25.0:
            fails.append(f"NIFTY {nifty_mtf:+.1f}")
        elif side == "BEAR" and nifty_mtf >= 25.0:
            fails.append(f"NIFTY {nifty_mtf:+.1f}")

    if (not is_idx_mode) and (sec_mtf is not None):
        if side == "BULL" and sec_mtf < 10.0:
            fails.append(f"Sec {sec_ref}")
        elif side == "BEAR" and sec_mtf > -10.0:
            fails.append(f"Sec {sec_ref}")

    if fails:
        return False, fails, 0.0

    chop_bonus = max(0.0, 52.0 - chop_v) * 0.5
    ivp_bonus = (max(0.0, 78.0 - float(r.get("ivp") or 40.0)) * 0.22) if not is_cash_mode else 10.0
    sec_bonus = min(12.0, abs(sec_mtf) * 0.18) if sec_mtf is not None else 4.0
    score = round(min(100.0, abs_mtf + chop_bonus + ivp_bonus + sec_bonus + eis_bonus + oi_bonus), 1)
    return True, ["ALL 9 A+ PILLARS ALIGNED"], score


def _check_aplus_invalidation(
    r, bar, mode, side, spot_sl, nifty_mtf=None, sec_mtf=None, sec_ref="", is_last=False
):
    """
    Evaluate TRUE STRUCTURAL INVALIDATION ("Instant Skip") for an already-eligible A+ setup.
    CRITICAL: Profit-expansion (MTF moving to -85 Overheated, Day% extending past 2.8%) or a
    normal 1-bar BLUE EIS breather is NEVER an Instant Skip — those stay IN_TREND (Trail / Book)!
    Only genuine structural failures (SL breached, MTF collapsed, CHOP, Opposite EIS, Higher-TF
    reversal, SuperTrend/VWAP flip, Opposite Session OI, or NIFTY/Sector reversal) trigger Instant Skip.
    Returns list[str] of invalidation reasons (empty list == trade structure still INTACT!).
    """
    is_cash_mode = (mode == "CASH_EQUITY")
    is_idx_mode = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    is_swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    sgn = 1 if side == "BULL" else -1
    inv = []

    bar_ltp = float(bar.get("ltp") or 0.0)
    mtf_v = float(bar.get("mtf_score") or 0.0)
    adx_v = float(bar.get("adx") or 0.0)
    chop_v = float(bar.get("chop") or 100.0)
    eis = str(bar.get("eis") or "BLUE").upper()
    tf_grid = bar.get("tf_grid") or {}
    inds = bar.get("indicators") or {}

    # 1. Candle-Close Spot SL Breached
    if spot_sl > 0.0 and bar_ltp > 0.0:
        if (side == "BULL" and bar_ltp <= spot_sl) or (side == "BEAR" and bar_ltp >= spot_sl):
            inv.append(f"SL breached ({spot_sl:.2f})")

    # 2. MTF Momentum Collapsed / Reversed
    if (side == "BULL" and mtf_v < 35.0) or (side == "BEAR" and mtf_v > -35.0):
        inv.append(f"MTF collapsed ({mtf_v:+.1f})")

    # 3. CHOP / Weak Trend Regime
    if chop_v > 57.5:
        inv.append(f"CHOP={chop_v:.1f}")
    if adx_v < 18.0:
        inv.append(f"ADX={adx_v:.1f}")

    # 4. Opposing Elder Impulse System (RED kills CE, GREEN kills PE; BLUE is neutral!)
    if (side == "BULL" and eis == "RED") or (side == "BEAR" and eis == "GREEN"):
        inv.append(f"EIS flipped {eis}")

    # 5. Higher Timeframe Reversal (15m/30m/75m/180m intraday; 1D/1W swing)
    htfs = ("1D", "1W") if is_swing_mode else ("15m", "30m", "75m", "180m")
    opp_htfs = [
        tf for tf in htfs
        if tf in tf_grid and ((side == "BULL" and int(tf_grid[tf]) < 0) or (side == "BEAR" and int(tf_grid[tf]) > 0))
    ]
    if opp_htfs:
        inv.append(f"HTF opp({','.join(opp_htfs)})")

    # 6. Core Trend Structure Flipped Opposite (Supertrend 3x or VWAP)
    flipped_inds = []
    if int(inds.get("ST_3X", 0)) == -sgn:
        flipped_inds.append("ST_3X")
    if bool(r.get("has_volume", True)) and int(inds.get("VWAP", 0)) == -sgn:
        flipped_inds.append("VWAP")
    if flipped_inds:
        inv.append(f"Flipped({','.join(flipped_inds)})")

    # 7. Session OI Flipped Strictly Opposite (F&O / Index only)
    if not is_cash_mode:
        oi_q = str(bar.get("sess_oi_quad") or bar.get("oi_quad") or "NA").upper()
        if (side == "BULL" and oi_q == "SB") or (side == "BEAR" and oi_q == "LB"):
            inv.append(f"SessOI={oi_q}")
        if is_last and r.get("pcr") is not None:
            pcr_f = float(r["pcr"])
            if (side == "BULL" and pcr_f < 0.65) or (side == "BEAR" and pcr_f > 1.05):
                inv.append(f"PCR={pcr_f:.2f}")

    # 8. Market / Sector Tailwind Reversed Strongly Against Trade
    if (not is_idx_mode) and (nifty_mtf is not None):
        if (side == "BULL" and nifty_mtf <= -30.0) or (side == "BEAR" and nifty_mtf >= 30.0):
            inv.append(f"NIFTY opp ({nifty_mtf:+.1f})")
    if (not is_idx_mode) and (sec_mtf is not None):
        if (side == "BULL" and sec_mtf <= -20.0) or (side == "BEAR" and sec_mtf >= 20.0):
            inv.append(f"Sec opp ({sec_ref})")

    return inv


def _build_side_strike_rec(r, side, spot_px):
    """Build or reuse a direction-matched strike recommendation for email A+ BULL/BEAR rows."""
    sr = r.get("strike_rec") or {}
    want_opt = "CE" if side == "BULL" else "PE"
    if (not sr.get("suppressed")) and sr.get("opt_type") == want_opt and sr.get("contract"):
        return sr
    ctx = r.get("_strike_ctx") or {}
    return recommend_rankdelta_strike(
        r["symbol"], float(spot_px or r["ltp"]), side, float(r.get("ivp") or 40.0),
        float(ctx.get("hv_curr") or 0.22),
        step=ctx.get("step"), dte_days=ctx.get("dte_days"), strikes=ctx.get("strikes"),
        expiry_date=ctx.get("expiry_date") or r.get("expiry") or "",
        lot_size=ctx.get("lot_size") or r.get("lot_size"),
        has_fno=bool(r.get("has_fno", False)), kind=r.get("kind", "STOCK"),
        state_code=("PRIME_BULL" if side == "BULL" else "PRIME_BEAR"),
        ref_date=ctx.get("ref_date"),
    )


def enrich_rows_with_aplus(rows, mode):
    """
    Evaluate the 9-Point A+ High-Conviction Confluence Filter across all rows AND replay each
    symbol's causal session bars through a clean 3-Tier Trader State Machine:
      1. ACTIVE       : Passes ALL 9 A+ pillars RIGHT NOW -> Fresh actionable entry!
      2. IN_TREND     : Became A+ Eligible earlier & structure is STILL INTACT (running in
                        profit / Overheated / extended / brief 5m breather) -> Trail SL or
                        Book Profits (do NOT chase fresh late — NOT an Instant Skip!).
      3. INSTANT_SKIP : Became A+ Eligible earlier and hit a TRUE structural invalidation
                        (SL breached, MTF collapsed, CHOP, opposite EIS, higher-TF flip,
                        opposite Session OI, or Sector/NIFTY reversal) -> Skip / Exit!
    Keeps `is_aplus` / `aplus_side` / `aplus_label` strictly for CURRENTLY ACTIVE A+ rows
    (so the full HTML dashboard remains 100% unchanged), and stores full session timeline
    + trade plan (Spot SL, Target 1, Target 2, Since-Eligible Move) in `r["aplus_history"]`.
    """
    if not rows:
        return [], []

    is_cash_mode = (mode == "CASH_EQUITY")
    is_idx_mode = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    _, max_fresh_chg = _aplus_day_chg_bounds(mode)

    # Latest-bar cross-row context (fallback when session_bars isn't present)
    adv_now = sum(1 for r in rows if float(r.get("day_chg_pct", 0.0)) > 0)
    dec_now = sum(1 for r in rows if float(r.get("day_chg_pct", 0.0)) < 0)
    nifty_row = next((r for r in rows if str(r.get("symbol") or "").upper() in ("NIFTY", "NIFTY 50")), None)
    nifty_mtf_now = float(nifty_row["mtf_score"]) if nifty_row else None
    idx_mtf_now = {
        str(r.get("symbol") or "").upper(): float(r["mtf_score"])
        for r in rows
        if r.get("category") in ("SECTORAL", "THEMATIC", "BROAD")
    }
    peer_mtf_now = {}
    for r in rows:
        if r.get("category") in ("STOCK_FNO", "CASH_EQUITY"):
            sk = str(r.get("sector") or "").strip().lower()
            if sk:
                peer_mtf_now.setdefault(sk, []).append(float(r["mtf_score"]))

    # Per-timestamp cross-row context from causal session_bars (for exact historical bar replay!)
    breadth_by_ts = {}
    nifty_by_ts = {}
    idx_mtf_by_ts = {}
    peer_mtf_by_ts = {}
    for r in rows:
        sym_u = str(r.get("symbol") or "").upper()
        cat_u = str(r.get("category") or "").upper()
        sk = str(r.get("sector") or "").strip().lower()
        for sb in (r.get("session_bars") or []):
            tk = sb["ts_key"]
            b_rec = breadth_by_ts.setdefault(tk, [0, 0])
            chg_k = float(sb.get("day_chg_pct", 0.0))
            if chg_k > 0:
                b_rec[0] += 1
            elif chg_k < 0:
                b_rec[1] += 1
            mtf_k = float(sb.get("mtf_score", 0.0))
            if sym_u in ("NIFTY", "NIFTY 50"):
                nifty_by_ts[tk] = mtf_k
            if cat_u in ("SECTORAL", "THEMATIC", "BROAD"):
                idx_mtf_by_ts.setdefault(tk, {})[sym_u] = mtf_k
            if cat_u in ("STOCK_FNO", "CASH_EQUITY") and sk:
                peer_mtf_by_ts.setdefault(tk, {}).setdefault(sk, []).append(mtf_k)

    aplus_bulls, aplus_bears = [], []

    for r in rows:
        r["is_aplus"] = False
        r["aplus_side"] = ""
        r["aplus_label"] = ""
        r["aplus_sector_ref"] = ""
        r["aplus_score"] = 0.0
        r["aplus_reasons"] = []
        r["aplus_history"] = {"BULL": None, "BEAR": None}

        # Realistic structural Spot SL on underlying (never tiny 0.17% 1x5m ATR!)
        atr_v = float(r.get("atr") or 0.0)
        ltp_v = float(r.get("ltp") or 0.0)
        mtf_v = float(r.get("mtf_score") or 0.0)
        def_side = "BULL" if mtf_v >= 0 else "BEAR"
        def_sl, _, _, _ = _compute_aplus_trade_plan(ltp_v, atr_v, def_side, mode)
        r["aplus_sl"] = def_sl

        # 1. Mode-aware tradable instrument gate
        cat = str(r.get("category") or "").upper()
        kind = str(r.get("kind") or "").upper()
        has_fno = bool(r.get("has_fno", False))
        if is_cash_mode:
            if not (cat in ("CASH_EQUITY", "STOCK_FNO") and kind == "STOCK"):
                r["aplus_reasons"].append("Non-cash/index benchmark")
                continue
        elif is_idx_mode:
            if not (kind == "INDEX" and has_fno):
                r["aplus_reasons"].append("Non-F&O index")
                continue
        else:
            if not (cat == "STOCK_FNO" and has_fno):
                r["aplus_reasons"].append("Non-F&O stock/index")
                continue

        sec_mtf_now, sec_ref_now = (None, "") if is_idx_mode else _resolve_sector_mtf(r, idx_mtf_now, peer_mtf_now)
        r["aplus_sector_ref"] = sec_ref_now

        # Build bar sequence (full causal session_bars if available; else single latest snapshot bar)
        s_bars = r.get("session_bars") or []
        if not s_bars:
            ts_raw = str(r.get("timestamp") or "")
            t_lbl_now = ts_raw[11:16] if len(ts_raw) >= 16 else ts_raw
            s_bars = [{
                "ts_key": ts_raw,
                "ts_lbl": t_lbl_now or "NOW",
                "ltp": ltp_v,
                "day_chg_pct": float(r.get("day_chg_pct") or 0.0),
                "mtf_score": mtf_v,
                "state_code": str(r.get("state_code") or "NEUTRAL"),
                "tf_grid": r.get("tf_grid") or {},
                "eis": str(r.get("eis") or "BLUE"),
                "adx": float(r.get("adx") or 0.0),
                "chop": float(r.get("chop") or 100.0),
                "oi_quad": str(r.get("oi_quad") or "NA"),
                "sess_oi_quad": str(r.get("sess_oi_quad") or r.get("oi_quad") or "NA"),
                "indicators": r.get("indicators") or {},
            }]
        last_bar_idx = len(s_bars) - 1

        # Replay session bars independently for BULL (CE / BUY CASH) and BEAR (PE / SELL CASH)
        for side in ("BULL", "BEAR"):
            sgn = 1 if side == "BULL" else -1
            state = "NONE"  # NONE -> ACTIVE <-> IN_TREND -> INSTANT_SKIP
            ever_eligible = False
            first_elig_at = ""
            elig_at = ""
            elig_px = 0.0
            elig_mtf = 0.0
            elig_score = 0.0
            elig_sec_ref = sec_ref_now
            spot_sl, tgt_1, tgt_2, risk_dist = 0.0, 0.0, 0.0, EPS
            skip_at = ""
            skip_px = 0.0
            skip_mtf = 0.0
            skip_reason = ""
            last_fails = []
            last_score = 0.0

            for b_idx, sb in enumerate(s_bars):
                is_last = (b_idx == last_bar_idx)
                tk = sb["ts_key"]
                if tk in breadth_by_ts:
                    b_adv, b_dec = breadth_by_ts[tk]
                else:
                    b_adv, b_dec = adv_now, dec_now
                b_nifty = nifty_by_ts.get(tk, nifty_mtf_now)
                if is_idx_mode:
                    b_sec_mtf, b_sec_ref = None, ""
                elif tk in idx_mtf_by_ts or tk in peer_mtf_by_ts:
                    b_sec_mtf, b_sec_ref = _resolve_sector_mtf(
                        r, idx_mtf_by_ts.get(tk, idx_mtf_now), peer_mtf_by_ts.get(tk, peer_mtf_now)
                    )
                else:
                    b_sec_mtf, b_sec_ref = sec_mtf_now, sec_ref_now

                ok_bar, fails_bar, sc_bar = _evaluate_aplus_bar(
                    r, sb, mode, side,
                    adv=b_adv, dec=b_dec, nifty_mtf=b_nifty,
                    sec_mtf=b_sec_mtf, sec_ref=b_sec_ref,
                    check_suppressed=is_last,
                )
                if is_last:
                    last_fails = fails_bar
                    last_score = sc_bar

                if state in ("NONE", "INSTANT_SKIP"):
                    if ok_bar:
                        state = "ACTIVE"
                        elig_at = sb["ts_lbl"]
                        elig_px = float(sb["ltp"])
                        elig_mtf = float(sb["mtf_score"])
                        elig_score = sc_bar
                        elig_sec_ref = b_sec_ref or sec_ref_now
                        spot_sl, tgt_1, tgt_2, risk_dist = _compute_aplus_trade_plan(elig_px, atr_v, side, mode)
                        if not ever_eligible:
                            ever_eligible = True
                            first_elig_at = elig_at
                        # Re-qualified cleanly -> clear prior skip for new active leg
                        skip_at = ""
                        skip_px = 0.0
                        skip_mtf = 0.0
                        skip_reason = ""
                else:
                    # Already ACTIVE or IN_TREND -> check TRUE structural invalidation FIRST!
                    inv_reasons = _check_aplus_invalidation(
                        r, sb, mode, side, spot_sl,
                        nifty_mtf=b_nifty, sec_mtf=b_sec_mtf, sec_ref=b_sec_ref,
                        is_last=is_last,
                    )
                    if inv_reasons:
                        state = "INSTANT_SKIP"
                        skip_at = sb["ts_lbl"]
                        skip_px = float(sb["ltp"])
                        skip_mtf = float(sb["mtf_score"])
                        skip_reason = ", ".join(inv_reasons[:3])
                    elif ok_bar:
                        state = "ACTIVE"
                        elig_score = sc_bar
                    else:
                        # Structure is 100% intact (not invalidated!), just extended / overheated / brief breather
                        state = "IN_TREND"

            if ever_eligible:
                lbl_s = (
                    ("A+ BUY CASH" if side == "BULL" else "A+ SELL CASH")
                    if is_cash_mode
                    else ("A+ BUY CE" if side == "BULL" else "A+ BUY PE")
                )
                # For ACTIVE fresh entries, align live trade plan to current spot so entry/SL/targets are fresh now
                if state == "ACTIVE":
                    plan_sl, plan_t1, plan_t2, plan_risk = _compute_aplus_trade_plan(ltp_v, atr_v, side, mode)
                else:
                    plan_sl, plan_t1, plan_t2, plan_risk = spot_sl, tgt_1, tgt_2, risk_dist

                signed_move = (ltp_v - elig_px) * sgn
                move_pct = round((signed_move / max(elig_px, EPS)) * 100.0, 2) if elig_px > 0 else 0.0
                move_r = round(signed_move / max(risk_dist, EPS), 2)

                # Clear trader action guidance for IN_TREND rows
                trend_tag = ""
                trend_note = ""
                if state == "IN_TREND":
                    last_bar = s_bars[-1]
                    now_mtf_b = float(last_bar.get("mtf_score") or mtf_v)
                    now_chg_b = float(last_bar.get("day_chg_pct") or r.get("day_chg_pct") or 0.0)
                    if abs(now_mtf_b) >= TMV_OVERHEATED_SCORE:
                        trend_tag = "OVERHEATED — BOOK / TRAIL"
                        trend_note = f"MTF {now_mtf_b:+.1f} extended — book profits or trail SL, don't chase fresh"
                    elif (now_chg_b * sgn) > max_fresh_chg:
                        trend_tag = "EXTENDED — TRAIL SL"
                        trend_note = f"Day% {now_chg_b:+.2f}% extended — trail SL, wait pullback for fresh"
                    else:
                        why = ", ".join(last_fails[:2]) if last_fails else "brief breather"
                        trend_tag = "IN TREND — HOLD / TRAIL"
                        trend_note = f"Structure intact ({why}) — hold/trail SL"

                hist_rec = {
                    "side": side,
                    "label": lbl_s,
                    "status": state,  # ACTIVE | IN_TREND | INSTANT_SKIP
                    "first_eligible_at": first_elig_at,
                    "eligible_at": elig_at,
                    "eligible_px": round(elig_px, 2),
                    "eligible_mtf": round(elig_mtf, 1),
                    "skip_at": skip_at,
                    "skip_px": round(skip_px, 2) if skip_at else 0.0,
                    "skip_mtf": round(skip_mtf, 1) if skip_at else 0.0,
                    "skip_reason": skip_reason,
                    "trend_tag": trend_tag,
                    "trend_note": trend_note,
                    "move_pct": move_pct,
                    "move_r": move_r,
                    "score": last_score if state == "ACTIVE" else elig_score,
                    "sector_ref": sec_ref_now or elig_sec_ref,
                    "spot_sl": plan_sl,
                    "target_1": plan_t1,
                    "target_2": plan_t2,
                    "strike_rec": (
                        None if is_cash_mode
                        else _build_side_strike_rec(r, side, ltp_v if state == "ACTIVE" else elig_px)
                    ),
                }
                r["aplus_history"][side] = hist_rec

                if state == "ACTIVE":
                    r["is_aplus"] = True
                    r["aplus_side"] = side
                    r["aplus_label"] = lbl_s
                    r["aplus_score"] = last_score
                    r["aplus_sl"] = plan_sl
                    r["aplus_reasons"] = ["ALL 9 A+ PILLARS ALIGNED"]
                    if side == "BULL":
                        aplus_bulls.append(r)
                    else:
                        aplus_bears.append(r)
            else:
                if (side == "BULL" and mtf_v >= 0) or (side == "BEAR" and mtf_v < 0):
                    r["aplus_reasons"] = last_fails

    aplus_bulls.sort(key=lambda x: (x["aplus_score"], abs(x["mtf_score"])), reverse=True)
    aplus_bears.sort(key=lambda x: (x["aplus_score"], abs(x["mtf_score"])), reverse=True)
    return aplus_bulls, aplus_bears


def _row_filter_tokens(r):
    """
    Canonical 1-to-1 filter tokens for HTML data-cat (guarantees KPI counts == filter button counts == matching rows!).
      - 'aplus'      : Qualified A+ BUY CE / A+ BUY PE / A+ BUY CASH / A+ SELL CASH ONLY
      - 'aplus_bull' : Qualified A+ Bullish setup
      - 'aplus_bear' : Qualified A+ Bearish setup
      - 'bull'       : Actionable Prime/Extreme Bull ONLY (never CHOP or OVERHEATED)
      - 'bear'       : Actionable Prime/Extreme Bear ONLY (never CHOP or OVERHEATED)
      - 'hot'        : Overheated Bull/Bear ONLY (never CHOP)
      - 'watch'      : Watch / Pullback / Mild Wait
      - 'chop'       : Chop / Avoid or Neutral / Range
      - 'live'       : Has an active open trade
      - category token: broad | sectoral | thematic | stock_fno | cash_equity
    """
    sc = str(r.get("state_code") or "NEUTRAL").upper()
    cats = []
    if r.get("is_aplus"):
        cats.append("aplus")
        cats.append("aplus_bull" if r.get("aplus_side") == "BULL" else "aplus_bear")

    if sc in ("PRIME_BULL", "SUPER_BULL"):
        cats.append("bull")
    elif sc in ("PRIME_BEAR", "SUPER_BEAR"):
        cats.append("bear")
    elif sc in ("OVERHEATED_BULL", "OVERHEATED_BEAR"):
        cats.append("hot")
    elif sc in ("WATCH_BULL", "WATCH_BEAR", "PULLBACK", "WAIT"):
        cats.append("watch")
    else:
        cats.append("chop")
        if sc == "NEUTRAL":
            cats.append("neutral")

    if r.get("active_trade"):
        cats.append("live")
    row_cat = str(r.get("category") or "STOCK_FNO").lower()
    if row_cat not in cats:
        cats.append(row_cat)
    return cats


def _build_dedup_search_text(r, is_cash_mode=False):
    """Build clean, rich, deduplicated search index string covering symbol, sector, category, signal, A+, EIS, and strike."""
    parts = [
        str(r.get("symbol") or "").strip(),
        str(r.get("sector") or "").strip(),
        str(r.get("category") or "").strip(),
        str(r.get("aplus_label") or "").strip(),
        str(r.get("badge") or "").strip(),
        str(r.get("state_code") or "").strip(),
        str(r.get("eis") or "").strip(),
    ]
    if r.get("is_aplus"):
        parts.append("a+ aplus")
    if not is_cash_mode:
        parts.append(str(r.get("oi_quad") or "").strip())
        sr = r.get("strike_rec") or {}
        if sr.get("contract"):
            parts.append(str(sr["contract"]).strip())
    seen_phrases = set()
    uniq = []
    for p in parts:
        pl = re.sub(r"\s+", " ", p).strip().lower()
        if not pl or pl in seen_phrases:
            continue
        seen_phrases.add(pl)
        uniq.append(pl)
    return " ".join(uniq)


def print_spider_console_dashboard(rows, mode, title_extra="", max_rows_console=60):
    """Print Asit Baran Pati's Spider Software 15-Indicator & 6-TF TMV Console Matrix (mode-aware)."""
    if not rows:
        print("No symbols evaluated.")
        return

    is_cash_mode = (mode == "CASH_EQUITY")
    base_tf = rows[0].get("base_tf", "5m")
    prime_bull = sum(1 for r in rows if r["state_code"] in ("PRIME_BULL", "SUPER_BULL"))
    prime_bear = sum(1 for r in rows if r["state_code"] in ("PRIME_BEAR", "SUPER_BEAR"))
    overheated = sum(1 for r in rows if r["state_code"] in ("OVERHEATED_BULL", "OVERHEATED_BEAR"))
    n_sec = sum(1 for r in rows if r.get("category") == "SECTORAL")
    n_thm = sum(1 for r in rows if r.get("category") == "THEMATIC")
    n_brd = sum(1 for r in rows if r.get("category") == "BROAD")
    n_stk = sum(1 for r in rows if r.get("category") in ("STOCK_FNO", "CASH_EQUITY"))
    adv = sum(1 for r in rows if r["day_chg_pct"] > 0)
    dec = sum(1 for r in rows if r["day_chg_pct"] < 0)
    flat = sum(1 for r in rows if r["day_chg_pct"] == 0)
    ts_str = rows[0]["timestamp"]
    stk_lbl = "Cash Equities" if is_cash_mode else "F&O Stocks"

    def _collect_side_events(side_key):
        evts = []
        for r in rows:
            h = (r.get("aplus_history") or {}).get(side_key)
            if h:
                evts.append((r, h))
        rank_map = {"ACTIVE": 0, "IN_TREND": 1, "INSTANT_SKIP": 2}
        evts.sort(key=lambda x: (rank_map.get(x[1]["status"], 3), -x[1]["score"], -abs(x[0]["mtf_score"])))
        return evts

    bull_evts = _collect_side_events("BULL")
    bear_evts = _collect_side_events("BEAR")
    act_bull = sum(1 for _, h in bull_evts if h["status"] == "ACTIVE")
    trd_bull = sum(1 for _, h in bull_evts if h["status"] == "IN_TREND")
    skp_bull = sum(1 for _, h in bull_evts if h["status"] == "INSTANT_SKIP")
    act_bear = sum(1 for _, h in bear_evts if h["status"] == "ACTIVE")
    trd_bear = sum(1 for _, h in bear_evts if h["status"] == "IN_TREND")
    skp_bear = sum(1 for _, h in bear_evts if h["status"] == "INSTANT_SKIP")
    ap_b_lbl = "A+ BUY CASH" if is_cash_mode else "A+ BUY CE"
    ap_s_lbl = "A+ SELL CASH" if is_cash_mode else "A+ BUY PE"

    width = 132 if is_cash_mode else 176
    print("\n" + "=" * width)
    print(f"  SYSTEM 5.0 — ASIT BARAN PATI SPIDER TMV 15-INDICATOR DASHBOARD [{mode}] {title_extra}")
    print(
        f"  Snapshot: {ts_str} IST | Live Universe: {n_brd} Broad, {n_sec} Sectoral, {n_thm} Thematic, {n_stk} {stk_lbl} | "
        f"Breadth: {adv} Adv / {dec} Dec / {flat} Flat | {ap_b_lbl}: {act_bull} Active/{trd_bull} Trend/{skp_bull} Skip | "
        f"{ap_s_lbl}: {act_bear} Active/{trd_bear} Trend/{skp_bear} Skip | Prime: {prime_bull}B/{prime_bear}S | Hot: {overheated}"
    )
    if bull_evts or bear_evts:
        print("-" * width)
        print(
            f"  ★ SESSION A+ TIMELINE (SENT IN EMAIL BODY): "
            f"{ap_b_lbl} [{act_bull} Active | {trd_bull} In-Trend | {skp_bull} Skip] | "
            f"{ap_s_lbl} [{act_bear} Active | {trd_bear} In-Trend | {skp_bear} Skip]"
        )
        for r, h in bull_evts + bear_evts:
            elig_txt = f"Eligible: {h['eligible_at']} @ {h['eligible_px']:.2f}"
            st = h["status"]
            mv_s = f"{h.get('move_pct', 0.0):+.2f}% ({h.get('move_r', 0.0):+.1f}R)"
            if st == "ACTIVE":
                st_txt = f"ACTIVE — ENTER NOW ({mv_s})"
                ico = "★"
            elif st == "IN_TREND":
                st_txt = f"{h.get('trend_tag') or 'IN TREND'} ({mv_s})"
                ico = "🔥"
            else:
                st_txt = f"INSTANT SKIP @ {h['skip_at']} ({h['skip_px']:.2f}) [{h['skip_reason']}]"
                ico = "⛔"
            plan_txt = f"SL={h['spot_sl']:.2f} T1={h.get('target_1', 0.0):.2f} T2={h.get('target_2', 0.0):.2f}"
            if is_cash_mode:
                tgt_txt = f"LTP={r['ltp']:.2f} | {plan_txt}"
            else:
                sr = h.get("strike_rec") or r["strike_rec"]
                tgt_txt = f"{sr['contract']} (Δ{sr['delta']:+.2f}) | {plan_txt}"
            print(
                f"     {ico} {h['label']:<12} | {r['symbol']:<16} | {elig_txt:<28} | {st_txt:<52} | {tgt_txt}"
            )
    else:
        print(f"  ★ SESSION A+ TIMELINE (SENT IN EMAIL BODY): 0 ({ap_b_lbl}: 0 | {ap_s_lbl}: 0) — Stay Cash / Avoid Chop & Reversals")
    print("=" * width)
    tfs = list(rows[0]["tf_grid"].keys())
    tf_hdr = " ".join(f"{tf:>4}" for tf in tfs)
    br_hdr = f"B/R({base_tf})"
    if is_cash_mode:
        print(f"{'Symbol':<18} {'Cat':<5} {'LTP':>9} {'Chg%':>7} | {'MTF':>6} {br_hdr:>7} | {tf_hdr} | {'ADX':>4} {'CHOP':>4} {'EIS':<5} {'OBV':<4} | {'Status'}")
    else:
        print(f"{'Symbol':<18} {'Cat':<5} {'LTP':>9} {'Chg%':>7} | {'MTF':>6} {br_hdr:>7} | {tf_hdr} | {'ADX':>4} {'CHOP':>4} {'EIS':<5} {'OBV':<4} {'OI':<3} {'PCR':>4} {'IVP':>3} | {'Strike (Live Exp & Delta)':<37} | {'Status'}")
    print("-" * width)

    cat_short = {"BROAD": "BROAD", "SECTORAL": "SECT", "THEMATIC": "THEM", "STOCK_FNO": "F&O", "CASH_EQUITY": "CASH"}
    sorted_rows = sorted(rows, key=lambda r: abs(r["mtf_score"]), reverse=True)
    show_rows = sorted_rows[:max_rows_console] if max_rows_console > 0 else sorted_rows
    for r in show_rows:
        tf_vals = " ".join(f"{r['tf_grid'][tf]:+4d}" for tf in tfs)
        c_tag = cat_short.get(r.get("category", "STOCK_FNO"), "CASH" if is_cash_mode else "F&O")
        br_txt = f"{r['bull_rank']:2d}/{r['bear_rank']:<2d}"
        if is_cash_mode:
            print(
                f"{r['symbol'][:18]:<18} {c_tag:<5} {r['ltp']:9.2f} {r['day_chg_pct']:+6.2f}% | "
                f"{r['mtf_score']:+6.1f} {br_txt:>7} | {tf_vals} | "
                f"{r['adx']:4.1f} {r['chop']:4.1f} {r['eis']:<5} {r['obv_state']:<4} | {r['badge']}"
            )
        else:
            sr = r["strike_rec"]
            if r.get("has_fno", True) and not sr.get("suppressed"):
                stk_txt = f"{sr['contract']} Δ{sr['delta']:+.2f}"
            else:
                stk_txt = sr["contract"]
            pcr_txt = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "  --"
            print(
                f"{r['symbol'][:18]:<18} {c_tag:<5} {r['ltp']:9.2f} {r['day_chg_pct']:+6.2f}% | "
                f"{r['mtf_score']:+6.1f} {br_txt:>7} | {tf_vals} | "
                f"{r['adx']:4.1f} {r['chop']:4.1f} {r['eis']:<5} {r['obv_state']:<4} {r['oi_quad']:<3} {pcr_txt:>4} {r['ivp']:3.0f} | "
                f"{stk_txt[:37]:<37} | {r['badge']}"
            )
    if len(sorted_rows) > len(show_rows):
        print(f"  ... showing top {len(show_rows)} of {len(sorted_rows)} live scrips by |MTF| rank (all {len(sorted_rows)} saved in HTML Dashboard).")
    print("=" * width)


def generate_spider_html_dashboard(rows, mode, out_path=HTML_DASHBOARD_PATH, backtest_summary=None):
    """
    Generate an interactive Spider Software (IRIS/ACE) Dark-Terminal HTML Dashboard:
      - Mode-aware columns (omits F&O-only OI/PCR, IVP/IVR, RankDelta Strike in CASH_EQUITY mode)
      - 100% row completeness (NEVER truncates tbody or bearish sector cards)
      - Exact 1-to-1 KPI count <-> filter button <-> data-cat parity
      - Sticky header + sticky first column + clickable sorting on every column
      - Distinct state badges, distinct overheated bull/bear colors, blue EIS, flat 0.00%,
        2-decimal active trade anchors with separated direction & R-multiple colors,
        rich deduplicated search, live row counter, and empty-state feedback.
    """
    if not rows:
        return ""
    is_cash_mode = (mode == "CASH_EQUITY")
    sorted_rows = sorted(rows, key=lambda r: r["mtf_score"], reverse=True)
    tfs = list(sorted_rows[0]["tf_grid"].keys())
    base_tf = sorted_rows[0].get("base_tf", tfs[0] if tfs else "5m")
    ts_str = sorted_rows[0]["timestamp"]

    # 3-bucket Market Breadth (Adv / Dec / Flat)
    adv = sum(1 for r in sorted_rows if r["day_chg_pct"] > 0)
    dec = sum(1 for r in sorted_rows if r["day_chg_pct"] < 0)
    flat = sum(1 for r in sorted_rows if r["day_chg_pct"] == 0)

    # Ensure A+ enrichment has run even if generate_spider_html_dashboard is called standalone
    if sorted_rows and "is_aplus" not in sorted_rows[0]:
        enrich_rows_with_aplus(sorted_rows, mode)

    # Exact 1-to-1 state counts matching _row_filter_tokens()
    aplus_bull = sum(1 for r in sorted_rows if r.get("is_aplus") and r.get("aplus_side") == "BULL")
    aplus_bear = sum(1 for r in sorted_rows if r.get("is_aplus") and r.get("aplus_side") == "BEAR")
    aplus_total = aplus_bull + aplus_bear
    ap_b_short = "A+ BUY" if is_cash_mode else "A+ CE"
    ap_s_short = "A+ SELL" if is_cash_mode else "A+ PE"
    prime_bull = sum(1 for r in sorted_rows if r["state_code"] in ("PRIME_BULL", "SUPER_BULL"))
    prime_bear = sum(1 for r in sorted_rows if r["state_code"] in ("PRIME_BEAR", "SUPER_BEAR"))
    overheated = sum(1 for r in sorted_rows if r["state_code"] in ("OVERHEATED_BULL", "OVERHEATED_BEAR"))
    watch_cnt = sum(1 for r in sorted_rows if r["state_code"] in ("WATCH_BULL", "WATCH_BEAR", "PULLBACK", "WAIT"))
    chop_cnt = sum(1 for r in sorted_rows if r["state_code"] in ("CHOP", "NEUTRAL"))
    live_cnt = sum(1 for r in sorted_rows if r.get("active_trade"))
    mtf_ge50 = sum(1 for r in sorted_rows if r["mtf_score"] >= TMV_ENTRY_MIN_SCORE)
    mtf_le50 = sum(1 for r in sorted_rows if r["mtf_score"] <= -TMV_ENTRY_MIN_SCORE)

    n_sec = sum(1 for r in sorted_rows if r.get("category") == "SECTORAL")
    n_thm = sum(1 for r in sorted_rows if r.get("category") == "THEMATIC")
    n_brd = sum(1 for r in sorted_rows if r.get("category") == "BROAD")
    n_stk = sum(1 for r in sorted_rows if r.get("category") in ("STOCK_FNO", "CASH_EQUITY"))
    stk_cat_token = "cash_equity" if is_cash_mode else "stock_fno"
    stk_label = "Cash Equity" if is_cash_mode else "Stock F&O"
    stk_plural = "Cash Equities" if is_cash_mode else "F&O Stocks"

    # Complete Live Sectoral & Thematic Index Heatmap (ALL indices rendered, zero bearish truncation!)
    idx_heat_rows = [r for r in sorted_rows if r.get("category") in ("SECTORAL", "THEMATIC")]
    sec_cards = []
    sec_bull_cnt = 0
    sec_bear_cnt = 0
    if idx_heat_rows:
        for r in idx_heat_rows:
            avg_s = r["mtf_score"]
            if avg_s >= 35:
                cls = "sec-bull"
                sec_bull_cnt += 1
            elif avg_s <= -35:
                cls = "sec-bear"
                sec_bear_cnt += 1
            else:
                cls = "sec-neu"
            sym_esc = html.escape(r["symbol"])
            sym_js = r["symbol"].replace("\\", "\\\\").replace("'", "\\'")
            sec_cards.append(
                f"<button type='button' class='sec-card {cls}' onclick=\"quickSearch('{sym_js}')\" title='Click to filter {sym_esc}'>"
                f"<div class='sec-name'>{sym_esc}</div>"
                f"<div class='sec-val'>{avg_s:+.1f}</div>"
                f"<div class='sec-cnt'>{html.escape(r.get('category', 'INDEX'))} | {r['day_chg_pct']:+.2f}%</div>"
                f"</button>"
            )
    else:
        sec_buckets = {}
        for r in sorted_rows:
            sec_buckets.setdefault(r["sector"], []).append(r["mtf_score"])
        for sec, vals in sorted(sec_buckets.items(), key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True):
            avg_s = sum(vals) / len(vals)
            if avg_s >= 35:
                cls = "sec-bull"
                sec_bull_cnt += 1
            elif avg_s <= -35:
                cls = "sec-bear"
                sec_bear_cnt += 1
            else:
                cls = "sec-neu"
            sec_esc = html.escape(sec)
            sec_js = sec.replace("\\", "\\\\").replace("'", "\\'")
            sec_cards.append(
                f"<button type='button' class='sec-card {cls}' onclick=\"quickSearch('{sec_js}')\" title='Click to filter {sec_esc}'>"
                f"<div class='sec-name'>{sec_esc}</div>"
                f"<div class='sec-val'>{avg_s:+.1f}</div>"
                f"<div class='sec-cnt'>{len(vals)} scrips</div>"
                f"</button>"
            )

    def _cell_cls(v):
        return "c-bull" if v > 0 else ("c-bear" if v < 0 else "c-flat")

    def _tf_cls(v):
        if v >= 12: return "tf-s-bull"
        if v >= 6: return "tf-bull"
        if v <= -12: return "tf-s-bear"
        if v <= -6: return "tf-bear"
        return "tf-flat"

    def _mtf_cls(v):
        if v >= 75: return "m-hot-b"
        if v >= 50: return "m-bull"
        if v <= -75: return "m-hot-r"
        if v <= -50: return "m-bear"
        return "m-neu"

    def _oi_cls(q):
        if q == "LB": return "c-bull"
        if q == "SB": return "c-bear"
        if q in ("SC", "LU"): return "c-blue"
        return "c-flat"

    # Omit EIS from trailing matrix to eliminate duplicate Elder EIS column (EIS is already in summary block)
    matrix_specs = [spec for spec in INDICATOR_SPECS if spec[0] != "EIS"]
    vol_ind_keys = {"OBV_EMA", "VWAP", "VOL_FLOW"}

    # Build sortable table headers (track exact column index for JS sortTable)
    col_defs = [
        ("Symbol / Category", "str", "Live NSE scrip symbol, category & sector"),
        ("LTP", "num", "Latest Traded Price"),
        ("Day%", "num", "Intraday % change vs previous close"),
        ("MTF /100", "num", "Composite Multi-Timeframe TMV Score (-100 to +100)"),
        (f"Bull/Bear ({base_tf})", "num", f"Bullish vs Bearish indicator count on {base_tf} (15 on volume scrips, 12 on zero-volume spot indices)"),
    ]
    for tf in tfs:
        col_defs.append((tf, "num", f"Net TMV indicator score on {tf} timeframe"))
    col_defs.append((f"EIS ({base_tf})", "str", f"Elder Impulse System on {base_tf}: GREEN=Bullish, RED=Bearish, BLUE=Neutral/Transition"))
    col_defs.append((f"ADX / CHOP ({base_tf})", "num", f"ADX(14) trend strength (>=20 required for Prime/Overheated) & Choppiness Index (>57.5 = Chop) on {base_tf}"))
    if not is_cash_mode:
        col_defs.append(("OI / PCR", "str", "Futures Open Interest buildup quadrant (LB/SB/SC/LU) & Live Option Chain Put-Call Ratio"))
        col_defs.append(("IVP / IVR", "num", "1-Year Implied/Historical Volatility Percentile & Rank (0-100)"))
        col_defs.append(("RankDelta Strike (Live Exp)", "str", "Recommended Live Exchange Option Strike, Expiry (with Year), Lot Size & Signed Greeks"))
    col_defs.append(("Active Trade", "num", "Active causal Pati TMV trade direction, live R-multiple, Anchor & Stop-Loss"))
    col_defs.append(("TMV Signal", "str", "Final gated Asit Baran Pati TMV execution state"))
    for k, lbl, pillar, desc in matrix_specs:
        col_defs.append((f"{lbl}<span class='th-tf'>{base_tf}</span>", "num", f"[{base_tf} | {pillar}] {desc}"))

    th_html_parts = []
    for idx, (label, dtype, tip) in enumerate(col_defs):
        th_html_parts.append(
            f"<th data-col='{idx}' data-type='{dtype}' title='{html.escape(tip)}' onclick='sortTable({idx})'>"
            f"{label}<span class='sort-ico'></span></th>"
        )
    total_cols = len(col_defs)

    body_trs = []
    for r in sorted_rows:
        sr = r["strike_rec"]
        has_vol = bool(r.get("has_volume", True))
        act_cnt = int(r.get("active_ind_count", MAX_TF_RANK))

        tf_tds = "".join(
            f"<td class='{_tf_cls(r['tf_grid'][tf])}' data-sort='{r['tf_grid'][tf]}'>{r['tf_grid'][tf]:+d}</td>"
            for tf in tfs
        )
        ind_cells = []
        for k, _, _, _ in matrix_specs:
            if (not has_vol) and (k in vol_ind_keys):
                ind_cells.append("<td class='c-na' data-sort='0' title='No exchange volume on NSE spot index'>&mdash;</td>")
            else:
                iv = int(r["indicators"][k])
                txt = "+1" if iv > 0 else ("-1" if iv < 0 else "0")
                ind_cells.append(f"<td class='{_cell_cls(iv)}' data-sort='{iv}'>{txt}</td>")
        ind_tds = "".join(ind_cells)

        cats = _row_filter_tokens(r)
        cat_str = " ".join(cats)
        search_str = _build_dedup_search_text(r, is_cash_mode=is_cash_mode)

        eis_cls = "c-bull" if r["eis"] == "GREEN" else ("c-bear" if r["eis"] == "RED" else "c-blue")
        chg_v = float(r["day_chg_pct"])
        chg_cls = "c-bull" if chg_v > 0 else ("c-bear" if chg_v < 0 else "c-flat")

        at = r.get("active_trade")
        if at:
            dir_cls = "dir-bull" if at["direction"] == "BULL" else "dir-bear"
            r_cls = "r-pos" if at["r_mult"] >= 0 else "r-neg"
            at_sort = f"{at['r_mult']:.4f}"
            at_html = (
                f"<span class='{dir_cls}'>{html.escape(at['direction'])}</span> "
                f"<span class='{r_cls}'>{at['r_mult']:+.2f}R</span>"
                f"<span class='sub'>Anch {at['entry_px']:.2f} | SL {at['sl_px']:.2f}</span>"
            )
        else:
            at_sort = "-9999"
            at_html = "<span class='c-flat'>--</span>"

        fno_tds = ""
        if not is_cash_mode:
            pcr_s = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "--"
            lot_txt = f"Lot {sr['lot_size']} | " if sr.get("lot_size") else ""
            if sr.get("suppressed"):
                opt_sub = f"Suppressed ({r['state_code']}) | HV {sr['iv_pct']:.1f}%"
            elif r.get("has_fno", True):
                opt_sub = f"{lot_txt}{sr['moneyness']} | Δ{sr['delta']:+.2f} Γ{sr['gamma']:.4f} Θ{sr['theta']:.1f}"
            else:
                opt_sub = f"{sr['moneyness']} | HV {sr['iv_pct']:.1f}%"
            fno_tds = (
                f"<td class='{_oi_cls(r['oi_quad'])}' data-sort='{html.escape(r['oi_quad'])}'>{html.escape(r['oi_quad'])} / {pcr_s}</td>"
                f"<td data-sort='{r['ivp']:.2f}'>{r['ivp']:.0f} / {r['ivr']:.0f}</td>"
                f"<td class='opt-col' data-sort='{html.escape(sr['contract'].lower())}'>"
                f"<b>{html.escape(sr['contract'])}</b><span class='sub'>{html.escape(opt_sub)}</span></td>"
            )

        sub_meta = (
            f"{r.get('category', 'F&O')} · {r['sector']}"
            if r["sector"].lower() != r["symbol"].lower()
            else f"{r.get('category', 'INDEX')} · {r['sector']}"
        )
        net_br = r["bull_rank"] - r["bear_rank"]
        ap_html = ""
        if r.get("is_aplus"):
            ap_cls = "b-aplus-bull" if r.get("aplus_side") == "BULL" else "b-aplus-bear"
            ap_html = f"<span class='badge {ap_cls}' title='Passed all 9 A+ pillars (sent in email)'>★ {html.escape(r['aplus_label'])}</span> "
        sig_sort = ("0_" if r.get("is_aplus") else "1_") + r["badge"].lower()
        body_trs.append(
            f"<tr data-cat='{html.escape(cat_str)}' data-search='{html.escape(search_str)}'>"
            f"<td class='sym-col' data-sort='{html.escape(r['symbol'].lower())}'><b>{html.escape(r['symbol'])}</b><span class='sub'>{html.escape(sub_meta)}</span></td>"
            f"<td data-sort='{r['ltp']:.4f}'>{r['ltp']:.2f}</td>"
            f"<td class='{chg_cls}' data-sort='{chg_v:.4f}'>{chg_v:+.2f}%</td>"
            f"<td class='{_mtf_cls(r['mtf_score'])}' data-sort='{r['mtf_score']:.2f}'><b>{r['mtf_score']:+.1f}</b></td>"
            f"<td data-sort='{net_br}' title='{act_cnt} active indicators on {base_tf}'>{r['bull_rank']}/{r['bear_rank']}</td>"
            f"{tf_tds}"
            f"<td class='{eis_cls}' data-sort='{html.escape(r['eis'])}'>{html.escape(r['eis'])}</td>"
            f"<td data-sort='{r['adx']:.2f}'>{r['adx']:.1f} / {r['chop']:.1f}</td>"
            f"{fno_tds}"
            f"<td data-sort='{at_sort}'>{at_html}</td>"
            f"<td data-sort='{html.escape(sig_sort)}'>{ap_html}<span class='badge b-{html.escape(r['state_code'].lower())}'>{html.escape(r['badge'])}</span></td>"
            f"{ind_tds}"
            f"</tr>"
        )

    bt_html = f"<div class='bt-banner'>{html.escape(backtest_summary)}</div>" if backtest_summary else ""
    hdr_title = (
        "SYSTEM 5.0 — ASIT BARAN PATI SPIDER TMV 15-INDICATOR CASH EQUITY DASHBOARD"
        if is_cash_mode
        else "SYSTEM 5.0 — ASIT BARAN PATI SPIDER TMV 15-INDICATOR & RANKDELTA DASHBOARD"
    )
    hdr_tail = "Cash Equity Mode (F&O Columns Hidden)" if is_cash_mode else "Live Exchange Strikes, Expiries & Signed Greeks"
    search_ph = (
        "Search symbol, sector, signal, category..."
        if is_cash_mode
        else "Search symbol, sector, signal, category, strike..."
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>System 5.0 — Asit Baran Pati Spider TMV 15-Indicator Dashboard ({html.escape(mode)})</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:#0b111b; color:#e2e8f0; }}
  .wrap {{ max-width:100%; padding:16px 20px; }}
  .hdr {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:12px; margin-bottom:14px; }}
  .hdr h1 {{ margin:0; font-size:19px; letter-spacing:0.3px; color:#f8fafc; }}
  .hdr .meta {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:14px; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:8px; padding:10px 13px; }}
  .kpi .k-lbl {{ font-size:10.5px; text-transform:uppercase; color:#94a3b8; letter-spacing:0.4px; }}
  .kpi .k-val {{ font-size:18px; font-weight:700; margin-top:3px; }}
  .kpi .k-sub {{ font-size:10.5px; color:#64748b; margin-top:2px; }}
  .sec-panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:10px 12px; margin-bottom:14px; }}
  .sec-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:11.5px; color:#94a3b8; }}
  .sec-grid {{ display:flex; flex-wrap:wrap; gap:7px; max-height:178px; overflow-y:auto; padding-right:4px; }}
  .sec-grid.expanded {{ max-height:none; }}
  .sec-card {{ padding:7px 11px; border-radius:6px; min-width:136px; border:1px solid #1e293b; text-align:left; cursor:pointer; color:#e2e8f0; transition:filter 0.12s; }}
  .sec-card:hover {{ filter:brightness(1.22); }}
  .sec-bull {{ background:#064e3b77; border-color:#10b981; }}
  .sec-bear {{ background:#7f1d1d77; border-color:#ef4444; }}
  .sec-neu {{ background:#1e293b88; border-color:#334155; }}
  .sec-name {{ font-size:10px; font-weight:600; color:#e2e8f0; }}
  .sec-val {{ font-size:14px; font-weight:700; margin:1px 0; }}
  .sec-cnt {{ font-size:9.5px; color:#94a3b8; }}
  .bt-banner {{ background:#0f2942; border:1px solid #38bdf8; color:#e0f2fe; padding:9px 13px; border-radius:6px; font-size:12px; margin-bottom:12px; font-family:monospace; }}
  .controls {{ display:flex; gap:7px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }}
  .btn {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; padding:6px 11px; border-radius:6px; cursor:pointer; font-size:11.5px; font-weight:600; }}
  .btn.active, .btn:hover {{ background:#2563eb; border-color:#3b82f6; color:#fff; }}
  .btn-sm {{ padding:4px 9px; font-size:11px; }}
  input.search {{ background:#0f172a; border:1px solid #334155; color:#f8fafc; padding:6px 10px; border-radius:6px; font-size:12px; width:265px; }}
  .row-count {{ margin-left:auto; font-size:12px; color:#94a3b8; font-weight:600; }}
  .tbl-wrap {{ max-height:74vh; overflow:auto; border:1px solid #1e293b; border-radius:8px; position:relative; }}
  table {{ border-collapse:separate; border-spacing:0; width:100%; font-size:11.5px; white-space:nowrap; }}
  thead th {{ background:#111827; color:#94a3b8; font-weight:600; padding:8px 7px; border-bottom:1px solid #334155; position:sticky; top:0; z-index:4; text-align:center; cursor:pointer; user-select:none; }}
  thead th:hover {{ color:#f8fafc; background:#1e293b; }}
  thead th .th-tf {{ display:block; font-size:9px; color:#64748b; font-weight:500; }}
  thead th .sort-ico {{ margin-left:3px; font-size:9px; color:#38bdf8; }}
  td {{ padding:6px 7px; border-bottom:1px solid #1e293b; text-align:center; background:#0b111b; }}
  th:first-child, td:first-child {{ position:sticky; left:0; z-index:3; background:#0f172a; box-shadow:2px 0 6px rgba(0,0,0,0.45); }}
  thead th:first-child {{ z-index:6; background:#111827; }}
  tbody tr:hover td {{ filter:brightness(1.24); box-shadow:inset 0 1px 0 #38bdf866, inset 0 -1px 0 #38bdf866; }}
  tbody tr:hover td:first-child {{ background:#1e293b; }}
  .sym-col, .opt-col {{ text-align:left; }}
  .sub {{ display:block; font-size:10px; color:#94a3b8; font-weight:400; }}
  .c-bull {{ color:#34d399; background:#064e3b55; font-weight:600; }}
  .c-bear {{ color:#f87171; background:#7f1d1d55; font-weight:600; }}
  .c-blue {{ color:#60a5fa; background:#1e3a8a55; font-weight:600; }}
  .c-flat {{ color:#94a3b8; background:#0f172a; }}
  .c-na {{ color:#475569; background:#0b111b; font-style:italic; }}
  .dir-bull {{ color:#34d399; font-weight:700; }}
  .dir-bear {{ color:#f87171; font-weight:700; }}
  .r-pos {{ color:#6ee7b7; font-weight:600; }}
  .r-neg {{ color:#fca5a5; font-weight:600; }}
  .tf-s-bull {{ background:#059669; color:#fff; font-weight:700; }}
  .tf-bull {{ background:#065f46; color:#a7f3d0; font-weight:600; }}
  .tf-s-bear {{ background:#dc2626; color:#fff; font-weight:700; }}
  .tf-bear {{ background:#7f1d1d; color:#fecaca; font-weight:600; }}
  .tf-flat {{ color:#94a3b8; background:#0f172a; }}
  .m-bull {{ background:#065f46; color:#6ee7b7; }}
  .m-bear {{ background:#7f1d1d; color:#fca5a5; }}
  .m-hot-b {{ background:#047857; color:#fef08a; box-shadow:inset 0 0 0 1px #facc15; }}
  .m-hot-r {{ background:#991b1b; color:#fed7aa; box-shadow:inset 0 0 0 1px #fb923c; }}
  .m-neu {{ color:#94a3b8; background:#0f172a; }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:4px; font-size:10px; font-weight:700; border:1px solid transparent; }}
  .b-aplus-bull {{ background:linear-gradient(135deg,#047857,#065f46); color:#fef08a; border-color:#facc15; box-shadow:0 0 8px rgba(250,204,21,0.35); }}
  .b-aplus-bear {{ background:linear-gradient(135deg,#b91c1c,#7f1d1d); color:#fef08a; border-color:#facc15; box-shadow:0 0 8px rgba(250,204,21,0.35); }}
  .btn-aplus {{ background:#422006; color:#fef08a; border-color:#eab308; }}
  .btn-aplus.active, .btn-aplus:hover {{ background:#ca8a04; color:#0b111b; border-color:#facc15; }}
  .b-super_bull {{ background:#059669; color:#ecfdf5; border-color:#34d399; }}
  .b-prime_bull {{ background:#065f46; color:#6ee7b7; border-color:#10b98166; }}
  .b-super_bear {{ background:#dc2626; color:#fef2f2; border-color:#f87171; }}
  .b-prime_bear {{ background:#7f1d1d; color:#fca5a5; border-color:#ef444466; }}
  .b-overheated_bull {{ background:#065f46; color:#fde047; border-color:#eab308; }}
  .b-overheated_bear {{ background:#7f1d1d; color:#fdba74; border-color:#f97316; }}
  .b-watch_bull {{ background:#134e4a; color:#5eead4; border-color:#14b8a666; }}
  .b-watch_bear {{ background:#4c0519; color:#fda4af; border-color:#f43f5e66; }}
  .b-pullback {{ background:#312e81; color:#c7d2fe; border-color:#6366f188; }}
  .b-wait {{ background:#1e293b; color:#cbd5e1; border-color:#475569; }}
  .b-neutral {{ background:#172554; color:#93c5fd; border-color:#3b82f666; }}
  .b-chop {{ background:#292524; color:#a8a29e; border-color:#57534e; }}
  .empty-msg {{ text-align:center; padding:24px; color:#94a3b8; font-size:13px; background:#0f172a; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>{html.escape(hdr_title)}</h1>
      <div class="meta">Mode: {html.escape(mode)} | Snapshot: {html.escape(ts_str)} IST | Base TF: {html.escape(base_tf)} | 100% Live NSE Universe: {n_brd} Broad, {n_sec} Sectoral, {n_thm} Thematic, {n_stk} {stk_plural} | {hdr_tail}</div>
    </div>
  </div>
  {bt_html}
  <div class="kpi-row">
    <div class="kpi" style="border-color:#ca8a04;">
      <div class="k-lbl" style="color:#facc15;">★ A+ Setups (Email Body)</div>
      <div class="k-val" style="color:#fef08a">{ap_b_short}: {aplus_bull} / {ap_s_short}: {aplus_bear}</div>
      <div class="k-sub">{aplus_total} passed all 9 A+ pillars</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Market Breadth</div>
      <div class="k-val" style="color:#38bdf8">{adv} Adv / {dec} Dec / {flat} Flat</div>
      <div class="k-sub">{len(sorted_rows)} total scrips evaluated</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Prime Bull (Actionable)</div>
      <div class="k-val" style="color:#34d399">{prime_bull}</div>
      <div class="k-sub">Total MTF &gt;= +50: {mtf_ge50}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Prime Bear (Actionable)</div>
      <div class="k-val" style="color:#f87171">{prime_bear}</div>
      <div class="k-sub">Total MTF &lt;= -50: {mtf_le50}</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Overheated (Book)</div>
      <div class="k-val" style="color:#fbbf24">{overheated}</div>
      <div class="k-sub">|MTF| &gt;= 75 &amp; ADX &gt;= 20</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Watch / Chop</div>
      <div class="k-val" style="color:#93c5fd">{watch_cnt} / {chop_cnt}</div>
      <div class="k-sub">Watch/Pullback vs Chop/Neutral</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Live Indices</div>
      <div class="k-val">{n_brd} Broad / {n_sec} Sect / {n_thm} Them</div>
      <div class="k-sub">{n_brd + n_sec + n_thm} live NSE indices</div>
    </div>
    <div class="kpi">
      <div class="k-lbl">Live {stk_plural}</div>
      <div class="k-val">{n_stk} Scrips</div>
      <div class="k-sub">Active open trades: {live_cnt}</div>
    </div>
  </div>
  <div class="sec-panel">
    <div class="sec-hdr">
      <span><b>Live Sectoral &amp; Thematic Index Heatmap</b> ({len(sec_cards)} indices &mdash; {sec_bull_cnt} Bull &ge;+35 / {sec_bear_cnt} Bear &le;-35)</span>
      <button type="button" class="btn btn-sm" id="secToggle" onclick="toggleSecGrid()">Expand All ({len(sec_cards)})</button>
    </div>
    <div class="sec-grid" id="secGrid">{"".join(sec_cards)}</div>
  </div>
  <div class="controls">
    <button type="button" class="btn active" onclick="filt('all',this)">All ({len(sorted_rows)})</button>
    <button type="button" class="btn btn-aplus" onclick="filt('aplus',this)">★ A+ Setups ({aplus_total})</button>
    <button type="button" class="btn" onclick="filt('bull',this)">Prime Bull ({prime_bull})</button>
    <button type="button" class="btn" onclick="filt('bear',this)">Prime Bear ({prime_bear})</button>
    <button type="button" class="btn" onclick="filt('hot',this)">Overheated ({overheated})</button>
    <button type="button" class="btn" onclick="filt('watch',this)">Watch / Mild ({watch_cnt})</button>
    <button type="button" class="btn" onclick="filt('chop',this)">Chop / Neutral ({chop_cnt})</button>
    <button type="button" class="btn" onclick="filt('sectoral',this)">Sectoral ({n_sec})</button>
    <button type="button" class="btn" onclick="filt('thematic',this)">Thematic ({n_thm})</button>
    <button type="button" class="btn" onclick="filt('broad',this)">Broad Index ({n_brd})</button>
    <button type="button" class="btn" onclick="filt('{stk_cat_token}',this)">{stk_label} ({n_stk})</button>
    <button type="button" class="btn" onclick="filt('live',this)">Active Trades ({live_cnt})</button>
    <input class="search" id="q" placeholder="{html.escape(search_ph)}" oninput="applySearch()"/>
    <button type="button" class="btn btn-sm" onclick="resetFilters()">Reset</button>
    <span class="row-count" id="rowCount">Showing {len(sorted_rows)} of {len(sorted_rows)} scrips</span>
  </div>
  <div class="tbl-wrap">
    <table id="tbl">
      <thead>
        <tr>{"".join(th_html_parts)}</tr>
      </thead>
      <tbody>
        {"".join(body_trs)}
        <tr id="emptyRow" style="display:none;"><td colspan="{total_cols}" class="empty-msg">No matching scrips found for current filter / search.</td></tr>
      </tbody>
    </table>
  </div>
</div>
<script>
let curCat='all';
let sortState={{col:-1,asc:false}};
function filt(c,el){{
  curCat=c;
  document.querySelectorAll('.controls .btn').forEach(b=>b.classList.remove('active'));
  if(el) el.classList.add('active');
  applySearch();
}}
function quickSearch(txt){{
  const inp=document.getElementById('q');
  inp.value=(inp.value.trim().toLowerCase()===txt.toLowerCase())?'':txt;
  curCat='all';
  document.querySelectorAll('.controls .btn').forEach((b,i)=>b.classList.toggle('active',i===0));
  applySearch();
}}
function resetFilters(){{
  document.getElementById('q').value='';
  curCat='all';
  document.querySelectorAll('.controls .btn').forEach((b,i)=>b.classList.toggle('active',i===0));
  applySearch();
}}
function toggleSecGrid(){{
  const g=document.getElementById('secGrid');
  const btn=document.getElementById('secToggle');
  const exp=g.classList.toggle('expanded');
  btn.textContent=exp?'Compact View':'Expand All ({len(sec_cards)})';
}}
function applySearch(){{
  const q=(document.getElementById('q').value||'').trim().toLowerCase();
  const terms=q?q.split(/\\s+/):[];
  const rows=document.querySelectorAll('#tbl tbody tr[data-cat]');
  let shown=0;
  rows.forEach(tr=>{{
    const cats=(tr.dataset.cat||'').split(' ');
    const okC=(curCat==='all')||cats.includes(curCat);
    const hay=tr.dataset.search||'';
    const okQ=terms.every(t=>hay.includes(t));
    const vis=okC&&okQ;
    tr.style.display=vis?'':'none';
    if(vis) shown++;
  }});
  document.getElementById('rowCount').textContent='Showing '+shown+' of '+rows.length+' scrips';
  const er=document.getElementById('emptyRow');
  if(er) er.style.display=(shown===0)?'':'none';
}}
function sortTable(colIdx){{
  const tbl=document.getElementById('tbl');
  const tbody=tbl.tBodies[0];
  const ths=tbl.tHead.rows[0].cells;
  const dtype=ths[colIdx].dataset.type||'str';
  const asc=(sortState.col===colIdx)?!sortState.asc:(dtype==='str');
  sortState={{col:colIdx,asc:asc}};
  Array.from(ths).forEach((th,i)=>{{
    const ico=th.querySelector('.sort-ico');
    if(ico) ico.textContent=(i===colIdx)?(asc?'▲':'▼'):'';
  }});
  const rows=Array.from(tbody.querySelectorAll('tr[data-cat]'));
  rows.sort((a,b)=>{{
    const av=a.cells[colIdx]?.dataset.sort ?? a.cells[colIdx]?.textContent.trim() ?? '';
    const bv=b.cells[colIdx]?.dataset.sort ?? b.cells[colIdx]?.textContent.trim() ?? '';
    if(dtype==='num'){{
      const na=parseFloat(av), nb=parseFloat(bv);
      const va=isNaN(na)?-1e15:na, vb=isNaN(nb)?-1e15:nb;
      return asc?(va-vb):(vb-va);
    }}
    return asc?av.localeCompare(bv):bv.localeCompare(av);
  }});
  const emptyRow=document.getElementById('emptyRow');
  rows.forEach(r=>tbody.insertBefore(r,emptyRow));
}}
</script>
</body>
</html>"""
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(doc)
    return doc


def _collect_aplus_email_events(rows, side):
    """
    Collect all rows that became A+ eligible on `side` ('BULL' or 'BEAR') during the session,
    returning list of (row, hist_dict) sorted: ACTIVE first -> IN_TREND second -> INSTANT_SKIP third.
    """
    out = []
    for r in rows:
        h = (r.get("aplus_history") or {}).get(side)
        if h:
            out.append((r, h))
        elif r.get("is_aplus") and r.get("aplus_side") == side:
            # Backwards-compatible fallback if a row was enriched without aplus_history
            ts_raw = str(r.get("timestamp") or "")
            t_lbl = ts_raw[11:16] if len(ts_raw) >= 16 else (ts_raw or "NOW")
            sl_fb, t1_fb, t2_fb, _ = _compute_aplus_trade_plan(
                float(r.get("ltp") or 0.0), float(r.get("atr") or 0.0), side, "STOCK_FNO"
            )
            out.append((r, {
                "side": side,
                "label": r.get("aplus_label") or ("A+ BUY CE" if side == "BULL" else "A+ BUY PE"),
                "status": "ACTIVE",
                "first_eligible_at": t_lbl,
                "eligible_at": t_lbl,
                "eligible_px": float(r.get("ltp") or 0.0),
                "eligible_mtf": float(r.get("mtf_score") or 0.0),
                "skip_at": "",
                "skip_px": 0.0,
                "skip_mtf": 0.0,
                "skip_reason": "",
                "trend_tag": "",
                "trend_note": "",
                "move_pct": 0.0,
                "move_r": 0.0,
                "score": float(r.get("aplus_score") or 0.0),
                "sector_ref": r.get("aplus_sector_ref") or "",
                "spot_sl": float(r.get("aplus_sl") or sl_fb),
                "target_1": t1_fb,
                "target_2": t2_fb,
                "strike_rec": r.get("strike_rec"),
            }))
    rank_map = {"ACTIVE": 0, "IN_TREND": 1, "INSTANT_SKIP": 2}
    out.sort(key=lambda x: (rank_map.get(x[1]["status"], 3), -x[1]["score"], -abs(x[0]["mtf_score"])))
    return out


def _should_send_system5_email(aplus_bull_events, aplus_bear_events):
    """Zero-Empty-Email Guard: NEVER send an email when 0 session A+ setups exist."""
    return (len(aplus_bull_events) + len(aplus_bear_events)) > 0


def _fmt_status_summary(n_act, n_trd, n_skp):
    parts = [f"{n_act} Active"]
    if n_trd:
        parts.append(f"{n_trd} In-Trend")
    if n_skp:
        parts.append(f"{n_skp} Skip")
    return " | ".join(parts)


def build_aplus_email_html(rows, aplus_bulls, aplus_bears, mode, snapshot_label=""):
    """
    Build a crisp, action-only HTML Email Body containing STRICTLY A+ BUY CE / A+ BUY PE
    (or A+ BUY CASH / A+ SELL CASH in CASH_EQUITY mode) with a 3-Tier Actionable Timeline:
      1. ★ ACTIVE — ENTER NOW      : Fresh entry right now with Option Strike, Spot SL, T1 & T2
      2. 🔥 IN TREND — TRAIL / BOOK : Triggered earlier & still running in profit (do NOT chase fresh)
      3. ⛔ INSTANT SKIP @ HH:MM   : Triggered earlier & hit a TRUE structural invalidation (Skip/Exit)
    The complete all-rows Spider TMV dashboard is attached separately as System5_Spider_{mode}.html.
    """
    is_cash_mode = (mode == "CASH_EQUITY")
    is_swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    tz_sfx = "" if is_swing_mode else " IST"
    bull_title = "A+ BUY CASH (LONG)" if is_cash_mode else "A+ BUY CE (BULLISH)"
    bear_title = "A+ SELL CASH (SHORT)" if is_cash_mode else "A+ BUY PE (BEARISH)"
    snap_txt = snapshot_label or (rows[0]["timestamp"] + " IST" if rows else "")
    adv = sum(1 for r in rows if float(r.get("day_chg_pct", 0.0)) > 0)
    dec = sum(1 for r in rows if float(r.get("day_chg_pct", 0.0)) < 0)
    flat = sum(1 for r in rows if float(r.get("day_chg_pct", 0.0)) == 0)
    prime_cnt = sum(1 for r in rows if r.get("state_code") in ("PRIME_BULL", "SUPER_BULL", "PRIME_BEAR", "SUPER_BEAR"))
    hot_cnt = sum(1 for r in rows if r.get("state_code") in ("OVERHEATED_BULL", "OVERHEATED_BEAR"))
    nifty_row = next((r for r in rows if str(r.get("symbol") or "").upper() in ("NIFTY", "NIFTY 50")), None)
    nifty_txt = (
        f"NIFTY 50: {nifty_row['ltp']:.2f} ({nifty_row['day_chg_pct']:+.2f}%) | MTF {nifty_row['mtf_score']:+.1f} | {nifty_row['badge']}"
        if nifty_row
        else ""
    )

    def _normalize_events(items, side):
        norm = []
        for it in (items or []):
            if isinstance(it, tuple) and len(it) == 2:
                norm.append(it)
            else:
                r = it
                h = (r.get("aplus_history") or {}).get(side)
                if h:
                    norm.append((r, h))
                else:
                    ts_raw = str(r.get("timestamp") or "")
                    t_lbl = ts_raw[11:16] if len(ts_raw) >= 16 else (ts_raw or "NOW")
                    sl_fb, t1_fb, t2_fb, _ = _compute_aplus_trade_plan(
                        float(r.get("ltp") or 0.0), float(r.get("atr") or 0.0), side, mode
                    )
                    norm.append((r, {
                        "side": side,
                        "label": r.get("aplus_label") or ("A+ BUY CE" if side == "BULL" else "A+ BUY PE"),
                        "status": "ACTIVE",
                        "first_eligible_at": t_lbl,
                        "eligible_at": t_lbl,
                        "eligible_px": float(r.get("ltp") or 0.0),
                        "eligible_mtf": float(r.get("mtf_score") or 0.0),
                        "skip_at": "",
                        "skip_px": 0.0,
                        "skip_mtf": 0.0,
                        "skip_reason": "",
                        "trend_tag": "",
                        "trend_note": "",
                        "move_pct": 0.0,
                        "move_r": 0.0,
                        "score": float(r.get("aplus_score") or 0.0),
                        "sector_ref": r.get("aplus_sector_ref") or "",
                        "spot_sl": float(r.get("aplus_sl") or sl_fb),
                        "target_1": t1_fb,
                        "target_2": t2_fb,
                        "strike_rec": r.get("strike_rec"),
                    }))
        return norm

    bull_evts = _normalize_events(aplus_bulls, "BULL")
    bear_evts = _normalize_events(aplus_bears, "BEAR")
    act_bull = sum(1 for _, h in bull_evts if h["status"] == "ACTIVE")
    trd_bull = sum(1 for _, h in bull_evts if h["status"] == "IN_TREND")
    skp_bull = sum(1 for _, h in bull_evts if h["status"] == "INSTANT_SKIP")
    act_bear = sum(1 for _, h in bear_evts if h["status"] == "ACTIVE")
    trd_bear = sum(1 for _, h in bear_evts if h["status"] == "IN_TREND")
    skp_bear = sum(1 for _, h in bear_evts if h["status"] == "INSTANT_SKIP")

    def _render_section(title, events, accent_hex, bg_hex):
        if not events:
            return ""
        n_act = sum(1 for _, h in events if h["status"] == "ACTIVE")
        n_trd = sum(1 for _, h in events if h["status"] == "IN_TREND")
        n_skp = sum(1 for _, h in events if h["status"] == "INSTANT_SKIP")
        hdr_cnt = _fmt_status_summary(n_act, n_trd, n_skp)
        tfs = list(events[0][0]["tf_grid"].keys())
        tf_hdr = "/".join(tfs)
        opt_ths = (
            ""
            if is_cash_mode
            else "<th style='padding:8px;text-align:center;border-bottom:1px solid #334155;white-space:nowrap;'>Sess OI / PCR / IVP</th>"
                 "<th style='padding:8px;text-align:left;border-bottom:1px solid #334155;'>RankDelta Strike (Live Exp)</th>"
        )
        trs = []
        for r, h in events:
            st = h["status"]
            is_act = (st == "ACTIVE")
            is_trd = (st == "IN_TREND")
            row_bg = "#0f172a" if is_act else ("#0c1a2a" if is_trd else "#111827")
            row_op = "" if (is_act or is_trd) else "opacity:0.78;"
            sym_color = "#fef08a" if is_act else ("#38bdf8" if is_trd else "#cbd5e1")
            sym_ico = "★" if is_act else ("🔥" if is_trd else "⛔")
            sr = (h.get("strike_rec") or r["strike_rec"]) if not is_cash_mode else None
            tf_str = "/".join(f"{r['tf_grid'][tf]:+d}" for tf in tfs)
            sec_ref = h.get("sector_ref") or r.get("aplus_sector_ref") or ""
            sec_sub = f"{r['sector']}" + (f" · {sec_ref}" if sec_ref else "")

            # A+ Eligible Since cell
            first_note = (
                f" (1st: {h['first_eligible_at']}{tz_sfx})"
                if h.get("first_eligible_at") and h["first_eligible_at"] != h["eligible_at"]
                else ""
            )
            elig_cell = (
                f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                f"<div style='font-weight:700;color:#38bdf8;'>{html.escape(h['eligible_at'])}{tz_sfx}</div>"
                f"<div style='font-size:11px;color:#94a3b8;'>@ {h['eligible_px']:.2f} (MTF {h['eligible_mtf']:+.1f}){html.escape(first_note)}</div>"
                f"</td>"
            )

            # Action / Status / Instant Skip cell
            mv_pct = float(h.get("move_pct") or 0.0)
            mv_r = float(h.get("move_r") or 0.0)
            mv_color = "#34d399" if mv_pct >= 0 else "#f87171"
            if is_act:
                status_cell = (
                    f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;'>"
                    f"<span style='display:inline-block;padding:2px 8px;border-radius:4px;background:{bg_hex};color:#fef08a;border:1px solid {accent_hex};font-weight:700;font-size:11px;white-space:nowrap;'>★ ACTIVE &mdash; ENTER NOW</span>"
                    f"<div style='font-size:11px;color:#86efac;margin-top:3px;'>Fresh A+ entry &middot; All 9 pillars intact</div>"
                    f"</td>"
                )
            elif is_trd:
                t_tag = html.escape(h.get("trend_tag") or "IN TREND — TRAIL / BOOK")
                t_note = html.escape(h.get("trend_note") or "Trend intact — trail SL / book profits")
                status_cell = (
                    f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;'>"
                    f"<span style='display:inline-block;padding:2px 8px;border-radius:4px;background:#0c4a6e;color:#7dd3fc;border:1px solid #38bdf8;font-weight:700;font-size:11px;white-space:nowrap;'>🔥 {t_tag}</span>"
                    f"<div style='font-size:11px;color:#bae6fd;margin-top:3px;'>{t_note}</div>"
                    f"</td>"
                )
            else:
                reason_txt = html.escape(h.get("skip_reason") or "Structure invalidated")
                status_cell = (
                    f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;'>"
                    f"<span style='display:inline-block;padding:2px 8px;border-radius:4px;background:#451a03;color:#fbbf24;border:1px solid #f59e0b;font-weight:700;font-size:11px;white-space:nowrap;'>⛔ INSTANT SKIP @ {html.escape(h['skip_at'])}{tz_sfx}</span>"
                    f"<div style='font-size:11px;color:#fca5a5;margin-top:3px;'>@ {h['skip_px']:.2f} &middot; {reason_txt}</div>"
                    f"</td>"
                )

            if is_cash_mode:
                opt_tds = ""
            else:
                pcr_s = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "--"
                s_oi = r.get("sess_oi_quad") or r.get("oi_quad") or "NA"
                lot_s = f"Lot {sr['lot_size']} | " if sr and sr.get("lot_size") else ""
                opt_sub = (
                    f"{lot_s}{sr['moneyness']} | Δ{sr['delta']:+.2f} Γ{sr['gamma']:.4f} Θ{sr['theta']:.1f}"
                    if sr and not sr.get("suppressed")
                    else "Skip — Do Not Enter Fresh"
                )
                stk_lbl = sr["contract"] if sr else "--"
                stk_note = (
                    ""
                    if is_act
                    else (" <span style='color:#38bdf8;font-size:10px;'>(from Eligible)</span>" if is_trd else " <span style='color:#fbbf24;font-size:10px;'>(Skipped)</span>")
                )
                opt_tds = (
                    f"<td style='padding:8px;text-align:center;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                    f"<div style='font-weight:700;color:{accent_hex if (is_act or is_trd) else '#94a3b8'};'>{html.escape(s_oi)} / {pcr_s}</div>"
                    f"<div style='font-size:11px;color:#94a3b8;'>IVP {r['ivp']:.0f}</div></td>"
                    f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;'>"
                    f"<div style='font-weight:700;color:{'#f8fafc' if (is_act or is_trd) else '#94a3b8'};'>{html.escape(stk_lbl)}{stk_note}</div>"
                    f"<div style='font-size:11px;color:#94a3b8;'>{html.escape(opt_sub)}</div></td>"
                )

            eis_c = "#34d399" if r["eis"] == "GREEN" else ("#f87171" if r["eis"] == "RED" else "#60a5fa")
            t1_v = float(h.get("target_1") or 0.0)
            t2_v = float(h.get("target_2") or 0.0)
            plan_cell = (
                f"<td style='padding:8px;text-align:right;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                f"<div style='color:#fbbf24;font-weight:700;'>SL {h['spot_sl']:.2f}</div>"
                f"<div style='font-size:11px;color:#86efac;'>T1 {t1_v:.2f} &middot; T2 {t2_v:.2f}</div>"
                f"</td>"
            )

            trs.append(
                f"<tr style='background:{row_bg};{row_op}'>"
                f"<td style='padding:8px;text-align:left;border-bottom:1px solid #1e293b;'>"
                f"<div style='font-weight:700;color:{sym_color};font-size:13px;white-space:nowrap;'>{sym_ico} {html.escape(r['symbol'])}</div>"
                f"<div style='font-size:11px;color:#94a3b8;'>{html.escape(sec_sub)}</div></td>"
                f"{elig_cell}"
                f"{status_cell}"
                f"<td style='padding:8px;text-align:right;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                f"<div style='font-weight:700;color:#f8fafc;'>{r['ltp']:.2f} <span style='font-size:11px;color:#94a3b8;'>({r['day_chg_pct']:+.2f}%)</span></div>"
                f"<div style='font-size:11px;font-weight:700;color:{mv_color};'>Since Elig: {mv_pct:+.2f}% ({mv_r:+.1f}R)</div></td>"
                f"<td style='padding:8px;text-align:center;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                f"<div style='font-weight:700;color:{accent_hex if (is_act or is_trd) else '#94a3b8'};'>{r['mtf_score']:+.1f}</div>"
                f"<div style='font-family:monospace;font-size:10.5px;color:#cbd5e1;'>{tf_str}</div></td>"
                f"<td style='padding:8px;text-align:center;border-bottom:1px solid #1e293b;white-space:nowrap;'>"
                f"<div style='font-weight:700;color:{eis_c};'>{html.escape(r['eis'])}</div>"
                f"<div style='font-size:11px;color:#cbd5e1;'>ADX {r['adx']:.0f} / CH {r['chop']:.0f}</div></td>"
                f"{opt_tds}"
                f"{plan_cell}"
                f"</tr>"
            )
        return f"""
        <div style="margin-top:16px;border:1px solid {accent_hex};border-radius:8px;overflow:hidden;">
          <div style="background:{bg_hex};padding:10px 14px;font-weight:700;font-size:14px;color:#fef08a;letter-spacing:0.3px;">
            ★ {html.escape(title)} &mdash; {html.escape(hdr_cnt)}
          </div>
          <table style="width:100%;border-collapse:collapse;font-size:12px;color:#e2e8f0;background:#0b111b;">
            <thead>
              <tr style="background:#111827;color:#94a3b8;font-size:11px;text-transform:uppercase;">
                <th style="padding:8px;text-align:left;border-bottom:1px solid #334155;">Symbol / Sector</th>
                <th style="padding:8px;text-align:left;border-bottom:1px solid #334155;white-space:nowrap;">A+ Eligible Since</th>
                <th style="padding:8px;text-align:left;border-bottom:1px solid #334155;">Action / Status</th>
                <th style="padding:8px;text-align:right;border-bottom:1px solid #334155;white-space:nowrap;">Now LTP / Move</th>
                <th style="padding:8px;text-align:center;border-bottom:1px solid #334155;white-space:nowrap;">MTF &amp; TFs ({html.escape(tf_hdr)})</th>
                <th style="padding:8px;text-align:center;border-bottom:1px solid #334155;white-space:nowrap;">EIS / ADX / CHOP</th>
                {opt_ths}
                <th style="padding:8px;text-align:right;border-bottom:1px solid #334155;white-space:nowrap;">Trade Plan (Spot)</th>
              </tr>
            </thead>
            <tbody>{"".join(trs)}</tbody>
          </table>
        </div>"""

    bull_sec = _render_section(bull_title, bull_evts, "#34d399", "#064e3b")
    bear_sec = _render_section(bear_title, bear_evts, "#f87171", "#7f1d1d")

    if not (bull_evts or bear_evts):
        body_core = f"""
        <div style="margin-top:16px;padding:18px;border:1px solid #334155;border-radius:8px;background:#0f172a;text-align:center;">
          <div style="font-size:15px;font-weight:700;color:#fbbf24;">NO A+ SETUPS IN THIS SESSION &mdash; STAY CASH</div>
          <div style="font-size:12.5px;color:#94a3b8;margin-top:6px;">
            0 scrips qualified across all 9 A+ pillars (MTF &plusmn;50..&plusmn;75, All TFs aligned, non-opposing EIS, ADX 20-55, CHOP &le;52, Fresh Day%,
            {"OBV/VWAP/ST3x/Alligator" if is_cash_mode else "Session OI LB/SB, PCR &amp; IVP &le;78"}, Breadth &amp; Sector Sync).<br/>
            Filtered out {prime_cnt} raw Prime and {hot_cnt} Overheated rows to protect against reversals.
          </div>
        </div>"""
    else:
        body_core = bull_sec + bear_sec

    b_stat = _fmt_status_summary(act_bull, trd_bull, skp_bull)
    s_stat = _fmt_status_summary(act_bear, trd_bear, skp_bear)
    nifty_bar = f"<div style='margin-top:6px;font-size:12px;color:#93c5fd;'>{html.escape(nifty_txt)}</div>" if nifty_txt else ""
    how_to_bar = """
    <div style="margin-top:10px;padding:10px 12px;background:#0f172a;border:1px solid #1e293b;border-radius:8px;font-size:11.5px;color:#cbd5e1;line-height:1.5;">
      <b style="color:#fef08a;">HOW TO TRADE THIS EMAIL:</b>
      <span style="color:#86efac;font-weight:700;">★ ACTIVE &mdash; ENTER NOW</span> = Enter fresh immediately using listed Strike, Spot SL &amp; T1/T2. &nbsp;|&nbsp;
      <span style="color:#7dd3fc;font-weight:700;">🔥 IN TREND / OVERHEATED</span> = Triggered earlier &amp; running in profit; <b>trail SL or book at T1/T2</b> (do NOT chase fresh late). &nbsp;|&nbsp;
      <span style="color:#fbbf24;font-weight:700;">⛔ INSTANT SKIP</span> = Hit true invalidation (SL/MTF/EIS/Sector reversed); <b>skip fresh entry / exit</b>.
    </div>"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"/><title>System 5.0 A+ Alerts ({html.escape(mode)})</title></head>
<body style="margin:0;padding:16px;background:#0b111b;color:#e2e8f0;font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;">
  <div style="max-width:1240px;margin:0 auto;">
    <div style="background:#111827;border:1px solid #ca8a04;border-radius:10px;padding:16px 18px;">
      <div style="font-size:17px;font-weight:700;color:#fef08a;">★ SYSTEM 5.0 &mdash; A+ HIGH-CONVICTION ALERTS &amp; TIMELINE [{html.escape(mode)}]</div>
      <div style="font-size:12px;color:#cbd5e1;margin-top:4px;">
        Snapshot: <b>{html.escape(snap_txt)}</b> | Scanned: <b>{len(rows)}</b> live NSE scrips |
        Breadth: <b style="color:#34d399;">{adv} Adv</b> / <b style="color:#f87171;">{dec} Dec</b> / {flat} Flat |
        <b>{html.escape(bull_title)}: {b_stat}</b> | <b>{html.escape(bear_title)}: {s_stat}</b>
      </div>
      {nifty_bar}
    </div>
    {how_to_bar}
    {body_core}
    <div style="margin-top:14px;font-size:11.5px;color:#94a3b8;padding:10px 12px;background:#111827;border:1px solid #1e293b;border-radius:6px;">
      <b>Full Universe Dashboard Attached:</b> Open the attached <code>System5_Spider_{html.escape(mode)}.html</code> to inspect all {len(rows)} live NSE scrips, Sectoral/Thematic Heatmap, Watchlists, and Overheated profit-booking alerts.
    </div>
  </div>
</body>
</html>"""


def send_spider_email(rows, mode, html_doc, always_send=False, all_window_content=False, snapshot_label=""):
    """
    Send STRICTLY A+ BUY CE / A+ BUY PE (or A+ BUY CASH / A+ SELL CASH in CASH_EQUITY mode)
    in the email body — including exact A+ Eligible Since, ACTIVE / IN_TREND / INSTANT_SKIP
    action status, and executable Spot SL / T1 / T2 trade plans — while attaching the COMPLETE
    all-rows Spider TMV HTML dashboard (unchanged).
    Supports both STARTTLS port 587 and SSL port 465 with automatic failover.
    """
    if rows and "aplus_history" not in rows[0]:
        enrich_rows_with_aplus(rows, mode)

    is_cash_mode = (mode == "CASH_EQUITY")
    is_swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    tz_sfx = "" if is_swing_mode else " IST"
    ap_b_lbl = "A+ BUY CASH" if is_cash_mode else "A+ BUY CE"
    ap_s_lbl = "A+ SELL CASH" if is_cash_mode else "A+ BUY PE"

    bull_evts = _collect_aplus_email_events(rows, "BULL")
    bear_evts = _collect_aplus_email_events(rows, "BEAR")
    act_bull = sum(1 for _, h in bull_evts if h["status"] == "ACTIVE")
    trd_bull = sum(1 for _, h in bull_evts if h["status"] == "IN_TREND")
    skp_bull = sum(1 for _, h in bull_evts if h["status"] == "INSTANT_SKIP")
    act_bear = sum(1 for _, h in bear_evts if h["status"] == "ACTIVE")
    trd_bear = sum(1 for _, h in bear_evts if h["status"] == "IN_TREND")
    skp_bear = sum(1 for _, h in bear_evts if h["status"] == "INSTANT_SKIP")
    raw_prime_bulls = sum(1 for r in rows if r["state_code"] in ("PRIME_BULL", "SUPER_BULL"))
    raw_prime_bears = sum(1 for r in rows if r["state_code"] in ("PRIME_BEAR", "SUPER_BEAR"))

    if (not always_send) and ZERO_EMPTY_EMAIL_GUARD and not _should_send_system5_email(bull_evts, bear_evts):
        print(
            f"[System5 Email] Skipped: 0 qualifying {ap_b_lbl}/{ap_s_lbl} session setups in {mode} "
            f"(Raw Prime Bull={raw_prime_bulls}, Bear={raw_prime_bears} filtered out by 9-Point A+ Guard)."
        )
        return False

    sender = (os.environ.get(ENV_SENDER_EMAIL) or "").strip()
    pwd = (os.environ.get(ENV_SENDER_PASSWORD) or "").strip()
    rcpt_raw = (os.environ.get(ENV_RECIPIENT_EMAIL) or "").strip()
    if not (sender and pwd and rcpt_raw):
        print("[System5 Email] SMTP credentials not configured in env; saved full HTML dashboard locally instead.")
        return False

    rcpt_list = [r.strip() for r in re.split(r"[,;]+", rcpt_raw) if r.strip()]
    if not rcpt_list:
        return False

    def _subj_cnt(a, t, s):
        extras = []
        if t:
            extras.append(f"{t} Trend")
        if s:
            extras.append(f"{s} Skip")
        return f"{a} Active" + (f" ({', '.join(extras)})" if extras else "")

    snap_tag = f" [{snapshot_label}]" if snapshot_label else ""
    b_subj = _subj_cnt(act_bull, trd_bull, skp_bull)
    s_subj = _subj_cnt(act_bear, trd_bear, skp_bear)
    msg = EmailMessage()
    msg["Subject"] = (
        f"[System5 A+ {mode}]{snap_tag} "
        f"{ap_b_lbl}: {b_subj} | {ap_s_lbl}: {s_subj}"
    )
    msg["From"] = sender
    msg["To"] = ", ".join(rcpt_list)

    # Plain-text body: STRICTLY A+ setups with Eligible Since, Action Status & Trade Plan
    summary_lines = [
        f"System 5.0 A+ High-Conviction Alerts & Timeline ({mode}){snap_tag}",
        f"Scanned: {len(rows)} live NSE symbols | {ap_b_lbl}: {b_subj} | {ap_s_lbl}: {s_subj}",
    ]

    def _append_plain_section(sec_lbl, evts):
        if not evts:
            return
        summary_lines.append(f"\n=== {sec_lbl} ({len(evts)}) ===")
        for r, h in evts:
            elig_s = f"Eligible: {h['eligible_at']}{tz_sfx} @ {h['eligible_px']:.2f}"
            st = h["status"]
            mv_s = f"{h.get('move_pct', 0.0):+.2f}% ({h.get('move_r', 0.0):+.1f}R)"
            if st == "ACTIVE":
                st_s = f"ACTIVE — ENTER NOW ({mv_s})"
                ico = "★"
            elif st == "IN_TREND":
                st_s = f"{h.get('trend_tag') or 'IN TREND'} ({mv_s})"
                ico = "🔥"
            else:
                st_s = f"INSTANT SKIP @ {h['skip_at']}{tz_sfx} ({h['skip_px']:.2f}) [{h['skip_reason']}]"
                ico = "⛔"
            plan_s = f"SL={h['spot_sl']:.2f} T1={h.get('target_1', 0.0):.2f} T2={h.get('target_2', 0.0):.2f}"
            if is_cash_mode:
                summary_lines.append(
                    f"  {ico} {r['symbol']:16s} | {elig_s} | {st_s} | "
                    f"Now LTP={r['ltp']:.2f} ({r['day_chg_pct']:+.2f}%) | MTF={r['mtf_score']:+.1f} | {plan_s}"
                )
            else:
                sr = h.get("strike_rec") or r["strike_rec"]
                pcr_s = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "--"
                s_oi = r.get("sess_oi_quad") or r.get("oi_quad") or "NA"
                summary_lines.append(
                    f"  {ico} {r['symbol']:16s} | {elig_s} | {st_s} | "
                    f"Now LTP={r['ltp']:.2f} ({r['day_chg_pct']:+.2f}%) | SessOI={s_oi}/{pcr_s} IVP={r['ivp']:.0f} | "
                    f"{sr['contract']} (Δ{sr['delta']:+.2f}) | {plan_s}"
                )

    _append_plain_section(ap_b_lbl, bull_evts)
    _append_plain_section(ap_s_lbl, bear_evts)
    if not (bull_evts or bear_evts):
        summary_lines.append("\nNo A+ setups passed all 9 confluence pillars in this session — Stay Cash / Avoid Chop.")
    summary_lines.append(f"\nFull all-rows dashboard attached: System5_Spider_{mode}.html")

    email_html_body = build_aplus_email_html(rows, bull_evts, bear_evts, mode, snapshot_label=snapshot_label)
    msg.set_content("\n".join(summary_lines))
    msg.add_alternative(email_html_body, subtype="html")
    msg.add_attachment(html_doc.encode("utf-8"), maintype="text", subtype="html", filename=f"System5_Spider_{mode}.html")

    host = (os.environ.get(ENV_SMTP_SERVER) or "").strip() or DEFAULT_SMTP_SERVER
    port_raw = (os.environ.get(ENV_SMTP_PORT) or "").strip()
    try:
        port = int(port_raw) if port_raw else DEFAULT_SMTP_PORT
    except ValueError:
        port = DEFAULT_SMTP_PORT

    def _deliver(target_port, use_ssl):
        if use_ssl:
            with smtplib.SMTP_SSL(host, target_port, timeout=30) as srv:
                srv.login(sender, pwd)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(host, target_port, timeout=30) as srv:
                srv.ehlo()
                srv.starttls()
                srv.ehlo()
                srv.login(sender, pwd)
                srv.send_message(msg)

    # Attempt configured mode first (465 -> SSL, 587/other -> STARTTLS), then automatic failover
    attempts = [(port, True), (587, False)] if port == SMTP_SSL_PORT else [(port, False), (SMTP_SSL_PORT, True)]
    last_err = None
    for idx, (try_port, use_ssl) in enumerate(attempts):
        try:
            _deliver(try_port, use_ssl)
            proto = "SSL" if use_ssl else "STARTTLS"
            print(
                f"[System5 Email] Sent A+-only timeline body + full HTML attachment via {host}:{try_port} ({proto}) to {', '.join(rcpt_list)} "
                f"({ap_b_lbl}:{b_subj} | {ap_s_lbl}:{s_subj} | always_send={always_send})."
            )
            return True
        except Exception as e:
            last_err = e
            if idx == 0:
                print(f"[System5 Email] [warn] {host}:{try_port} failed ({e}); retrying fallback port...", flush=True)
    print(f"[System5 Email] [warn] Email delivery failed after fallback ({last_err}); HTML dashboard saved locally.")
    return False


# ==============================================================================
# 9. UNIFIED LIVE TARGET BUILDER + 100% UPSTOX v2 ORCHESTRATORS
# ==============================================================================
def _summarize_trades(all_trades, mode, tag):
    nt = len(all_trades)
    wins = [t for t in all_trades if t["r_mult"] > 0]
    losses = [t for t in all_trades if t["r_mult"] <= 0]
    gw = sum(t["r_mult"] for t in wins)
    gl = abs(sum(t["r_mult"] for t in losses))
    pf = gw / gl if gl > EPS else (99.9 if gw > 0 else 0.0)
    net_r = sum(t["r_mult"] for t in all_trades)
    wr = (len(wins) / nt * 100.0) if nt else 0.0
    morn = sum(1 for t in all_trades if t["morning"])
    avg_mae = (sum(t["mae_r"] for t in all_trades) / nt) if nt else 0.0
    nodrop = (sum(1 for t in all_trades if t["mae_r"] >= -0.60) / nt * 100.0) if nt else 0.0
    return (
        f"UPSTOX NSE BACKTEST [{mode}] ({tag}): {nt} trades (Morn:{morn} Aft:{nt-morn}) | "
        f"Win Rate: {wr:.1f}% | Net R: {net_r:+.2f}R ({(net_r/nt if nt else 0.0):+.2f}R/tr) | "
        f"Profit Factor: {pf:.2f} | Avg MAE: {avg_mae:+.2f}R | NoDrop(MAE>=-0.60R): {nodrop:.1f}%"
    )


def _parse_snapshot_cutoff(date_str="", time_str=""):
    """
    Parse optional --date (YYYY-MM-DD) and --time (HH:MM or HH:MM:SS) IST arguments.
    Returns (target_date, cutoff_dt_or_None, label_str).
    """
    now_ist = datetime.now(IST).replace(tzinfo=None)
    if not date_str and not time_str:
        return now_ist.date(), None, now_ist.strftime("%Y-%m-%d %H:%M IST")

    if date_str:
        try:
            tgt_d = datetime.strptime(str(date_str).strip(), "%Y-%m-%d").date()
        except ValueError:
            print(f"[System 5.0] [warn] Invalid --date '{date_str}' (expected YYYY-MM-DD); using today {now_ist.date()}.")
            tgt_d = now_ist.date()
    else:
        tgt_d = now_ist.date()

    if time_str:
        t_clean = str(time_str).strip()
        parsed_t = None
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                parsed_t = datetime.strptime(t_clean, fmt).time()
                break
            except ValueError:
                continue
        if parsed_t is None:
            print(f"[System 5.0] [warn] Invalid --time '{time_str}' (expected HH:MM); using 15:30 IST.")
            cutoff_dt = datetime(tgt_d.year, tgt_d.month, tgt_d.day, 15, 30, 0)
        else:
            cutoff_dt = datetime(tgt_d.year, tgt_d.month, tgt_d.day, parsed_t.hour, parsed_t.minute, parsed_t.second)
        return tgt_d, cutoff_dt, cutoff_dt.strftime("%Y-%m-%d %H:%M IST")

    cutoff_dt = datetime(tgt_d.year, tgt_d.month, tgt_d.day, 15, 30, 0)
    return tgt_d, cutoff_dt, f"{tgt_d.strftime('%Y-%m-%d')} 15:30 IST"


def _parse_track_symbols(track_str=""):
    """Parse optional --track symbol list (ignores empty/masked tokens like '***')."""
    if not track_str:
        return []
    out = []
    for tok in re.split(r"[,;\s]+", str(track_str).strip()):
        s = tok.strip().upper()
        if not s or set(s) <= {"*", "-", "_"}:
            continue
        if s not in out:
            out.append(s)
    return out


def _build_live_scan_targets(
    mode, universe, max_stocks=0, include_sectoral=True, include_thematic=True,
    expiry_type="auto", expiry_override="", ref_date=None, sector_filter=""
):
    """
    Build the complete 100% LIVE Upstox target list (zero hardcoded symbols/expiries/strikes):
      - Live Broad F&O Indices (discovered dynamically from NSE_FO underlying_type == INDEX)
      - Live Sectoral Indices (discovered dynamically from NSE_INDEX + NiftyIndices portal)
      - Live Thematic Indices (discovered dynamically from NSE_INDEX + NiftyIndices portal)
      - Live NSE F&O Equity Stocks (ALL ~218 active F&O stocks discovered dynamically from NSE_FO!)
      - Exact live expiries, DTEs, strikes, strike steps, and lot sizes attached to every target!
    """
    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    eff_exp_type = ("monthly" if swing_mode else "nearest") if expiry_type == "auto" else expiry_type
    sec_filt = str(sector_filter or "").strip().upper()
    targets = []
    seen = set()

    def _add_index_entry(entry):
        sym = entry["symbol"]
        if sym in seen:
            return
        if sec_filt and entry["category"] in ("SECTORAL", "THEMATIC"):
            if sec_filt not in sym.upper() and sec_filt not in entry["name"].upper():
                return
        seen.add(sym)
        fno_sym = entry["fno_symbol"]
        has_fno = bool(entry["has_fno"] and fno_sym)
        exp_str, dte_v = (
            _pick_live_expiry(universe, fno_sym, expiry_type=eff_exp_type, expiry_override=expiry_override, ref_date=ref_date)
            if has_fno else ("", 0.0)
        )
        targets.append({
            "symbol": sym,
            "kind": "INDEX",
            "category": entry["category"],
            "sector": entry["name"],
            "instrument_key": entry["instrument_key"],
            "underlying_key": entry["instrument_key"],
            "fut_key": universe["fut_by_sym"].get(fno_sym, "") if has_fno else "",
            "fno_symbol": fno_sym,
            "has_fno": has_fno,
            "strikes": universe["opt_strikes"].get(fno_sym, []) if has_fno else [],
            "step": universe["opt_steps"].get(fno_sym) if has_fno else None,
            "expiry": exp_str,
            "dte_days": dte_v,
            "lot_size": universe["lot_sizes"].get(fno_sym, 0) if has_fno else 0,
        })

    # 1. Always include active Broad F&O Indices (for NIFTY breadth sync & index trading)
    for b_idx in universe["broad_indices"]:
        if b_idx["has_fno"] or mode in ("INDEX_OPTIONS", "SWING_INDEX", "ALL"):
            _add_index_entry(b_idx)

    # 2. Include ALL Live Sectoral Indices
    if include_sectoral:
        for s_idx in universe["sectoral_indices"]:
            _add_index_entry(s_idx)

    # 3. Include ALL Live Thematic Indices
    if include_thematic:
        for t_idx in universe["thematic_indices"]:
            _add_index_entry(t_idx)

    if mode in ("INDEX_OPTIONS", "SWING_INDEX"):
        return targets

    # 4. Include ALL Live NSE F&O Equity Stocks (prefer FUT key in Upstox for live OI buildup; EQ key for CASH_EQUITY)
    fno_stocks = list(universe["fno_stocks"])
    stock_sec_map = universe["stock_to_sector"]
    if sec_filt:
        fno_stocks = [s for s in fno_stocks if sec_filt in stock_sec_map.get(s, "").upper()]
    if max_stocks and int(max_stocks) > 0:
        fno_stocks = fno_stocks[:int(max_stocks)]

    is_cash_mode = (mode == "CASH_EQUITY")
    for sym in fno_stocks:
        if sym in seen:
            continue
        seen.add(sym)
        eq_key = universe["eq_by_sym"].get(sym, "")
        fut_key = universe["fut_by_sym"].get(sym, "")
        ikey = eq_key if is_cash_mode else (fut_key or eq_key)
        u_key = eq_key or ikey
        has_fno = (not is_cash_mode) and (sym in universe["opt_expiries"] or sym in universe["fut_by_sym"])
        exp_str, dte_v = (
            _pick_live_expiry(universe, sym, expiry_type=eff_exp_type, expiry_override=expiry_override, ref_date=ref_date)
            if has_fno else ("", 0.0)
        )
        targets.append({
            "symbol": sym,
            "kind": "STOCK",
            "category": "CASH_EQUITY" if is_cash_mode else "STOCK_FNO",
            "sector": stock_sec_map.get(sym, "NSE Equity" if is_cash_mode else "NSE F&O"),
            "instrument_key": ikey,
            "underlying_key": u_key,
            "fut_key": "" if is_cash_mode else fut_key,
            "fno_symbol": sym if has_fno else "",
            "has_fno": has_fno,
            "strikes": universe["opt_strikes"].get(sym, []) if has_fno else [],
            "step": universe["opt_steps"].get(sym) if has_fno else None,
            "expiry": exp_str,
            "dte_days": dte_v,
            "lot_size": universe["lot_sizes"].get(sym, 0) if has_fno else 0,
        })
    return targets


# Backward-compatible helper alias
def _build_upstox_scan_targets(
    mode, master, max_stocks=0, include_sectoral=True, include_thematic=True,
    expiry_type="auto", expiry_override="", ref_date=None, sector_filter=""
):
    return _build_live_scan_targets(
        mode, master, max_stocks=max_stocks,
        include_sectoral=include_sectoral, include_thematic=include_thematic,
        expiry_type=expiry_type, expiry_override=expiry_override,
        ref_date=ref_date, sector_filter=sector_filter,
    )


def run_upstox_live_scanner(
    mode="STOCK_FNO", send_email=True, max_stocks=0,
    include_sectoral=True, include_thematic=True, expiry_type="auto",
    expiry_override="", target_date_str="", target_time_str="",
    track_str="", sector_filter="", html_out="", save_html=True,
    email_always_send=False, email_all_window_content=False,
):
    """
    Run COMPLETE 100% UPSTOX Asit Baran Pati Spider TMV & RankDelta Dashboard:
      - Discovers ALL live NSE F&O stocks + live Sectoral & Thematic indices + live expiries/strikes/lots
      - Fetches 100% real Upstox v2 API candles (supports live market OR exact --date / --time snapshot)
      - Enriches qualifying setups with LIVE Upstox Option Chain PCR, IV, Delta, Gamma, Theta, Vega
      - Generates Interactive Spider HTML Dashboard + Configurable SMTP Alert
    """
    tok = get_upstox_token()
    if not tok:
        print(f"[System 5.0] [ERROR] Missing {ENV_UPSTOX_TOKEN} / {ENV_FALLBACK_TOKEN} environment variable. Upstox token is required.")
        sys.exit(1)

    t0 = time.time()
    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    candle_iv = "30minute" if swing_mode else "1minute"
    lookback_days = 180 if swing_mode else 25
    today_d = datetime.now(IST).date()
    to_d, cutoff_dt, snap_label = _parse_snapshot_cutoff(target_date_str, target_time_str)
    from_d = to_d - timedelta(days=lookback_days)
    include_intraday = (to_d >= today_d)
    track_syms = _parse_track_symbols(track_str)
    out_html_path = html_out or f"System5_Spider_{mode}.html"
    fetch_daily_iv = (mode != "CASH_EQUITY") and (not swing_mode)
    allow_live_oc = (mode != "CASH_EQUITY") and (abs((today_d - to_d).days) <= 3)

    print(f"[System 5.0] Discovering LIVE NSE Universe & scanning Upstox v2 Spider TMV [{mode}] @ {snap_label}...", flush=True)
    universe = load_live_nse_universe()
    targets = [
        t for t in _build_live_scan_targets(
            mode, universe, max_stocks=max_stocks,
            include_sectoral=include_sectoral, include_thematic=include_thematic,
            expiry_type=expiry_type, expiry_override=expiry_override,
            ref_date=to_d, sector_filter=sector_filter,
        )
        if t.get("instrument_key")
    ]
    n_brd = sum(1 for t in targets if t["category"] == "BROAD")
    n_sec = sum(1 for t in targets if t["category"] == "SECTORAL")
    n_thm = sum(1 for t in targets if t["category"] == "THEMATIC")
    n_stk = sum(1 for t in targets if t["category"] in ("STOCK_FNO", "CASH_EQUITY"))
    stk_lbl = "Cash Equities" if mode == "CASH_EQUITY" else "F&O Stocks"
    print(
        f"[System 5.0] Live Upstox Universe Ready ({time.time() - t0:.1f}s): {len(targets)} targets "
        f"[{n_brd} Broad, {n_sec} Sectoral, {n_thm} Thematic, {n_stk} {stk_lbl}] | Upstox {candle_iv} ({from_d}..{to_d})...",
        flush=True,
    )

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(targets)))) as ex:
        futs = {
            ex.submit(
                _fetch_upstox_target_candles, t, candle_iv, from_d, to_d,
                include_intraday, cutoff_dt, fetch_daily_iv and bool(t.get("has_fno"))
            ): t
            for t in targets
        }
        for f in concurrent.futures.as_completed(futs):
            t = futs[f]
            try:
                df, hist_daily_df = f.result()
                if df is None or len(df) < 30:
                    continue
                pkg = build_mtf_tmv_dashboard_series(df, swing_mode=swing_mode, hist_daily_df=hist_daily_df)
                if pkg is None:
                    continue
                row = build_dashboard_row(
                    t["symbol"], pkg, mode=mode, step=t["step"], sector=t["sector"],
                    category=t["category"], strikes=t["strikes"], expiry_date=t["expiry"],
                    dte_days=t["dte_days"], lot_size=t["lot_size"], has_fno=t["has_fno"],
                    kind=t["kind"], ref_date=to_d,
                )
                if not row:
                    continue
                # Enrich top trending setups & active F&O indices with LIVE Upstox Option Chain PCR & Greeks
                fno_sym = t["fno_symbol"]
                exp_use = t["expiry"]
                if allow_live_oc and t["has_fno"] and exp_use and (abs(row["mtf_score"]) >= 45.0 or t["category"] == "BROAD"):
                    oc = fetch_upstox_option_chain_metrics(
                        t["underlying_key"], exp_use, row["ltp"],
                        "BULL" if row["mtf_score"] >= 0 else "BEAR", row["ivp"],
                    )
                    if oc:
                        row["pcr"] = oc["pcr"]
                        if oc.get("best_opt") and not row["strike_rec"].get("suppressed"):
                            bo = oc["best_opt"]
                            opt_t = "CE" if row["mtf_score"] >= 0 else "PE"
                            exp_lbl = _fmt_expiry_label(exp_use)
                            row["strike_rec"].update({
                                "contract": f"{fno_sym} {bo['strike']} {opt_t} {exp_lbl}",
                                "strike": bo["strike"],
                                "price": bo["ltp"],
                                "delta": bo["delta"],
                                "abs_delta": bo["abs_delta"],
                                "gamma": bo["gamma"],
                                "theta": bo["theta"],
                                "vega": bo["vega"],
                                "iv_pct": bo["iv_pct"] or row["strike_rec"]["iv_pct"],
                            })
                rows.append(row)
            except Exception:
                continue

    print(f"[System 5.0] Upstox scan finished in {time.time() - t0:.1f}s | Evaluated {len(rows)}/{len(targets)} live NSE symbols.", flush=True)
    if track_syms and rows:
        tracked_hits = [r for r in rows if r["symbol"].upper() in track_syms or any(ts in r["symbol"].upper() for ts in track_syms)]
        if tracked_hits:
            print(f"[System 5.0] Tracked Symbols ({len(tracked_hits)}):")
            for r in tracked_hits:
                print(f"   -> {r['symbol']:18s} | LTP={r['ltp']:9.2f} | MTF={r['mtf_score']:+5.1f} | {r['badge']} | {r['strike_rec']['contract']}")

    enrich_rows_with_aplus(rows, mode)
    print_spider_console_dashboard(rows, mode, title_extra=f"| UPSTOX @ {snap_label}")
    html_doc = generate_spider_html_dashboard(
        rows, mode, out_path=(out_html_path if save_html else None),
        backtest_summary=f"UPSTOX LIVE SNAPSHOT [{mode}] @ {snap_label} | {len(rows)}/{len(targets)} live NSE scrips",
    )
    if save_html:
        print(f"[System 5.0] Interactive Spider Dashboard saved -> {out_html_path}")
    if send_email and rows:
        send_spider_email(
            rows, mode, html_doc,
            always_send=email_always_send,
            all_window_content=email_all_window_content,
            snapshot_label=snap_label,
        )
    return rows


def run_upstox_historical_backtest(
    mode="STOCK_FNO", from_str="", to_str="", days=10, max_stocks=0, sync_nifty=True,
    include_sectoral=True, include_thematic=True, expiry_type="auto",
    expiry_override="", sector_filter="", html_out="", save_html=True,
    send_email=False, email_always_send=False, email_all_window_content=False,
):
    """Run historical backtest strictly via Upstox v2 API (100% live NSE discovery)."""
    tok = get_upstox_token()
    if not tok:
        print(f"[System 5.0] [ERROR] Missing {ENV_UPSTOX_TOKEN} / {ENV_FALLBACK_TOKEN} environment variable. Upstox token is required.")
        sys.exit(1)

    t0 = time.time()
    to_d = datetime.strptime(to_str, "%Y-%m-%d").date() if to_str else datetime.now(IST).date()
    from_d = datetime.strptime(from_str, "%Y-%m-%d").date() if from_str else (to_d - timedelta(days=max(1, int(days or 10))))
    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    warmup_d = from_d - timedelta(days=(180 if swing_mode else 25))
    candle_iv = "30minute" if swing_mode else "1minute"

    print(f"[System 5.0] Discovering LIVE NSE Universe for Upstox Backtest [{mode}] ({from_d}..{to_d})...", flush=True)
    universe = load_live_nse_universe()
    targets = [
        t for t in _build_live_scan_targets(
            mode, universe, max_stocks=max_stocks,
            include_sectoral=include_sectoral, include_thematic=include_thematic,
            expiry_type=expiry_type, expiry_override=expiry_override,
            ref_date=to_d, sector_filter=sector_filter,
        )
        if t.get("instrument_key")
    ]

    fetch_daily_iv = (mode != "CASH_EQUITY") and (not swing_mode)
    data_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(targets)))) as ex:
        futs = {
            ex.submit(_fetch_upstox_target_candles, t, candle_iv, warmup_d, to_d, False, None, fetch_daily_iv and bool(t.get("has_fno"))): t
            for t in targets
        }
        for f in concurrent.futures.as_completed(futs):
            t = futs[f]
            try:
                df, hist_daily_df = f.result()
                if df is not None and len(df) >= 40:
                    data_map[t["symbol"]] = (df, hist_daily_df, t)
            except Exception:
                continue

    print(f"[System 5.0] Loaded Upstox {candle_iv} candles for {len(data_map)}/{len(targets)} NSE symbols in {time.time() - t0:.1f}s.", flush=True)

    nifty_sync = None
    nf_key = "NIFTY" if "NIFTY" in data_map else ("NIFTY 50" if "NIFTY 50" in data_map else None)
    if sync_nifty and nf_key:
        nf_pkg = build_mtf_tmv_dashboard_series(data_map[nf_key][0], swing_mode=swing_mode, hist_daily_df=data_map[nf_key][1])
        if nf_pkg is not None:
            nifty_sync = {
                dt_k: ("BULL" if nf_pkg["mtf_score"][k] >= 25.0 else "BEAR")
                for k, dt_k in enumerate(nf_pkg["df"]["Datetime"])
                if abs(nf_pkg["mtf_score"][k]) >= 25.0
            }

    all_trades, rows = [], []
    f_str, t_str = from_d.strftime("%Y-%m-%d"), to_d.strftime("%Y-%m-%d")
    is_idx_only = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    for sym, (df, hist_daily_df, t) in data_map.items():
        try:
            pkg = build_mtf_tmv_dashboard_series(df, swing_mode=swing_mode, hist_daily_df=hist_daily_df)
        except Exception:
            continue
        if pkg is None:
            continue
        r = build_dashboard_row(
            sym, pkg, mode=mode, step=t["step"], sector=t["sector"],
            category=t["category"], strikes=t["strikes"], expiry_date=t["expiry"],
            dte_days=t["dte_days"], lot_size=t["lot_size"], has_fno=t["has_fno"],
            kind=t["kind"], ref_date=to_d,
        )
        if r:
            rows.append(r)
        if (not is_idx_only) and t["kind"] == "INDEX":
            continue
        sync_arg = None if t["kind"] == "INDEX" else nifty_sync
        if swing_mode:
            trs, _ = evaluate_pati_trade_lifecycle(pkg, mode=mode, target_session=None, market_sync_by_dt=sync_arg)
            for tr in trs:
                if f_str <= tr["session"] <= t_str:
                    tr["symbol"] = sym
                    all_trades.append(tr)
        else:
            eval_s = [s for s in sorted(pkg["df"]["Session"].unique().tolist()) if f_str <= s <= t_str]
            for s_str in eval_s:
                trs, _ = evaluate_pati_trade_lifecycle(pkg, mode=mode, target_session=s_str, market_sync_by_dt=sync_arg)
                for tr in trs:
                    tr["symbol"] = sym
                    all_trades.append(tr)

    summary = _summarize_trades(all_trades, mode, f"UPSTOX {f_str}..{t_str} | {len(rows)} live scrips")
    print("\n" + summary)
    enrich_rows_with_aplus(rows, mode)
    print_spider_console_dashboard(rows, mode, title_extra=f"| UPSTOX {f_str}..{t_str}")
    out_f = html_out or f"System5_Spider_{mode}.html"
    if rows:
        html_doc = generate_spider_html_dashboard(
            rows, mode, out_path=(out_f if save_html else None), backtest_summary=summary
        )
        if save_html:
            print(f"[System 5.0] Backtest Spider Dashboard saved -> {out_f}")
        if send_email:
            send_spider_email(
                rows, mode, html_doc,
                always_send=email_always_send,
                all_window_content=email_all_window_content,
                snapshot_label=f"BT {f_str}..{t_str}",
            )
    return all_trades, rows, summary


# ==============================================================================
# 10. CLI ENTRYPOINT (100% UPSTOX + FULL SYSTEM4 WORKFLOW COMPATIBILITY)
# ==============================================================================
def main():
    valid_modes = list(MODE_RISK_PROFILES.keys()) + ["ALL"]
    p = argparse.ArgumentParser(
        description="System 5.0 — Asit Baran Pati 15-Indicator Spider TMV & RankDelta Engine (100% Upstox v2 + Live NSE Discovery)"
    )
    p.add_argument("--mode", default=TRADING_MODE, choices=valid_modes, help="Trading mode")
    p.add_argument("--backtest", action="store_true", help="Run Upstox historical backtest across --from .. --to (or --days)")
    p.add_argument("--from", dest="from_date", nargs="?", const="", default="", help="Start date YYYY-MM-DD (for --backtest)")
    p.add_argument("--to", dest="to_date", nargs="?", const="", default="", help="End date YYYY-MM-DD (for --backtest)")
    p.add_argument("--date", dest="target_date", nargs="?", const="", default="", help="Target snapshot date YYYY-MM-DD (IST)")
    p.add_argument("--time", dest="target_time", nargs="?", const="", default="", help="Target snapshot cutoff time HH:MM (IST)")
    p.add_argument("--days", type=int, default=10, help="Lookback evaluation days for --backtest")
    p.add_argument("--max-stocks", type=int, default=0, help="Max live F&O stocks to scan (0 = ALL active NSE F&O stocks)")
    p.add_argument("--expiry", dest="expiry_override", nargs="?", const="", default="", help="Live expiry choice: CURRENT, NEXT1, MONTHLY, NEXT_MONTHLY, or YYYY-MM-DD")
    p.add_argument("--expiry-type", default="auto", choices=["auto", "nearest", "monthly"], help="Live option expiry selection")
    p.add_argument("--no-sectoral", "--no-sector-indices", dest="no_sectoral", action="store_true", help="Exclude live Sectoral indices from scan")
    p.add_argument("--no-thematic", action="store_true", help="Exclude live Thematic indices from scan")
    p.add_argument("--sector", nargs="?", const="", default="", help="Optional sector/industry name filter")
    p.add_argument("--no-nifty-sync", action="store_true", help="Disable NIFTY market-breadth sync filter")
    p.add_argument("--track", nargs="?", const="", default="", help="Optional comma-separated symbols to highlight in console output")

    # Full System4-compatible Email & HTML CLI flags
    p.add_argument("--send-email", dest="send_email", action="store_true", default=SEND_EMAIL_ALERTS)
    p.add_argument("--no-send-email", "--no-email", dest="send_email", action="store_false")
    p.add_argument("--email-always-send", dest="email_always_send", action="store_true", default=False)
    p.add_argument("--email-only-when-pure-1st-time", dest="email_always_send", action="store_false")
    p.add_argument("--email-all-window-popups-content", dest="email_all_window_content", action="store_true", default=False)
    p.add_argument("--email-only-pure-1st-time-content", dest="email_all_window_content", action="store_false")
    p.add_argument("--send-still-holding-email", dest="send_still_holding_email", action="store_true", default=False)
    p.add_argument("--no-send-still-holding-email", dest="send_still_holding_email", action="store_false")
    p.add_argument("--send-sync-1st-time-email", dest="send_sync_1st_time_email", action="store_true", default=False)
    p.add_argument("--no-send-sync-1st-time-email", dest="send_sync_1st_time_email", action="store_false")
    p.add_argument("--send-sync-still-holding-email", dest="send_sync_still_holding_email", action="store_true", default=False)
    p.add_argument("--no-send-sync-still-holding-email", dest="send_sync_still_holding_email", action="store_false")
    p.add_argument("--email-always-send-still-holding", dest="email_always_send_still_holding", action="store_true", default=False)
    p.add_argument("--email-only-when-still-holding-gt-0", dest="email_always_send_still_holding", action="store_false")
    p.add_argument("--save-html", dest="save_html", action="store_true", default=True)
    p.add_argument("--no-save-html", dest="save_html", action="store_false")
    p.add_argument("--html-out", default="", help="Custom output path for Spider HTML dashboard")

    # Use parse_known_args so extra workflow/runner flags NEVER crash execution with exit code 2
    args, unknown = p.parse_known_args()
    if unknown:
        print(f"[System 5.0] [info] Ignoring extra compatibility args: {' '.join(unknown)}", flush=True)

    inc_sec = not args.no_sectoral
    inc_thm = not args.no_thematic

    if args.backtest:
        run_upstox_historical_backtest(
            mode=args.mode, from_str=args.from_date, to_str=(args.to_date or args.target_date),
            days=args.days, max_stocks=args.max_stocks, sync_nifty=not args.no_nifty_sync,
            include_sectoral=inc_sec, include_thematic=inc_thm, expiry_type=args.expiry_type,
            expiry_override=args.expiry_override, sector_filter=args.sector,
            html_out=args.html_out, save_html=args.save_html,
            send_email=args.send_email, email_always_send=args.email_always_send,
            email_all_window_content=args.email_all_window_content,
        )
    else:
        run_upstox_live_scanner(
            mode=args.mode, send_email=args.send_email,
            max_stocks=args.max_stocks, include_sectoral=inc_sec, include_thematic=inc_thm,
            expiry_type=args.expiry_type, expiry_override=args.expiry_override,
            target_date_str=args.target_date, target_time_str=args.target_time,
            track_str=args.track, sector_filter=args.sector,
            html_out=args.html_out, save_html=args.save_html,
            email_always_send=args.email_always_send,
            email_all_window_content=args.email_all_window_content,
        )


if __name__ == "__main__":
    main()

