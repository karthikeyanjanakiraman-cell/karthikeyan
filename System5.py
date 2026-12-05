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
     - Seamless Upstox API live & historical backtest + standalone Yahoo NSE backtest
     - Zero-Empty-Email protection (never sends empty alert emails)
================================================================================
"""

import os
import sys
import re
import html
import math
import json
import gzip
import time
import argparse
import threading
import traceback
import urllib.parse
import urllib.request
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
DEFAULT_SMTP_PORT = 465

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

# --- NSE Index & Sectoral Universe ---
SECTOR_INDEX_KEYS = {
    "NIFTY 50":          "NSE_INDEX|Nifty 50",
    "NIFTY BANK":        "NSE_INDEX|Nifty Bank",
    "NIFTY FIN SERVICE": "NSE_INDEX|Nifty Fin Service",
    "NIFTY IT":          "NSE_INDEX|Nifty IT",
    "NIFTY AUTO":        "NSE_INDEX|Nifty Auto",
    "NIFTY PHARMA":      "NSE_INDEX|Nifty Pharma",
    "NIFTY METAL":       "NSE_INDEX|Nifty Metal",
    "NIFTY FMCG":        "NSE_INDEX|Nifty FMCG",
    "NIFTY ENERGY":      "NSE_INDEX|Nifty Energy",
    "NIFTY REALTY":      "NSE_INDEX|Nifty Realty",
    "NIFTY PSU BANK":    "NSE_INDEX|Nifty PSU Bank",
    "NIFTY INFRA":       "NSE_INDEX|Nifty Infra",
    "NIFTY MEDIA":       "NSE_INDEX|Nifty Media",
}

STOCK_TO_SECTOR = {
    "HDFCBANK": "NIFTY BANK", "ICICIBANK": "NIFTY BANK", "SBIN": "NIFTY PSU BANK",
    "KOTAKBANK": "NIFTY BANK", "AXISBANK": "NIFTY BANK", "INDUSINDBK": "NIFTY BANK",
    "BAJFINANCE": "NIFTY FIN SERVICE", "BAJAJFINSV": "NIFTY FIN SERVICE", "JIOFIN": "NIFTY FIN SERVICE",
    "TCS": "NIFTY IT", "INFY": "NIFTY IT", "HCLTECH": "NIFTY IT", "WIPRO": "NIFTY IT", "TECHM": "NIFTY IT",
    "RELIANCE": "NIFTY ENERGY", "ONGC": "NIFTY ENERGY", "NTPC": "NIFTY ENERGY", "POWERGRID": "NIFTY ENERGY",
    "BPCL": "NIFTY ENERGY", "COALINDIA": "NIFTY ENERGY", "TATAPOWER": "NIFTY ENERGY",
    "MARUTI": "NIFTY AUTO", "M&M": "NIFTY AUTO", "TATAMOTORS": "NIFTY AUTO", "BAJAJ-AUTO": "NIFTY AUTO",
    "EICHERMOT": "NIFTY AUTO", "HEROMOTOCO": "NIFTY AUTO",
    "SUNPHARMA": "NIFTY PHARMA", "DRREDDY": "NIFTY PHARMA", "CIPLA": "NIFTY PHARMA", "DIVISLAB": "NIFTY PHARMA",
    "TATASTEEL": "NIFTY METAL", "HINDALCO": "NIFTY METAL", "JSWSTEEL": "NIFTY METAL", "VEDL": "NIFTY METAL",
    "HINDUNILVR": "NIFTY FMCG", "ITC": "NIFTY FMCG", "NESTLEIND": "NIFTY FMCG", "BRITANNIA": "NIFTY FMCG",
    "LT": "NIFTY INFRA", "BHARTIARTL": "NIFTY INFRA", "ULTRACEMCO": "NIFTY INFRA", "ADANIPORTS": "NIFTY INFRA",
    "ADANIENT": "NIFTY INFRA", "TITAN": "NIFTY 50", "ASIANPAINT": "NIFTY 50", "TRENT": "NIFTY 50",
    "DLF": "NIFTY REALTY", "GODREJPROP": "NIFTY REALTY", "HAL": "NIFTY INFRA", "BEL": "NIFTY INFRA",
}

DEFAULT_YAHOO_UNIVERSE = [
    ("^NSEI", "NIFTY", 50, "INDEX"),
    ("^NSEBANK", "BANKNIFTY", 100, "INDEX"),
    ("RELIANCE.NS", "RELIANCE", 20, "STOCK"),
    ("TCS.NS", "TCS", 50, "STOCK"),
    ("INFY.NS", "INFY", 20, "STOCK"),
    ("HDFCBANK.NS", "HDFCBANK", 20, "STOCK"),
    ("ICICIBANK.NS", "ICICIBANK", 20, "STOCK"),
    ("SBIN.NS", "SBIN", 10, "STOCK"),
    ("BHARTIARTL.NS", "BHARTIARTL", 20, "STOCK"),
    ("LT.NS", "LT", 50, "STOCK"),
    ("AXISBANK.NS", "AXISBANK", 20, "STOCK"),
    ("KOTAKBANK.NS", "KOTAKBANK", 20, "STOCK"),
    ("ITC.NS", "ITC", 5, "STOCK"),
    ("BAJFINANCE.NS", "BAJFINANCE", 100, "STOCK"),
    ("MARUTI.NS", "MARUTI", 100, "STOCK"),
    ("SUNPHARMA.NS", "SUNPHARMA", 20, "STOCK"),
    ("TITAN.NS", "TITAN", 50, "STOCK"),
    ("HCLTECH.NS", "HCLTECH", 20, "STOCK"),
    ("TATASTEEL.NS", "TATASTEEL", 5, "STOCK"),
    ("HINDALCO.NS", "HINDALCO", 10, "STOCK"),
    ("M&M.NS", "M&M", 50, "STOCK"),
    ("NTPC.NS", "NTPC", 5, "STOCK"),
    ("POWERGRID.NS", "POWERGRID", 5, "STOCK"),
    ("ONGC.NS", "ONGC", 5, "STOCK"),
    ("ADANIENT.NS", "ADANIENT", 50, "STOCK"),
    ("JSWSTEEL.NS", "JSWSTEEL", 20, "STOCK"),
    ("TECHM.NS", "TECHM", 20, "STOCK"),
]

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

    # Handle zero-volume indices gracefully (synthetic range-weighted activity proxy)
    eff_v = v.copy()
    if n > 0 and float(np.sum(eff_v)) <= 0.0:
        eff_v = np.maximum(h - l, np.abs(c - o)) * 1000.0 + 1.0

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

        # 8. ADX / DMI (14) — trend strength gate
        if adx[i] >= 18.0 and pdi[i] > mdi[i]:
            sc["ADX_DMI"][i] = 1
        elif adx[i] >= 18.0 and mdi[i] > pdi[i]:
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
    net_rank = bull_rank - bear_rank
    pct_rank = (net_rank.astype(float) / float(MAX_TF_RANK)) * 100.0

    return {
        "scores": sc,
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


def build_mtf_tmv_dashboard_series(base_df, swing_mode=False):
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

    # Rolling 1-Year / Multi-day Historical Volatility & IVP / IVR Proxy (for option strike selection!)
    daily_df = resample_ohlcv_nse(base_df, "1D")
    ivp, ivr, hv_curr = compute_ivp_ivr_from_daily(daily_df)

    # OI Buildup Quadrant (LB / SB / SC / LU) on base_res
    oi_quads = compute_oi_quadrants(base_res)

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


def compute_ivp_ivr_from_daily(daily_df, hv_win=10):
    """
    Compute IV Percentile (IVP: 0..100) and IV Rank (IVR: 0..100) from rolling
    annualized realized volatility (proxy when historical IV chain isn't stored).
    """
    if daily_df is None or len(daily_df) < hv_win + 5:
        return 42.0, 42.0, 0.16
    c = daily_df["Close"].values.astype(float)
    rets = [math.log(c[i] / max(c[i - 1], EPS)) for i in range(1, len(c))]
    hvs = []
    for i in range(hv_win - 1, len(rets)):
        w = rets[i - hv_win + 1:i + 1]
        mu = sum(w) / len(w)
        var = sum((x - mu) ** 2 for x in w) / max(len(w) - 1, 1)
        hvs.append(math.sqrt(max(var, 1e-10) * 252.0))
    if not hvs:
        return 42.0, 42.0, 0.16
    curr = hvs[-1]
    lo, hi = min(hvs), max(hvs)
    ivr = ((curr - lo) / max(hi - lo, EPS)) * 100.0 if hi > lo else 50.0
    ivp = (sum(1 for x in hvs if x <= curr) / len(hvs)) * 100.0
    return round(ivp, 1), round(ivr, 1), max(0.10, min(0.65, curr))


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


def recommend_rankdelta_strike(symbol, spot_px, direction, ivp, hv_curr, step=50, dte_days=4):
    """
    Asit Baran Pati's IV-Adaptive RankDelta Strike Selector:
      - IVP <= 55 (Fair/Cheap IV): Select ATM strike (|Delta| ~0.50) to maximize Gamma surge
      - IVP >  55 (Expensive IV):  Shift 1-2 strikes ITM (|Delta| ~0.62-0.75) to shield Vega/Theta
      - IVP >  85 (Extreme IV):    Flag IV-Crush Risk!
    """
    atm = round(float(spot_px) / float(step)) * float(step)
    is_call = (direction == "BULL")
    opt_type = "CE" if is_call else "PE"
    if ivp > IVP_HIGH_SHIFT_ITM:
        # 1 step ITM (lower strike for CE, higher strike for PE)
        strike = atm - step if is_call else atm + step
        moneyness = "ITM-1 (IV Shield)"
    else:
        strike = atm
        moneyness = "ATM (Gamma Zone)"
    greeks = bs_greeks(spot_px, strike, max(0.4, dte_days) / 365.0, hv_curr, is_call)
    iv_tag = "CRUSH-RISK" if ivp > IVP_EXTREME_AVOID else ("HIGH-IV->ITM" if ivp > IVP_HIGH_SHIFT_ITM else "PRIME-IV->ATM")
    return {
        "contract": f"{symbol} {int(strike)} {opt_type}",
        "strike": int(strike),
        "opt_type": opt_type,
        "moneyness": moneyness,
        "iv_tag": iv_tag,
        **greeks,
    }


# ==============================================================================
# 5. ASIT BARAN PATI SIGNAL, ENTRY, EXIT & ANTI-CHOP ENGINE (INTRADAY & SWING)
# ==============================================================================
def classify_tmv_state(mtf_score, pilot_rank, exec_rank, chop_val, adx_val, eis_val):
    """Classify the current bar into Pati's exact Spider Dashboard status badge."""
    abs_m = abs(mtf_score)
    if chop_val > TMV_MAX_CHOP_IDX + 4.0 or adx_val < 15.0 or abs(pilot_rank) <= TMV_CHOP_DEADBAND:
        return "CHOP / AVOID", "CHOP"
    if mtf_score >= TMV_OVERHEATED_SCORE:
        return "OVERHEATED BULL (BOOK)", "OVERHEATED_BULL"
    if mtf_score <= -TMV_OVERHEATED_SCORE:
        return "OVERHEATED BEAR (BOOK)", "OVERHEATED_BEAR"
    if mtf_score >= TMV_STRONG_SCORE and pilot_rank >= TMV_PILOT_EXTREME_RANK and exec_rank >= TMV_EXEC_TF_MIN_RANK:
        return "EXTREME BULL (+12..+15)", "SUPER_BULL"
    if mtf_score <= -TMV_STRONG_SCORE and pilot_rank <= -TMV_PILOT_EXTREME_RANK and exec_rank <= -TMV_EXEC_TF_MIN_RANK:
        return "EXTREME BEAR (-12..-15)", "SUPER_BEAR"
    if mtf_score >= TMV_ENTRY_MIN_SCORE and pilot_rank >= TMV_PILOT_MIN_RANK_INTRADAY and exec_rank >= TMV_EXEC_TF_MIN_RANK:
        return "PRIME BULL (BUY CE)", "PRIME_BULL"
    if mtf_score <= -TMV_ENTRY_MIN_SCORE and pilot_rank <= -TMV_PILOT_MIN_RANK_INTRADAY and exec_rank <= -TMV_EXEC_TF_MIN_RANK:
        return "PRIME BEAR (BUY PE)", "PRIME_BEAR"
    if mtf_score > 25.0:
        return "MILD BULL (WAIT >=50)", "WAIT"
    if mtf_score < -25.0:
        return "MILD BEAR (WAIT <=-50)", "WAIT"
    return "NEUTRAL / RANGE", "CHOP"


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

        direction = None
        if (min_mtf <= ms <= TMV_MAX_FRESH_ENTRY_SCORE
                and pr >= min_pilot
                and mr_tf >= min_mid
                and tr_tf >= min_top
                and er >= min_exec
                and ei == 1
                and sc["OBV_EMA"][i] == 1
                and sc["ST_3X"][i] == 1
                and sc["VWAP"][i] >= (0 if swing_mode else 1)
                and (not req_renko or sc["RENKO_FRACTAL"][i] == 1)
                and (not req_e55 or sc["EMA55_89"][i] == 1)):
            direction = "BULL"
        elif (-TMV_MAX_FRESH_ENTRY_SCORE <= ms <= -min_mtf
                and pr <= -min_pilot
                and mr_tf <= -min_mid
                and tr_tf <= -min_top
                and er <= -min_exec
                and ei == -1
                and sc["OBV_EMA"][i] == -1
                and sc["ST_3X"][i] == -1
                and sc["VWAP"][i] <= (0 if swing_mode else -1)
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

        r_mult = ((exit_px - entry_px) / eff_atr) if is_b else ((entry_px - exit_px) / eff_atr)
        t_rec = {
            "session": s_cur,
            "direction": direction,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "entry_dt": entry_dt,
            "exit_dt": dts[exit_idx],
            "entry_px": round(entry_px, 2),
            "exit_px": round(exit_px, 2),
            "sl_px": round(init_sl, 2),
            "target_px": round(entry_px + (2.5 * eff_atr if is_b else -2.5 * eff_atr), 2),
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
def build_dashboard_row(symbol, mtf_pkg, mode="STOCK_FNO", step=50, sector="NIFTY 50"):
    """Extract live/latest Spider Software Dashboard row with all 15 indicators + 6 TFs + Greeks."""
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
    day_chg_pct = ((c_last - prev_close) / max(prev_close, EPS)) * 100.0

    mtf_val = round(float(mtf_pkg["mtf_score"][last]), 1)
    pilot_net = int(mtf_pkg["tf_net"][mtf_pkg["base_tf"]][last])
    exec_net = int(mtf_pkg["tf_net"][mtf_pkg["exec_tf"]][last])
    bull_r = int(mat["bull_rank"][last])
    bear_r = int(mat["bear_rank"][last])
    chop_v = round(float(mat["chop"][last]), 1)
    adx_v = round(float(mat["adx"][last]), 1)
    atr_v = round(float(mat["atr"][last]), 2)
    eis_v = int(mat["eis"][last])
    eis_lbl = "GREEN" if eis_v == 1 else ("RED" if eis_v == -1 else "BLUE")
    rsi11_v = round(float(mat["rsi11"][last]), 1)

    badge, state_code = classify_tmv_state(mtf_val, pilot_net, exec_net, chop_v, adx_v, eis_v)
    dir_bias = "BULL" if mtf_val >= 0 else "BEAR"

    ind_map = {k: int(mat["scores"][k][last]) for k in INDICATOR_KEYS}
    tf_grid = {tf: int(mtf_pkg["tf_net"][tf][last]) for tf in mtf_pkg["tfs"]}

    strike_rec = recommend_rankdelta_strike(
        symbol, c_last, dir_bias, mtf_pkg["ivp"], mtf_pkg["hv_curr"],
        step=step, dte_days=(18 if "STOCK" in mode or "SWING" in mode else 4),
    )

    trades, active_t = evaluate_pati_trade_lifecycle(mtf_pkg, mode=mode, target_session=cur_s if not mtf_pkg["swing_mode"] else None)

    return {
        "symbol": symbol,
        "sector": sector,
        "ltp": round(c_last, 2),
        "day_chg_pct": round(day_chg_pct, 2),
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
        "obv_state": "BULL" if ind_map["OBV_EMA"] == 1 else ("BEAR" if ind_map["OBV_EMA"] == -1 else "FLAT"),
        "renko_state": "UP" if mat["renko_dir"][last] == 1 else ("DN" if mat["renko_dir"][last] == -1 else "FLAT"),
        "oi_quad": mtf_pkg["oi_quads"][last],
        "ivp": mtf_pkg["ivp"],
        "ivr": mtf_pkg["ivr"],
        "strike_rec": strike_rec,
        "badge": badge,
        "state_code": state_code,
        "active_trade": active_t,
        "session_trades": trades,
        "timestamp": df["Datetime"].values[last].strftime("%Y-%m-%d %H:%M") if hasattr(df["Datetime"].values[last], "strftime") else str(df["Datetime"].values[last]),
    }


# ==============================================================================
# 7. UPSTOX LIVE/HISTORICAL & YAHOO REAL-NSE DATA CONNECTORS
# ==============================================================================
def get_upstox_token():
    return os.environ.get(ENV_UPSTOX_TOKEN) or os.environ.get(ENV_FALLBACK_TOKEN) or ""


def fetch_yahoo_nse_candles(yahoo_symbol, interval="5m", range_str="60d"):
    """Fetch real NSE historical OHLCV candles from Yahoo Finance (no API key needed)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_symbol)}?interval={interval}&range={range_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    res = payload.get("chart", {}).get("result", [])
    if not res:
        return pd.DataFrame()
    r0 = res[0]
    ts_list = r0.get("timestamp") or []
    q = r0.get("indicators", {}).get("quote", [{}])[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    vols = q.get("volume") or []

    rows = []
    sess_map = {}
    for ts, bo, bh, bl, bc, bv in zip(ts_list, opens, highs, lows, closes, vols):
        if bo is None or bh is None or bl is None or bc is None or bc <= 0:
            continue
        dt = datetime.fromtimestamp(ts, tz=IST).replace(tzinfo=None)
        m_day = dt.hour * 60 + dt.minute
        if interval in ("5m", "15m", "60m") and (m_day < SESSION_OPEN_MIN or m_day > 15 * 60 + 25):
            continue
        s_str = dt.strftime("%Y-%m-%d")
        if s_str not in sess_map:
            sess_map[s_str] = len(sess_map)
        rows.append((dt, s_str, sess_map[s_str], m_day, float(bo), float(bh), float(bl), float(bc), float(bv or 0.0), 0.0))

    if not rows:
        return pd.DataFrame()
    cols = ["Datetime", "Session", "SessId", "Min", "Open", "High", "Low", "Close", "Volume", "OI"]
    return pd.DataFrame({c: [r[idx] for r in rows] for idx, c in enumerate(cols)})


_UPSTOX_MASTER_CACHE = None
_UPSTOX_SESSION_LOCAL = threading.local()


def _get_upstox_http():
    """Thread-local pooled requests.Session for Upstox v2 API."""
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


def load_upstox_nse_master():
    """
    Download and index Upstox NSE instrument master (NSE.json.gz) into:
      - eq_by_sym:   symbol -> NSE_EQ instrument_key
      - fut_by_sym:  symbol -> nearest-expiry NSE_FO FUT instrument_key (for live OI buildup!)
      - opt_expiries: symbol -> sorted list of expiry YYYY-MM-DD strings
      - opt_steps:   symbol -> strike step size (e.g. 50 for NIFTY, 100 for BANKNIFTY)
      - fno_symbols: sorted list of all active NSE F&O underlying symbols
    """
    global _UPSTOX_MASTER_CACHE
    if _UPSTOX_MASTER_CACHE is not None:
        return _UPSTOX_MASTER_CACHE

    url = f"{MASTER_BASE_URL}/NSE.json.gz"
    raw_bytes = None
    sess = _get_upstox_http()
    if sess is not None:
        r = sess.get(url, timeout=45)
        r.raise_for_status()
        raw_bytes = r.content
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw_bytes = resp.read()

    items = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    today_ms = int(datetime.now(IST).replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)

    eq_by_sym = {}
    fut_cands = {}
    opt_strikes = {}
    opt_expiries = {}

    for it in items:
        seg = it.get("segment")
        itype = it.get("instrument_type")
        ikey = it.get("instrument_key")
        if not ikey:
            continue
        if seg == "NSE_EQ" and itype == "EQ":
            tsym = str(it.get("trading_symbol") or "").upper()
            if tsym:
                eq_by_sym[tsym] = ikey
        elif seg == "NSE_FO":
            usym = str(it.get("underlying_symbol") or it.get("name") or "").upper()
            exp_ms = it.get("expiry")
            if not usym or not isinstance(exp_ms, (int, float)) or exp_ms < today_ms:
                continue
            if itype == "FUT":
                fut_cands.setdefault(usym, []).append((int(exp_ms), ikey))
            elif itype in ("CE", "PE"):
                exp_dt = datetime.fromtimestamp(exp_ms / 1000.0, tz=IST).strftime("%Y-%m-%d")
                opt_expiries.setdefault(usym, set()).add(exp_dt)
                sp = it.get("strike_price")
                if sp is not None:
                    opt_strikes.setdefault(usym, set()).add(float(sp))

    fut_by_sym = {}
    for sym, lst in fut_cands.items():
        lst.sort(key=lambda x: x[0])
        fut_by_sym[sym] = lst[0][1]

    opt_steps = {}
    for sym, sset in opt_strikes.items():
        slist = sorted(sset)
        diffs = [round(slist[k + 1] - slist[k], 2) for k in range(len(slist) - 1) if slist[k + 1] > slist[k]]
        if diffs:
            # Most common minimum strike interval
            opt_steps[sym] = min(diffs)

    _UPSTOX_MASTER_CACHE = {
        "eq_by_sym": eq_by_sym,
        "fut_by_sym": fut_by_sym,
        "opt_expiries": {k: sorted(v) for k, v in opt_expiries.items()},
        "opt_steps": opt_steps,
        "fno_symbols": sorted(fut_by_sym.keys()),
    }
    return _UPSTOX_MASTER_CACHE


def fetch_upstox_option_chain_metrics(underlying_key, expiry_date, spot_px, direction, ivp_fallback):
    """
    Query Upstox v2 Live Option Chain (/v2/option/chain) to extract:
      - Total Put-Call Ratio (PCR = Sum(PE OI) / Sum(CE OI))
      - Nearest ATM / ITM live Option IV, Delta, Gamma, Theta, Vega, LTP & OI
    Gracefully returns None if unavailable (caller falls back to Black-Scholes RankDelta).
    """
    tok = get_upstox_token()
    sess = _get_upstox_http()
    if not tok or sess is None or not expiry_date:
        return None
    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    try:
        url = f"{API_HOST}/v2/option/chain"
        r = sess.get(url, headers=headers, params={"instrument_key": underlying_key, "expiry_date": expiry_date}, timeout=12)
        if r.status_code != 200:
            return None
        chain = r.json().get("data") or []
        if not chain:
            return None
    except Exception:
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
        # Target strike: ATM if IVP<=55, 1-step ITM (~1% ITM) if IVP>55
        target_k = spot_px * (0.992 if (want_itm and direction == "BULL") else (1.008 if (want_itm and direction == "BEAR") else 1.0))
        dist = abs(strike - target_k)
        side_node = row.get(side_key) or {}
        md = side_node.get("market_data") or {}
        gk = side_node.get("option_greeks") or {}
        if dist < best_dist and float(md.get("ltp") or 0.0) > 0:
            best_dist = dist
            best_opt = {
                "strike": int(strike),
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


def fetch_upstox_candles(instrument_key, interval="1minute", from_date=None, to_date=None, include_intraday=True):
    """Fetch live + historical OHLCV+OI candles from Upstox v2 API using UPSTOX_ACCESS_TOKEN."""
    tok = get_upstox_token()
    sess = _get_upstox_http()
    if not tok or sess is None:
        return pd.DataFrame()
    headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
    enc_key = urllib.parse.quote(instrument_key, safe="")
    today_d = datetime.now(IST).date()
    to_d = to_date or today_d
    from_d = from_date or (to_d - timedelta(days=25))
    all_raw = []

    try:
        url_h = f"{API_HOST}/v2/historical-candle/{enc_key}/{interval}/{to_d.strftime('%Y-%m-%d')}/{from_d.strftime('%Y-%m-%d')}"
        r = sess.get(url_h, headers=headers, timeout=20)
        if r.status_code == 200:
            all_raw.extend(r.json().get("data", {}).get("candles", []) or [])
    except Exception:
        pass

    if include_intraday and to_d == today_d:
        try:
            url_i = f"{API_HOST}/v2/historical-candle/intraday/{enc_key}/{interval}"
            r2 = sess.get(url_i, headers=headers, timeout=15)
            if r2.status_code == 200:
                all_raw.extend(r2.json().get("data", {}).get("candles", []) or [])
        except Exception:
            pass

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
        m_day = dt.hour * 60 + dt.minute
        if m_day < SESSION_OPEN_MIN or m_day > SESSION_CLOSE_MIN:
            continue
        oi_v = float(row[6]) if len(row) >= 7 and row[6] is not None else 0.0
        parsed[dt] = (float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5] or 0.0), oi_v)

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


# ==============================================================================
# 8. SPIDER-SOFTWARE-STYLE CONSOLE MATRIX & INTERACTIVE HTML DASHBOARD
# ==============================================================================
def print_spider_console_dashboard(rows, mode, title_extra=""):
    """Print Asit Baran Pati's Spider Software 15-Indicator & 6-TF TMV Console Matrix."""
    if not rows:
        print("No symbols evaluated.")
        return

    bulls = [r for r in rows if r["mtf_score"] >= TMV_ENTRY_MIN_SCORE]
    bears = [r for r in rows if r["mtf_score"] <= -TMV_ENTRY_MIN_SCORE]
    overheated = [r for r in rows if abs(r["mtf_score"]) >= TMV_OVERHEATED_SCORE]
    adv = sum(1 for r in rows if r["day_chg_pct"] > 0)
    dec = len(rows) - adv
    ts_str = rows[0]["timestamp"]

    print("\n" + "=" * 148)
    print(f"  SYSTEM 5.0 — ASIT BARAN PATI SPIDER TMV 15-INDICATOR DASHBOARD [{mode}] {title_extra}")
    print(f"  Snapshot: {ts_str} IST | Breadth: {adv} Adv / {dec} Dec | Prime Bull (>=+50): {len(bulls)} | Prime Bear (<=-50): {len(bears)} | Overheated (>=75): {len(overheated)}")
    print("=" * 148)
    tfs = list(rows[0]["tf_grid"].keys())
    tf_hdr = " ".join(f"{tf:>4}" for tf in tfs)
    print(f"{'Symbol':<12} {'LTP':>9} {'Chg%':>7} | {'MTF':>6} {'B/R':>5} | {tf_hdr} | {'ADX':>4} {'CHOP':>4} {'EIS':<5} {'OBV':<4} {'OI':<3} {'PCR':>4} {'IVP':>3} | {'Strike (RankDelta)':<22} | {'Status'}")
    print("-" * 148)

    sorted_rows = sorted(rows, key=lambda r: abs(r["mtf_score"]), reverse=True)
    for r in sorted_rows:
        tf_vals = " ".join(f"{r['tf_grid'][tf]:+4d}" for tf in tfs)
        sr = r["strike_rec"]
        stk_txt = f"{sr['contract']} Δ{sr['abs_delta']:.2f}"
        pcr_txt = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "  --"
        print(
            f"{r['symbol']:<12} {r['ltp']:9.2f} {r['day_chg_pct']:+6.2f}% | "
            f"{r['mtf_score']:+6.1f} {r['bull_rank']:2d}/{r['bear_rank']:<2d} | {tf_vals} | "
            f"{r['adx']:4.1f} {r['chop']:4.1f} {r['eis']:<5} {r['obv_state']:<4} {r['oi_quad']:<3} {pcr_txt:>4} {r['ivp']:3.0f} | "
            f"{stk_txt:<22} | {r['badge']}"
        )
    print("=" * 148)


def generate_spider_html_dashboard(rows, mode, out_path=HTML_DASHBOARD_PATH, backtest_summary=None):
    """
    Generate an interactive Spider Software (IRIS/ACE) Dark-Terminal HTML Dashboard:
      - Market Breadth & Sectoral Heatmap Cards
      - Filterable / Searchable 15-Indicator Matrix (every single indicator cell colored!)
      - 6-Timeframe TMV Score Matrix (5m, 15m, 30m, 75m, 180m, 1D + Composite Score /100)
      - RankDelta Options Desk (IV-adaptive ATM/ITM strike, Delta/Gamma/Theta/Vega, IVP/IVR, OI Quad, PCR)
      - Live Active Trade Anchor / SL / Target / R-Multiple Monitor
    """
    if not rows:
        return ""
    sorted_rows = sorted(rows, key=lambda r: r["mtf_score"], reverse=True)
    tfs = list(sorted_rows[0]["tf_grid"].keys())
    ts_str = sorted_rows[0]["timestamp"]
    adv = sum(1 for r in sorted_rows if r["day_chg_pct"] > 0)
    dec = len(sorted_rows) - adv
    prime_bull = sum(1 for r in sorted_rows if r["state_code"] in ("PRIME_BULL", "SUPER_BULL"))
    prime_bear = sum(1 for r in sorted_rows if r["state_code"] in ("PRIME_BEAR", "SUPER_BEAR"))
    overheated = sum(1 for r in sorted_rows if "OVERHEATED" in r["state_code"])

    # Sector aggregation heatmap
    sec_buckets = {}
    for r in sorted_rows:
        sec_buckets.setdefault(r["sector"], []).append(r["mtf_score"])
    sec_cards = []
    for sec, vals in sorted(sec_buckets.items(), key=lambda kv: sum(kv[1]) / len(kv[1]), reverse=True):
        avg_s = sum(vals) / len(vals)
        cls = "sec-bull" if avg_s >= 35 else ("sec-bear" if avg_s <= -35 else "sec-neu")
        sec_cards.append(
            f"<div class='sec-card {cls}'><div class='sec-name'>{html.escape(sec)}</div>"
            f"<div class='sec-val'>{avg_s:+.1f}</div><div class='sec-cnt'>{len(vals)} scrips</div></div>"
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
        return "c-flat"

    ind_th = "".join(f"<th title='{html.escape(desc)}'>{html.escape(lbl)}</th>" for _, lbl, _, desc in INDICATOR_SPECS)
    tf_th = "".join(f"<th>{html.escape(tf)}</th>" for tf in tfs)

    body_trs = []
    for r in sorted_rows:
        sr = r["strike_rec"]
        tf_tds = "".join(f"<td class='{_tf_cls(r['tf_grid'][tf])}'>{r['tf_grid'][tf]:+d}</td>" for tf in tfs)
        ind_tds = "".join(
            f"<td class='{_cell_cls(r['indicators'][k])}'>{'+1' if r['indicators'][k] > 0 else ('-1' if r['indicators'][k] < 0 else '0')}</td>"
            for k in INDICATOR_KEYS
        )
        cat = "bull" if r["mtf_score"] >= 50 else ("bear" if r["mtf_score"] <= -50 else "chop")
        if abs(r["mtf_score"]) >= 75:
            cat += " hot"
        if r.get("active_trade"):
            cat += " live"
        eis_cls = "c-bull" if r["eis"] == "GREEN" else ("c-bear" if r["eis"] == "RED" else "c-flat")
        pcr_s = f"{r['pcr']:.2f}" if r.get("pcr") is not None else "--"
        at = r.get("active_trade")
        if at:
            at_html = f"<span class='{'c-bull' if at['r_mult'] >= 0 else 'c-bear'}'>{at['direction']} {at['r_mult']:+.2f}R</span><span class='sub'>Anch {at['entry_px']:.1f} | SL {at['sl_px']:.1f}</span>"
        else:
            at_html = "<span class='c-flat'>--</span>"
        body_trs.append(
            f"<tr data-cat='{cat}' data-sym='{html.escape(r['symbol'].lower())}'>"
            f"<td class='sym-col'><b>{html.escape(r['symbol'])}</b><span class='sub'>{html.escape(r['sector'])}</span></td>"
            f"<td>{r['ltp']:.2f}</td>"
            f"<td class='{'c-bull' if r['day_chg_pct'] >= 0 else 'c-bear'}'>{r['day_chg_pct']:+.2f}%</td>"
            f"<td class='{_mtf_cls(r['mtf_score'])}'><b>{r['mtf_score']:+.1f}</b></td>"
            f"<td>{r['bull_rank']}/{r['bear_rank']}</td>"
            f"{tf_tds}"
            f"<td class='{eis_cls}'>{r['eis']}</td>"
            f"<td>{r['adx']:.1f} / {r['chop']:.1f}</td>"
            f"<td class='{_oi_cls(r['oi_quad'])}'>{r['oi_quad']} / {pcr_s}</td>"
            f"<td>{r['ivp']:.0f} / {r['ivr']:.0f}</td>"
            f"<td class='opt-col'><b>{html.escape(sr['contract'])}</b><span class='sub'>{sr['moneyness']} | Δ{sr['abs_delta']:.2f} Γ{sr['gamma']:.4f} Θ{sr['theta']:.1f}</span></td>"
            f"<td>{at_html}</td>"
            f"<td><span class='badge b-{r['state_code'].lower()}'>{html.escape(r['badge'])}</span></td>"
            f"{ind_tds}"
            f"</tr>"
        )

    bt_html = ""
    if backtest_summary:
        bt_html = f"<div class='bt-banner'>{html.escape(backtest_summary)}</div>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>System 5.0 — Asit Baran Pati Spider TMV 15-Indicator Dashboard ({html.escape(mode)})</title>
<style>
  body {{ margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:#0b111b; color:#e2e8f0; }}
  .wrap {{ max-width:100%; padding:18px 22px; }}
  .hdr {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:14px; margin-bottom:16px; }}
  .hdr h1 {{ margin:0; font-size:20px; letter-spacing:0.3px; color:#f8fafc; }}
  .hdr .meta {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
  .kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:8px; padding:10px 14px; }}
  .kpi .k-lbl {{ font-size:11px; text-transform:uppercase; color:#94a3b8; }}
  .kpi .k-val {{ font-size:20px; font-weight:700; margin-top:3px; }}
  .sec-grid {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; }}
  .sec-card {{ padding:8px 12px; border-radius:6px; min-width:128px; border:1px solid #1e293b; }}
  .sec-bull {{ background:#064e3b66; border-color:#10b981; }}
  .sec-bear {{ background:#7f1d1d66; border-color:#ef4444; }}
  .sec-neu {{ background:#1e293b66; }}
  .sec-name {{ font-size:10px; font-weight:600; color:#cbd5e1; }}
  .sec-val {{ font-size:15px; font-weight:700; }}
  .sec-cnt {{ font-size:10px; color:#94a3b8; }}
  .bt-banner {{ background:#0f2942; border:1px solid #38bdf8; color:#e0f2fe; padding:10px 14px; border-radius:6px; font-size:12px; margin-bottom:14px; font-family:monospace; }}
  .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:12px; }}
  .btn {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:12px; font-weight:600; }}
  .btn.active, .btn:hover {{ background:#2563eb; border-color:#3b82f6; color:#fff; }}
  input.search {{ background:#0f172a; border:1px solid #334155; color:#f8fafc; padding:6px 10px; border-radius:6px; font-size:12px; width:200px; }}
  .tbl-wrap {{ overflow-x:auto; border:1px solid #1e293b; border-radius:8px; }}
  table {{ border-collapse:collapse; width:100%; font-size:11.5px; white-space:nowrap; }}
  th {{ background:#111827; color:#94a3b8; font-weight:600; padding:8px 7px; border-bottom:1px solid #334155; position:sticky; top:0; text-align:center; }}
  td {{ padding:6px 7px; border-bottom:1px solid #1e293b; text-align:center; }}
  tr:hover {{ background:#1e293b55; }}
  .sym-col, .opt-col {{ text-align:left; }}
  .sub {{ display:block; font-size:10px; color:#94a3b8; font-weight:400; }}
  .c-bull {{ color:#34d399; background:#064e3b44; font-weight:600; }}
  .c-bear {{ color:#f87171; background:#7f1d1d44; font-weight:600; }}
  .c-flat {{ color:#64748b; }}
  .tf-s-bull {{ background:#059669; color:#fff; font-weight:700; }}
  .tf-bull {{ background:#065f46; color:#a7f3d0; font-weight:600; }}
  .tf-s-bear {{ background:#dc2626; color:#fff; font-weight:700; }}
  .tf-bear {{ background:#7f1d1d; color:#fecaca; font-weight:600; }}
  .tf-flat {{ color:#94a3b8; }}
  .m-bull {{ background:#065f46; color:#6ee7b7; }}
  .m-bear {{ background:#7f1d1d; color:#fca5a5; }}
  .m-hot-b {{ background:#b45309; color:#fef3c7; }}
  .m-hot-r {{ background:#9a3412; color:#ffedd5; }}
  .m-neu {{ color:#94a3b8; }}
  .badge {{ padding:3px 7px; border-radius:4px; font-size:10px; font-weight:700; }}
  .b-super_bull, .b-prime_bull {{ background:#065f46; color:#6ee7b7; }}
  .b-super_bear, .b-prime_bear {{ background:#7f1d1d; color:#fca5a5; }}
  .b-overheated_bull, .b-overheated_bear {{ background:#92400e; color:#fde68a; }}
  .b-chop, .b-wait {{ background:#1e293b; color:#94a3b8; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1>SYSTEM 5.0 — ASIT BARAN PATI SPIDER TMV 15-INDICATOR & RANKDELTA DASHBOARD</h1>
      <div class="meta">Mode: {html.escape(mode)} | Snapshot: {html.escape(ts_str)} IST | Rules: Entry 50..74 (Exec TF >= 6) | Extreme Pilot +/-12..15 | Overheated Exit >= 75 | OBV EMA(10/20) + Elder EIS + Renko/Fractals + OI Quad/PCR + IVP Strike Selector</div>
    </div>
  </div>
  {bt_html}
  <div class="kpi-row">
    <div class="kpi"><div class="k-lbl">Market Breadth</div><div class="k-val" style="color:#38bdf8">{adv} Adv / {dec} Dec</div></div>
    <div class="kpi"><div class="k-lbl">Prime Bull (>=+50)</div><div class="k-val" style="color:#34d399">{prime_bull}</div></div>
    <div class="kpi"><div class="k-lbl">Prime Bear (<=-50)</div><div class="k-val" style="color:#f87171">{prime_bear}</div></div>
    <div class="kpi"><div class="k-lbl">Overheated (>=75)</div><div class="k-val" style="color:#fbbf24">{overheated}</div></div>
    <div class="kpi"><div class="k-lbl">Indicators / Timeframes</div><div class="k-val">15 Ind × {len(tfs)} TFs</div></div>
  </div>
  <div class="sec-grid">{"".join(sec_cards)}</div>
  <div class="controls">
    <button class="btn active" onclick="filt('all',this)">All ({len(sorted_rows)})</button>
    <button class="btn" onclick="filt('bull',this)">Prime Bull (>=+50)</button>
    <button class="btn" onclick="filt('bear',this)">Prime Bear (<=-50)</button>
    <button class="btn" onclick="filt('hot',this)">Overheated (>=75)</button>
    <button class="btn" onclick="filt('live',this)">Active Trades</button>
    <input class="search" id="q" placeholder="Filter symbol..." oninput="applySearch()"/>
  </div>
  <div class="tbl-wrap">
    <table id="tbl">
      <thead>
        <tr>
          <th>Symbol / Sector</th><th>LTP</th><th>Day%</th><th>MTF /100</th><th>Bull/Bear</th>
          {tf_th}
          <th>EIS</th><th>ADX/CHOP</th><th>OI / PCR</th><th>IVP/IVR</th><th>RankDelta Strike</th><th>Active Trade</th><th>TMV Signal</th>
          {ind_th}
        </tr>
      </thead>
      <tbody>{"".join(body_trs)}</tbody>
    </table>
  </div>
</div>
<script>
let curCat='all';
function filt(c,el){{ curCat=c; document.querySelectorAll('.btn').forEach(b=>b.classList.remove('active')); el.classList.add('active'); applySearch(); }}
function applySearch(){{
  const q=(document.getElementById('q').value||'').toLowerCase();
  document.querySelectorAll('#tbl tbody tr').forEach(tr=>{{
    const cats=(tr.dataset.cat||'').split(' ');
    const okC=(curCat==='all')||cats.includes(curCat);
    const okQ=!q||(tr.dataset.sym||'').includes(q);
    tr.style.display=(okC&&okQ)?'':'none';
  }});
}}
</script>
</body>
</html>"""
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(doc)
    return doc


def _should_send_system5_email(prime_bull_rows, prime_bear_rows):
    """Zero-Empty-Email Guard: NEVER send an email when 0 qualifying setups exist."""
    return (len(prime_bull_rows) + len(prime_bear_rows)) > 0


def send_spider_email(rows, mode, html_doc):
    """Send Spider TMV HTML Dashboard via Gmail SMTP only when qualifying setups exist."""
    bulls = [r for r in rows if r["state_code"] in ("PRIME_BULL", "SUPER_BULL")]
    bears = [r for r in rows if r["state_code"] in ("PRIME_BEAR", "SUPER_BEAR")]
    if ZERO_EMPTY_EMAIL_GUARD and not _should_send_system5_email(bulls, bears):
        print("[System5 Email] Skipped: 0 qualifying Prime Bull/Bear setups (Zero-Empty-Email Guard).")
        return False

    sender = os.environ.get(ENV_SENDER_EMAIL, "")
    pwd = os.environ.get(ENV_SENDER_PASSWORD, "")
    rcpt = os.environ.get(ENV_RECIPIENT_EMAIL, "")
    if not (sender and pwd and rcpt):
        print("[System5 Email] SMTP credentials not configured in env; saved HTML locally instead.")
        return False

    msg = EmailMessage()
    msg["Subject"] = f"[System5 Asit Baran Pati TMV {mode}] Prime Bull: {len(bulls)} | Prime Bear: {len(bears)}"
    msg["From"] = sender
    msg["To"] = rcpt
    msg.set_content(f"System 5.0 Spider TMV Dashboard ({mode}): {len(bulls)} Prime Bull, {len(bears)} Prime Bear setups.")
    msg.add_alternative(html_doc, subtype="html")
    msg.add_attachment(html_doc.encode("utf-8"), maintype="text", subtype="html", filename=f"System5_Spider_{mode}.html")

    host = os.environ.get(ENV_SMTP_SERVER, DEFAULT_SMTP_SERVER)
    port = int(os.environ.get(ENV_SMTP_PORT, DEFAULT_SMTP_PORT))
    with smtplib.SMTP_SSL(host, port, timeout=30) as srv:
        srv.login(sender, pwd)
        srv.send_message(msg)
    print(f"[System5 Email] Sent to {rcpt} (Bull:{len(bulls)} Bear:{len(bears)}).")
    return True


# ==============================================================================
# 9. REAL-DATA BACKTEST & UPSTOX LIVE/HISTORICAL ORCHESTRATOR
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
        f"REAL NSE BACKTEST [{mode}] ({tag}): {nt} trades (Morn:{morn} Aft:{nt-morn}) | "
        f"Win Rate: {wr:.1f}% | Net R: {net_r:+.2f}R ({(net_r/nt if nt else 0.0):+.2f}R/tr) | "
        f"Profit Factor: {pf:.2f} | Avg MAE: {avg_mae:+.2f}R | NoDrop(MAE>=-0.60R): {nodrop:.1f}%"
    )


def run_yahoo_real_nse_backtest(mode="STOCK_FNO", n_days_oos=20, save_html=True, sync_nifty=True):
    """
    Run a complete, zero-mock historical verification of Asit Baran Pati's System 5.0
    directly on REAL NSE historical candles from Yahoo Finance (60d 5m for Intraday,
    1-Year 1h for Swing) and generate the full Spider Software HTML Dashboard!
    """
    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    is_idx_only = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    interval = "60m" if swing_mode else "5m"
    rng = "1y" if swing_mode else "60d"

    universe = [u for u in DEFAULT_YAHOO_UNIVERSE if (u[3] == "INDEX" if is_idx_only else True)]
    print(f"[System 5.0] Fetching real NSE {interval} ({rng}) candles for {len(universe)} symbols ({mode})...", flush=True)

    data_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(universe))) as ex:
        futs = {ex.submit(fetch_yahoo_nse_candles, y_sym, interval, rng): (y_sym, name, step, kind) for y_sym, name, step, kind in universe}
        for f in concurrent.futures.as_completed(futs):
            y_sym, name, step, kind = futs[f]
            try:
                df = f.result()
                if df is not None and len(df) >= 40:
                    data_map[name] = (df, step, kind)
            except Exception as e:
                print(f"  [warn] {name}: {e}")

    # Build NIFTY market-sync direction map for STOCK_FNO / CASH_EQUITY
    nifty_sync_map = None
    if sync_nifty and (not is_idx_only) and "NIFTY" in data_map:
        nf_pkg = build_mtf_tmv_dashboard_series(data_map["NIFTY"][0], swing_mode=swing_mode)
        if nf_pkg is not None:
            nf_dts = list(nf_pkg["df"]["Datetime"])
            nf_ms = nf_pkg["mtf_score"]
            nifty_sync_map = {}
            for k, dt_k in enumerate(nf_dts):
                if nf_ms[k] >= 25.0:
                    nifty_sync_map[dt_k] = "BULL"
                elif nf_ms[k] <= -25.0:
                    nifty_sync_map[dt_k] = "BEAR"

    all_trades = []
    dashboard_rows = []
    for _, name, step, kind in universe:
        if name not in data_map:
            continue
        df, stp, knd = data_map[name]
        mtf_pkg = build_mtf_tmv_dashboard_series(df, swing_mode=swing_mode)
        if mtf_pkg is None:
            continue

        sec = "NIFTY BANK" if name == "BANKNIFTY" else ("NIFTY 50" if name == "NIFTY" else STOCK_TO_SECTOR.get(name, "NIFTY 50"))
        row = build_dashboard_row(name, mtf_pkg, mode=mode, step=stp, sector=sec)
        if row:
            dashboard_rows.append(row)

        if (not is_idx_only) and knd == "INDEX":
            continue

        sessions = sorted(mtf_pkg["df"]["Session"].unique().tolist())
        sync_arg = None if knd == "INDEX" else nifty_sync_map
        if swing_mode:
            trs, _ = evaluate_pati_trade_lifecycle(mtf_pkg, mode=mode, target_session=None, market_sync_by_dt=sync_arg)
            for t in trs:
                t["symbol"] = name
                all_trades.append(t)
        else:
            eval_sessions = sessions[-n_days_oos:] if n_days_oos > 0 else sessions[5:]
            for s_str in eval_sessions:
                trs, _ = evaluate_pati_trade_lifecycle(mtf_pkg, mode=mode, target_session=s_str, market_sync_by_dt=sync_arg)
                for t in trs:
                    t["symbol"] = name
                    all_trades.append(t)

    summary = _summarize_trades(all_trades, mode, f"{rng} {interval}")
    print("\n" + summary)
    print_spider_console_dashboard(dashboard_rows, mode, title_extra=f"| {rng} {interval}")
    if save_html and dashboard_rows:
        out_file = f"System5_Spider_{mode}.html"
        generate_spider_html_dashboard(dashboard_rows, mode, out_path=out_file, backtest_summary=summary)
        print(f"[System 5.0] Interactive Spider Dashboard saved -> {out_file}")
    return all_trades, dashboard_rows, summary


def _build_upstox_scan_targets(mode, master):
    """Build full Upstox scan list (Sectoral Indices + F&O Futures for OI / EQ for cash)."""
    targets = []
    # Always include Sectoral Indices for Spider Sectoral Heatmap & NIFTY Breadth Sync
    for sname, ikey in SECTOR_INDEX_KEYS.items():
        u_sym = "NIFTY" if sname == "NIFTY 50" else ("BANKNIFTY" if sname == "NIFTY BANK" else ("FINNIFTY" if sname == "NIFTY FIN SERVICE" else sname))
        stp = master["opt_steps"].get(u_sym, 50)
        targets.append((sname, ikey, ikey, u_sym, stp, sname, "INDEX"))

    if mode in ("INDEX_OPTIONS", "SWING_INDEX"):
        return targets

    # Add F&O stocks (prefer near-month FUT key so candles carry LIVE Open Interest for LB/SB/SC/LU!)
    fno_syms = [s for s in master["fno_symbols"] if s not in ("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50")]
    for sym in fno_syms:
        if mode == "CASH_EQUITY":
            ikey = master["eq_by_sym"].get(sym)
            u_key = ikey
        else:
            ikey = master["fut_by_sym"].get(sym) or master["eq_by_sym"].get(sym)
            u_key = master["eq_by_sym"].get(sym) or ikey
        if not ikey:
            continue
        stp = master["opt_steps"].get(sym, 20)
        sec = STOCK_TO_SECTOR.get(sym, "NIFTY 50")
        targets.append((sym, ikey, u_key, sym, stp, sec, "STOCK"))
    return targets


def run_upstox_live_scanner(mode="STOCK_FNO", send_email=True, max_stocks=80):
    """
    Run COMPLETE LIVE Asit Baran Pati Spider TMV & RankDelta Dashboard via Upstox v2 API:
      - Downloads NSE instrument master (Sectoral Indices + Active F&O Futures with Live OI)
      - Computes 15-Indicator x 6-TF TMV Matrix for every index & stock
      - Enriches qualifying setups with LIVE Upstox Option Chain PCR, IV, Delta, Gamma, Theta, Vega
      - Generates full Interactive Spider HTML Dashboard + Zero-Empty-Email SMTP Alert
    """
    tok = get_upstox_token()
    if not tok:
        print("[System 5.0] UPSTOX_ACCESS_TOKEN not set — running live Spider scan on Yahoo Finance NSE feed.")
        _, rows, summary = run_yahoo_real_nse_backtest(mode=mode, n_days_oos=5, save_html=True)
        if send_email and rows:
            html_doc = generate_spider_html_dashboard(rows, mode, out_path=HTML_DASHBOARD_PATH, backtest_summary=summary)
            send_spider_email(rows, mode, html_doc)
        return rows

    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    candle_iv = "30minute" if swing_mode else "1minute"
    lookback_days = 180 if swing_mode else 25
    today_d = datetime.now(IST).date()
    from_d = today_d - timedelta(days=lookback_days)

    print(f"[System 5.0] Loading Upstox NSE Instrument Master & scanning LIVE Spider TMV [{mode}]...", flush=True)
    master = load_upstox_nse_master()
    targets = _build_upstox_scan_targets(mode, master)
    if max_stocks > 0:
        idx_t = [t for t in targets if t[6] == "INDEX"]
        stk_t = [t for t in targets if t[6] == "STOCK"][:max_stocks]
        targets = idx_t + stk_t

    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(targets)))) as ex:
        futs = {
            ex.submit(fetch_upstox_candles, ikey, candle_iv, from_d, today_d, True): (name, ikey, u_key, u_sym, stp, sec, kind)
            for name, ikey, u_key, u_sym, stp, sec, kind in targets
        }
        for f in concurrent.futures.as_completed(futs):
            name, ikey, u_key, u_sym, stp, sec, kind = futs[f]
            try:
                df = f.result()
                if df is None or len(df) < 30:
                    continue
                pkg = build_mtf_tmv_dashboard_series(df, swing_mode=swing_mode)
                if pkg is None:
                    continue
                row = build_dashboard_row(name, pkg, mode=mode, step=stp, sector=sec)
                if not row:
                    continue
                # Enrich top trending setups + main indices with LIVE Upstox Option Chain PCR & Greeks
                exps = master["opt_expiries"].get(u_sym) or []
                if exps and (abs(row["mtf_score"]) >= 45.0 or u_sym in ("NIFTY", "BANKNIFTY", "FINNIFTY")):
                    oc = fetch_upstox_option_chain_metrics(
                        u_key, exps[0], row["ltp"], "BULL" if row["mtf_score"] >= 0 else "BEAR", row["ivp"]
                    )
                    if oc:
                        row["pcr"] = oc["pcr"]
                        if oc.get("best_opt"):
                            bo = oc["best_opt"]
                            opt_t = "CE" if row["mtf_score"] >= 0 else "PE"
                            row["strike_rec"].update({
                                "contract": f"{u_sym} {bo['strike']} {opt_t} ({exps[0]})",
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

    print_spider_console_dashboard(rows, mode, title_extra="| UPSTOX LIVE")
    html_doc = generate_spider_html_dashboard(rows, mode, out_path=HTML_DASHBOARD_PATH)
    print(f"[System 5.0] Live Interactive Spider Dashboard saved -> {HTML_DASHBOARD_PATH}")
    if send_email and rows:
        send_spider_email(rows, mode, html_doc)
    return rows


def run_upstox_historical_backtest(mode="STOCK_FNO", from_str="", to_str="", max_stocks=50, sync_nifty=True):
    """Run historical backtest via Upstox v2 API for exact date range (compatible with --backtest --from --to)."""
    tok = get_upstox_token()
    if not tok:
        print("[System 5.0] UPSTOX_ACCESS_TOKEN not set — falling back to Yahoo NSE historical backtest.")
        return run_yahoo_real_nse_backtest(mode=mode, n_days_oos=20, save_html=True, sync_nifty=sync_nifty)

    to_d = datetime.strptime(to_str, "%Y-%m-%d").date() if to_str else datetime.now(IST).date()
    from_d = datetime.strptime(from_str, "%Y-%m-%d").date() if from_str else (to_d - timedelta(days=10))
    swing_mode = mode in ("SWING_FNO", "SWING_INDEX")
    warmup_d = from_d - timedelta(days=(180 if swing_mode else 25))
    candle_iv = "30minute" if swing_mode else "1minute"

    master = load_upstox_nse_master()
    targets = _build_upstox_scan_targets(mode, master)
    if max_stocks > 0:
        targets = [t for t in targets if t[6] == "INDEX"] + [t for t in targets if t[6] == "STOCK"][:max_stocks]

    data_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(WORKERS, max(1, len(targets)))) as ex:
        futs = {ex.submit(fetch_upstox_candles, t[1], candle_iv, warmup_d, to_d, False): t for t in targets}
        for f in concurrent.futures.as_completed(futs):
            t = futs[f]
            try:
                df = f.result()
                if df is not None and len(df) >= 40:
                    data_map[t[0]] = (df, t)
            except Exception:
                continue

    nifty_sync = None
    if sync_nifty and "NIFTY 50" in data_map:
        nf_pkg = build_mtf_tmv_dashboard_series(data_map["NIFTY 50"][0], swing_mode=swing_mode)
        if nf_pkg is not None:
            nifty_sync = {
                dt_k: ("BULL" if nf_pkg["mtf_score"][k] >= 25.0 else "BEAR")
                for k, dt_k in enumerate(nf_pkg["df"]["Datetime"])
                if abs(nf_pkg["mtf_score"][k]) >= 25.0
            }

    all_trades, rows = [], []
    f_str, t_str = from_d.strftime("%Y-%m-%d"), to_d.strftime("%Y-%m-%d")
    is_idx_only = mode in ("INDEX_OPTIONS", "SWING_INDEX")
    for name, (df, t) in data_map.items():
        pkg = build_mtf_tmv_dashboard_series(df, swing_mode=swing_mode)
        if pkg is None:
            continue
        r = build_dashboard_row(name, pkg, mode=mode, step=t[4], sector=t[5])
        if r:
            rows.append(r)
        if (not is_idx_only) and t[6] == "INDEX":
            continue
        sync_arg = None if t[6] == "INDEX" else nifty_sync
        if swing_mode:
            trs, _ = evaluate_pati_trade_lifecycle(pkg, mode=mode, target_session=None, market_sync_by_dt=sync_arg)
            for tr in trs:
                if f_str <= tr["session"] <= t_str:
                    tr["symbol"] = name
                    all_trades.append(tr)
        else:
            eval_s = [s for s in sorted(pkg["df"]["Session"].unique().tolist()) if f_str <= s <= t_str]
            for s_str in eval_s:
                trs, _ = evaluate_pati_trade_lifecycle(pkg, mode=mode, target_session=s_str, market_sync_by_dt=sync_arg)
                for tr in trs:
                    tr["symbol"] = name
                    all_trades.append(tr)

    summary = _summarize_trades(all_trades, mode, f"UPSTOX {f_str}..{t_str}")
    print("\n" + summary)
    print_spider_console_dashboard(rows, mode, title_extra=f"| UPSTOX {f_str}..{t_str}")
    if rows:
        out_f = f"System5_Spider_{mode}.html"
        generate_spider_html_dashboard(rows, mode, out_path=out_f, backtest_summary=summary)
    return all_trades, rows, summary


# ==============================================================================
# 10. CLI ENTRYPOINT
# ==============================================================================
def main():
    p = argparse.ArgumentParser(description="System 5.0 — Asit Baran Pati 15-Indicator Spider TMV & RankDelta Engine")
    p.add_argument("--mode", default=TRADING_MODE, choices=list(MODE_RISK_PROFILES.keys()), help="Trading mode")
    p.add_argument("--backtest", action="store_true", help="Run historical backtest (Upstox if token set, else Yahoo NSE)")
    p.add_argument("--yahoo-backtest", action="store_true", help="Run historical backtest directly on real NSE Yahoo candles")
    p.add_argument("--from", dest="from_date", default="", help="Start date YYYY-MM-DD (for --backtest)")
    p.add_argument("--to", dest="to_date", default="", help="End date YYYY-MM-DD (for --backtest)")
    p.add_argument("--days", type=int, default=20, help="Intraday evaluation days (for --yahoo-backtest)")
    p.add_argument("--max-stocks", type=int, default=80, help="Max F&O stocks in Upstox live/historical scan (0 = all)")
    p.add_argument("--no-nifty-sync", action="store_true", help="Disable NIFTY market-breadth sync filter")
    p.add_argument("--no-email", action="store_true", help="Skip sending SMTP email alerts")
    args = p.parse_args()

    if args.yahoo_backtest:
        run_yahoo_real_nse_backtest(mode=args.mode, n_days_oos=args.days, save_html=True, sync_nifty=not args.no_nifty_sync)
    elif args.backtest:
        run_upstox_historical_backtest(
            mode=args.mode, from_str=args.from_date, to_str=args.to_date,
            max_stocks=args.max_stocks, sync_nifty=not args.no_nifty_sync,
        )
    else:
        run_upstox_live_scanner(
            mode=args.mode, send_email=(SEND_EMAIL_ALERTS and not args.no_email), max_stocks=args.max_stocks
        )


if __name__ == "__main__":
    main()
