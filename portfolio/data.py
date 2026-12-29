"""Universe + market data loading (yfinance / NSE). No Streamlit imports."""
from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TICKER_CSV = "nse_tickers.csv"
NSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"

# Built-in fallback (current Nifty 50 constituents). NOTE: today's constituents -> survivorship bias in backtests.
NIFTY50 = {
    "RELIANCE": "Reliance Industries", "TCS": "Tata Consultancy Services", "HDFCBANK": "HDFC Bank",
    "INFY": "Infosys", "ICICIBANK": "ICICI Bank", "HINDUNILVR": "Hindustan Unilever", "ITC": "ITC",
    "SBIN": "State Bank of India", "BHARTIARTL": "Bharti Airtel", "KOTAKBANK": "Kotak Mahindra Bank",
    "LT": "Larsen & Toubro", "AXISBANK": "Axis Bank", "ASIANPAINT": "Asian Paints", "MARUTI": "Maruti Suzuki",
    "SUNPHARMA": "Sun Pharmaceutical", "TITAN": "Titan Company", "ULTRACEMCO": "UltraTech Cement",
    "BAJFINANCE": "Bajaj Finance", "NESTLEIND": "Nestle India", "WIPRO": "Wipro", "HCLTECH": "HCL Technologies",
    "M&M": "Mahindra & Mahindra", "NTPC": "NTPC", "POWERGRID": "Power Grid Corp", "TATASTEEL": "Tata Steel",
    "TECHM": "Tech Mahindra", "ONGC": "Oil & Natural Gas Corp", "COALINDIA": "Coal India",
    "ADANIENT": "Adani Enterprises", "ADANIPORTS": "Adani Ports", "JSWSTEEL": "JSW Steel",
    "BAJAJFINSV": "Bajaj Finserv", "GRASIM": "Grasim Industries", "CIPLA": "Cipla", "DRREDDY": "Dr. Reddy's Labs",
    "EICHERMOT": "Eicher Motors", "HEROMOTOCO": "Hero MotoCorp", "HINDALCO": "Hindalco Industries",
    "BRITANNIA": "Britannia Industries", "APOLLOHOSP": "Apollo Hospitals", "DIVISLAB": "Divi's Laboratories",
    "INDUSINDBK": "IndusInd Bank", "TATACONSUMER": "Tata Consumer Products", "SBILIFE": "SBI Life Insurance",
    "HDFCLIFE": "HDFC Life Insurance", "BPCL": "Bharat Petroleum", "TRENT": "Trent", "BEL": "Bharat Electronics",
    "SHRIRAMFIN": "Shriram Finance", "BAJAJ-AUTO": "Bajaj Auto",
}


def normalize_universe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        raise ValueError("CSV needs a SYMBOL column")
    if "SERIES" in df.columns:  # mainboard equity only (drop SME / bonds / etc.)
        df = df[df["SERIES"].astype(str).str.strip().isin(["EQ", "BE"])]
    name_col = next((c for c in ("NAME OF COMPANY", "NAME", "COMPANY") if c in df.columns), None)
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip().str.upper()
    df["NAME"] = df[name_col].astype(str).str.strip() if name_col else df["SYMBOL"]
    df = df[["SYMBOL", "NAME"]].drop_duplicates("SYMBOL").sort_values("SYMBOL").reset_index(drop=True)
    df["TICKER"] = df["SYMBOL"] + ".NS"
    df["LABEL"] = df["SYMBOL"] + " — " + df["NAME"]
    return df


def fetch_nse_list() -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
               "Accept": "text/csv,*/*", "Referer": "https://www.nseindia.com/"}
    r = requests.get(NSE_URL, headers=headers, timeout=20)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def load_universe(use_local: bool, uploaded_bytes: bytes | None = None):
    """Returns (universe_df, source_description, warnings)."""
    warns = []
    if uploaded_bytes:
        try:
            return normalize_universe(pd.read_csv(io.BytesIO(uploaded_bytes))), "uploaded CSV", warns
        except Exception as e:
            warns.append(f"Uploaded CSV invalid ({e}); using other source.")
    if use_local and os.path.exists(TICKER_CSV):
        try:
            return normalize_universe(pd.read_csv(TICKER_CSV)), f"local {TICKER_CSV}", warns
        except Exception:
            pass
    try:
        raw = fetch_nse_list()
        raw.to_csv(TICKER_CSV, index=False)
        return normalize_universe(raw), "live NSE list", warns
    except Exception:
        pass
    fb = pd.DataFrame({"SYMBOL": list(NIFTY50), "NAME": list(NIFTY50.values()), "SERIES": "EQ"})
    return normalize_universe(fb), "built-in Nifty 50 (NSE download failed)", warns


def to_yahoo_ticker(t: str) -> str:
    t = t.strip().upper()
    if not t:
        return ""
    return t if t.endswith((".NS", ".BO")) or t.startswith("^") else t + ".NS"


def _naive(idx) -> pd.DatetimeIndex:
    return pd.to_datetime(idx).tz_localize(None)


def download_market_data(tickers: tuple, years: int):
    """Returns (close, volume) DataFrames (adjusted close)."""
    data = yf.download(list(tickers), period=f"{years}y", interval="1d",
                       auto_adjust=True, progress=False, threads=True)
    if data is None or data.empty:
        return pd.DataFrame(), pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        close, vol = data["Close"], data["Volume"]
    else:  # single ticker, older yfinance
        close = data[["Close"]].rename(columns={"Close": tickers[0]})
        vol = data[["Volume"]].rename(columns={"Volume": tickers[0]})
    close = close.dropna(axis=1, how="all")
    close.index = _naive(close.index)
    vol = vol.reindex(columns=close.columns)
    vol.index = _naive(vol.index)
    return close, vol


def download_benchmark(years: int) -> pd.Series:
    d = yf.download("^NSEI", period=f"{years}y", interval="1d", auto_adjust=True, progress=False)
    if d is None or d.empty:
        return pd.Series(dtype=float)
    c = d["Close"]
    c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    c.index = _naive(c.index)
    return c.dropna()


def clean_prices(prices: pd.DataFrame, min_coverage: float = 0.8):
    """Drop tickers with too little history; forward-fill short gaps. Rows are NOT dropped here
    (stocks listed later keep leading NaNs) so the backtester can use each stock's full history."""
    counts = prices.notna().sum()
    keep = counts[counts >= min_coverage * counts.max()].index
    dropped = [c for c in prices.columns if c not in keep]
    return prices[keep].ffill(limit=5), dropped


def fetch_market_caps(tickers) -> pd.Series:
    """Current market caps (for the Black-Litterman prior). NaN where unavailable."""
    def one(t):
        try:
            fi = yf.Ticker(t).fast_info
            for key in ("market_cap", "marketCap"):
                try:
                    return t, float(fi[key])
                except Exception:
                    continue
        except Exception:
            pass
        return t, np.nan
    with ThreadPoolExecutor(8) as ex:
        return pd.Series(dict(ex.map(one, list(tickers))))
