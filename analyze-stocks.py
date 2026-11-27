"""

Example:
python analyze-stocks.py --vol_momentum_min 0.5 sndk mrna dell mu stx mrvl wdc intc lite hpe mpc amd vlo panw ter ftnt amat psx lrcx ntap fix apa ddog glw tgt

get-technical-data.py
Fetches per-ticker technical indicators and market-wide sentiment data,
writing one JSON file per ticker plus a single market file.

Output files (datafiles/):
  {TICKER}.json  — one file per ticker (fetch_ticker_data)
  __market.json  — single record of market-wide conditions (fetch_market_indicators)
  __etfs.json    — sector ETF snapshot (fetch_etf_data)

All output files include a generatedAt timestamp (local timezone).

--- TICKER DATA ---
Per-ticker fields pulled via yfinance:
  Price & range:
    - Current price, 52W low/high, % from each, range position (0-100)
  Momentum:
    - RSI (7), RSI (14)
    - MACD (12/26/9) with histogram, current state (bullish/bearish), and crossover event
  Moving averages:
    - Price vs 50D SMA (% above/below + direction)
    - Price vs 200D SMA (% above/below + direction)
  Volume & volatility:
    - Latest volume, 20D avg volume, volume/avg ratio
    - ATR (7), ATR (14), ATR % of price for both
    - Beta (24M)
  Short interest:
    - Short % of float, days to cover
  Fundamentals:
    - Earnings date

--- SECTOR ETF DATA ---
Fetched once for breadth / rotation context:
  - XLK XLF XLE XLV XLI XLY XLP XLB XLU XLRE XLC
  Per ETF: price, 52W range position, RSI-14, MACD (12/26/9),
           % vs 20/50/200D SMA, 200D SMA trend, volume/avg ratio, RS vs SPY (10D, 20D)

--- MARKET-WIDE DATA ---
Fetched once, not tied to any individual ticker:
  - S&P 500 price, 200D SMA, % above/below, SMA trend (^GSPC)
  - VIX level + 1Y percentile rank (^VIX)
  - VVIX level + 1Y percentile rank (^VVIX)
  - HYG price, 1Y percentile, % vs 20D SMA, trend
  - ES futures price, 1Y percentile, % vs 20D SMA, trend (ES=F)
  - NQ futures price, 1Y percentile, % vs 20D SMA, trend (NQ=F)
  - SOX price, 1Y percentile, % vs 20D SMA, trend (^SOX)
  - CNN Fear & Greed Index: composite score, rating, 1W/1M history,
    and all seven sub-indicators (momentum, price strength, price breadth,
    put/call, VIX, junk bond demand, safe haven demand)

Usage:
    pip install yfinance pandas numpy scipy fear-greed requests-cache
    python get-technical-data.py --tickers=AAPL,MSFT,NVDA
"""

import os
import json
import argparse
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import fear_greed as fg
import requests_cache
from datetime import date, datetime
from scipy.stats import percentileofscore

warnings.filterwarnings("ignore")

_parser = argparse.ArgumentParser()
_parser.add_argument("tickers_positional",      nargs="*",  default=[])
_parser.add_argument("--tickers",               default=None)
_parser.add_argument("--position_size",         type=int,   default=10000)
_parser.add_argument("--short_int_pct_max",     type=float, default=0.15)
_parser.add_argument("--dtc_max",               type=int,   default=7)
_parser.add_argument("--vol_momentum_min",      type=float, default=0.5)
_parser.add_argument("--earnings_window_days",  type=int,   default=7)
args = _parser.parse_args()

if args.tickers:
    tickers = args.tickers.split(",")
elif args.tickers_positional:
    tickers = [t for item in args.tickers_positional for t in item.split(",")]
else:
    tickers = []

TICKERS = sorted(set(t.upper().replace(".", "-") for t in tickers if t.strip()))

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLB", "XLU", "XLRE", "XLC"]

_CACHE_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_DATAFILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datafiles")
os.makedirs(_CACHE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Price-history derived indicators
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = 14) -> float | None:
    if len(close) < period + 1:
        return None
    delta = close.diff()
    # Wilder's smoothing (alpha = 1/period), matching standard RSI (TradingView, etc.)
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2)


def compute_macd(close: pd.Series) -> dict:
    exp12 = close.ewm(span=12, adjust=False).mean()
    exp26 = close.ewm(span=26, adjust=False).mean()
    macd = exp12 - exp26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal

    # macd_state: current sign of the histogram (MACD above/below signal line right now)
    state = "bullish" if histogram.iloc[-1] > 0 else "bearish"

    # macd_crossover: only set when MACD actually crossed the signal line in the last 3 bars
    h = histogram.iloc[-3:]
    if h.iloc[-1] > 0 and h.iloc[0] <= 0:
        crossover = "bullish"
    elif h.iloc[-1] < 0 and h.iloc[0] >= 0:
        crossover = "bearish"
    else:
        crossover = None

    return {
        "macd": round(float(macd.iloc[-1]), 4),
        "macd_signal_line": round(float(signal.iloc[-1]), 4),
        "macd_histogram": round(float(histogram.iloc[-1]), 4),
        "macd_state": state,
        "macd_crossover": crossover,
    }


def compute_atr(df: pd.DataFrame) -> dict:
    high = df["High"].squeeze()
    low = df["Low"].squeeze()
    close = df["Close"].squeeze()
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    price = float(close.iloc[-1])
    # Wilder's smoothing (alpha = 1/period), matching standard ATR
    atr14 = round(float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]), 4)
    atr7  = round(float(tr.ewm(alpha=1 / 7,  adjust=False).mean().iloc[-1]), 4)
    return {
        "atr_14":         atr14,
        "atr_14_percent": round(atr14 / price * 100, 4) if price else None,
        "atr_7":          atr7,
        "atr_7_percent":  round(atr7  / price * 100, 4) if price else None,
    }


def compute_sma_metrics(close: pd.Series, window: int) -> dict:
    if len(close) < window:
        return {
            f"price_vs_{window}d_sma_pct": None,
            f"sma_{window}d_direction": None,
        }
    sma = close.rolling(window=window).mean()
    latest_sma = float(sma.iloc[-1])
    latest_price = float(close.iloc[-1])
    pct_above = round((latest_price / latest_sma - 1) * 100, 2)

    # Direction: is SMA itself rising vs 5 bars ago?
    valid_sma = sma.dropna()
    lookback = min(6, len(valid_sma) - 1)
    direction = "up" if lookback > 0 and latest_sma > float(valid_sma.iloc[-1 - lookback]) else "down"

    return {
        f"price_vs_{window}d_sma_pct": pct_above,
        f"sma_{window}d_direction": direction,
    }


def compute_52w_range(close: pd.Series) -> dict:
    w52 = close.tail(252)
    low = float(w52.min())
    high = float(w52.max())
    price = float(close.iloc[-1])
    pct_from_low = round((price / low - 1) * 100, 2)
    pct_from_high = round((price / high - 1) * 100, 2)
    range_position = round((price - low) / (high - low) * 100, 2) if high != low else None
    return {
        "52w_low": round(low, 2),
        "52w_high": round(high, 2),
        "pct_from_52w_low": pct_from_low,   # positive = above low
        "pct_from_52w_high": pct_from_high,  # negative = below high
        "52w_range_position_pct": range_position,  # 0=at low, 100=at high
    }


def compute_volume_ratio(df: pd.DataFrame, avg_window: int = 20) -> dict:
    # Use iloc[-2] if market is open today, iloc[-1] if closed
    vol = df["Volume"].squeeze()
    today = pd.Timestamp.now(tz="America/New_York").date()
    last_bar_date = vol.index[-1].date() if hasattr(vol.index[-1], 'date') else None
    is_today = (last_bar_date == today)
    ref_idx = -2 if is_today else -1
    raw_latest = vol.iloc[ref_idx]
    raw_avg = vol.iloc[-(avg_window + 1 + (1 if is_today else 0)):ref_idx].mean()
    latest_vol = float(raw_latest) if pd.notna(raw_latest) else None
    avg_vol = float(raw_avg) if pd.notna(raw_avg) else None
    ratio = round(latest_vol / avg_vol, 2) if (latest_vol is not None and avg_vol) else None
    return {
        "volume": int(latest_vol) if latest_vol is not None else None,
        "avg_volume_20d": int(avg_vol) if avg_vol is not None else None,
        "volume_vs_avg_ratio": ratio,
    }





def compute_rs_vs_spy(df_ticker: pd.DataFrame, df_spy: pd.DataFrame) -> dict:
    t = df_ticker["Close"].squeeze()
    s = df_spy["Close"].squeeze()
    combined = pd.DataFrame({"ticker": t, "spy": s}).dropna()

    def _rs(window):
        if len(combined) < window + 1:
            return None
        t_ret = combined["ticker"].iloc[-1] / combined["ticker"].iloc[-window] - 1
        s_ret = combined["spy"].iloc[-1] / combined["spy"].iloc[-window] - 1
        return round((1 + t_ret) / (1 + s_ret), 4) if (1 + s_ret) != 0 else None

    return {
        "rs_vs_spy_10d": _rs(10),
        "rs_vs_spy_20d": _rs(20),
    }


# ---------------------------------------------------------------------------
# yfinance .info derived
# ---------------------------------------------------------------------------

def get_info_fields(info: dict) -> dict:
    price = info.get("currentPrice") or info.get("regularMarketPrice")
    short_pct = info.get("shortPercentOfFloat")
    return {
        "price": round(float(price), 2) if price else None,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "beta_24m": info.get("beta"),
        "short_interest_pct_float": round(short_pct * 100, 2) if short_pct else None,
        "days_to_cover": info.get("shortRatio"),
    }


# ---------------------------------------------------------------------------
# Earnings date
# ---------------------------------------------------------------------------

def get_earnings_date(t: yf.Ticker) -> str | None:
    try:
        cal = t.calendar
        if cal is None:
            return None
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if ed and len(ed) > 0:
                v = ed[0]
                return str(v.date()) if hasattr(v, "date") else str(v)
        if hasattr(cal, "loc"):
            ed = cal.loc["Earnings Date"]
            v = ed.iloc[0]
            return str(v.date()) if hasattr(v, "date") else str(v)
    except Exception:
        pass
    return None



# ---------------------------------------------------------------------------
# Market-wide indicators (fetched once, applied to all records)
# ---------------------------------------------------------------------------

def get_sp500_vs_200ma(period: str = "2y") -> dict:
    """
    Download ^GSPC and compute S&P 500 position relative to its 200D SMA.

    Returns:
      sp500_price         – latest close
      sp500_200d_sma      – current 200D SMA value
      sp500_vs_200d_pct   – % above/below the 200D SMA (positive = above)
      sp500_200d_trend    – 'up' / 'down' based on SMA direction vs 5 bars ago
    """
    null = {"sp500_price": None, "sp500_200d_sma": None,
            "sp500_vs_200d_pct": None, "sp500_200d_trend": None}
    try:
        df = yf.download("^GSPC", period=period, interval="1d", progress=False)
        if df.empty:
            return null

        close = df["Close"].squeeze().dropna()
        if close.empty:
            return null
        sma200 = close.rolling(window=200).mean().dropna()

        if sma200.empty:
            return null

        price = round(float(close.iloc[-1]), 2)
        sma_val = round(float(sma200.iloc[-1]), 2)
        vs_pct = round((price / sma_val - 1) * 100, 2)

        lookback = min(5, len(sma200) - 1)
        trend = "up" if lookback > 0 and float(sma200.iloc[-1]) > float(sma200.iloc[-1 - lookback]) else ("down" if lookback > 0 else None)

        return {
            "sp500_price": price,
            "sp500_200d_sma": sma_val,
            "sp500_vs_200d_pct": vs_pct,
            "sp500_200d_trend": trend,
        }
    except Exception as e:
        print(f"  ^GSPC ERROR: {e!r}")
        return null


def get_vix(period: str = "1y") -> dict:
    """Download ^VIX and return current level + 1Y percentile rank."""
    try:
        df = yf.download("^VIX", period=period, interval="1d", progress=False)
        if df.empty:
            return {"vix": None, "vix_percentile": None}
        close = df["Close"].squeeze().dropna()
        if close.empty:
            return {"vix": None, "vix_percentile": None}
        current = round(float(close.iloc[-1]), 2)
        percentile = round(float(percentileofscore(close, current)), 1)
        return {"vix": current, "vix_percentile": percentile}
    except Exception as e:
        print(f"  ^VIX ERROR: {e!r}")
        return {"vix": None, "vix_percentile": None}


def get_vvix(period: str = "1y") -> dict:
    """Download ^VVIX and return current level + 1Y percentile rank."""
    try:
        df = yf.download("^VVIX", period=period, interval="1d", progress=False)
        if df.empty:
            return {"vvix": None, "vvix_percentile": None}
        close = df["Close"].squeeze().dropna()
        if close.empty:
            return {"vvix": None, "vvix_percentile": None}
        current = round(float(close.iloc[-1]), 2)
        percentile = round(float(percentileofscore(close, current)), 1)
        return {"vvix": current, "vvix_percentile": percentile}
    except Exception as e:
        print(f"  ^VVIX ERROR: {e!r}")
        return {"vvix": None, "vvix_percentile": None}




def get_hyg(period: str = "1y") -> dict:
    """
    Download HYG (iShares HY Corporate Bond ETF) as a credit / risk-sentiment gauge.

    Returns:
      hyg_price         – latest closing price
      hyg_1y_percentile – where today's price sits in the trailing 1Y range (0=low, 100=high)
      hyg_vs_20d_sma    – % above/below 20D SMA (positive = above)
      hyg_trend         – 'up' / 'down' based on 20D SMA direction vs 5 bars ago
    """
    try:
        df = yf.download("HYG", period=period, interval="1d", progress=False)
        if df.empty:
            return {"hyg_price": None, "hyg_1y_percentile": None,
                    "hyg_vs_20d_sma": None, "hyg_trend": None}

        close = df["Close"].squeeze().dropna()
        if close.empty:
            return {"hyg_price": None, "hyg_1y_percentile": None,
                    "hyg_vs_20d_sma": None, "hyg_trend": None}
        price = round(float(close.iloc[-1]), 2)
        percentile = round(float(percentileofscore(close, price)), 1)

        sma20 = close.rolling(window=20).mean()
        latest_sma = float(sma20.iloc[-1])
        vs_sma = round((price / latest_sma - 1) * 100, 2) if not pd.isna(latest_sma) and latest_sma != 0 else None

        valid_sma20 = sma20.dropna()
        lookback = min(5, len(valid_sma20) - 1)
        trend = "up" if lookback > 0 and latest_sma > float(valid_sma20.iloc[-1 - lookback]) else ("down" if lookback > 0 else None)

        return {
            "hyg_price": price,
            "hyg_1y_percentile": percentile,
            "hyg_vs_20d_sma": vs_sma,
            "hyg_trend": trend,
        }
    except Exception as e:
        print(f"  HYG ERROR: {e!r}")
        return {"hyg_price": None, "hyg_1y_percentile": None,
                "hyg_vs_20d_sma": None, "hyg_trend": None}


def _get_futures_or_index(symbol: str, prefix: str, period: str = "1y") -> dict:
    null = {f"{prefix}_price": None, f"{prefix}_1y_percentile": None,
            f"{prefix}_vs_20d_sma": None, f"{prefix}_trend": None}
    try:
        df = yf.download(symbol, period=period, interval="1d", progress=False)
        if df.empty:
            return null

        close = df["Close"].squeeze().dropna()
        if close.empty:
            return null
        price = round(float(close.iloc[-1]), 2)
        percentile = round(float(percentileofscore(close, price)), 1)

        sma20 = close.rolling(window=20).mean()
        latest_sma = float(sma20.iloc[-1])
        vs_sma = round((price / latest_sma - 1) * 100, 2) if not pd.isna(latest_sma) and latest_sma != 0 else None

        valid_sma20 = sma20.dropna()
        lookback = min(5, len(valid_sma20) - 1)
        trend = "up" if lookback > 0 and latest_sma > float(valid_sma20.iloc[-1 - lookback]) else ("down" if lookback > 0 else None)

        return {
            f"{prefix}_price": price,
            f"{prefix}_1y_percentile": percentile,
            f"{prefix}_vs_20d_sma": vs_sma,
            f"{prefix}_trend": trend,
        }
    except Exception as e:
        print(f"  {symbol} ERROR: {e!r}")
        return null


def get_es_futures() -> dict:
    return _get_futures_or_index("ES=F", "es_futures")


def get_nq_futures() -> dict:
    return _get_futures_or_index("NQ=F", "nq_futures")


def get_sox() -> dict:
    return _get_futures_or_index("^SOX", "sox")


def get_fear_greed() -> dict:
    """
    Fetch CNN Fear & Greed Index via the fear_greed package.

    Returns:
      fear_greed_score   – current score (0 = extreme fear, 100 = extreme greed)
      fear_greed_rating  – text label, e.g. 'Extreme Fear', 'Greed'
    """
    try:
        requests_cache.install_cache(
            os.path.join(_CACHE_DIR, "yf_daily"), expire_after=1800
        )
        data = fg.get()
        history = data.get("history", {})
        ind = data.get("indicators", {})

        def _ind(key):
            return ind.get(key, {})

        return {
            "fear_greed_score":                         round(data["score"], 1),
            "fear_greed_rating":                        data["rating"],
            "fear_greed_1w_ago":                        history.get("1w"),
            "fear_greed_1m_ago":                        history.get("1m"),
            # Sub-indicators
            "fear_greed_momentum_sp500_score":          _ind("market_momentum_sp500").get("score"),
            "fear_greed_momentum_sp500_rating":         _ind("market_momentum_sp500").get("rating"),
            "fear_greed_price_strength_score":          _ind("stock_price_strength").get("score"),
            "fear_greed_price_strength_rating":         _ind("stock_price_strength").get("rating"),
            "fear_greed_price_breadth_score":           _ind("stock_price_breadth").get("score"),
            "fear_greed_price_breadth_rating":          _ind("stock_price_breadth").get("rating"),
            "fear_greed_put_call_score":                _ind("put_call_options").get("score"),
            "fear_greed_put_call_rating":               _ind("put_call_options").get("rating"),
            "fear_greed_market_volatility_vix_score":   _ind("market_volatility_vix").get("score"),
            "fear_greed_market_volatility_vix_rating":  _ind("market_volatility_vix").get("rating"),
            "fear_greed_junk_bond_demand_score":        _ind("junk_bond_demand").get("score"),
            "fear_greed_junk_bond_demand_rating":       _ind("junk_bond_demand").get("rating"),
            "fear_greed_safe_haven_demand_score":       _ind("safe_haven_demand").get("score"),
            "fear_greed_safe_haven_demand_rating":      _ind("safe_haven_demand").get("rating"),
        }
    except Exception as e:
        print(f"  fear_greed ERROR: {e!r}")
        return {
            "fear_greed_score": None,                        "fear_greed_rating": None,
            "fear_greed_1w_ago": None,                       "fear_greed_1m_ago": None,
            "fear_greed_momentum_sp500_score": None,         "fear_greed_momentum_sp500_rating": None,
            "fear_greed_price_strength_score": None,         "fear_greed_price_strength_rating": None,
            "fear_greed_price_breadth_score": None,          "fear_greed_price_breadth_rating": None,
            "fear_greed_put_call_score": None,               "fear_greed_put_call_rating": None,
            "fear_greed_market_volatility_vix_score": None,  "fear_greed_market_volatility_vix_rating": None,
            "fear_greed_junk_bond_demand_score": None,       "fear_greed_junk_bond_demand_rating": None,
            "fear_greed_safe_haven_demand_score": None,      "fear_greed_safe_haven_demand_rating": None,
        }
    finally:
        requests_cache.uninstall_cache()


# ---------------------------------------------------------------------------
# Main fetch loop
# ---------------------------------------------------------------------------

def fetch_ticker_data(tickers: list[str], spy_data: pd.DataFrame) -> list[dict]:

    results = []
    for ticker in tickers:
        print(f"  {ticker:<6}", end=" ", flush=True)
        try:
            pass_fail = "OK"
            fail_reasons = []
    
            t = yf.Ticker(ticker)
            df = yf.download(ticker, period="1y", interval="1d", progress=False)

            if df.empty:
                print("NO DATA")
                results.append({"ticker": ticker, "error": "no_price_data"})
                continue

            close = df["Close"].squeeze().dropna()
            info = t.info

            record = {"ticker": ticker}

            # Price / info fields (daily)
            record.update(get_info_fields(info))
            industry = record.get("industry") or ""
            if any(kw in industry for kw in ("Biotech", "Pharma", "Drug Manufacturer")):
                fail_reasons.append(industry)
                pass_fail = "FAIL"
            short_pct = record.get("short_interest_pct_float")
            if short_pct is not None and short_pct > args.short_int_pct_max * 100:
                fail_reasons.append(f"short interest {short_pct}")
                pass_fail = "FAIL"
            days_to_cover = record.get("days_to_cover")
            if days_to_cover is not None and days_to_cover > args.dtc_max:
                fail_reasons.append(f"days to cover {days_to_cover}")
                pass_fail = "FAIL"

            # 52W range
            record.update(compute_52w_range(close))

            # Volume vs avg
            record.update(compute_volume_ratio(df))
            vol_momentum = record.get("volume_vs_avg_ratio")
            if vol_momentum is not None and vol_momentum < args.vol_momentum_min:
                fail_reasons.append(f"vol momentum {vol_momentum}")
                pass_fail = "FAIL"
            avg_vol = record.get("avg_volume_20d")
            price = record.get("price")
            if avg_vol is not None and price:
                min_vol_liquidity = args.position_size * 100 / price
                if avg_vol < min_vol_liquidity:
                    fail_reasons.append(f"vol {avg_vol} < min liquidity {min_vol_liquidity:.0f}")
                    pass_fail = "FAIL"

            # RSI-7 (daily session)
            record["rsi_7"] = compute_rsi(close, period=7)

            # RSI-14
            record["rsi_14"] = compute_rsi(close, period=14)

            # MACD (daily)
            record.update(compute_macd(close))
            if record.get("macd_state") == "bearish":
                fail_reasons.append("MACD bearish")
                pass_fail = "FAIL"

            # ATR-7 and ATR-14 (daily)
            record.update(compute_atr(df))

            # SMA metrics (daily)
            record.update(compute_sma_metrics(close, 50))
            record.update(compute_sma_metrics(close, 200))

            # Relative strength vs SPY (daily)
            record.update(compute_rs_vs_spy(df, spy_data))

            # Earnings date (daily)
            record["earnings_date"] = get_earnings_date(t)
            if record["earnings_date"]:
                try:
                    days_to_earnings = (date.fromisoformat(record["earnings_date"]) - date.today()).days
                    if 0 < days_to_earnings < args.earnings_window_days:
                        fail_reasons.append(f"earnings {record['earnings_date']}")
                        pass_fail = "FAIL"
                except ValueError:
                    pass

            if pass_fail == "OK":
                print(pass_fail)
                results.append(record)
            else:
                print(", ".join(fail_reasons))

        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"ticker": ticker, "error": str(e)})

    return results

def fetch_market_indicators() -> tuple[dict, pd.DataFrame]:
    print("Downloading SPY (relative strength baseline)...")
    try:
        spy_data = yf.download("SPY", period="1y", interval="1d", progress=False)
    except Exception as e:
        print(f"  SPY ERROR: {e!r} — RS vs SPY will be null for all tickers")
        spy_data = pd.DataFrame()
    if spy_data.empty:
        print("  SPY WARNING: no data returned — RS vs SPY will be null for all tickers")

    print("Downloading S&P 500 vs 200D MA...")
    sp500_data = get_sp500_vs_200ma()

    print("Downloading VIX...")
    vix_data = get_vix()

    print("Downloading VVIX...")
    vvix_data = get_vvix()

    print("Downloading HYG (credit / risk sentiment)...")
    hyg_data = get_hyg()

    print("Downloading ES futures...")
    es_data = get_es_futures()

    print("Downloading NQ futures...")
    nq_data = get_nq_futures()

    print("Downloading SOX...")
    sox_data = get_sox()

    print("Fetching Fear & Greed Index...")
    fear_greed_data = get_fear_greed()

    record = {}
    record.update(sp500_data)
    record.update(vix_data)
    record.update(vvix_data)
    record.update(hyg_data)
    record.update(es_data)
    record.update(nq_data)
    record.update(sox_data)
    record.update(fear_greed_data)
    print("OK")
    return record, spy_data


# ---------------------------------------------------------------------------
# Sector ETF snapshot
# ---------------------------------------------------------------------------

def fetch_etf_data(spy_data: pd.DataFrame) -> list[dict]:
    print("Downloading sector ETFs...")
    results = []
    for ticker in SECTOR_ETFS:
        print(f"  {ticker:<6}", end=" ", flush=True)
        try:
            df = yf.download(ticker, period="1y", interval="1d", progress=False)
            if df.empty:
                print("NO DATA")
                results.append({"ticker": ticker, "error": "no_price_data"})
                continue

            close = df["Close"].squeeze().dropna()
            record = {"ticker": ticker}
            record["price"] = round(float(close.iloc[-1]), 2)
            record.update(compute_52w_range(close))
            record["rsi_14"] = compute_rsi(close, period=14)
            record.update(compute_macd(close))
            record.update(compute_sma_metrics(close, 20))
            record.update(compute_sma_metrics(close, 50))
            record.update(compute_sma_metrics(close, 200))
            record.update(compute_volume_ratio(df))
            record.update(compute_rs_vs_spy(df, spy_data))
            print("OK")
            results.append(record)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"ticker": ticker, "error": str(e)})
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    now = datetime.now().astimezone()
    generated_at = now.strftime("%Y-%m-%d %H:%M:%S %Z")
    run_dir = os.path.join(_DATAFILES_DIR, now.strftime("%Y-%m-%d-%H"))
    os.makedirs(run_dir, exist_ok=True)

    print(f"  tickers              : {', '.join(TICKERS)}")
    print(f"  position_size        : {args.position_size}")
    print(f"  short_int_pct_max    : {args.short_int_pct_max:.0%}")
    print(f"  dtc_max              : {args.dtc_max}")
    print(f"  vol_momentum_min     : {args.vol_momentum_min}")
    print(f"  earnings_window_days : {args.earnings_window_days}")
    print()

    print(f"Fetching market indicators\n")
    market, spy_data = fetch_market_indicators()
    market["generatedAt"] = generated_at
    f_market = os.path.join(run_dir, "__market.json")
    try:
        with open(f_market, "w") as f:
            json.dump(market, f, indent=2, default=str)
    except OSError as e:
        print(f"  WARNING: could not write {f_market}: {e}")

    print()
    etf_records = fetch_etf_data(spy_data)
    for record in etf_records:
        record["generatedAt"] = generated_at
    f_etfs = os.path.join(run_dir, "__etfs.json")
    try:
        with open(f_etfs, "w") as f:
            json.dump(etf_records, f, indent=2, default=str)
    except OSError as e:
        print(f"  WARNING: could not write {f_etfs}: {e}")

    ticker_records = []
    if TICKERS:
        print(f"\nFetching ticker data\n")
        for record in fetch_ticker_data(TICKERS, spy_data):
            record["generatedAt"] = generated_at
            filepath = os.path.join(run_dir, f"{record['ticker']}.json")
            try:
                with open(filepath, "w") as f:
                    json.dump(record, f, indent=2, default=str)
            except OSError as e:
                print(f"  WARNING: could not write {filepath}: {e}")
            ticker_records.append(record)
    passing_tickers = [r["ticker"] for r in ticker_records if "error" not in r]
    f_composite = os.path.join(run_dir, "__tickers.json")
    try:
        with open(f_composite, "w") as f:
            json.dump({"tickers": passing_tickers, "records": ticker_records}, f, indent=2, default=str)
    except OSError as e:
        print(f"  WARNING: could not write {f_composite}: {e}")
    print(f"  Passing tickers ({len(passing_tickers)}): {', '.join(passing_tickers)}")
    print(f"\nOutput written to: {run_dir}")
