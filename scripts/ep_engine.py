"""
ep_engine.py — EP Loop Methodology (v2) Core Engine & Static JSON Exporter.

Implements every rule in EP Loop Methodology (v2):
- Corporate action back-adjustment via NSE prev_close vs prior raw close
- NEW EP, Persistent EP, Sustained EP, Failed, Expired state machine
- Market Regime Strip (MIDSML 400, Nifty 500, Breadth, 50-DMA slopes)
- RS Leaders screener
- Zero-look-ahead Track Record (5/10/15/20d windows x +5/+10/+20/+30d horizons)
- Per-ticker Audit JSONs
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_bhavcopy"
INDEX_CSV = DATA_DIR / "index_history.csv"
RESULTS_CSV = DATA_DIR / "results_calendar.csv"

CRORE = 1e7
NEW_EP_PCT = 0.04
NEW_EP_VOL_MULT = 5.0
NEW_EP_VOL_LOOKBACK = 50
NEW_EP_CLOSE_STRENGTH = 0.40  # Top 60% of high-low range => (C - L)/(H - L) >= 0.40
NEW_EP_MIN_TV = 50 * CRORE
NEW_EP_MIN_PRICE = 100.0

PERSIST_PCT = 0.03
PERSIST_MIN_TV = 20 * CRORE
EXPIRE_SESSIONS = 50

SUST_MIN_PCT = 0.01
SUST_MAX_PCT = 0.03
SUST_MIN_TV = 10 * CRORE

RS_MIN_PRICE = 100.0
RS_MIN_AVG_TV = 30 * CRORE
RS_MIN_EXCESS = 20.0

WINDOWS = [5, 10, 15, 20]
HORIZONS = [5, 10, 20, 30]


def round_or_none(v, digits=2):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), digits)


def load_all_bhavcopies() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No bhavcopy files found in {RAW_DIR}")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["date"].astype(str)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")
    return df.reset_index(drop=True)


def back_adjust_corporate_actions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detects splits, bonuses, and rights by comparing NSE's prev_close on day t
    against the raw close on day t-1. Back-adjusts earlier prices & volumes so
    DMAs, RS, and returns are undistorted, while keeping raw prices for day-of rules.
    """
    df = df.sort_values(["symbol", "date"]).copy()
    prev_raw_close = df.groupby("symbol")["close"].shift(1)

    # Adjustment ratio for day t relative to day t-1
    ratio = np.where(
        prev_raw_close.notna() & (prev_raw_close > 0) & (df["prev_close"] > 0),
        df["prev_close"] / prev_raw_close,
        1.0,
    )
    # Ignore tiny rounding noise (< 0.5%)
    ratio = np.where(np.abs(ratio - 1.0) < 0.005, 1.0, ratio)
    df["_ratio"] = ratio

    # Cumulative adjustment factor backwards from the latest date
    def _cum_factor(s: pd.Series) -> pd.Series:
        arr = s.to_numpy(dtype=float)
        fac = np.ones(len(arr), dtype=float)
        running = 1.0
        for i in range(len(arr) - 1, 0, -1):
            running *= arr[i]
            fac[i - 1] = running
        return pd.Series(fac, index=s.index)

    df["adj_factor"] = df.groupby("symbol", group_keys=False)["_ratio"].apply(_cum_factor)
    df["adj_close"] = df["close"] * df["adj_factor"]
    df["adj_prev_close"] = df["prev_close"] * df["adj_factor"]
    df["adj_volume"] = np.where(df["adj_factor"] > 0, df["volume"] / df["adj_factor"], df["volume"])
    df.drop(columns=["_ratio"], inplace=True)
    return df


def load_index_history(dates: list[str]) -> pd.DataFrame:
    base = pd.DataFrame({"date": dates})
    if INDEX_CSV.exists():
        idx = pd.read_csv(INDEX_CSV)
        idx["date"] = idx["date"].astype(str)
        base = base.merge(idx, on="date", how="left")
    else:
        base["NIFTY500"] = np.nan
        base["MIDSMALL400"] = np.nan

    base = base.sort_values("date").reset_index(drop=True)
    for col in ["NIFTY500", "MIDSMALL400"]:
        base[f"{col}_ma50"] = base[col].rolling(50, min_periods=50).mean()
        base[f"{col}_ret30"] = (base[col] / base[col].shift(30) - 1.0) * 100.0
        base[f"{col}_ret60"] = (base[col] / base[col].shift(60) - 1.0) * 100.0
    return base


def load_results_map(date_to_idx: dict[str, int], dates: list[str]) -> dict[str, list[tuple[int, str]]]:
    """
    Returns {symbol: [(effective_session_idx, results_date_str), ...]}
    Results filed after 15:30 count from the next trading session.
    """
    res_map: dict[str, list[tuple[int, str]]] = defaultdict(list)
    if not RESULTS_CSV.exists():
        return res_map
    rdf = pd.read_csv(RESULTS_CSV)
    for _, row in rdf.iterrows():
        sym = str(row["symbol"]).strip().upper()
        rdate = str(row["results_date"]).strip()
        after_hrs = bool(row.get("after_hours", False))
        # Find first trading session >= rdate
        idx = None
        for i, d in enumerate(dates):
            if d >= rdate:
                idx = i + (1 if after_hrs else 0)
                break
        if idx is not None and idx < len(dates):
            res_map[sym].append((idx, rdate))
    return res_map


def nearest_results(res_list: list[tuple[int, str]], session_idx: int):
    best = None
    for r_idx, r_date in res_list:
        offset = session_idx - r_idx  # negative = results still to come
        if abs(offset) <= 3:
            if best is None or abs(offset) < abs(best["offset"]):
                best = {"date": r_date, "offset": int(offset)}
    return best


def compute_regime(df: pd.DataFrame, idx_df: pd.DataFrame) -> dict:
    # Breadth: share of NSE EQ stocks above their own 50-DMA
    valid_50 = df[df["dma50"].notna()]
    breadth_s = valid_50.groupby("date").apply(
        lambda g: float((g["adj_close"] > g["dma50"]).mean() * 100.0),
        include_groups=False,
    )
    idx_df = idx_df.copy()
    idx_df["breadth_pct"] = idx_df["date"].map(breadth_s)
    idx_df["breadth_chg10"] = idx_df["breadth_pct"] - idx_df["breadth_pct"].shift(10)

    regime = {}
    for i, row in idx_df.iterrows():
        d = row["date"]
        ms_above = None if pd.isna(row["MIDSMALL400_ma50"]) else bool(row["MIDSMALL400"] > row["MIDSMALL400_ma50"])
        n5_above = None if pd.isna(row["NIFTY500_ma50"]) else bool(row["NIFTY500"] > row["NIFTY500_ma50"])
        ms_rising = None
        n5_rising = None
        if i >= 10:
            prev_ms = idx_df.at[i - 10, "MIDSMALL400_ma50"]
            prev_n5 = idx_df.at[i - 10, "NIFTY500_ma50"]
            if pd.notna(row["MIDSMALL400_ma50"]) and pd.notna(prev_ms):
                ms_rising = bool(row["MIDSMALL400_ma50"] > prev_ms)
            if pd.notna(row["NIFTY500_ma50"]) and pd.notna(prev_n5):
                n5_rising = bool(row["NIFTY500_ma50"] > prev_n5)

        b_pct = round_or_none(row["breadth_pct"], 1)
        b_chg = round_or_none(row["breadth_chg10"], 1)

        if ms_above is None:
            phase = None
        elif ms_above:
            phase = "RISING"
        elif b_chg is not None and b_chg >= 0:
            phase = "FALLING_IMPROVING"
        elif b_chg is not None:
            phase = "FALLING_DETERIORATING"
        else:
            phase = "FALLING"

        regime[d] = {
            "phase": phase,
            "ms400": {"above": ms_above, "ma_rising": ms_rising},
            "n500": {"above": n5_above, "ma_rising": n5_rising},
            "breadth": {"pct": b_pct, "chg10": b_chg},
        }
    return regime


def build_all() -> None:
    print("Loading bhavcopies...")
    raw_df = load_all_bhavcopies()
    df = back_adjust_corporate_actions(raw_df)

    dates = sorted(df["date"].unique().tolist())
    date_to_idx = {d: i for i, d in enumerate(dates)}
    idx_df = load_index_history(dates)
    idx_by_date = idx_df.set_index("date").to_dict("index")
    results_map = load_results_map(date_to_idx, dates)

    # Pre-compute per-symbol rolling indicators
    print("Computing rolling DMAs, RS30/RS60, median volume, and turnover...")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = df.groupby("symbol", sort=False)

    df["daily_ret"] = (df["close"] / df["prev_close"]) - 1.0
    df["med_vol_50"] = g["adj_volume"].transform(lambda s: s.shift(1).rolling(NEW_EP_VOL_LOOKBACK, min_periods=NEW_EP_VOL_LOOKBACK).median())
    df["avg_tv_50"] = g["traded_value"].transform(lambda s: s.rolling(50, min_periods=20).mean())
    df["dma20"] = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["dma50"] = g["adj_close"].transform(lambda s: s.rolling(50, min_periods=50).mean())
    df["dma100"] = g["adj_close"].transform(lambda s: s.rolling(100, min_periods=100).mean())
    df["high_252"] = g["adj_close"].transform(lambda s: s.rolling(252, min_periods=252).max())
    df["ret30"] = g["adj_close"].transform(lambda s: (s / s.shift(30) - 1.0) * 100.0)
    df["ret60"] = g["adj_close"].transform(lambda s: (s / s.shift(60) - 1.0) * 100.0)

    n500_r30_map = idx_df.set_index("date")["NIFTY500_ret30"].to_dict()
    n500_r60_map = idx_df.set_index("date")["NIFTY500_ret60"].to_dict()
    df["rs30"] = df["ret30"] - df["date"].map(n500_r30_map)
    df["rs60"] = df["ret60"] - df["date"].map(n500_r60_map)

    # Day-before indicators (for NEW EP / Persistent EP tags)
    df["prev_rs30"] = g["rs30"].shift(1)
    df["prev_rs60"] = g["rs60"].shift(1)
    df["prev_above20"] = g.apply(lambda x: (x["adj_close"].shift(1) > x["dma20"].shift(1)).where(x["dma20"].shift(1).notna()), include_groups=False).reset_index(level=0, drop=True)
    df["prev_above50"] = g.apply(lambda x: (x["adj_close"].shift(1) > x["dma50"].shift(1)).where(x["dma50"].shift(1).notna()), include_groups=False).reset_index(level=0, drop=True)
    df["prev_above100"] = g.apply(lambda x: (x["adj_close"].shift(1) > x["dma100"].shift(1)).where(x["dma100"].shift(1).notna()), include_groups=False).reset_index(level=0, drop=True)

    # Regime
    regime = compute_regime(df, idx_df)

    # Containers for outputs
    daily_receipts = {d: {"date": d, "sections": {"new": [], "persistent": [], "sustained": []}} for d in dates}
    active_by_date = {d: [] for d in dates}
    rs_by_date = {d: [] for d in dates}
    audit_by_symbol = {}
    all_episodes = []

    print("Running EP Lifecycle State Machine...")
    for sym, sdf in df.groupby("symbol", sort=False):
        sdf = sdf.reset_index(drop=True)
        sym_res = results_map.get(sym, [])
        episodes = []
        live = None  # current live episode dict

        # Fast arrays for forward return lookups
        sym_dates = sdf["date"].tolist()
        sym_adj_close = sdf["adj_close"].to_numpy(dtype=float)

        for i in range(len(sdf)):
            row = sdf.iloc[i]
            d = row["date"]
            s_idx = date_to_idx[d]
            raw_c = float(row["close"])
            raw_h = float(row["high"])
            raw_l = float(row["low"])
            adj_c = float(row["adj_close"])
            adj_pc = float(row["adj_prev_close"])
            tv = float(row["traded_value"])
            ret = float(row["daily_ret"])
            med_v = row["med_vol_50"]
            vol_x = (float(row["adj_volume"]) / float(med_v)) if (pd.notna(med_v) and med_v > 0) else None
            hl_range = raw_h - raw_l
            close_str = ((raw_c - raw_l) / hl_range) if hl_range > 0 else (1.0 if ret >= 0 else 0.0)

            meets_new_ep = (
                ret >= NEW_EP_PCT
                and vol_x is not None
                and vol_x >= NEW_EP_VOL_MULT
                and close_str >= NEW_EP_CLOSE_STRENGTH
                and tv > NEW_EP_MIN_TV
                and raw_c > NEW_EP_MIN_PRICE
            )

            dma_prev = {
                "20": None if pd.isna(row["prev_above20"]) else bool(row["prev_above20"]),
                "50": None if pd.isna(row["prev_above50"]) else bool(row["prev_above50"]),
                "100": None if pd.isna(row["prev_above100"]) else bool(row["prev_above100"]),
            }
            dma_now = {
                "20": None if pd.isna(row["dma20"]) else bool(adj_c > float(row["dma20"])),
                "50": None if pd.isna(row["dma50"]) else bool(adj_c > float(row["dma50"])),
                "100": None if pd.isna(row["dma100"]) else bool(adj_c > float(row["dma100"])),
            }

            if live is not None:
                live["sessions"] += 1
                live["since_p"] += 1

                # Check Failed first
                if adj_c < live["floor"]:
                    live["status"] = "FAILED"
                    live["end_date"] = d
                    live["fail_session_offset"] = live["sessions"]
                    live["events"].append({"date": d, "type": "FAILED", "label": "Failed (closed below pre-EP close)"})
                    episodes.append(live)
                    live = None
                else:
                    # Check Persistent EP
                    is_p = (ret >= PERSIST_PCT) and (adj_c > live["anchor"]) and (tv > PERSIST_MIN_TV)
                    is_s = (SUST_MIN_PCT <= ret < SUST_MAX_PCT) and (adj_c > live["anchor"]) and (tv > SUST_MIN_TV)

                    if is_p:
                        live["p_count"] += 1
                        live["since_p"] = 0
                        live["p_offsets"].append(live["sessions"])
                        vs_ep = (adj_c / live["anchor"] - 1.0) * 100.0
                        daily_receipts[d]["sections"]["persistent"].append({
                            "ticker": sym,
                            "pct": round_or_none(ret * 100.0, 2),
                            "new_ep_date": live["new_ep_date"],
                            "count": live["p_count"],
                            "vs_new_ep": round_or_none(vs_ep, 1),
                            "sessions": live["sessions"],
                            "rs30": round_or_none(row["prev_rs30"], 1),
                            "rs60": round_or_none(row["prev_rs60"], 1),
                            "dma": dma_prev,
                            "results": nearest_results(sym_res, s_idx),
                            "strong": bool(meets_new_ep),
                        })
                        live["events"].append({
                            "date": d,
                            "type": "PERSISTENT",
                            "label": f"Persistent EP ×{live['p_count']}" + (" (NEW-EP strength)" if meets_new_ep else ""),
                            "offset": live["sessions"],
                        })
                    elif is_s:
                        live["s_count"] += 1
                        vs_ep = (adj_c / live["anchor"] - 1.0) * 100.0
                        daily_receipts[d]["sections"]["sustained"].append({
                            "ticker": sym,
                            "pct": round_or_none(ret * 100.0, 2),
                            "new_ep_date": live["new_ep_date"],
                            "count": live["s_count"],
                            "vs_new_ep": round_or_none(vs_ep, 1),
                            "sessions": live["sessions"],
                        })
                        live["events"].append({
                            "date": d,
                            "type": "SUSTAINED",
                            "label": f"Sustained EP ×{live['s_count']}",
                            "offset": live["sessions"],
                        })

                    # Check Expired (50 sessions with no Persistent EP)
                    if live is not None and live["since_p"] >= EXPIRE_SESSIONS:
                        live["status"] = "EXPIRED"
                        live["end_date"] = d
                        live["events"].append({"date": d, "type": "EXPIRED", "label": "Expired (50 sessions without Persistent EP)"})
                        episodes.append(live)
                        live = None

            # If no live NEW EP, check if a fresh NEW EP fires today
            if live is None and meets_new_ep:
                live = {
                    "symbol": sym,
                    "new_ep_date": d,
                    "start_sym_idx": i,
                    "anchor": adj_c,
                    "floor": adj_pc,
                    "status": "ACTIVE",
                    "end_date": None,
                    "sessions": 0,
                    "since_p": 0,
                    "p_count": 0,
                    "s_count": 0,
                    "p_offsets": [],
                    "fail_session_offset": None,
                    "at": {
                        "rs30": round_or_none(row["prev_rs30"], 1),
                        "rs60": round_or_none(row["prev_rs60"], 1),
                        "dma": dma_prev,
                    },
                    "events": [{"date": d, "type": "NEW_EP", "label": f"NEW EP (+{ret*100:.1f}%, {vol_x:.1f}× vol)"}],
                }
                daily_receipts[d]["sections"]["new"].append({
                    "ticker": sym,
                    "pct": round_or_none(ret * 100.0, 2),
                    "vol_x": round_or_none(vol_x, 1),
                    "tv_cr": round_or_none(tv / CRORE, 0),
                    "rs30": round_or_none(row["prev_rs30"], 1),
                    "rs60": round_or_none(row["prev_rs60"], 1),
                    "dma": dma_prev,
                    "results": nearest_results(sym_res, s_idx),
                })

            # Record Active EP snapshot for this date
            if live is not None:
                vs_ep = (adj_c / live["anchor"] - 1.0) * 100.0
                active_by_date[d].append({
                    "ticker": sym,
                    "new_ep_date": live["new_ep_date"],
                    "p": live["p_count"],
                    "s": live["s_count"],
                    "vs_new_ep": round_or_none(vs_ep, 1),
                    "sessions": live["sessions"],
                    "left": EXPIRE_SESSIONS - live["since_p"],
                    "at": live["at"],
                    "now": {
                        "rs30": round_or_none(row["rs30"], 1),
                        "rs60": round_or_none(row["rs60"], 1),
                        "dma": dma_now,
                    },
                })

            # Record RS Leaders snapshot for this date
            r30_v = row["rs30"]
            r60_v = row["rs60"]
            avg_tv = row["avg_tv_50"]
            if (
                raw_c > RS_MIN_PRICE
                and pd.notna(avg_tv) and float(avg_tv) > RS_MIN_AVG_TV
                and ((pd.notna(r30_v) and float(r30_v) > RS_MIN_EXCESS) or (pd.notna(r60_v) and float(r60_v) > RS_MIN_EXCESS))
            ):
                from_hi = None
                if pd.notna(row["high_252"]) and float(row["high_252"]) > 0:
                    from_hi = (adj_c / float(row["high_252"]) - 1.0) * 100.0
                rs_by_date[d].append({
                    "ticker": sym,
                    "close": round_or_none(raw_c, 2),
                    "rs30": round_or_none(r30_v, 1),
                    "rs60": round_or_none(r60_v, 1),
                    "avg_tv_cr": round_or_none(float(avg_tv) / CRORE, 0),
                    "from_high": round_or_none(from_hi, 1),
                    "dma": dma_now,
                    "active_ep": live is not None,
                })

        if live is not None:
            episodes.append(live)

        # Compute zero-look-ahead window buckets & forward returns for each episode
        if episodes:
            audit_eps = []
            for ep in episodes:
                t0 = ep["start_sym_idx"]
                win_summary = {}
                for w in WINDOWS:
                    tw = t0 + w
                    if tw >= len(sdf):
                        win_summary[str(w)] = {"bucket": None, "end_date": None, "returns": {}}
                        continue

                    if ep["fail_session_offset"] is not None and ep["fail_session_offset"] <= w:
                        bucket = "Failed in window"
                    else:
                        p_in_w = sum(1 for o in ep["p_offsets"] if 1 <= o <= w)
                        if p_in_w == 0:
                            bucket = "NEW only"
                        elif p_in_w == 1:
                            bucket = "Persistent ×1"
                        elif p_in_w == 2:
                            bucket = "Persistent ×2"
                        else:
                            bucket = "Persistent ×3+"

                    w_end_date = sym_dates[tw]
                    base_p = sym_adj_close[tw]
                    rets = {}
                    for h in HORIZONS:
                        th = tw + h
                        if th >= len(sdf):
                            rets[str(h)] = None
                            continue
                        h_date = sym_dates[th]
                        stk_ret = (sym_adj_close[th] / base_p - 1.0) * 100.0
                        b1_s = idx_by_date.get(w_end_date, {}).get("NIFTY500")
                        b1_e = idx_by_date.get(h_date, {}).get("NIFTY500")
                        b2_s = idx_by_date.get(w_end_date, {}).get("MIDSMALL400")
                        b2_e = idx_by_date.get(h_date, {}).get("MIDSMALL400")

                        ex1 = None if (pd.isna(b1_s) or pd.isna(b1_e) or not b1_s) else stk_ret - ((b1_e / b1_s - 1.0) * 100.0)
                        ex2 = None if (pd.isna(b2_s) or pd.isna(b2_e) or not b2_s) else stk_ret - ((b2_e / b2_s - 1.0) * 100.0)
                        rets[str(h)] = {
                            "stock": round_or_none(stk_ret, 2),
                            "NIFTY500": round_or_none(ex1, 2),
                            "MIDSMALL400": round_or_none(ex2, 2),
                        }
                    win_summary[str(w)] = {"bucket": bucket, "end_date": w_end_date, "returns": rets}

                ep_out = {
                    "new_ep_date": ep["new_ep_date"],
                    "status": ep["status"],
                    "end_date": ep["end_date"],
                    "p_count": ep["p_count"],
                    "s_count": ep["s_count"],
                    "windows": win_summary,
                    "events": ep["events"],
                }
                audit_eps.append(ep_out)
                all_episodes.append({"symbol": sym, "month": ep["new_ep_date"][:7], "windows": win_summary})

            audit_by_symbol[sym] = {"symbol": sym, "episodes": list(reversed(audit_eps))}

    # Build Track Record aggregations
    BUCKETS = ["NEW only", "Persistent ×1", "Persistent ×2", "Persistent ×3+", "Failed in window"]

    def summarize(vals: list[float]):
        if not vals:
            return {"n": 0, "mean": None, "median": None, "hit": None}
        arr = np.array(vals, dtype=float)
        return {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 1),
            "hit": round(float(np.mean(arr > 0) * 100.0), 1),
        }

    track_record = {"windows": WINDOWS, "horizons": HORIZONS, "buckets": BUCKETS, "data": {}}
    for w in WINDOWS:
        w_key = str(w)
        track_record["data"][w_key] = {}
        for h in HORIZONS:
            h_key = str(h)
            bucket_out = {}
            for b in BUCKETS:
                overall = {"NIFTY500": [], "MIDSMALL400": []}
                by_month = defaultdict(lambda: {"NIFTY500": [], "MIDSMALL400": []})
                for ep in all_episodes:
                    w_info = ep["windows"].get(w_key, {})
                    if w_info.get("bucket") != b:
                        continue
                    r_info = w_info.get("returns", {}).get(h_key)
                    if not r_info:
                        continue
                    for bm in ["NIFTY500", "MIDSMALL400"]:
                        if r_info[bm] is not None:
                            overall[bm].append(r_info[bm])
                            by_month[ep["month"]][bm].append(r_info[bm])

                cohorts = {}
                for m in sorted(by_month.keys()):
                    cohorts[m] = {
                        "NIFTY500": summarize(by_month[m]["NIFTY500"]),
                        "MIDSMALL400": summarize(by_month[m]["MIDSMALL400"]),
                    }
                bucket_out[b] = {
                    "NIFTY500": summarize(overall["NIFTY500"]),
                    "MIDSMALL400": summarize(overall["MIDSMALL400"]),
                    "cohorts": cohorts,
                }
            track_record["data"][w_key][h_key] = bucket_out

    # Write JSON files
    print("Writing static JSON files...")
    (DATA_DIR / "active").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "rs").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "audit").mkdir(parents=True, exist_ok=True)

    cal_index = {}
    active_index = {}
    rs_index = {}

    for d in dates:
        rec = daily_receipts[d]
        cal_index[d] = {k: len(v) for k, v in rec["sections"].items()}
        with open(DATA_DIR / f"{d}.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, separators=(",", ":"))

        act_rows = active_by_date[d]
        active_index[d] = len(act_rows)
        with open(DATA_DIR / "active" / f"{d}.json", "w", encoding="utf-8") as f:
            json.dump({"date": d, "rows": act_rows}, f, separators=(",", ":"))

        rs_rows = rs_by_date[d]
        rs_index[d] = len(rs_rows)
        with open(DATA_DIR / "rs" / f"{d}.json", "w", encoding="utf-8") as f:
            json.dump({"date": d, "rows": rs_rows}, f, separators=(",", ":"))

    for sym, payload in audit_by_symbol.items():
        with open(DATA_DIR / "audit" / f"{sym}.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))

    with open(DATA_DIR / "regime.json", "w", encoding="utf-8") as f:
        json.dump(regime, f, separators=(",", ":"))
    with open(DATA_DIR / "calendar_index.json", "w", encoding="utf-8") as f:
        json.dump(cal_index, f, separators=(",", ":"))
    with open(DATA_DIR / "active_index.json", "w", encoding="utf-8") as f:
        json.dump(active_index, f, separators=(",", ":"))
    with open(DATA_DIR / "rs_index.json", "w", encoding="utf-8") as f:
        json.dump(rs_index, f, separators=(",", ":"))
    with open(DATA_DIR / "track_record.json", "w", encoding="utf-8") as f:
        json.dump(track_record, f, separators=(",", ":"))

    print(f"Done! Processed {len(dates)} sessions and {len(audit_by_symbol)} symbols with EP history.")


if __name__ == "__main__":
    build_all()
