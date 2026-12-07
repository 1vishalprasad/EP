"""
fetch_nse.py — Downloads NSE CM-UDiFF Bhavcopy (EQ series), Index closes
(Nifty 500 & NIFTY MIDSML 400), and NSE corporate results dates.

Permanent raw archive: data/raw_bhavcopy/YYYY-MM-DD.csv.gz
Index history:         data/index_history.csv
Results calendar:      data/results_calendar.csv
"""

import io
import os
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_bhavcopy"
HOLIDAYS_CSV = DATA_DIR / "nse_holidays.csv"
INDEX_CSV = DATA_DIR / "index_history.csv"
RESULTS_CSV = DATA_DIR / "results_calendar.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get("https://www.nseindia.com", timeout=15)
    except Exception:
        pass
    return s


def load_holidays() -> set[str]:
    if not HOLIDAYS_CSV.exists():
        return set()
    df = pd.read_csv(HOLIDAYS_CSV)
    return set(df["date"].astype(str).str.strip())


def trading_days_between(start_dt: date, end_dt: date, holidays: set[str]) -> list[date]:
    days = []
    cur = start_dt
    while cur <= end_dt:
        if cur.weekday() < 5 and cur.isoformat() not in holidays:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def download_udiff_bhavcopy(session: requests.Session, dt: date) -> pd.DataFrame | None:
    """
    Fetches NSE CM-UDiFF bhavcopy zip for a given date:
    https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip
    """
    ymd = dt.strftime("%Y%m%d")
    url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
    try:
        r = session.get(url, timeout=25)
        if r.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f)
    except Exception as exc:
        print(f"  [warn] Bhavcopy fetch failed for {dt}: {exc}")
        return None

    # Normalize UDiFF column names and keep EQ series only
    df.columns = [c.strip() for c in df.columns]
    if "SctySrs" in df.columns:
        df = df[df["SctySrs"].astype(str).str.strip() == "EQ"].copy()
    elif "SERIES" in df.columns:
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"].copy()

    col_map = {
        "TckrSymb": "symbol",
        "OpnPric": "open",
        "HghPric": "high",
        "LwPric": "low",
        "ClsPric": "close",
        "PrvsClsgPric": "prev_close",
        "TtlTradgVol": "volume",
        "TtlTrfVal": "traded_value",
    }
    # Fallback for legacy column names if encountered
    legacy_map = {
        "SYMBOL": "symbol",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "CLOSE": "close",
        "PREVCLOSE": "prev_close",
        "TOTTRDQTY": "volume",
        "TOTTRDVAL": "traded_value",
    }
    use_map = col_map if "TckrSymb" in df.columns else legacy_map
    df = df[list(use_map.keys())].rename(columns=use_map)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["date"] = dt.isoformat()
    for c in ["open", "high", "low", "close", "prev_close", "volume", "traded_value"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["symbol", "close", "prev_close"]).reset_index(drop=True)
    return df


def download_index_close(session: requests.Session, dt: date) -> dict | None:
    """
    Fetches NSE daily index close file:
    https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
    Extracts NIFTY 500 and NIFTY MIDSMALLCAP 400.
    """
    dmy = dt.strftime("%d%m%Y")
    url = f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{dmy}.csv"
    try:
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            return None
        df = pd.read_csv(io.StringIO(r.text))
    except Exception as exc:
        print(f"  [warn] Index fetch failed for {dt}: {exc}")
        return None

    df.columns = [c.strip() for c in df.columns]
    name_col = df.columns[0]
    close_col = next((c for c in df.columns if "closing" in c.lower() or c.lower() == "close"), None)
    if not close_col:
        return None

    df[name_col] = df[name_col].astype(str).str.strip().str.upper()
    n500 = df.loc[df[name_col] == "NIFTY 500", close_col]
    ms400 = df.loc[df[name_col].isin(["NIFTY MIDSMALLCAP 400", "NIFTY MIDSML 400"]), close_col]

    if n500.empty and ms400.empty:
        return None
    return {
        "date": dt.isoformat(),
        "NIFTY500": float(n500.iloc[0]) if not n500.empty else None,
        "MIDSMALL400": float(ms400.iloc[0]) if not ms400.empty else None,
    }


def fetch_results_calendar(session: requests.Session) -> None:
    """
    Collects upcoming/recent financial results board-meeting dates from NSE API
    and merges into data/results_calendar.csv.
    """
    url = "https://www.nseindia.com/api/corporate-board-meetings?index=equities"
    try:
        r = session.get(url, timeout=20)
        if r.status_code != 200:
            return
        rows = r.json()
    except Exception:
        return

    parsed = []
    for item in rows:
        purpose = str(item.get("bm_purpose", "")).lower()
        if "financial result" not in purpose and "results" not in purpose:
            continue
        sym = str(item.get("bm_symbol", "")).strip().upper()
        dt_str = str(item.get("bm_date", "")).strip()
        try:
            res_dt = datetime.strptime(dt_str, "%d-%b-%Y").date().isoformat()
        except Exception:
            continue
        parsed.append({"symbol": sym, "results_date": res_dt, "after_hours": False})

    if not parsed:
        return

    new_df = pd.DataFrame(parsed)
    if RESULTS_CSV.exists():
        old_df = pd.read_csv(RESULTS_CSV)
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined = combined.drop_duplicates(subset=["symbol", "results_date"]).sort_values(["results_date", "symbol"])
    combined.to_csv(RESULTS_CSV, index=False)


def sync_data(start_date: date | None = None, end_date: date | None = None) -> int:
    """
    Downloads all missing trading sessions between start_date and end_date.
    If start_date is None, continues from the latest archived bhavcopy date.
    Returns count of newly downloaded sessions.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    holidays = load_holidays()
    end_dt = end_date or date.today()

    existing = sorted(p.stem.replace(".csv", "") for p in RAW_DIR.glob("*.csv.gz"))
    if start_date is None:
        if existing:
            last_dt = date.fromisoformat(existing[-1])
            start_dt = last_dt + timedelta(days=1)
        else:
            start_dt = end_dt - timedelta(days=240)
    else:
        start_dt = start_date

    target_days = trading_days_between(start_dt, end_dt, holidays)
    if not target_days:
        print("No new trading days to fetch.")
        return 0

    session = make_session()
    idx_df = pd.read_csv(INDEX_CSV) if INDEX_CSV.exists() else pd.DataFrame(columns=["date", "NIFTY500", "MIDSMALL400"])
    idx_map = idx_df.set_index("date").to_dict("index")

    fetched = 0
    for dt in target_days:
        out_path = RAW_DIR / f"{dt.isoformat()}.csv.gz"
        if not out_path.exists():
            print(f"Fetching {dt.isoformat()} ...")
            bhav = download_udiff_bhavcopy(session, dt)
            if bhav is None or bhav.empty:
                print(f"  -> Not published yet (will retry next run).")
                continue
            bhav.to_csv(out_path, index=False, compression="gzip")
            fetched += 1

        if dt.isoformat() not in idx_map:
            idx_row = download_index_close(session, dt)
            if idx_row:
                idx_map[dt.isoformat()] = {
                    "NIFTY500": idx_row["NIFTY500"],
                    "MIDSMALL400": idx_row["MIDSMALL400"],
                }
        time.sleep(0.35)

    # Save updated index history
    if idx_map:
        out_idx = pd.DataFrame.from_dict(idx_map, orient="index").reset_index().rename(columns={"index": "date"})
        out_idx = out_idx.sort_values("date").reset_index(drop=True)
        out_idx.to_csv(INDEX_CSV, index=False)

    fetch_results_calendar(session)
    print(f"Sync complete. Newly downloaded bhavcopies: {fetched}")
    return fetched


if __name__ == "__main__":
    sync_data()
