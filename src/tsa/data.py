"""Загрузка Online Retail, очистка и построение рядов продаж."""
import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"

# неделя считается с понедельника по воскресенье
FREQS = {"D": "D", "W": "W-SUN", "M": "MS"}
FREQ_NAMES = {"D": "дневная", "W": "недельная", "M": "месячная"}


def load_raw(data_dir=DEFAULT_DATA_DIR):
    """Читает датасет, при необходимости скачивает его с UCI. Кэш хранится в parquet."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "online_retail.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    xlsx = data_dir / "Online Retail.xlsx"
    if not xlsx.exists():
        with urllib.request.urlopen(DATA_URL) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            zf.extract("Online Retail.xlsx", data_dir)
    df = pd.read_excel(
        xlsx,
        dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
    )
    df.to_parquet(cache)
    return df


@dataclass
class CleaningReport:
    steps: dict = field(default_factory=dict)

    def as_frame(self):
        return pd.DataFrame([{"шаг": k, "удалено строк": v} for k, v in self.steps.items()])


def clean_transactions(df):
    """Убирает отмены, возвраты, строки с нулевой ценой и дубликаты."""
    rep = CleaningReport()
    out = df.copy()
    n = len(out)
    out = out[~out["InvoiceNo"].str.startswith("C")]
    rep.steps["отменённые счета (C...)"] = n - len(out)
    n = len(out)
    out = out[out["Quantity"] > 0]
    rep.steps["Quantity <= 0"] = n - len(out)
    n = len(out)
    out = out[out["UnitPrice"] > 0]
    rep.steps["UnitPrice <= 0"] = n - len(out)
    n = len(out)
    out = out.drop_duplicates()
    rep.steps["полные дубликаты"] = n - len(out)
    out = out.assign(
        Date=out["InvoiceDate"].dt.normalize(),
        Revenue=out["Quantity"] * out["UnitPrice"],
    )
    return out.reset_index(drop=True), rep


@dataclass
class StoreCalendar:
    """Календарь работы магазина: день рабочий, если в нём есть хотя бы один счёт."""

    days: pd.DataFrame  # колонки: is_open, n_invoices, reason

    @classmethod
    def from_transactions(cls, raw, drop_last_partial_day=True):
        dates = raw["InvoiceDate"].dt.normalize()
        n_inv = raw.groupby(dates)["InvoiceNo"].nunique()
        idx = pd.date_range(dates.min(), dates.max(), freq="D")
        # последний день выгружен не полностью
        if drop_last_partial_day:
            idx = idx[:-1]
        cal = pd.DataFrame(index=idx)
        cal.index.name = "date"
        cal["n_invoices"] = n_inv.reindex(idx).fillna(0).astype(int)
        cal["is_open"] = cal["n_invoices"] > 0
        cal["reason"] = np.where(
            cal["is_open"],
            "рабочий день",
            np.where(cal.index.dayofweek == 5, "суббота (магазин не работает)", "праздник / каникулы"),
        )
        return cls(cal)

    @property
    def start(self):
        return self.days.index[0]

    @property
    def end(self):
        return self.days.index[-1]

    def closed_days(self):
        return self.days[~self.days["is_open"]]


def build_daily_frame(clean, calendar, stock_codes, value="Quantity"):
    """Дневные продажи товара (или нескольких товаров) на полном календаре.

    raw - NaN в дни, когда магазин закрыт, и 0 в рабочие дни без продаж;
    sales - то же самое, но закрытые дни заполнены нулём.
    """
    codes = [stock_codes] if isinstance(stock_codes, str) else list(stock_codes)
    sub = clean[clean["StockCode"].isin(codes)]
    daily = sub.groupby("Date").agg(value=(value, "sum"), n_orders=("InvoiceNo", "nunique"))
    frame = calendar.days[["is_open"]].copy()
    frame["raw"] = daily["value"].reindex(frame.index)
    frame.loc[frame["is_open"] & frame["raw"].isna(), "raw"] = 0.0
    frame["n_orders"] = daily["n_orders"].reindex(frame.index).fillna(0).astype(int)
    frame["sales"] = frame["raw"].fillna(0.0)
    return frame


def complete_periods(calendar, freq):
    """Недели или месяцы, которые целиком попадают в период наблюдений."""
    if freq == "D":
        return calendar.days.index
    days = pd.Series(1, index=calendar.days.index)
    counts = days.resample(FREQS[freq]).count()
    if freq == "W":
        expected = pd.Series(7, index=counts.index)
    else:
        expected = pd.Series(counts.index.days_in_month, index=counts.index)
    return counts.index[counts.values == expected.values]


def aggregate(daily, calendar, freq):
    """Агрегирует дневной ряд по неделям или месяцам, неполные периоды отбрасываются."""
    if freq == "D":
        s = daily.copy()
        s.index.freq = "D"
        return s
    s = daily.resample(FREQS[freq]).sum()
    s = s.loc[complete_periods(calendar, freq)]
    s.index.freq = FREQS[freq]
    return s


def build_series_set(clean, calendar, stock_codes, value="Quantity"):
    """Ряды продаж с дневной, недельной и месячной частотой: {'D': ..., 'W': ..., 'M': ...}."""
    daily = build_daily_frame(clean, calendar, stock_codes, value)["sales"]
    return {f: aggregate(daily, calendar, f).rename(f"sales_{f}") for f in FREQS}
