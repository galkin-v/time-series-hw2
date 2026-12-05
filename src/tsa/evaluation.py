"""Метрики и оценка моделей по схеме rolling origin."""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def wape(y, f):
    """Сумма абсолютных ошибок, делённая на сумму факта."""
    y, f = np.asarray(y), np.asarray(f)
    return float(np.sum(np.abs(y - f)) / np.sum(np.abs(y)))


def bias_pct(y, f):
    """Относительное смещение: больше 0 - прогноз завышен, меньше 0 - занижен."""
    y, f = np.asarray(y), np.asarray(f)
    return float(np.sum(f - y) / np.sum(y))


def mase_scale(train, m):
    """Знаменатель MASE: средняя ошибка сезонного наивного прогноза на обучении."""
    d = np.abs(train.values[m:] - train.values[:-m])
    return float(d.mean())


METRICS = {"MAE": mae, "RMSE": rmse, "WAPE": wape, "Bias": bias_pct}


@dataclass
class FrequencyConfig:
    freq: str  # 'D', 'W' или 'M'
    horizons: list
    test_size: int
    mase_m: int
    mask: pd.Series = None  # 1 - магазин работает, 0 - закрыт (только для дневных данных)
    models: dict = field(default_factory=dict)


def rolling_origin(y, cfg, verbose=True):
    """Для каждой точки в тестовом периоде модель обучается на данных до неё и строит прогноз.

    Возвращает таблицу всех прогнозов и таблицу метрик по горизонтам.
    """
    n = len(y)
    H = max(cfg.horizons)
    origins = list(range(n - cfg.test_size, n - min(cfg.horizons) + 1))
    rows = []
    for mname, factory in cfg.models.items():
        t0 = time.time()
        for o in origins:
            train = y.iloc[:o]
            h = min(H, n - o)
            model = factory().fit(train)
            fc = model.predict(h).clip(lower=0)
            if cfg.mask is not None:
                # в дни, когда магазин закрыт, продаж нет
                fc = fc * cfg.mask.reindex(fc.index).fillna(1).values
            scale = mase_scale(train, cfg.mase_m)
            for step, (ts, v) in enumerate(fc.items(), start=1):
                rows.append({"model": mname, "origin": train.index[-1], "step": step, "date": ts,
                             "y": y.loc[ts], "yhat": v, "scale": scale})
        if verbose:
            print(f"  [{cfg.freq}] {mname:<28s} точек прогноза: {len(origins):3d}  время: {time.time() - t0:5.1f} c")
    fc_df = pd.DataFrame(rows)
    return fc_df, horizon_metrics(fc_df, cfg)


def horizon_metrics(fc_df, cfg):
    """Метрики для горизонта H считаются по первым H шагам всех прогнозов, где эти шаги есть в тесте."""
    out = []
    for (mname,), g in fc_df.groupby(["model"], sort=False):
        for H in cfg.horizons:
            ok = g.groupby("origin")["step"].transform("max") >= H
            w = g[ok & (g["step"] <= H)]
            if w.empty:
                continue
            per_window_mase = w.groupby("origin").apply(
                lambda d: mae(d["y"], d["yhat"]) / d["scale"].iloc[0], include_groups=False)
            rec = {"model": mname, "freq": cfg.freq, "horizon": H,
                   "n_windows": w["origin"].nunique(), "n_points": len(w)}
            for k, fn in METRICS.items():
                rec[k] = fn(w["y"], w["yhat"])
            rec["MASE"] = float(per_window_mase.mean())
            out.append(rec)
    return pd.DataFrame(out)[["model", "freq", "horizon", "n_windows", "n_points",
                              "MAE", "RMSE", "WAPE", "MASE", "Bias"]]


def last_window_forecasts(fc_df, horizon):
    """Прогнозы каждой модели из первой точки, от которой виден весь горизонт."""
    res = {}
    for m, g in fc_df.groupby("model", sort=False):
        full = g.groupby("origin")["step"].max()
        o = full[full >= horizon].index.min()
        w = g[(g["origin"] == o) & (g["step"] <= horizon)]
        res[m] = pd.Series(w["yhat"].values, index=pd.DatetimeIndex(w["date"]))
    return res


def best_by(summary, metric="MASE"):
    idx = summary.groupby(["freq", "horizon"])[metric].idxmin()
    return summary.loc[idx, ["freq", "horizon", "model", metric]].reset_index(drop=True)
