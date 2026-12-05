"""Функции для графиков."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

DOW = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
PALETTE = ["#2a6fdb", "#e4572e", "#29a36a", "#8e44ad", "#f2a541", "#555555", "#17becf"]


def setup_style():
    plt.rcParams.update(
        {
            "figure.figsize": (13, 4.2),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def _finish(ax, title, xlabel="Дата", ylabel="Продажи, шт.", legend=True):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left")
    return ax


def plot_series(series, title, ylabel="Продажи, шт.", ax=None, **kw):
    if isinstance(series, pd.Series):
        series = {series.name or "ряд": series}
    ax = ax or plt.subplots()[1]
    for label, s in series.items():
        ax.plot(s.index, s.values, label=label, **kw)
    return _finish(ax, title, ylabel=ylabel)


def plot_daily_with_status(frame, title):
    """Дневной ряд с отмеченными нулями и днями, когда магазин закрыт."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(frame.index, frame["raw"], lw=0.9, color=PALETTE[0], label="продажи (рабочие дни)")
    zero = frame[(frame["raw"] == 0)]
    ax.scatter(zero.index, zero["raw"], color=PALETTE[1], s=25, zorder=3, label="рабочий день без продаж (0)")
    closed = frame[~frame["is_open"]]
    ax.scatter(closed.index, np.zeros(len(closed)), color="grey", marker="|", s=60, alpha=0.6,
               label="магазин закрыт (NaN)")
    return _finish(ax, title)


def plot_outliers(y, res, title, ax=None):
    ax = ax or plt.subplots(figsize=(14, 4.5))[1]
    ax.plot(y.index, y.values, lw=0.9, label="ряд")
    if isinstance(res.upper, pd.Series):
        ax.fill_between(y.index, res.lower, res.upper, color=PALETTE[2], alpha=0.15, label="допустимый коридор")
    else:
        ax.axhline(res.upper, color=PALETTE[2], ls="--", label="верхняя граница")
    out = y[res.flags]
    ax.scatter(out.index, out.values, color=PALETTE[1], s=40, zorder=3, label=f"выбросы ({len(out)})")
    return _finish(ax, f"{title}: {res.method}")


def plot_rolling(y, window, title, unit):
    fig, ax = plt.subplots()
    ax.plot(y.index, y, lw=0.8, alpha=0.5, label="ряд")
    ax.plot(y.index, y.rolling(window).mean(), lw=2, label=f"скользящее среднее ({window} {unit})")
    ax2 = ax.twinx()
    ax2.plot(y.index, y.rolling(window).std(), lw=2, color=PALETTE[1], label=f"скользящее ст. откл. ({window} {unit})")
    ax2.set_ylabel("Ст. отклонение, шт.")
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    _finish(ax, title, legend=False)
    return ax


def plot_profile(prof, title, xlabel, labels=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(prof))
    ax.bar(x, prof["mean"], yerr=prof["std"], capsize=4, alpha=0.8, label="среднее и ст. откл.")
    ax.plot(x, prof["median"], "o-", color=PALETTE[1], label="медиана")
    ax.set_xticks(x, labels if labels is not None else prof.index)
    return _finish(ax, title, xlabel=xlabel)


def plot_hist(y, title, bins=40):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(y.dropna(), bins=bins, alpha=0.8, label="частота")
    ax.axvline(y.mean(), color=PALETTE[1], ls="--", label=f"среднее = {y.mean():.1f}")
    ax.axvline(y.median(), color=PALETTE[2], ls="--", label=f"медиана = {y.median():.1f}")
    return _finish(ax, title, xlabel="Продажи, шт.", ylabel="Число периодов")


def plot_decomposition(dec, title, ylabel="Продажи, шт."):
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    parts = [("наблюдаемый ряд", dec.observed), ("тренд", dec.trend),
             (f"сезонность (период {dec.period})", dec.seasonal), ("остаток", dec.resid)]
    for ax, (name, s), c in zip(axes, parts, PALETTE):
        if name == "остаток":
            ax.scatter(s.index, s.values, s=6, color=c, label=name)
            ax.axhline(0, color="k", lw=0.6)
        else:
            ax.plot(s.index, s.values, color=c, lw=1, label=name)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left")
    axes[0].set_title(f"{title}, F_T = {dec.trend_strength:.2f}, F_S = {dec.seasonal_strength:.2f}")
    axes[-1].set_xlabel("Дата")
    fig.tight_layout()
    return fig


def plot_acf_pacf(y, lags, title):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    plot_acf(y.dropna(), lags=lags, ax=axes[0], label="ACF")
    plot_pacf(y.dropna(), lags=lags, ax=axes[1], method="ywm", label="PACF")
    for ax, n in zip(axes, ["ACF", "PACF"]):
        ax.set_title(f"{n}: {title}")
        ax.set_xlabel("Лаг")
        ax.set_ylabel("Корреляция")
        ax.set_ylim(-0.6, 1.05)
        ax.legend(handles=[Line2D([], [], color=PALETTE[0], marker="o", ls="-", label=n),
                           Patch(color=PALETTE[0], alpha=0.25, label="95% дов. интервал")],
                  loc="upper right")
    fig.tight_layout()
    return fig


def plot_forecasts(y, forecasts, title, history=None, ylabel="Продажи, шт.", ax=None):
    ax = ax or plt.subplots(figsize=(14, 4.5))[1]
    start = min(f.index[0] for f in forecasts.values())
    hist = y if history is None else y.loc[:start].iloc[-history:]
    ax.plot(hist.index, hist.values, color="k", lw=1.3, label="факт (история)")
    fact = y.loc[start:max(f.index[-1] for f in forecasts.values())]
    ax.plot(fact.index, fact.values, color="k", lw=1.3, ls="--", marker=".", label="факт (тест)")
    for (name, f), c in zip(forecasts.items(), PALETTE):
        ax.plot(f.index, f.values, lw=1.6, marker="o" if len(f) < 15 else None, ms=4, color=c, label=name)
    ax.axvline(start, color="grey", ls=":", lw=1)
    if len(hist) > 60:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    return _finish(ax, title, ylabel=ylabel)


def plot_metric_by_horizon(summary, metric, title):
    freqs = list(dict.fromkeys(summary["freq"]))
    fig, axes = plt.subplots(1, len(freqs), figsize=(5 * len(freqs), 4))
    axes = np.atleast_1d(axes)
    for ax, fq in zip(axes, freqs):
        sub = summary[summary["freq"] == fq]
        for (m, g), c in zip(sub.groupby("model", sort=False), PALETTE):
            ax.plot(g["horizon"], g[metric], "o-", color=c, label=m)
        ax.set_xticks(sorted(sub["horizon"].unique()))
        _finish(ax, f"{fq}", xlabel="Горизонт, шагов", ylabel=metric)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig
