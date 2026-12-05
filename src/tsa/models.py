"""Модели прогнозирования для ДЗ 2 и ДЗ 3. У всех моделей одинаковый интерфейс: fit(y), predict(h)."""
import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def future_index(y, h):
    return pd.date_range(y.index[-1], periods=h + 1, freq=y.index.freq)[1:]


class Forecaster:
    name = "base"

    def fit(self, y):
        raise NotImplementedError

    def predict(self, h):
        raise NotImplementedError

    def in_sample_residuals(self):
        """Остатки на обучающей выборке, нужны для MinT в ДЗ 3."""
        return None


class SeasonalNaive(Forecaster):
    """Повторяет последний сезон длины m. При m=1 это обычный наивный прогноз."""

    def __init__(self, m=1):
        self.m = m
        self.name = f"SeasonalNaive(m={m})" if m > 1 else "Naive"

    def fit(self, y):
        self.y_ = y
        return self

    def predict(self, h):
        last = self.y_.values[-self.m:]
        vals = np.array([last[i % self.m] for i in range(h)])
        return pd.Series(vals, index=future_index(self.y_, h))

    def in_sample_residuals(self):
        return (self.y_ - self.y_.shift(self.m)).dropna()


class ETS(Forecaster):
    """Экспоненциальное сглаживание (ExponentialSmoothing из statsmodels)."""

    def __init__(self, trend=None, damped=False, seasonal=None, m=None, name=None):
        self.trend, self.damped, self.seasonal, self.m = trend, damped, seasonal, m
        t = ("Ad" if damped else "A") if trend else "N"
        s = f"A,m={m}" if seasonal else "N"
        self.name = name or f"ETS({t},{s})"

    def fit(self, y):
        self.y_ = y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = ExponentialSmoothing(
                y.astype(float),
                trend=self.trend,
                damped_trend=self.damped if self.trend else False,
                seasonal=self.seasonal,
                seasonal_periods=self.m if self.seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True)
        return self

    def predict(self, h):
        f = self.model_.forecast(h)
        return pd.Series(np.asarray(f), index=future_index(self.y_, h))

    def in_sample_residuals(self):
        return pd.Series(np.asarray(self.model_.resid), index=self.y_.index)


def select_ets(y, m=None):
    """Перебирает варианты тренда и сезонности и выбирает модель с минимальным AICc."""
    cands = []
    for trend, damped in [(None, False), ("add", False), ("add", True)]:
        for seas in [None] + (["add"] if m else []):
            cands.append(dict(trend=trend, damped=damped, seasonal=seas, m=m if seas else None))
    rows = []
    for c in cands:
        mdl = ETS(**c).fit(y)
        rows.append({"модель": mdl.name, "AICc": mdl.model_.aicc, "params": c})
    tab = pd.DataFrame(rows).sort_values("AICc").reset_index(drop=True)
    return tab.loc[0, "params"], tab


def select_sarima_order(y, p_range=(0, 1, 2), d_range=(0, 1), q_range=(0, 1, 2),
                        seasonal_candidates=((0, 0, 0, 0),)):
    """Перебор порядков SARIMA по AIC."""
    rows = []
    for (p, d, q), so in itertools.product(itertools.product(p_range, d_range, q_range), seasonal_candidates):
        trend = "c" if d + so[1] == 0 else None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y.astype(float), order=(p, d, q), seasonal_order=so, trend=trend).fit(disp=False)
            rows.append({"order": (p, d, q), "seasonal_order": so, "AIC": res.aic})
        except Exception:
            # некоторые комбинации не сходятся, их просто пропускаем
            continue
    tab = pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
    return tab.loc[0, "order"], tab.loc[0, "seasonal_order"], tab


class SARIMA(Forecaster):
    def __init__(self, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), name=None):
        self.order, self.seasonal_order = tuple(order), tuple(seasonal_order)
        s = f"x{self.seasonal_order[:3]}{self.seasonal_order[3]}" if self.seasonal_order[3] else ""
        self.name = name or f"SARIMA{self.order}{s}"

    def fit(self, y):
        self.y_ = y
        # константу добавляем только если нет разностей
        trend = "c" if self.order[1] + self.seasonal_order[1] == 0 else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res_ = SARIMAX(y.astype(float), order=self.order, seasonal_order=self.seasonal_order,
                                trend=trend).fit(disp=False)
        return self

    def predict(self, h):
        f = self.res_.forecast(h)
        return pd.Series(np.asarray(f), index=future_index(self.y_, h))

    def in_sample_residuals(self):
        return pd.Series(np.asarray(self.res_.resid), index=self.y_.index)


@dataclass
class LagFeatureSpec:
    lags: list
    rolling: list = field(default_factory=list)
    calendar: list = field(default_factory=list)  # 'dow', 'is_open', 'month'

    @property
    def max_lag(self):
        return max(self.lags + self.rolling)


def _make_booster(backend, params):
    if backend == "catboost":
        from catboost import CatBoostRegressor

        base = dict(iterations=300, learning_rate=0.05, depth=4, l2_leaf_reg=3.0, loss_function="RMSE",
                    random_seed=42, verbose=False, allow_writing_files=False, thread_count=1)
        base.update(params)
        return CatBoostRegressor(**base)
    if backend == "lightgbm":
        # на macOS для lightgbm нужен libomp (brew install libomp)
        import lightgbm as lgb

        base = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
        base.update(params)
        return lgb.LGBMRegressor(**base)
    raise ValueError(backend)


class GBMForecaster(Forecaster):
    """Бустинг на лагах, скользящих средних и календарных признаках.

    Прогноз на несколько шагов строится рекурсивно: предсказание на шаге h
    используется как лаг для шага h+1.
    """

    def __init__(self, spec, open_calendar=None, params=None, log_target=False, backend="catboost", name=None):
        self.spec = spec
        self.open_calendar = open_calendar
        self.log_target = log_target
        self.backend = backend
        self.params = params or {}
        self.name = name or {"catboost": "CatBoost", "lightgbm": "LightGBM"}[backend]

    def _row(self, vals, t, ts):
        # признаки для момента t считаются только по vals[:t]
        row = [vals[t - k] for k in self.spec.lags]
        row += [vals[t - w:t].mean() for w in self.spec.rolling]
        for c in self.spec.calendar:
            if c == "dow":
                row.append(ts.dayofweek)
            elif c == "is_open":
                row.append(float(self.open_calendar.get(ts, True)))
            elif c == "month":
                row.append(ts.month)
        return row

    def _tf(self, v):
        return np.log1p(v) if self.log_target else v

    def _itf(self, v):
        return np.expm1(v) if self.log_target else v

    def fit(self, y):
        self.y_ = y
        vals = self._tf(y.values.astype(float))
        start = self.spec.max_lag
        X = np.array([self._row(vals, t, y.index[t]) for t in range(start, len(y))])
        target = vals[start:]
        self.model_ = _make_booster(self.backend, self.params).fit(X, target)
        self.fitted_ = pd.Series(self._itf(self.model_.predict(X)), index=y.index[start:])
        return self

    def predict(self, h):
        idx = future_index(self.y_, h)
        vals = list(self._tf(self.y_.values.astype(float)))
        preds = []
        for ts in idx:
            t = len(vals)
            x = np.array([self._row(np.asarray(vals + [np.nan]), t, ts)])
            p = float(self.model_.predict(x)[0])
            vals.append(p)
            preds.append(p)
        return pd.Series(self._itf(np.array(preds)), index=idx)

    def in_sample_residuals(self):
        return (self.y_ - self.fitted_).dropna()

    def feature_names(self):
        return ([f"lag_{k}" for k in self.spec.lags] + [f"roll_mean_{w}" for w in self.spec.rolling]
                + list(self.spec.calendar))
