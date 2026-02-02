from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


@dataclass(frozen=True)
class Config:
    toyota: str
    vw: str
    usdjpy: str
    start: str
    end: str | None
    ma_short: int
    ma_long: int
    bb_window: int
    n_splits: int
    seed: int


def _set_series_name(series: Any, name: str):
    s = series.copy()
    s.name = name
    return s


def _download_close(ticker: str, start: str, end: str | None):
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if "Close" not in df.columns:
        return None
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        if close.shape[1] == 1:
            close_series = close.iloc[:, 0]
        elif ticker in close.columns:
            close_series = close[ticker]
        else:
            close_series = close.iloc[:, 0]
    else:
        close_series = close

    close_series = close_series.copy()
    close_series.name = ticker
    return close_series


def _download_usdjpy(start: str, end: str | None):
    for ticker in ("JPY=X", "USDJPY=X"):
        s = _download_close(ticker, start, end)
        if s is not None and not s.empty:
            s = s.copy()
            s.name = "USDJPY"
            return s
    return None


def _make_features(cfg: Config):
    toyota_close = _download_close(cfg.toyota, cfg.start, cfg.end)
    vw_close = _download_close(cfg.vw, cfg.start, cfg.end)
    usdjpy_close = (
        _download_usdjpy(cfg.start, cfg.end)
        if cfg.usdjpy == "auto"
        else _download_close(cfg.usdjpy, cfg.start, cfg.end)
    )

    missing: list[str] = []
    if toyota_close is None:
        missing.append(cfg.toyota)
    if vw_close is None:
        missing.append(cfg.vw)
    if usdjpy_close is None:
        missing.append("USDJPY")
    if missing:
        msg = "データ取得に失敗しました: " + ", ".join(missing)
        raise RuntimeError(msg)

    df = pd.concat(
        [
            _set_series_name(toyota_close, "toyota_close"),
            _set_series_name(vw_close, "vw_close"),
            _set_series_name(usdjpy_close, "usdjpy_close"),
        ],
        axis=1,
        sort=False,
    ).sort_index()

    df = df.ffill().dropna()

    df["y"] = df["toyota_close"].diff()

    df["usd_jpy_change"] = df["usdjpy_close"].diff()
    df["vw_change"] = df["vw_close"].diff()

    df["ma_short"] = df["toyota_close"].rolling(cfg.ma_short).mean()
    df["ma_long"] = df["toyota_close"].rolling(cfg.ma_long).mean()

    bb_mean = df["toyota_close"].rolling(cfg.bb_window).mean()
    bb_std = df["toyota_close"].rolling(cfg.bb_window).std(ddof=0)
    df["bb_upper_1s"] = bb_mean + 1.0 * bb_std
    df["bb_lower_1s"] = bb_mean - 1.0 * bb_std
    df["bb_upper_2s"] = bb_mean + 2.0 * bb_std
    df["bb_lower_2s"] = bb_mean - 2.0 * bb_std

    df["high_26"] = df["toyota_close"].rolling(26).max()
    df["low_26"] = df["toyota_close"].rolling(26).min()
    df["high_26_change"] = df["high_26"].diff()
    df["low_26_change"] = df["low_26"].diff()

    feature_cols = [
        "usd_jpy_change",
        "ma_short",
        "ma_long",
        "bb_upper_1s",
        "bb_lower_1s",
        "bb_upper_2s",
        "bb_lower_2s",
        "vw_change",
        "high_26",
        "low_26",
        "high_26_change",
        "low_26_change",
    ]

    df[feature_cols] = df[feature_cols].shift(1)

    df = df.dropna()

    X = df[feature_cols].copy()
    y = df["y"].copy()
    return df, X, y


def _evaluate_expanding_window(X, y, n_splits: int, seed: int):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    preds = pd.Series(index=y.index, dtype="float64", name="y_pred")

    for train_idx, test_idx in tscv.split(X):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_test = X.iloc[test_idx]

        model = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        preds.iloc[test_idx] = model.predict(X_test)

    valid = preds.notna()
    y_true = y.loc[valid]
    y_pred = preds.loc[valid]

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return mae, rmse, y_pred


def _evaluate_naive_same_as_yesterday(y_true: pd.Series):
    y_pred = pd.Series(0.0, index=y_true.index, name="y_pred_naive")
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return mae, rmse


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="README.mdのベースライン（LightGBM + expanding window）を実行します。")
    p.add_argument("--toyota", default="7203.T", help="トヨタ株のティッカー（例: 7203.T）")
    p.add_argument("--vw", default="VOW3.DE", help="フォルクスワーゲンのティッカー（例: VOW3.DE）")
    p.add_argument(
        "--usdjpy",
        default="auto",
        help="ドル円のティッカー（auto, JPY=X, USDJPY=X など）。autoは JPY=X / USDJPY=X を順に試します。",
    )
    p.add_argument("--start", default="2015-01-01", help="開始日（YYYY-MM-DD）")
    p.add_argument("--end", default="2024-06-30", help="終了日（YYYY-MM-DD）")
    p.add_argument("--ma-short", type=int, default=5, help="短期移動平均の窓（デフォルト: 5）")
    p.add_argument("--ma-long", type=int, default=25, help="長期移動平均の窓（デフォルト: 25）")
    p.add_argument("--bb-window", type=int, default=25, help="ボリンジャーバンドの窓（デフォルト: 25）")
    p.add_argument("--n-splits", type=int, default=5, help="expanding window の分割数（デフォルト: 5）")
    p.add_argument("--seed", type=int, default=42, help="乱数シード（デフォルト: 42）")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    cfg = Config(
        toyota=args.toyota,
        vw=args.vw,
        usdjpy=args.usdjpy,
        start=args.start,
        end=args.end,
        ma_short=args.ma_short,
        ma_long=args.ma_long,
        bb_window=args.bb_window,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    try:
        _, X, y = _make_features(cfg)
        mae, rmse, y_pred = _evaluate_expanding_window(X, y, n_splits=cfg.n_splits, seed=cfg.seed)
    except Exception as exc:
        print(f"失敗: {exc}", file=sys.stderr)
        raise SystemExit(1)

    valid_idx = y_pred.dropna().index
    y_true = y.loc[valid_idx]
    naive_mae, naive_rmse = _evaluate_naive_same_as_yesterday(y_true)

    print("ベースライン")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print("比較用（前日と同じ株価=変化量0を予測）")
    print(f"MAE : {naive_mae:.6f}")
    print(f"RMSE: {naive_rmse:.6f}")
