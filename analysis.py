"""원인재역 두 노선의 하루 승차 기록을 정리하고 다음 날 예측을 비교한다."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


ROOT = Path(__file__).resolve().parent
START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2026-06-30")
TEST_START = pd.Timestamp("2026-04-01")
LINES = {"incheon": "인천 1호선", "suin": "수인분당선"}
METHODS = {
    "last_week": "지난주 같은 요일",
    "four_week": "직전 네 번의 같은 요일 평균",
    "linear": "선형 회귀",
    "forest": "랜덤 포레스트",
}
LAGS = (7, 14, 21, 28)
LAG_COLUMNS = [f"lag_{lag}" for lag in LAGS]
DOW_COLUMNS = [f"dow_{dow}" for dow in range(1, 7)]
FEATURES = LAG_COLUMNS + DOW_COLUMNS + ["calendar_holiday"]
FEATURES_WITHOUT_CALENDAR = LAG_COLUMNS + DOW_COLUMNS
FOREST_SETTINGS = [(4, 3), (4, 8), (8, 3), (8, 8)]


def read_csv(path, **kwargs):
    try:
        return pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp949", **kwargs)


def checked_series(rows, name):
    """날짜마다 한 건의 정상 승차 집계가 있는지 확인한다."""
    days = pd.date_range(START, END, name="date")
    actual = rows.set_index("date")["boardings"].sort_index()
    duplicates = actual.index[actual.index.duplicated()].unique()
    missing = days.difference(actual.index)
    extra = actual.index.difference(days)
    if len(duplicates) or len(missing) or len(extra):
        raise ValueError(
            f"{name} 날짜 오류. 중복 {list(duplicates)}, 누락 {list(missing)}, "
            f"범위 밖 {list(extra)}"
        )
    counts = actual.to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError(f"{name} 승차 값에 결측, 음수 또는 정수가 아닌 값이 있습니다.")
    return actual.astype("int64").rename(name)


def load_boardings(data_dir=ROOT / "data"):
    """두 원본에서 원인재역을 찾아 노선별 하루 승차 합계를 만든다."""
    data_dir = Path(data_dir)
    raw = data_dir / "raw"
    incheon = read_csv(raw / "incheon_hourly_20260630.csv", dtype={"호선명": str, "역번호": str})
    hour_start = incheon.columns.get_loc("06시이전")
    hour_end = incheon.columns.get_loc("24시이후") + 1
    hours = incheon.columns[hour_start:hour_end]
    if len(hours) != 20:
        raise ValueError("인천교통공사 원본의 시간대별 20개 열을 확인하세요.")
    target = incheon.loc[
        (incheon["호선명"].str.strip() == "1")
        & (incheon["역번호"].str.strip() == "3130")
        & (incheon["역명"].str.strip() == "원인재")
        & (incheon["승하차구분"].str.strip() == "승차")
    ]
    counts = target[hours].apply(pd.to_numeric, errors="raise")
    if counts.isna().any().any() or (counts < 0).any().any():
        raise ValueError("인천교통공사 원본의 승차 시간대 값에 결측 또는 음수가 있습니다.")
    line_one = pd.DataFrame(
        {
            "date": pd.to_datetime(target["수송일자"], format="%Y-%m-%d"),
            "boardings": counts.sum(axis=1, min_count=len(hours)),
        }
    )

    files = sorted((raw / "seoul").glob("CARD_SUBWAY_MONTH_*.csv"))
    labels = [p.stem[-6:] for p in files]
    months = pd.period_range(START, END, freq="M").strftime("%Y%m").tolist()
    if labels != months:
        raise ValueError(f"서울시 월별 파일이 필요합니다. 필요한 월은 {months}입니다.")
    suin_rows = []
    raw_suin_counts = {}
    for month, path in zip(months, files):
        file = read_csv(
            path,
            usecols=["사용일자", "노선명", "역명", "승차총승객수"],
            dtype={"사용일자": str},
            index_col=False,
        )
        raw_suin_counts[month] = len(file)
        target = file.loc[
            (file["노선명"].str.strip() == "수인선") & (file["역명"].str.strip() == "원인재")
        ]
        dates = pd.to_datetime(target["사용일자"], format="%Y%m%d")
        if not dates.dt.strftime("%Y%m").eq(month).all():
            raise ValueError(f"{path.name}의 이름과 사용일자가 일치하지 않습니다.")
        suin_rows.append(
            pd.DataFrame({"date": dates, "boardings": pd.to_numeric(target["승차총승객수"])})
        )
    suin = pd.concat(suin_rows, ignore_index=True)
    daily = pd.concat(
        [checked_series(line_one, "incheon"), checked_series(suin, "suin")], axis=1
    )
    audit = {
        "source_rows": {"incheon": int(len(incheon)), "seoul_all_lines": int(sum(raw_suin_counts.values()))},
        "seoul_monthly_source_rows": raw_suin_counts,
        "retained": {line: int(len(daily[line])) for line in LINES},
        "common_start": daily.index.min().strftime("%Y-%m-%d"),
        "common_end": daily.index.max().strftime("%Y-%m-%d"),
        "common_dates": int(len(daily)),
        "duplicate_dates": 0,
        "missing_dates": 0,
    }
    return daily, audit


def load_calendar(data_dir=ROOT / "data"):
    return pd.read_csv(Path(data_dir) / "calendar_days.csv", parse_dates=["date"]).set_index("date")[
        "label"
    ]


def make_features(boardings, calendar):
    """요일, 달력일 여부와 7·14·21·28일 전 승차 인원을 입력으로 만든다."""
    frame = pd.DataFrame({"actual": boardings})
    for lag in LAGS:
        frame[f"lag_{lag}"] = boardings.shift(lag)
    frame["calendar_label"] = calendar.reindex(frame.index).fillna("")
    frame["calendar_holiday"] = frame["calendar_label"].ne("").astype(int)
    for dow in range(1, 7):
        frame[f"dow_{dow}"] = (frame.index.dayofweek == dow).astype(int)
    frame["day_type"] = np.select(
        [frame["calendar_holiday"].eq(1), frame.index.dayofweek >= 5],
        ["달력 휴일", "일반 주말"],
        default="일반 평일",
    )
    frame["last_week"] = frame["lag_7"]
    frame["four_week"] = frame[LAG_COLUMNS].mean(axis=1)
    return frame.dropna(subset=FEATURES)


def make_forest(depth, leaf):
    return RandomForestRegressor(
        n_estimators=120, max_depth=depth, min_samples_leaf=leaf, random_state=42, n_jobs=1
    )


def select_forest_settings(train):
    """평가 기간 앞에서 세 번 순차 검증해 두 노선에 공통 설정을 고른다."""
    dates = train["incheon"].index
    splitter = TimeSeriesSplit(n_splits=3, test_size=56)
    validation = []
    for depth, leaf in FOREST_SETTINGS:
        for fold, (fit_indices, val_indices) in enumerate(splitter.split(dates), start=1):
            for line, train_frame in train.items():
                fit, val = train_frame.iloc[fit_indices], train_frame.iloc[val_indices]
                model = make_forest(depth, leaf).fit(fit[FEATURES], fit["actual"])
                forecast = model.predict(val[FEATURES])
                mae = mean_absolute_error(val["actual"], forecast)
                baseline = mean_absolute_error(val["actual"], val["four_week"])
                validation.append(
                    {
                        "max_depth": depth, "min_samples_leaf": leaf, "fold": fold, "line": line,
                        "fit_until": fit.index[-1], "validate_from": val.index[0],
                        "validate_until": val.index[-1], "mae": mae, "baseline_mae": baseline,
                        "mae_ratio": mae / baseline,
                    }
                )
    by_fold = pd.DataFrame(validation)
    scores = (
        by_fold.groupby(["max_depth", "min_samples_leaf"], as_index=False)["mae_ratio"]
        .mean()
        .rename(columns={"mae_ratio": "mean_mae_ratio"})
        .sort_values(["mean_mae_ratio", "max_depth", "min_samples_leaf"])
        .reset_index(drop=True)
    )
    choice = scores.iloc[0]
    return (int(choice["max_depth"]), int(choice["min_samples_leaf"])), by_fold, scores


def score_predictions(predictions):
    scores = []
    for line, group in predictions.groupby("line", sort=False):
        baseline_mae = mean_absolute_error(group["actual"], group["four_week"])
        for method in METHODS:
            actual, predicted = group["actual"], group[method]
            mae = mean_absolute_error(actual, predicted)
            scores.append(
                {
                    "line": line, "method": method, "n_days": len(group), "mae": mae,
                    "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
                    "mae_change_vs_four_weeks_pct": 100 * (baseline_mae - mae) / baseline_mae,
                }
            )
    return pd.DataFrame(scores)


def run_experiment(daily, calendar):
    frames = {line: make_features(daily[line], calendar) for line in LINES}
    train = {line: f.loc[f.index < TEST_START] for line, f in frames.items()}
    setting, cv_rows, cv_scores = select_forest_settings(train)
    predictions, importance, sensitivity = [], [], []
    for line, frame in frames.items():
        learn, test = train[line], frame.loc[frame.index >= TEST_START].copy()
        linear = LinearRegression().fit(learn[FEATURES], learn["actual"])
        forest = make_forest(*setting).fit(learn[FEATURES], learn["actual"])
        calendar_control = make_forest(*setting).fit(learn[FEATURES_WITHOUT_CALENDAR], learn["actual"])
        test["linear"] = np.clip(linear.predict(test[FEATURES]), 0, None)
        test["forest"] = forest.predict(test[FEATURES])
        test["forest_without_calendar"] = calendar_control.predict(test[FEATURES_WITHOUT_CALENDAR])
        for period, group in [
            ("전체 평가일", test),
            ("달력 휴일", test.loc[test["calendar_holiday"].eq(1)]),
        ]:
            sensitivity.append({
                "line": line, "day_type": period, "n_days": len(group),
                "mae_without_calendar": mean_absolute_error(group["actual"], group["forest_without_calendar"]),
                "mae_with_calendar": mean_absolute_error(group["actual"], group["forest"]),
            })
        test.insert(0, "line", line)
        predictions.append(
            test[
                ["line", "actual", *METHODS, "forest_without_calendar", "calendar_label", "day_type"]
            ].reset_index()
        )
        values = pd.Series(forest.feature_importances_, index=FEATURES)
        groups = {column: values[column] for column in LAG_COLUMNS + ["calendar_holiday"]}
        groups["weekday"] = values[DOW_COLUMNS].sum()
        importance.extend(
            {"line": line, "feature": name, "share": value} for name, value in groups.items()
        )
    preds = pd.concat(predictions, ignore_index=True)
    typed_scores = []
    for day_type, group in preds.groupby("day_type", sort=False):
        typed_scores.append(score_predictions(group).assign(day_type=day_type))
    return {
        "predictions": preds,
        "metrics": score_predictions(preds),
        "by_day_type": pd.concat(typed_scores, ignore_index=True),
        "importance": pd.DataFrame(importance),
        "sensitivity": pd.DataFrame(sensitivity),
        "cv_rows": cv_rows,
        "cv_scores": cv_scores,
        "forest_setting": setting,
        "train_dates": train["incheon"].index,
    }


def write_results(daily, audit, result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output / "daily_boardings.csv", encoding="utf-8-sig")
    for key, name in {
        "predictions": "test_predictions.csv",
        "metrics": "model_metrics.csv",
        "by_day_type": "metrics_by_day_type.csv",
        "importance": "forest_feature_importance.csv",
        "sensitivity": "calendar_sensitivity.csv",
        "cv_rows": "validation_folds.csv",
        "cv_scores": "validation_settings.csv",
    }.items():
        result[key].to_csv(output / name, index=False, encoding="utf-8-sig")
    train = result["train_dates"]
    pred_dates = result["predictions"]["date"]
    summary = {
        **audit,
        "train_first_feature_day": train[0].strftime("%Y-%m-%d"),
        "train_last_day": train[-1].strftime("%Y-%m-%d"),
        "train_days_per_line": len(train),
        "test_first_day": pred_dates.min().strftime("%Y-%m-%d"),
        "test_last_day": pred_dates.max().strftime("%Y-%m-%d"),
        "test_days_per_line": int(pred_dates.nunique()),
        "forest_max_depth": result["forest_setting"][0],
        "forest_min_leaf": result["forest_setting"][1],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    daily, audit = load_boardings(args.data_dir)
    calendar = load_calendar(args.data_dir)
    result = run_experiment(daily, calendar)
    write_results(daily, audit, result, args.output_dir)
    print(result["metrics"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
