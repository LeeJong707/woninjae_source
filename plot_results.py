"""저장된 실험 결과로 보고서에 쓸 그림을 만든다."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from analysis import LINES, METHODS, ROOT, TEST_START, load_calendar


COLORS = {"incheon": "#24578B", "suin": "#997024"}
MODEL_COLORS = {"last_week": "#BBC6D2", "four_week": "#7C92AA", "linear": "#5D79A3", "forest": "#087B6A"}
INK = "#15293F"


def configure_font():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [
        "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP",
    ]
    font = next((candidate for candidate in preferred if candidate in installed), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": font, "axes.unicode_minus": False, "axes.edgecolor": "#D7E2ED",
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return font != "DejaVu Sans"


def draw_weekdays(daily, days_off, path, korean):
    observed = daily.loc[(daily.index < TEST_START) & ~daily.index.isin(days_off.index)]
    pattern = observed.groupby(observed.index.dayofweek).mean()
    fig, ax = plt.subplots(figsize=(8.0, 2.55), layout="constrained")
    ax.set_xticks(range(7), list("월화수목금토일") if korean else ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    for line in LINES:
        label = LINES[line] if korean else {"incheon": "Incheon Line 1", "suin": "Suin-Bundang"}[line]
        ax.plot(pattern.index, pattern[line], marker="o", ms=4.4, lw=2.1, label=label, color=COLORS[line])
    ax.set_ylim(0, 5600)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_ylabel("평균 승차 인원 (명)" if korean else "Mean boardings")
    ax.grid(axis="y", color="#DBE5EF", linewidth=0.65)
    ax.legend(loc="upper left", ncols=2, frameon=False)
    fig.savefig(path, dpi=210)
    plt.close(fig)


def draw_mae(metrics, path, korean):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True, layout="constrained")
    labels = ["지난주", "4주 평균", "선형 회귀", "랜덤 포레스트"] if korean else [
        "Last week", "4-week mean", "Linear regression", "Random forest",
    ]
    for ax, (line, name) in zip(axes, LINES.items()):
        rows = metrics.loc[metrics["line"].eq(line)].set_index("method").loc[list(METHODS)]
        bars = ax.barh(labels, rows["mae"], color=[MODEL_COLORS[method] for method in METHODS], height=0.66)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in rows["mae"]], padding=3, fontsize=9)
        ax.set_title(name if korean else {"incheon": "Incheon Line 1", "suin": "Suin-Bundang"}[line])
        ax.set_xlim(0, 380)
        ax.set_xlabel("평균 절대 오차 (명)" if korean else "Mean absolute error")
        ax.grid(axis="x", color="#DBE5EF", linewidth=0.65)
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=210)
    plt.close(fig)


def draw_traces(predictions, path, korean):
    window = predictions.loc[
        predictions["date"].between(pd.Timestamp("2026-05-01"), pd.Timestamp("2026-06-07"))
    ]
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 3.55), sharex=True, sharey=True, layout="constrained")
    labels = ["실제", "4주 평균", "랜덤 포레스트"] if korean else ["Observed", "4-week mean", "Random forest"]
    for ax, (line, name) in zip(axes, LINES.items()):
        frame = window.loc[window["line"].eq(line)]
        for day in frame.loc[frame["day_type"].eq("달력 휴일"), "date"]:
            ax.axvspan(day - pd.Timedelta(hours=9), day + pd.Timedelta(hours=9), color="#F5E6D6")
        ax.plot(frame["date"], frame["actual"], color=INK, label=labels[0], lw=1.6)
        ax.plot(frame["date"], frame["four_week"], color="#9A6333", linestyle="--", label=labels[1], lw=1.1)
        ax.plot(frame["date"], frame["forest"], color=MODEL_COLORS["forest"], label=labels[2], lw=1.2)
        ax.grid(axis="y", color="#DBE5EF", linewidth=0.65)
        ax.set_ylabel("승차 (명)" if korean else "Boardings")
        ax.set_title(name if korean else {"incheon": "Incheon Line 1", "suin": "Suin-Bundang"}[line], loc="left", fontsize=10)
    axes[0].legend(loc="upper right", frameon=False, ncols=3, fontsize=8)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    fig.savefig(path, dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = args.results_dir
    figure_dir = results / "figures"
    figure_dir.mkdir(exist_ok=True)
    daily = pd.read_csv(results / "daily_boardings.csv", parse_dates=["date"]).set_index("date")
    metrics = pd.read_csv(results / "model_metrics.csv")
    predictions = pd.read_csv(results / "test_predictions.csv", parse_dates=["date"])
    korean = configure_font()
    draw_weekdays(daily, load_calendar(), figure_dir / "weekday_boardings.png", korean)
    draw_mae(metrics, figure_dir / "mae_comparison.png", korean)
    draw_traces(predictions, figure_dir / "test_forecasts.png", korean)


if __name__ == "__main__":
    main()
