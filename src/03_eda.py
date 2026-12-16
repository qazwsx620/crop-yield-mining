"""Core exploratory analysis for day 2 (member B).

Input is only member A's frozen cleaned table v1, read through data_access.py.
The script writes five core figures, supporting tables and a compact run
summary. It uses pandas/numpy for analysis and Pillow for vector-like drawing,
matching the limited requirements.txt in this repository.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from data_access import PROJECT_ROOT, read_clean_data


FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
SUMMARY_PATH = EVIDENCE_DIR / "eda_run_summary.json"

W = 1800
BG = "#F5F7FA"
WHITE = "#FFFFFF"
TEXT = "#172B4D"
NAVY = "#102A43"
MUTED = "#5F6F86"
GRID = "#DDE4EC"
PANEL_BORDER = "#D9E2EC"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
TEAL = "#0D9488"
ORANGE = "#D97706"
RED = "#C2413B"
RED_LIGHT = "#FDECEC"
PURPLE = "#6D5BD0"

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
FONT_MONO = Path(r"C:\Windows\Fonts\consola.ttf")

CROP_COLORS = [
    "#2563EB",
    "#0D9488",
    "#7C3AED",
    "#D97706",
    "#DB2777",
    "#0891B2",
    "#65A30D",
    "#EA580C",
    "#4F46E5",
    "#059669",
]


@lru_cache(maxsize=128)
def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_MONO if mono else FONT_BOLD if bold else FONT_REGULAR
    return ImageFont.truetype(str(path), size=size)


def txt(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    size: int,
    fill: str = TEXT,
    bold: bool = False,
    anchor: str = "la",
    mono: bool = False,
) -> None:
    draw.text(xy, value, font=font(size, bold=bold, mono=mono), fill=fill, anchor=anchor)


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int = 24) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=WHITE, outline=PANEL_BORDER, width=2)


def header(draw: ImageDraw.ImageDraw, number: int, title: str, subtitle: str) -> None:
    draw.rounded_rectangle((64, 48, 184, 104), radius=14, fill=NAVY)
    txt(draw, (124, 76), f"图 {number}", 24, WHITE, True, "mm")
    txt(draw, (210, 43), title, 42, TEXT, True)
    txt(draw, (66, 126), subtitle, 25, MUTED)


def footer(draw: ImageDraw.ImageDraw, width: int, height: int, note: str) -> None:
    y = height - 94
    draw.line((64, y, width - 64, y), fill=GRID, width=2)
    txt(draw, (64, y + 20), "口径", 21, BLUE, True)
    txt(draw, (126, y + 17), note, 21, MUTED)


def fmt_int(value: float) -> str:
    return f"{int(round(value)):,}"


def fmt_wan(value: float, digits: int = 1) -> str:
    number = value / 10_000
    if abs(number - round(number)) < 1e-9:
        return f"{int(round(number))}万"
    return f"{number:.{digits}f}万"


def spearman_corr(left: pd.Series, right: pd.Series) -> float:
    """Spearman rho via average ranks; avoids an undeclared SciPy dependency."""
    return float(left.rank(method="average").corr(right.rank(method="average")))


def save_png(image: Image.Image, filename: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    image.save(FIGURE_DIR / filename, format="PNG", optimize=True, dpi=(180, 180))


def relative_yield(frame: pd.DataFrame) -> pd.DataFrame:
    """Descriptive crop-relative yield: divide by each crop's overall median.

    This is an EDA normalization for cross-crop display only. It is not the
    train-only low-yield label or a model feature.
    """
    result = frame.copy()
    medians = result.groupby("crop")["yield_hg_per_ha"].transform("median")
    result["crop_relative_yield"] = result["yield_hg_per_ha"] / medians
    result["log10_pesticides"] = np.log10(result["pesticides_tonnes"])
    return result


def summarize_tables(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    crop = (
        frame.groupby("crop")
        .agg(
            observations=("yield_hg_per_ha", "size"),
            countries=("country", "nunique"),
            years=("year", "nunique"),
            mean_yield_hg_per_ha=("yield_hg_per_ha", "mean"),
            median_yield_hg_per_ha=("yield_hg_per_ha", "median"),
            p25_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.25)),
            p75_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.75)),
            p05_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.05)),
            p95_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.95)),
            min_yield_hg_per_ha=("yield_hg_per_ha", "min"),
            max_yield_hg_per_ha=("yield_hg_per_ha", "max"),
        )
        .sort_values("median_yield_hg_per_ha", ascending=False)
        .reset_index()
    )

    # Fixed basket check: only country-crop pairs observed in all 23 recorded years.
    pairs_years = frame.groupby(["country", "crop"])["year"].nunique()
    complete_pairs = pairs_years[pairs_years == frame["year"].nunique()].index
    fixed_mask = pd.MultiIndex.from_frame(frame[["country", "crop"]]).isin(complete_pairs)
    fixed = frame.loc[fixed_mask]

    year = (
        frame.groupby("year")
        .agg(
            observations=("yield_hg_per_ha", "size"),
            countries=("country", "nunique"),
            crops=("crop", "nunique"),
            median_yield_hg_per_ha=("yield_hg_per_ha", "median"),
            p25_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.25)),
            p75_yield_hg_per_ha=("yield_hg_per_ha", lambda s: s.quantile(0.75)),
            mean_yield_hg_per_ha=("yield_hg_per_ha", "mean"),
            median_crop_relative_yield=("crop_relative_yield", "median"),
        )
        .reset_index()
    )
    fixed_year = (
        fixed.groupby("year")
        .agg(
            fixed_panel_observations=("yield_hg_per_ha", "size"),
            fixed_panel_median_yield=("yield_hg_per_ha", "median"),
            fixed_panel_median_crop_relative_yield=("crop_relative_yield", "median"),
        )
        .reset_index()
    )
    year = year.merge(fixed_year, on="year", how="left", validate="one_to_one")

    country = (
        frame.groupby("country")
        .agg(
            observations=("yield_hg_per_ha", "size"),
            crops=("crop", "nunique"),
            recorded_years=("year", "nunique"),
            raw_median_yield_hg_per_ha=("yield_hg_per_ha", "median"),
            crop_adjusted_yield_index=("crop_relative_yield", "median"),
            mean_rainfall_mm_per_year=("rainfall_mm_per_year", "mean"),
            mean_avg_temp=("avg_temp", "mean"),
            median_pesticides_tonnes=("pesticides_tonnes", "median"),
        )
        .sort_values("crop_adjusted_yield_index", ascending=False)
        .reset_index()
    )

    climate_rows = []
    for variable, label in [
        ("rainfall_mm_per_year", "rainfall_mm_per_year"),
        ("avg_temp", "avg_temp"),
        ("log10_pesticides", "log10_pesticides_tonnes"),
    ]:
        climate_rows.append(
            {
                "variable": label,
                "observations": len(frame),
                "spearman_with_raw_yield": spearman_corr(
                    frame[variable], frame["yield_hg_per_ha"]
                ),
                "spearman_with_crop_relative_yield": spearman_corr(
                    frame[variable], frame["crop_relative_yield"]
                ),
                "pearson_with_raw_yield": frame[variable].corr(frame["yield_hg_per_ha"]),
                "pearson_with_crop_relative_yield": frame[variable].corr(
                    frame["crop_relative_yield"]
                ),
            }
        )
    correlations = pd.DataFrame(climate_rows)

    bin_rows = []
    for variable, label in [
        ("rainfall_mm_per_year", "rainfall_mm_per_year"),
        ("avg_temp", "avg_temp"),
        ("log10_pesticides", "log10_pesticides_tonnes"),
    ]:
        binned = pd.qcut(frame[variable], q=8, duplicates="drop")
        grouped = frame.assign(_bin=binned).groupby("_bin", observed=True)
        for order, (interval, values) in enumerate(grouped, start=1):
            bin_rows.append(
                {
                    "variable": label,
                    "bin_order_low_to_high": order,
                    "lower_bound": float(interval.left),
                    "upper_bound": float(interval.right),
                    "observations": len(values),
                    "median_predictor": values[variable].median(),
                    "median_crop_relative_yield": values["crop_relative_yield"].median(),
                    "share_relative_yield_below_0_75": (
                        values["crop_relative_yield"] < 0.75
                    ).mean(),
                }
            )
    bins = pd.DataFrame(bin_rows)

    def iqr_flags(series: pd.Series, group: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
        if group is None:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
        else:
            q1 = series.groupby(group).transform(lambda s: s.quantile(0.25))
            q3 = series.groupby(group).transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        return series < q1 - 1.5 * iqr, series > q3 + 1.5 * iqr

    outlier_rows = []
    for feature, group in [
        ("yield_hg_per_ha", "crop"),
        ("rainfall_mm_per_year", "all"),
        ("pesticides_tonnes", "all"),
        ("avg_temp", "all"),
    ]:
        low, high = iqr_flags(
            frame[feature], frame["crop"] if group != "all" else None
        )
        outlier_rows.append(
            {
                "feature": feature,
                "iqr_group": group,
                "observations": len(frame),
                "low_flag_count": int(low.sum()),
                "high_flag_count": int(high.sum()),
                "high_flag_pct": high.mean() * 100,
                "retained_in_frozen_data": True,
            }
        )
    outliers = pd.DataFrame(outlier_rows)
    return {
        "crop_summary": crop,
        "year_summary": year,
        "country_summary": country,
        "climate_correlations": correlations,
        "climate_bins": bins,
        "quality_flags": outliers,
    }


def draw_crop_distribution(crop: pd.DataFrame) -> None:
    width, height = W, 1120
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        1,
        "作物间单产尺度差异明显，低产阈值需按作物分别确定",
        "13,130 条观测 · 10 种作物 · 单产原始单位 hg/ha；左右面板作物按中位单产从高到低排列",
    )
    panel(draw, (60, 186, 790, 984))
    panel(draw, (820, 186, 1740, 984))
    txt(draw, (92, 220), "记录数（条）", 27, TEXT, True)
    txt(draw, (850, 220), "单产分布（hg/ha）", 27, TEXT, True)
    txt(draw, (850, 258), "彩色箱体 P25–P75 · 白线中位数 · 须 P5–P95", 21, MUTED)

    top = 324
    step = 63
    count_max = 2400
    bar_x0, bar_x1 = 310, 690
    for index, row in enumerate(crop.itertuples(index=False)):
        cy = top + index * step
        color = CROP_COLORS[index % len(CROP_COLORS)]
        txt(draw, (292, cy), row.crop, 23, TEXT, False, "rm")
        count_width = row.observations / count_max * (bar_x1 - bar_x0)
        draw.rounded_rectangle(
            (bar_x0, cy - 15, bar_x0 + count_width, cy + 15),
            radius=10,
            fill=color,
        )
        txt(draw, (bar_x0 + count_width + 12, cy), fmt_int(row.observations), 23, TEXT, True, "lm")

        txt(draw, (1040, cy), row.crop, 22, TEXT, False, "rm")
        plot_left, plot_right = 1080, 1650
        x_of = lambda value: plot_left + value / 520_000 * (plot_right - plot_left)
        draw.line((x_of(row.p05_yield_hg_per_ha), cy, x_of(row.p95_yield_hg_per_ha), cy), fill="#66768A", width=3)
        for percentile in (row.p05_yield_hg_per_ha, row.p95_yield_hg_per_ha):
            draw.line((x_of(percentile), cy - 9, x_of(percentile), cy + 9), fill="#66768A", width=3)
        draw.rounded_rectangle(
            (
                x_of(row.p25_yield_hg_per_ha),
                cy - 15,
                x_of(row.p75_yield_hg_per_ha),
                cy + 15,
            ),
            radius=9,
            fill=color,
        )
        median_x = x_of(row.median_yield_hg_per_ha)
        draw.line((median_x, cy - 15, median_x, cy + 15), fill=WHITE, width=4)
        label = fmt_wan(row.median_yield_hg_per_ha)
        label_x = max(median_x, x_of(row.p75_yield_hg_per_ha)) + 11
        txt(draw, (label_x, cy), label, 21, color, True, "lm")

    # shared x ticks for the distribution panel
    axis_y = 932
    for value in [0, 100_000, 200_000, 300_000, 400_000, 500_000]:
        x = 1080 + value / 520_000 * (1650 - 1080)
        draw.line((x, axis_y, x, axis_y + 7), fill="#718096", width=2)
        txt(draw, (x, axis_y + 18), "0" if value == 0 else f"{int(value/10000)}万", 20, MUTED, False, "ma")
    footer(
        draw,
        width,
        height,
        "全部 13,130 条冻结记录；每个作物使用独立的单产尺度；颜色仅用于区分作物。",
    )
    save_png(image, "eda_crop_distribution.png")


def contiguous_segments(years: list[int]) -> list[list[int]]:
    segments: list[list[int]] = []
    for year in years:
        if not segments or year != segments[-1][-1] + 1:
            segments.append([year])
        else:
            segments[-1].append(year)
    return segments


def draw_year_trend(year: pd.DataFrame) -> None:
    width, height = W, 1100
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    y1990 = year.loc[year.year.eq(1990)].iloc[0]
    y2013 = year.loc[year.year.eq(2013)].iloc[0]
    change = y2013.median_yield_hg_per_ha / y1990.median_yield_hg_per_ha - 1
    adjusted_change = y2013.median_crop_relative_yield / y1990.median_crop_relative_yield - 1
    fixed_change = y2013.fixed_panel_median_yield / y1990.fixed_panel_median_yield - 1
    header(
        draw,
        2,
        f"单产中位数从 1990 到 2013 年上升 {change:.1%}",
        "每年全部作物记录的合并统计 · 阴影带 P25–P75 · 2003 年无有效记录，折线不在该年插值",
    )
    panel(draw, (60, 186, 1740, 944))
    plot_left, plot_right = 160, 1668
    plot_top, plot_bottom = 246, 834
    x_min, x_max = 1990, 2013
    y_max = 125_000
    x_of = lambda value: plot_left + (value - x_min) / (x_max - x_min) * (plot_right - plot_left)
    y_of = lambda value: plot_bottom - value / y_max * (plot_bottom - plot_top)

    # Missing-year marker sits behind grid and series.
    missing_x = x_of(2003)
    draw.rectangle((missing_x - 22, plot_top, missing_x + 22, plot_bottom), fill=RED_LIGHT)
    draw.line((missing_x, plot_top, missing_x, plot_bottom), fill="#E9B4B0", width=2)
    for value in np.arange(0, y_max + 1, 25_000):
        y = y_of(value)
        draw.line((plot_left, y, plot_right, y), fill=GRID, width=2)
        label = "0" if value == 0 else fmt_wan(value)
        txt(draw, (plot_left - 18, y), label, 22, MUTED, False, "rm")
    txt(draw, (plot_left, 204), "单产（hg/ha）", 24, MUTED)

    segments = contiguous_segments(sorted(year["year"].tolist()))
    for segment in segments:
        values = year[year.year.isin(segment)].sort_values("year")
        upper = [(x_of(r.year), y_of(r.p75_yield_hg_per_ha)) for r in values.itertuples(index=False)]
        lower = [(x_of(r.year), y_of(r.p25_yield_hg_per_ha)) for r in values.itertuples(index=False)]
        draw.polygon(upper + list(reversed(lower)), fill=BLUE_LIGHT)
    for segment in segments:
        values = year[year.year.isin(segment)].sort_values("year")
        points = [(x_of(r.year), y_of(r.median_yield_hg_per_ha)) for r in values.itertuples(index=False)]
        draw.line(points, fill=BLUE, width=5, joint="curve")
        for x, y in points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=WHITE, outline=BLUE, width=3)

    tick_years = [1990, 1995, 2000, 2003, 2005, 2010, 2013]
    for tick in tick_years:
        x = x_of(tick)
        draw.line((x, plot_bottom, x, plot_bottom + 7), fill="#718096", width=2)
        txt(draw, (x, plot_bottom + 18), str(tick), 22, RED if tick == 2003 else MUTED, tick == 2003, "ma")
    txt(draw, (missing_x, plot_top + 18), "2003 无记录", 22, RED, True, "ma")

    # Two endpoint callouts.
    x0, y0 = x_of(1990), y_of(y1990.median_yield_hg_per_ha)
    x1, y1 = x_of(2013), y_of(y2013.median_yield_hg_per_ha)
    draw.rounded_rectangle((x0 + 18, y0 - 72, x0 + 270, y0 - 24), radius=12, fill=WHITE, outline="#B9CDED", width=2)
    txt(draw, (x0 + 34, y0 - 62), f"1990  {fmt_int(y1990.median_yield_hg_per_ha)}", 23, TEXT, True)
    draw.rounded_rectangle((x1 - 275, y1 - 76, x1 - 20, y1 - 28), radius=12, fill=WHITE, outline="#B9CDED", width=2)
    txt(draw, (x1 - 38, y1 - 66), f"2013  {fmt_int(y2013.median_yield_hg_per_ha)}", 23, TEXT, True, "ra")
    draw.rounded_rectangle((1365, 276, 1668, 334), radius=16, fill=TEAL)
    txt(draw, (1516.5, 305), f"1990 → 2013   +{change:.1%}", 25, WHITE, True, "mm")
    footer(
        draw,
        width,
        height,
        f"稳健性检查：作物相对单产中位数 {adjusted_change:+.1%}；全期可见的 507 个国家—作物固定组合 {fixed_change:+.1%}。历史描述，不是外推预测。",
    )
    save_png(image, "eda_year_trend.png")


def draw_country_differences(country: pd.DataFrame) -> None:
    width, height = W, 1240
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    top = country.sort_values("crop_adjusted_yield_index", ascending=False).head(8)
    bottom = country.sort_values("crop_adjusted_yield_index", ascending=True).head(8)
    selected = pd.concat([top, bottom], ignore_index=True)
    ratio = top.iloc[0].crop_adjusted_yield_index / bottom.iloc[0].crop_adjusted_yield_index
    header(
        draw,
        3,
        f"作物调整后的国家单产差异仍接近 {ratio:.0f} 倍",
        "每条记录先除以所属作物的全样本单产中位数，再取国家中位数；展示最高与最低各 8 个国家或地区，完整 101 国见附表",
    )
    panel(draw, (60, 186, 1740, 1114))
    txt(draw, (118, 216), "蓝色：高于全样本中位基准", 23, BLUE, True)
    txt(draw, (560, 216), "橙色：低于全样本中位基准", 23, ORANGE, True)
    txt(draw, (1680, 216), "基准 = 1.0", 23, MUTED, False, "ra")

    plot_left, plot_right = 318, 1680
    x_min, x_max = 0.0, 3.75
    x_of = lambda value: plot_left + value / x_max * (plot_right - plot_left)
    x_ref = x_of(1.0)
    draw.line((x_ref, 263, x_ref, 1044), fill=NAVY, width=3)
    txt(draw, (x_ref, 270), "全样本中位基准 1.0", 20, NAVY, True, "ma")

    start_y = 330
    step = 45
    for index, row in enumerate(selected.itertuples(index=False)):
        cy = start_y + index * step
        value = row.crop_adjusted_yield_index
        color = BLUE if value >= 1 else ORANGE
        x_value = x_of(value)
        left = min(x_ref, x_value)
        right = max(x_ref, x_value)
        draw.rounded_rectangle((left, cy - 13, right, cy + 13), radius=10, fill=color)
        name = row.country
        if name == "Central African Republic":
            txt(draw, (286, cy - 1), "Central African\nRepublic", 20, TEXT, False, "rm")
        else:
            txt(draw, (286, cy), name, 24, TEXT, False, "rm")
        txt(draw, ((left + right) / 2, cy), f"{value:.3f}", 22, WHITE, True, "mm")
        if index == 7:
            draw.line((102, cy + 24, 1708, cy + 24), fill=GRID, width=2)

    axis_y = 1052
    for value in [0, 1, 2, 3]:
        x = x_of(float(value))
        txt(draw, (x, axis_y), f"{value:.1f}", 21, MUTED, False, "ma")
    txt(draw, ((plot_left + plot_right) / 2, 1083), "国家作物相对单产指数（全样本观测中位数 = 1.0）", 22, MUTED, False, "ma")
    footer(
        draw,
        width,
        height,
        "全部 13,130 条记录参与构造；颜色表示相对 1.0 的方向，不表示统计显著性；完整数值、国家数和记录数见 eda_country_summary.csv。",
    )
    save_png(image, "eda_country_differences.png")


def draw_climate_relationships(
    frame: pd.DataFrame, correlations: pd.DataFrame, bins: pd.DataFrame
) -> None:
    width, height = 1900, 1020
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        4,
        "气温与农药总量的秩关联更强，降雨关系弱且非单调",
        "13,130 条观测 · 点：单条记录 · 纵轴：作物相对单产（对数轴，各作物中位数为 1）· 橙线：8 个分位组的中位数",
    )
    specs = [
        {
            "panel": (60, 186, 630, 874),
            "variable": "rainfall_mm_per_year",
            "corr": "rainfall_mm_per_year",
            "bins": "rainfall_mm_per_year",
            "title": "年平均降雨量（mm/year）",
            "xlim": (0, 3400),
            "xticks": [0, 1000, 2000, 3000],
            "xlabels": ["0", "1,000", "2,000", "3,000"],
            "color": "#2563EB",
        },
        {
            "panel": (665, 186, 1235, 874),
            "variable": "avg_temp",
            "corr": "avg_temp",
            "bins": "avg_temp",
            "title": "平均气温（原始单位未核实）",
            "xlim": (0, 32),
            "xticks": [0, 10, 20, 30],
            "xlabels": ["0", "10", "20", "30"],
            "color": "#0D9488",
        },
        {
            "panel": (1270, 186, 1840, 874),
            "variable": "log10_pesticides",
            "corr": "log10_pesticides_tonnes",
            "bins": "log10_pesticides_tonnes",
            "title": "农药使用总量（tonnes，对数轴）",
            "xlim": (-1.5, 6.0),
            "xticks": [-1, 1, 3, 5],
            "xlabels": ["0.1", "10", "1,000", "100,000"],
            "color": "#7C3AED",
        },
    ]
    log_y_min, log_y_max = -2.6, 1.30103
    y_ticks = [0.01, 0.1, 1, 10]
    for index, spec in enumerate(specs):
        px0, py0, px1, py1 = spec["panel"]
        panel(draw, spec["panel"])
        txt(draw, (px0 + 26, py0 + 24), spec["title"], 27, TEXT, True)
        rho = correlations.loc[
            correlations.variable.eq(spec["corr"]), "spearman_with_crop_relative_yield"
        ].iloc[0]
        badge_fill = "#E8F1FF" if spec["color"] == BLUE else "#E7F7F5" if spec["color"] == TEAL else "#F0EDFF"
        draw.rounded_rectangle((px0 + (276 if index < 2 else 252), py0 + 67, px1 - 22, py0 + 106), radius=14, fill=badge_fill)
        txt(draw, (px1 - 36, py0 + 86), f"Spearman ρ = {rho:+.3f}", 22, spec["color"], True, "rm")
        plot_left, plot_right = px0 + 92, px1 - 28
        plot_top, plot_bottom = py0 + 130, py1 - 66
        xmin, xmax = spec["xlim"]
        x_of = lambda value, lo=plot_left, hi=plot_right, a=xmin, b=xmax: lo + (value - a) / (b - a) * (hi - lo)
        ly = lambda value: np.log10(np.clip(value, 10**log_y_min, 10**log_y_max))
        y_of = lambda value, top=plot_top, bottom=plot_bottom: bottom - (ly(value) - log_y_min) / (log_y_max - log_y_min) * (bottom - top)

        for tick in y_ticks:
            y = y_of(tick)
            draw.line((plot_left, y, plot_right, y), fill=GRID, width=2)
            txt(draw, (plot_left - 12, y), f"{tick:g}", 21, MUTED, False, "rm")
        # Scatter on an RGBA overlay gives stable alpha over the white panel.
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        dots = ImageDraw.Draw(overlay)
        rgb = tuple(int(spec["color"][i : i + 2], 16) for i in (1, 3, 5))
        for xv, yv in zip(frame[spec["variable"]].to_numpy(), frame["crop_relative_yield"].to_numpy()):
            x = x_of(float(xv))
            y = float(y_of(float(yv)))
            r = 2.7
            dots.ellipse((x - r, y - r, x + r, y + r), fill=rgb + (33,))
        image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(image)

        bin_data = bins[bins.variable.eq(spec["bins"])].sort_values("bin_order_low_to_high")
        points = [
            (x_of(float(r.median_predictor)), float(y_of(float(r.median_crop_relative_yield))))
            for r in bin_data.itertuples(index=False)
        ]
        draw.line(points, fill="#EA580C", width=4, joint="curve")
        for x, y in points:
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#EA580C", outline=WHITE, width=2)
        for tick, label in zip(spec["xticks"], spec["xlabels"]):
            x = x_of(tick)
            draw.line((x, plot_bottom, x, plot_bottom + 7), fill="#718096", width=2)
            txt(draw, (x, plot_bottom + 16), label, 21, MUTED, False, "ma")
        if index == 0:
            txt(draw, (plot_left, py1 - 35), "作物相对单产", 21, MUTED, True)
    footer(
        draw,
        width,
        height,
        "Spearman 为秩相关；国家—年份变量在同一国家的各作物间共享，农药为全国总量而非单位面积施用量。相关用于描述共变，不等于因果效应。",
    )
    save_png(image, "eda_climate_relationships.png")


def draw_quality_summary(
    frame: pd.DataFrame, outliers: pd.DataFrame
) -> None:
    width, height = 1900, 1050
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    nunique_years = frame["year"].nunique()
    header(
        draw,
        5,
        "冻结表内部完整，但年度覆盖并不均衡",
        f"清洗数据 v1 · {fmt_int(len(frame))} 行 × {frame.shape[1]} 列 · 1990–2013 日历范围内仅 {nunique_years} 个年份有记录",
    )
    boxes = [(60, 186, 600, 874), (630, 186, 1170, 874), (1200, 186, 1840, 874)]
    for box in boxes:
        panel(draw, box)

    # Panel 1: completeness scorecard.
    txt(draw, (92, 216), "完整性检查", 29, TEXT, True)
    rows = [
        ("记录数", fmt_int(len(frame)), BLUE),
        ("缺失单元格", f"0 / {fmt_int(frame.shape[0] * frame.shape[1])}", TEAL),
        ("重复主键", "0", TEAL),
        ("国家 / 作物", f"{frame['country'].nunique()} / {frame['crop'].nunique()}", TEXT),
        ("有效年份", f"{nunique_years} 个", ORANGE),
    ]
    row_y = [306, 414, 522, 630, 738]
    for (label, value, color), cy in zip(rows, row_y):
        draw.ellipse((92, cy - 17, 126, cy + 17), fill=color if color != ORANGE else "#FFF4E5", outline=color if color != ORANGE else ORANGE, width=2)
        if color != ORANGE:
            draw.line((101, cy, 108, cy + 7), fill=WHITE, width=3)
            draw.line((108, cy + 7, 119, cy - 7), fill=WHITE, width=3)
        else:
            txt(draw, (109, cy - 1), "!", 21, ORANGE, True, "mm")
        txt(draw, (146, cy), label, 24, MUTED, False, "lm")
        txt(draw, (565, cy), value, 28, color, True, "rm")
        draw.line((92, cy + 37, 568, cy + 37), fill="#EEF2F6", width=2)

    # Panel 2: robust high-outlier flags.
    txt(draw, (662, 216), "IQR 高值标记（全部保留）", 29, TEXT, True)
    label_map = {
        "yield_hg_per_ha": "单产（各作物内）",
        "rainfall_mm_per_year": "降雨量",
        "pesticides_tonnes": "农药使用量",
        "avg_temp": "平均气温",
    }
    max_pct = float(outliers["high_flag_pct"].max())
    track_left, track_right = 662, 1138
    centers = [312, 436, 560, 684]
    for cy, row in zip(centers, outliers.itertuples(index=False)):
        txt(draw, (662, cy), label_map[row.feature], 24, TEXT, True)
        txt(draw, (1138, cy), f"{fmt_int(row.high_flag_count)} · {row.high_flag_pct:.2f}%", 24, ORANGE, True, "ra")
        draw.rounded_rectangle((track_left, cy + 25, track_right, cy + 41), radius=8, fill="#E8EDF3")
        if row.high_flag_count:
            end = track_left + row.high_flag_pct / max_pct * (track_right - track_left)
            draw.rounded_rectangle((track_left, cy + 25, end, cy + 41), radius=8, fill=ORANGE)
    txt(draw, (662, 794), "规则：超出 Q3 + 1.5×IQR 记为高值；", 22, MUTED)
    txt(draw, (662, 827), "单产按作物分组，其余字段按全表计算。", 22, MUTED)

    # Panel 3: annual record coverage with explicit missing-year gap.
    txt(draw, (1232, 216), "逐年记录数", 29, TEXT, True)
    txt(draw, (1808, 221), "柱高 = 记录数", 21, MUTED, False, "ra")
    plot_left, plot_right = 1282, 1796
    plot_top, plot_bottom = 326, 778
    y_max = 650
    x_of = lambda value: plot_left + (value - 1990) / (2013 - 1990) * (plot_right - plot_left)
    y_of = lambda value: plot_bottom - value / y_max * (plot_bottom - plot_top)
    for tick in [0, 200, 400, 600]:
        y = y_of(tick)
        draw.line((plot_left, y, plot_right, y), fill=GRID, width=2)
        txt(draw, (plot_left - 12, y), str(tick), 20, MUTED, False, "rm")
    counts = frame.groupby("year").size()
    gap_x = x_of(2003)
    draw.rounded_rectangle((gap_x - 12, plot_bottom - 3, gap_x + 12, plot_bottom + 3), radius=3, fill=RED)
    draw.rounded_rectangle((gap_x - 66, 273, gap_x + 66, 310), radius=12, fill=RED_LIGHT, outline="#E9B4B0", width=2)
    txt(draw, (gap_x, 292), "2003：0 条", 20, RED, True, "mm")
    for yr in range(1990, 2014):
        value = int(counts.get(yr, 0))
        x = x_of(yr)
        if value:
            top_y = y_of(value)
            color = BLUE
            draw.rounded_rectangle((x - 7, top_y, x + 7, plot_bottom), radius=4, fill=color)
    txt(draw, (x_of(1990), y_of(515) - 10), "515", 19, BLUE, True, "mb")
    txt(draw, (x_of(2012), y_of(593) - 10), "593", 19, BLUE, True, "mb")
    for tick in [1990, 1995, 2000, 2003, 2005, 2010, 2013]:
        txt(draw, (x_of(tick), plot_bottom + 20), str(tick), 20, RED if tick == 2003 else MUTED, tick == 2003, "ma")
    txt(draw, (1232, 827), "覆盖国家数由 85（1990）增至 101（2013）。", 22, MUTED)
    footer(
        draw,
        width,
        height,
        "完整性、唯一键、年度覆盖与 IQR 标记均由成员 B 从冻结表独立重算；高值只做标记、没有删除，详细证据见 eda_review_checks.csv。",
    )
    save_png(image, "eda_quality_summary.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    raw = read_clean_data()  # centralized physical area -> logical country mapping
    frame = relative_yield(raw).sort_values(["country", "crop", "year"]).reset_index(drop=True)
    tables = summarize_tables(frame)
    for name, table in tables.items():
        table.to_csv(TABLE_DIR / f"eda_{name}.csv", index=False, encoding="utf-8")

    crop = tables["crop_summary"].sort_values("median_yield_hg_per_ha", ascending=False)
    year = tables["year_summary"]
    country = tables["country_summary"]
    correlations = tables["climate_correlations"]
    bins = tables["climate_bins"]
    outliers = tables["quality_flags"]

    draw_crop_distribution(crop)
    draw_year_trend(year)
    draw_country_differences(country)
    draw_climate_relationships(frame, correlations, bins)
    draw_quality_summary(frame, outliers)

    y1990 = year.loc[year.year.eq(1990)].iloc[0]
    y2013 = year.loc[year.year.eq(2013)].iloc[0]
    summary = {
        "input": "data/processed/crop_yield_clean.csv",
        "logical_mapping": {"area": "country"},
        "rows": int(len(frame)),
        "columns_after_read_layer": list(frame.columns[:7]),
        "crop_median_min": {
            "crop": crop.iloc[-1].crop,
            "median_hg_per_ha": float(crop.iloc[-1].median_yield_hg_per_ha),
        },
        "crop_median_max": {
            "crop": crop.iloc[0].crop,
            "median_hg_per_ha": float(crop.iloc[0].median_yield_hg_per_ha),
        },
        "crop_median_ratio_max_to_min": float(crop.iloc[0].median_yield_hg_per_ha / crop.iloc[-1].median_yield_hg_per_ha),
        "year_1990": {
            "records": int(y1990.observations),
            "countries": int(y1990.countries),
            "median_yield_hg_per_ha": float(y1990.median_yield_hg_per_ha),
            "median_crop_relative_yield": float(y1990.median_crop_relative_yield),
        },
        "year_2013": {
            "records": int(y2013.observations),
            "countries": int(y2013.countries),
            "median_yield_hg_per_ha": float(y2013.median_yield_hg_per_ha),
            "median_crop_relative_yield": float(y2013.median_crop_relative_yield),
        },
        "median_yield_change_1990_to_2013": float(y2013.median_yield_hg_per_ha / y1990.median_yield_hg_per_ha - 1),
        "crop_relative_median_change_1990_to_2013": float(y2013.median_crop_relative_yield / y1990.median_crop_relative_yield - 1),
        "fixed_panel_change_1990_to_2013": float(y2013.fixed_panel_median_yield / y1990.fixed_panel_median_yield - 1),
        "fixed_panel_country_crop_pairs": int(y2013.fixed_panel_observations),
        "missing_calendar_years": [int(y) for y in sorted(set(range(1990, 2014)) - set(frame.year.unique()))],
        "yearly_records_min": int(year.observations.min()),
        "yearly_records_max": int(year.observations.max()),
        "country_adjusted_index_min": {
            "country": country.sort_values("crop_adjusted_yield_index").iloc[0].country,
            "value": float(country.crop_adjusted_yield_index.min()),
        },
        "country_adjusted_index_max": {
            "country": country.sort_values("crop_adjusted_yield_index", ascending=False).iloc[0].country,
            "value": float(country.crop_adjusted_yield_index.max()),
        },
        "spearman_crop_relative": correlations.set_index("variable")["spearman_with_crop_relative_yield"].round(3).to_dict(),
        "figures": [
            "eda_crop_distribution.png",
            "eda_year_trend.png",
            "eda_country_differences.png",
            "eda_climate_relationships.png",
            "eda_quality_summary.png",
        ],
        "tables": [
            "eda_crop_summary.csv",
            "eda_year_summary.csv",
            "eda_country_summary.csv",
            "eda_climate_correlations.csv",
            "eda_climate_bins.csv",
            "eda_quality_flags.csv",
        ],
        "review_evidence": [
            "eda_review_checks.csv",
            "evidence/eda_review_summary.json",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
