"""Day 3 country-profile clustering for member B (cluster_v1).

Only split=train records from the frozen modeling labels are used to build
country profiles, fit StandardScaler, compare K-Means K=2..6 and fit PCA.
Validation and test periods are used afterward only for descriptive stability
checks. The held-out country Sudan is never assigned to a cluster.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from data_access import (
    CLEAN_DATA_PATH,
    MODELING_LABELS_PATH,
    PROJECT_ROOT,
    read_clean_data,
    read_modeling_labels,
)


FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"

ASSIGNMENTS_PATH = TABLE_DIR / "cluster_assignments.csv"
PROFILE_PATH = TABLE_DIR / "cluster_profile.csv"
SELECTION_PATH = TABLE_DIR / "cluster_k_selection.csv"
STABILITY_PATH = TABLE_DIR / "cluster_stability.csv"
LOADINGS_PATH = TABLE_DIR / "cluster_pca_loadings.csv"
MANIFEST_PATH = EVIDENCE_DIR / "cluster_manifest.json"

VERSION = "cluster_v1"
SEED = 42
K_VALUES = list(range(2, 7))
FINAL_K = 4
TRAIN_YEARS = {
    "train": (1990, 2008, 10_193, 100, 10, 18),
    "validation": (2009, 2011, 1_752, 100, 10, 3),
    "test": (2012, 2013, 1_185, 101, 10, 2),
}

FEATURE_MAP = {
    "yield_mean_hg_per_ha": "单产均值",
    "rainfall_mean_mm_per_year": "降雨均值",
    "pesticides_mean_log1p": "农药 log1p 均值",
    "avg_temp_mean": "平均气温",
}
FEATURES = list(FEATURE_MAP)

# Model labels are 0-based; reported cluster_id is 1-based.
CLUSTER_NAMES = {
    0: "高温多雨·中产组",
    1: "冷凉集约·高单产组",
    2: "少药偏暖·低产组",
    3: "偏冷高投入·中产组",
}
CLUSTER_COLORS = {
    1: "#2563EB",
    2: "#0D9488",
    3: "#D97706",
    4: "#7C3AED",
}
CLUSTER_MEANINGS = {
    1: "高温、多雨且单产中等，稳产管理需关注水热条件和农艺适配。",
    2: "冷凉、高投入且单产显著较高，是稳产对照群体，同时应关注投入与环境成本。",
    3: "农药使用低、气温偏暖且单产偏低，训练期低产比例最高，是稳产支持的优先群体。",
    4: "气温偏冷、农药使用偏高且单产中等，宜关注投入效率与稳产，不能据此推断增药效果。",
}

BG = "#F5F7FA"
WHITE = "#FFFFFF"
TEXT = "#172B4D"
NAVY = "#102A43"
MUTED = "#5F6F86"
GRID = "#DDE4EC"
PANEL_BORDER = "#D9E2EC"
BLUE = "#2563EB"
TEAL = "#0D9488"
ORANGE = "#D97706"
PURPLE = "#7C3AED"
PINK = "#DB2777"

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_and_validate_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clean = read_clean_data().sort_values(["country", "crop", "year"]).reset_index(drop=True)
    labels = read_modeling_labels().sort_values(["country", "crop", "year"]).reset_index(drop=True)
    if len(clean) != 13_130 or len(labels) != 13_130:
        raise ValueError("Clean data and labels must each contain 13,130 rows.")
    if labels.duplicated(["country", "crop", "year"]).any():
        raise ValueError("Duplicate modeling keys.")
    if labels.isna().any().any():
        raise ValueError("Frozen labels contain missing values.")
    joined = clean.merge(
        labels[
            [
                "country",
                "crop",
                "year",
                "yield_hg_per_ha",
                "threshold_hg_per_ha",
                "split",
                "low_yield_risk",
            ]
        ],
        on=["country", "crop", "year"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_label"),
    )
    if joined["split"].isna().any():
        raise ValueError("Some clean rows did not match frozen labels.")
    if not np.array_equal(
        joined["yield_hg_per_ha"].to_numpy(), joined["yield_hg_per_ha_label"].to_numpy()
    ):
        raise ValueError("Yield differs between clean data and label table.")
    joined = joined.drop(columns="yield_hg_per_ha_label")
    expected_label = (
        joined["yield_hg_per_ha"] <= joined["threshold_hg_per_ha"]
    ).astype(int)
    if not np.array_equal(expected_label.to_numpy(), joined["low_yield_risk"].to_numpy()):
        raise ValueError("Low-yield labels do not reproduce from frozen thresholds.")

    for split, (year_min, year_max, rows, countries, crops, years) in TRAIN_YEARS.items():
        part = joined[joined.split.eq(split)]
        observed = (
            len(part),
            part["country"].nunique(),
            part["crop"].nunique(),
            part["year"].nunique(),
        )
        if observed != (rows, countries, crops, years):
            raise ValueError(f"Unexpected {split} dimensions: {observed}")
        if part["year"].min() != year_min or part["year"].max() != year_max:
            raise ValueError(f"Unexpected {split} year boundaries.")
    return clean, labels, joined


def build_country_profiles(records: pd.DataFrame) -> pd.DataFrame:
    """Collapse records to country-year, then equally average observed years.

    Yield is first averaged over the crops observed in a country-year. The
    macro variables rainfall, pesticides and temperature are constant across
    crops within a country-year and enter once. log1p pesticides is averaged
    over country-years; the profile retains that model-scale value and also
    reports expm1(mean log1p) as a back-transformed typical total.
    """
    country_year = (
        records.groupby(["country", "year"], as_index=False)
        .agg(
            yield_hg_per_ha=("yield_hg_per_ha", "mean"),
            rainfall_mm_per_year=("rainfall_mm_per_year", "first"),
            pesticides_tonnes=("pesticides_tonnes", "first"),
            avg_temp=("avg_temp", "first"),
            crops_in_year=("crop", "nunique"),
        )
        .sort_values(["country", "year"])
    )
    country_year["pesticides_log1p"] = np.log1p(country_year["pesticides_tonnes"])
    record_counts = records.groupby("country").size().rename("training_records")
    crop_counts = records.groupby("country")["crop"].nunique().rename("training_crops")
    profile = (
        country_year.groupby("country", as_index=False)
        .agg(
            country_years=("year", "nunique"),
            yield_mean_hg_per_ha=("yield_hg_per_ha", "mean"),
            rainfall_mean_mm_per_year=("rainfall_mm_per_year", "mean"),
            pesticides_mean_log1p=("pesticides_log1p", "mean"),
            avg_temp_mean=("avg_temp", "mean"),
            mean_crops_per_year=("crops_in_year", "mean"),
        )
        .merge(record_counts, on="country", how="left", validate="one_to_one")
        .merge(crop_counts, on="country", how="left", validate="one_to_one")
        .sort_values("country")
        .reset_index(drop=True)
    )
    profile["pesticides_typical_tonnes"] = np.expm1(profile["pesticides_mean_log1p"])
    return profile


@lru_cache(maxsize=128)
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size=size)


def txt(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    size: int,
    fill: str = TEXT,
    bold: bool = False,
    anchor: str = "la",
) -> None:
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor=anchor)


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


def save_png(image: Image.Image, filename: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    image.save(FIGURE_DIR / filename, format="PNG", optimize=True, dpi=(180, 180))


def draw_k_selection(selection: pd.DataFrame) -> None:
    width, height = 1800, 1040
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    chosen = selection.loc[selection["k"].eq(FINAL_K)].iloc[0]
    header(
        draw,
        1,
        "K=4 同时取得最高轮廓系数与肘部拐点",
        "100 个训练期可见国家 · 4 维标准化画像 · K-Means 固定 random_state=42、n_init=50",
    )
    panel(draw, (60, 186, 1740, 888))
    left, right, top, bottom = 160, 1660, 258, 764
    ks = selection["k"].to_numpy()
    x_of = lambda k: left + (k - 2) / 4 * (right - left)
    inertia_min, inertia_max = 100.0, 290.0
    sil_min, sil_max = 0.28, 0.35
    y_left = lambda value: bottom - (value - inertia_min) / (inertia_max - inertia_min) * (bottom - top)
    y_right = lambda value: bottom - (value - sil_min) / (sil_max - sil_min) * (bottom - top)

    chosen_x = x_of(FINAL_K)
    draw.rounded_rectangle((chosen_x - 78, top - 12, chosen_x + 78, bottom), radius=18, fill="#EEF4FF")
    txt(draw, (chosen_x, top - 35), "选定 K=4", 23, BLUE, True, "ma")
    for tick in [100, 125, 150, 175, 200, 225, 250, 275]:
        y = y_left(tick)
        draw.line((left, y, right, y), fill=GRID, width=2)
        txt(draw, (left - 17, y), str(tick), 21, MUTED, False, "rm")
    for tick in [0.28, 0.30, 0.32, 0.34]:
        y = y_right(tick)
        txt(draw, (right + 17, y), f"{tick:.2f}", 21, ORANGE, True, "lm")
    txt(draw, (left, 210), "簇内平方和 Inertia（左轴，越低越紧凑）", 23, BLUE, True)
    txt(draw, (right, 210), "平均轮廓系数（右轴，越高越好）", 23, ORANGE, True, "ra")

    inertia_points = [(x_of(int(r.k)), y_left(float(r.inertia))) for r in selection.itertuples(index=False)]
    silhouette_points = [(x_of(int(r.k)), y_right(float(r.silhouette_score))) for r in selection.itertuples(index=False)]
    draw.line(inertia_points, fill=BLUE, width=5, joint="curve")
    draw.line(silhouette_points, fill=ORANGE, width=5, joint="curve")
    for row in selection.itertuples(index=False):
        x = x_of(int(row.k))
        yi, ys = y_left(float(row.inertia)), y_right(float(row.silhouette_score))
        draw.ellipse((x - 8, yi - 8, x + 8, yi + 8), fill=BLUE, outline=WHITE, width=3)
        draw.ellipse((x - 8, ys - 8, x + 8, ys + 8), fill=ORANGE, outline=WHITE, width=3)
        txt(draw, (x, yi - 18), f"{row.inertia:.1f}", 21, BLUE, True, "mb")
        txt(draw, (x, ys - 18), f"{row.silhouette_score:.3f}", 21, ORANGE, True, "mb")
        txt(draw, (x, bottom + 23), f"K={int(row.k)}", 23, BLUE if int(row.k) == FINAL_K else MUTED, int(row.k) == FINAL_K, "ma")
    footer(
        draw,
        width,
        height,
        "轮廓系数在 K=4 达到最高 0.339；Inertia 从 K=3 到 K=4 下降 48.5，随后仅下降 20.9，肘部与轮廓结论一致。",
    )
    save_png(image, "cluster_k_selection.png")


def draw_pca(
    assignments: pd.DataFrame,
    profile: pd.DataFrame,
    loadings: pd.DataFrame,
    explained: np.ndarray,
) -> None:
    width, height = 2000, 1120
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        2,
        "PCA 前两主成分保留 72.7% 的国家画像差异",
        "左：100 个训练期可见国家的二维投影，点为 PCA 坐标、菱形为簇中心 · 右：PC1/PC2 载荷 · PCA 仅用于展示",
    )
    panel(draw, (60, 186, 1380, 1000))
    panel(draw, (1410, 186, 1940, 1000))

    left, right, top, bottom = 130, 1320, 264, 886
    xmin, xmax, ymin, ymax = -4.0, 4.0, -3.0, 4.0
    x_of = lambda value: left + (value - xmin) / (xmax - xmin) * (right - left)
    y_of = lambda value: bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
    for tick in [-4, -2, 0, 2, 4]:
        x = x_of(tick)
        draw.line((x, top, x, bottom), fill=GRID if tick else "#94A3B8", width=2 if tick else 3)
        txt(draw, (x, bottom + 17), str(tick), 21, MUTED, False, "ma")
    for tick in [-3, -2, -1, 0, 1, 2, 3, 4]:
        y = y_of(tick)
        draw.line((left, y, right, y), fill=GRID if tick else "#94A3B8", width=2 if tick else 3)
        txt(draw, (left - 14, y), str(tick), 21, MUTED, False, "rm")
    txt(draw, ((left + right) / 2, bottom + 54), f"PC1（解释方差 {explained[0]:.1%}）", 24, TEXT, True, "ma")
    txt(draw, (105, 220), "PC2（解释方差 30.3%）", 23, TEXT, True)

    # Draw points on RGBA overlay for mild overlap transparency.
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    dots = ImageDraw.Draw(overlay)
    for row in assignments.itertuples(index=False):
        x, y = x_of(float(row.pca_component_1)), y_of(float(row.pca_component_2))
        color = CLUSTER_COLORS[int(row.cluster_id)]
        rgb = tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))
        r = 8
        dots.ellipse((x - r, y - r, x + r, y + r), fill=rgb + (185,), outline=(255, 255, 255, 230), width=2)
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Mark only centroids on the projection; the legend maps IDs to names and
    # the full country-to-cluster lookup is kept in cluster_assignments.csv.
    for cluster_id in [1, 2, 3, 4]:
        group = assignments[assignments.cluster_id.eq(cluster_id)].copy()
        color = CLUSTER_COLORS[cluster_id]
        cx, cy = x_of(float(group.pca_component_1.mean())), y_of(float(group.pca_component_2.mean()))
        offsets = {1: (24, -24), 2: (-26, -30), 3: (28, -20), 4: (24, 28)}
        dx, dy = offsets[cluster_id]
        label = f"簇 {cluster_id}"
        label_width = int(draw.textbbox((0, 0), label, font=font(21, True))[2]) + 22
        lx, ly = cx + dx, cy + dy
        draw.rounded_rectangle((lx - 4, ly - 18, lx + label_width, ly + 20), radius=13, fill=WHITE, outline=color, width=2)
        txt(draw, (lx + 8, ly + 1), label, 21, color, True, "lm")
        # Diamond marks the cluster centroid in the four-dimensional space.
        s = 12
        draw.polygon([(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)], fill=NAVY, outline=WHITE)

    # Explained variance and legend.
    ly = 936
    for i, cluster_id in enumerate([1, 2, 3, 4]):
        x = 102 + (i % 2) * 630
        y = ly + (i // 2) * 34
        draw.rounded_rectangle((x, y - 9, x + 26, y + 9), radius=8, fill=CLUSTER_COLORS[cluster_id])
        txt(draw, (x + 36, y), f"{cluster_id}  {CLUSTER_NAMES[cluster_id - 1]}（{int(assignments.cluster_id.eq(cluster_id).sum())} 国）", 21, TEXT, False, "lm")

    # Right panel: loadings for PC1 and PC2.
    txt(draw, (1440, 218), "PC1 / PC2 载荷", 28, TEXT, True)
    txt(draw, (1440, 259), f"PC1 {explained[0]:.1%} · PC2 {explained[1]:.1%}", 22, MUTED)
    txt(draw, (1440, 304), "蓝色 = PC1", 21, BLUE, True)
    txt(draw, (1580, 304), "橙色 = PC2", 21, ORANGE, True)
    bar_left, bar_right, zero = 1460, 1888, 1684
    scale = 220.0
    row_y = [384, 510, 636, 762]
    for cy, row in zip(row_y, loadings.itertuples(index=False)):
        txt(draw, (1440, cy), str(row.label), 23, TEXT, True)
        for value_key, color, dy in [("pc1", BLUE, -22), ("pc2", ORANGE, 8)]:
            value = float(getattr(row, value_key))
            x_end = zero + value * scale
            draw.rounded_rectangle((min(zero, x_end), cy + 26 + dy, max(zero, x_end), cy + 48 + dy), radius=8, fill=color)
            txt(draw, (x_end + (10 if value >= 0 else -10), cy + 37 + dy), f"{value:+.2f}", 19, color, True, "lm" if value >= 0 else "rm")
    draw.line((zero, 350, zero, 822), fill="#94A3B8", width=2)
    txt(draw, (zero, 836), "0", 20, MUTED, False, "ma")
    txt(draw, (1440, 878), "PC1：高单产/低气温与高温/少药方向形成对比", 21, MUTED)
    txt(draw, (1440, 914), "PC2：主要区分多雨高温与少雨偏冷国家", 21, MUTED)
    footer(
        draw,
        width,
        height,
        "PCA 拟合于同一训练期标准化画像，只用于二维展示，不参加 K-Means；载荷绝对值越大，表示该特征对主成分贡献越强。",
    )
    save_png(image, "cluster_pca.png")


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    return tuple(int(value[i : i + 2], 16) for i in (1, 3, 5))


def _mix(a: str, b: str, ratio: float) -> str:
    ar, ag, ab = _hex_to_rgb(a)
    br, bg, bb = _hex_to_rgb(b)
    return "#%02X%02X%02X" % (
        int(round(ar + (br - ar) * ratio)),
        int(round(ag + (bg - ag) * ratio)),
        int(round(ab + (bb - ab) * ratio)),
    )


def draw_profiles(profile: pd.DataFrame) -> None:
    width, height = 1900, 1080
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        3,
        "四类国家画像呈现清晰且互补的标准化特征轮廓",
        "热力格为簇中心相对 100 国训练期画像的 z 分数；括号内为还原到原始口径的簇中心均值",
    )
    panel(draw, (60, 186, 1840, 970))
    z_columns = [
        "z_yield_mean_hg_per_ha",
        "z_rainfall_mean_mm_per_year",
        "z_pesticides_mean_log1p",
        "z_avg_temp_mean",
    ]
    labels = list(FEATURE_MAP.values())
    grid_left, grid_top = 560, 300
    cell_w, cell_h, gap = 300, 132, 10
    for col, label in enumerate(labels):
        txt(draw, (grid_left + col * (cell_w + gap) + cell_w / 2, 238), label, 25, TEXT, True, "ma")
    txt(draw, (91, 238), "国家群体", 25, TEXT, True)

    for row_index, row in enumerate(profile.itertuples(index=False)):
        y = grid_top + row_index * (cell_h + gap)
        color = CLUSTER_COLORS[int(row.cluster_id)]
        draw.rounded_rectangle((86, y + 25, 98, y + cell_h - 25), radius=5, fill=color)
        txt(draw, (116, y + 39), f"{int(row.cluster_id)}  {row.cluster_name}", 26, TEXT, True)
        txt(draw, (116, y + 79), f"{int(row.n_countries)} 国 · {row.share_of_countries_pct:.0f}%", 22, MUTED)
        raw_values = [
            f"{row.yield_mean_hg_per_ha / 10000:.1f} 万",
            f"{row.rainfall_mean_mm_per_year:.0f} mm",
            f"{row.pesticides_typical_tonnes:,.0f} t",
            f"{row.avg_temp_mean:.1f}",
        ]
        for col, z_column in enumerate(z_columns):
            z = float(getattr(row, z_column))
            intensity = min(abs(z) / 2.3, 1.0)
            fill = _mix(WHITE, BLUE if z >= 0 else ORANGE, intensity)
            x = grid_left + col * (cell_w + gap)
            draw.rounded_rectangle((x, y, x + cell_w, y + cell_h), radius=18, fill=fill)
            text_color = WHITE if intensity > 0.46 else TEXT
            txt(draw, (x + cell_w / 2, y + 46), f"{z:+.2f}", 34, text_color, True, "mm")
            txt(draw, (x + cell_w / 2, y + 88), raw_values[col], 23, text_color, False, "mm")

    # Diverging color key.
    key_left, key_top, key_w, key_h = 650, 900, 360, 18
    for i in range(key_w):
        ratio = i / (key_w - 1)
        if ratio < 0.5:
            color = _mix(ORANGE, WHITE, ratio * 2)
        else:
            color = _mix(WHITE, BLUE, (ratio - 0.5) * 2)
        draw.line((key_left + i, key_top, key_left + i, key_top + key_h), fill=color)
    txt(draw, (key_left, key_top + 34), "−2.3", 20, ORANGE, True, "la")
    txt(draw, (key_left + key_w / 2, key_top + 34), "0", 20, MUTED, True, "ma")
    txt(draw, (key_left + key_w, key_top + 34), "+2.3", 20, BLUE, True, "ra")
    txt(draw, (1040, 909), "z < 0：低于 100 国训练期均值；z > 0：高于均值（单位为训练期标准差）", 22, MUTED)
    footer(
        draw,
        width,
        height,
        "画像只用训练期记录：单产按国家—年份内作物均值后再按年等权；降雨、平均气温为年值均值；农药为 log1p 后均值，图中 t 为反变换典型总量。",
    )
    save_png(image, "cluster_profiles.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    _, _, joined = load_and_validate_inputs()
    train = joined[joined["split"].eq("train")].copy()
    profile = build_country_profiles(train)
    if len(profile) != 100:
        raise ValueError(f"Expected 100 training-supported countries, got {len(profile)}.")
    X = profile[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    selection_rows = []
    fitted = {}
    for k in K_VALUES:
        model = KMeans(
            n_clusters=k,
            n_init=50,
            random_state=SEED,
            max_iter=500,
            tol=1e-6,
            algorithm="lloyd",
        ).fit(Z)
        fitted[k] = model
        labels = model.labels_
        selection_rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette_score": float(silhouette_score(Z, labels)),
                "iterations": int(model.n_iter_),
                "cluster_sizes": ";".join(str(int(x)) for x in np.bincount(labels, minlength=k)),
            }
        )
    selection = pd.DataFrame(selection_rows)
    selection["inertia_drop_from_previous"] = selection["inertia"].diff()
    selection["silhouette_rank"] = selection["silhouette_score"].rank(method="min", ascending=False).astype(int)
    best_k = int(selection.loc[selection.silhouette_score.idxmax(), "k"])
    if best_k != FINAL_K:
        raise ValueError(f"Silhouette selected K={best_k}, configured final K={FINAL_K}.")
    selection["selected"] = selection["k"].eq(FINAL_K)
    selection.to_csv(SELECTION_PATH, index=False, encoding="utf-8")

    final_model = fitted[FINAL_K]
    labels_raw = final_model.labels_
    silhouette_values = silhouette_samples(Z, labels_raw)
    pca_model = PCA(n_components=4, random_state=SEED).fit(Z)
    pca_coordinates = pca_model.transform(Z)
    explained = pca_model.explained_variance_ratio_
    loadings = pd.DataFrame(pca_model.components_.T, columns=["pc1", "pc2", "pc3", "pc4"])
    loadings.insert(0, "feature", FEATURES)
    loadings.insert(1, "label", [FEATURE_MAP[x] for x in FEATURES])
    loadings.to_csv(LOADINGS_PATH, index=False, encoding="utf-8")

    assignments = profile.copy()
    assignments["model_label"] = labels_raw
    assignments["cluster_id"] = labels_raw + 1
    assignments["cluster_name"] = [CLUSTER_NAMES[int(x)] for x in labels_raw]
    assignments["silhouette"] = silhouette_values
    assignments["pca_component_1"] = pca_coordinates[:, 0]
    assignments["pca_component_2"] = pca_coordinates[:, 1]
    for index, feature in enumerate(FEATURES):
        assignments[f"z_{feature}"] = Z[:, index]
    training_risk = train.groupby("country")["low_yield_risk"].mean().rename("training_low_yield_risk_rate")
    assignments = assignments.merge(training_risk, on="country", how="left", validate="one_to_one")
    assignments["training_low_yield_risk_pct"] = assignments["training_low_yield_risk_rate"] * 100
    assignments = assignments.sort_values(["cluster_id", "pca_component_1", "country"]).reset_index(drop=True)
    assignments.to_csv(ASSIGNMENTS_PATH, index=False, encoding="utf-8")

    training_with_cluster = train.merge(
        assignments[["country", "cluster_id"]], on="country", how="left", validate="many_to_one"
    )
    risk_by_cluster = (
        training_with_cluster.groupby("cluster_id")["low_yield_risk"].mean() * 100
    )
    profile_rows = []
    for cluster_id in [1, 2, 3, 4]:
        group = assignments[assignments.cluster_id.eq(cluster_id)]
        model_label = cluster_id - 1
        z_center = final_model.cluster_centers_[model_label]
        original_center = scaler.inverse_transform(final_model.cluster_centers_)[model_label]
        countries = "; ".join(sorted(group["country"].tolist()))
        profile_rows.append(
            {
                "cluster_id": cluster_id,
                "model_label": model_label,
                "cluster_name": CLUSTER_NAMES[model_label],
                "n_countries": len(group),
                "share_of_countries_pct": len(group) / len(assignments) * 100,
                "yield_mean_hg_per_ha": float(original_center[0]),
                "rainfall_mean_mm_per_year": float(original_center[1]),
                "pesticides_mean_log1p": float(original_center[2]),
                "pesticides_typical_tonnes": float(np.expm1(original_center[2])),
                "avg_temp_mean": float(original_center[3]),
                "z_yield_mean_hg_per_ha": float(z_center[0]),
                "z_rainfall_mean_mm_per_year": float(z_center[1]),
                "z_pesticides_mean_log1p": float(z_center[2]),
                "z_avg_temp_mean": float(z_center[3]),
                "mean_silhouette": float(group["silhouette"].mean()),
                "training_low_yield_risk_rate_pct": float(risk_by_cluster.loc[cluster_id]),
                "median_training_records_per_country": float(group["training_records"].median()),
                "key_features": (
                    f"单产 z={z_center[0]:+.2f}；降雨 z={z_center[1]:+.2f}；"
                    f"农药log1p z={z_center[2]:+.2f}；气温 z={z_center[3]:+.2f}"
                ),
                "application_meaning": CLUSTER_MEANINGS[cluster_id],
                "countries": countries,
            }
        )
    profile_table = pd.DataFrame(profile_rows)
    profile_table.to_csv(PROFILE_PATH, index=False, encoding="utf-8")

    # Post-hoc descriptive stability only: no refitting, no held-out country assignment.
    train_lookup = assignments.set_index("country")["cluster_id"]
    stability = assignments[["country", "cluster_id", "cluster_name"]].rename(
        columns={"cluster_id": "train_cluster_id", "cluster_name": "train_cluster_name"}
    )
    stability_summary = {}
    for split in ["validation", "test"]:
        records = joined[joined["split"].eq(split)].copy()
        period_profile = build_country_profiles(records)
        supported = period_profile[period_profile["country"].isin(train_lookup.index)].copy()
        unsupported = sorted(set(period_profile["country"]) - set(train_lookup.index))
        Z_period = scaler.transform(supported[FEATURES].to_numpy(dtype=float))
        predicted = final_model.predict(Z_period) + 1
        supported[f"{split}_cluster_id"] = predicted
        supported[f"{split}_cluster_name"] = [CLUSTER_NAMES[int(x) - 1] for x in predicted]
        supported[f"{split}_train_cluster_id"] = supported["country"].map(train_lookup)
        supported[f"{split}_changed_vs_train"] = supported[f"{split}_cluster_id"].ne(supported[f"{split}_train_cluster_id"])
        expected = supported[f"{split}_train_cluster_id"].to_numpy()
        agreement = float(np.mean(predicted == expected))
        ari = float(adjusted_rand_score(expected, predicted))
        stability_summary[split] = {
            "countries_assigned": int(len(supported)),
            "unsupported_countries": unsupported,
            "agreement_with_training_cluster": agreement,
            "adjusted_rand_index_vs_training": ari,
            "changed_country_count": int(np.sum(predicted != expected)),
            "cluster_counts": {str(i): int(np.sum(predicted == i)) for i in [1, 2, 3, 4]},
        }
        stability = stability.merge(
            supported[["country", f"{split}_cluster_id", f"{split}_cluster_name", f"{split}_changed_vs_train"]],
            on="country",
            how="outer",
        )
        stability[f"{split}_changed_vs_train"] = stability[f"{split}_changed_vs_train"].astype("boolean")
    for column in ["train_cluster_id", "validation_cluster_id", "test_cluster_id"]:
        stability[column] = stability[column].astype("Int64")
    for column in ["validation_changed_vs_train", "test_changed_vs_train"]:
        stability[column] = stability[column].astype("boolean")
    stability = stability.sort_values(["train_cluster_id", "country"], na_position="last").reset_index(drop=True)
    stability.to_csv(STABILITY_PATH, index=False, encoding="utf-8")

    draw_k_selection(selection)
    draw_pca(assignments, profile_table, loadings, explained)
    draw_profiles(profile_table)

    manifest = {
        "cluster_version": VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "owner": "成员 B",
        "algorithm": "K-Means (Lloyd), n_init=50, max_iter=500, tol=1e-6",
        "random_state": SEED,
        "input_clean_file": "data/processed/crop_yield_clean.csv",
        "input_clean_sha256": sha256_file(CLEAN_DATA_PATH),
        "input_labels_file": "data/processed/modeling_labels_v1.csv",
        "input_labels_sha256": sha256_file(MODELING_LABELS_PATH),
        "fit_scope": {
            "split": "train",
            "years": [1990, 2008],
            "distinct_recorded_years": 18,
            "training_records": 10_193,
            "training_countries": 100,
            "test_only_unassigned": ["Sudan"],
            "validation_or_test_used_for_fit": False,
        },
        "profile_definition": {
            "unit": "country, equal weight per observed training year",
            "yield_mean_hg_per_ha": "mean yield across crops within each country-year, then mean over country-years",
            "rainfall_mean_mm_per_year": "mean rainfall across observed country-years",
            "pesticides_mean_log1p": "mean of log1p(pesticides_tonnes) across country-years; expm1 used only for display",
            "avg_temp_mean": "mean avg_temp across observed country-years; original unit unverified",
        },
        "standardization": {
            "method": "StandardScaler fitted on 100 training country profiles only",
            "feature_order": FEATURES,
            "mean": [float(x) for x in scaler.mean_],
            "scale_population_std": [float(x) for x in scaler.scale_],
        },
        "selection": selection.to_dict(orient="records"),
        "selected_k": FINAL_K,
        "selection_reason": "K=4 has highest mean silhouette (0.3387); inertia elbow also occurs at K=4.",
        "pca": {
            "fit_scope": "same 100 training profiles and standardized matrix used for clustering; display only",
            "explained_variance_ratio": [float(x) for x in explained],
            "first_two_cumulative": float(np.sum(explained[:2])),
            "loadings_feature_order": FEATURES,
            "components": pca_model.components_.tolist(),
        },
        "outputs": {
            "assignments": "reports/tables/cluster_assignments.csv",
            "profile": "reports/tables/cluster_profile.csv",
            "k_selection": "reports/tables/cluster_k_selection.csv",
            "stability": "reports/tables/cluster_stability.csv",
            "pca_loadings": "reports/tables/cluster_pca_loadings.csv",
            "figures": ["cluster_k_selection.png", "cluster_pca.png", "cluster_profiles.png"],
        },
        "stability_posthoc_only": stability_summary,
        "validation": {
            "labels_13130_rows_0_missing_0_duplicates": True,
            "labels_reproduce_from_frozen_thresholds": True,
            "only_train_used_for_scaler_kmeans_k_selection_pca": True,
            "assignments_unique_countries_100": bool(assignments["country"].is_unique and len(assignments) == 100),
            "cluster_sizes": {str(k): int(assignments.cluster_id.eq(k).sum()) for k in [1, 2, 3, 4]},
            "profile_counts_sum_to_100": bool(profile_table.n_countries.sum() == 100),
            "selected_k_is_max_silhouette": bool(best_k == FINAL_K),
            "pca_first_two_exceed_70_percent": bool(np.sum(explained[:2]) > 0.70),
            "sudan_not_assigned": bool("Sudan" not in assignments.country.tolist()),
        },
    }
    manifest["deterministic_assignments_sha256"] = sha256_json(
        assignments[["country", "cluster_id"]].sort_values("country").to_dict(orient="records")
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "version": VERSION,
                "sklearn": sklearn.__version__,
                "training_countries": len(profile),
                "selection": selection[["k", "inertia", "silhouette_score"]].round(4).to_dict(orient="records"),
                "selected_k": FINAL_K,
                "cluster_sizes": manifest["validation"]["cluster_sizes"],
                "pca_explained": [round(float(x), 4) for x in explained],
                "pca_first_two": round(float(np.sum(explained[:2])), 4),
                "stability": stability_summary,
                "outputs": [str(ASSIGNMENTS_PATH.name), str(PROFILE_PATH.name), "cluster_k_selection.png", "cluster_pca.png", "cluster_profiles.png"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
