"""Day 4 association-rule mining for member B (association_v1).

All thresholds, transactions, frequent itemsets, rule metrics, redundancy
checks and selection use split=train only. Validation and test records are not
read for any association calculation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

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

RULES_PATH = TABLE_DIR / "association_rules.csv"
CANDIDATES_PATH = TABLE_DIR / "association_candidates.csv"
ITEMSETS_PATH = TABLE_DIR / "association_frequent_itemsets.csv"
THRESHOLDS_PATH = TABLE_DIR / "association_thresholds.csv"
YIELD_THRESHOLDS_PATH = TABLE_DIR / "association_yield_thresholds.csv"
MANIFEST_PATH = EVIDENCE_DIR / "association_manifest.json"

VERSION = "association_v1"
ALGORITHM = "Apriori (pure Python level-wise candidate generation)"
MIN_SUPPORT = 0.03
QUANTILES = (1 / 3, 2 / 3)
MAX_RULES = 15
FINAL_K = 4  # Frozen day-3 clustering is not re-opened here.

ENV_SPECS = [
    {
        "variable": "rainfall_mm_per_year",
        "prefix": "R",
        "name": "降雨",
        "unit": "mm/year",
    },
    {
        "variable": "pesticides_tonnes",
        "prefix": "P",
        "name": "农药",
        "unit": "tonnes",
    },
    {
        "variable": "avg_temp",
        "prefix": "T",
        "name": "气温",
        "unit": "原始单位待核，不标摄氏度",
    },
]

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
RED = "#C2413B"
PURPLE = "#7C3AED"

FONT_REGULAR = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rounded_rectangle(box, radius=24, fill=WHITE, outline=PANEL_BORDER, width=2)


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


def load_training_only() -> tuple[pd.DataFrame, dict[str, object]]:
    clean = read_clean_data()
    labels = read_modeling_labels()
    if len(clean) != 13_130 or len(labels) != 13_130:
        raise ValueError("Frozen inputs must each contain 13,130 rows.")
    if labels.duplicated(["country", "crop", "year"]).any() or labels.isna().any().any():
        raise ValueError("Frozen labels contain duplicates or missing values.")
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
        raise ValueError("Clean rows did not map one-to-one to frozen labels.")
    if not np.array_equal(
        joined["yield_hg_per_ha"].to_numpy(),
        joined["yield_hg_per_ha_label"].to_numpy(),
    ):
        raise ValueError("Yield differs between clean data and frozen labels.")
    joined = joined.drop(columns="yield_hg_per_ha_label")
    expected_low = (joined["yield_hg_per_ha"] <= joined["threshold_hg_per_ha"]).astype(int)
    if not np.array_equal(expected_low.to_numpy(), joined["low_yield_risk"].to_numpy()):
        raise ValueError("Frozen low-yield labels do not reproduce from thresholds.")

    # Hard boundary: discard every held-out row before thresholds or items.
    train = joined[joined["split"].eq("train")].copy().reset_index(drop=True)
    if len(train) != 10_193 or train["country"].nunique() != 100 or train["crop"].nunique() != 10:
        raise ValueError("Unexpected training dimensions.")
    if train["year"].min() != 1990 or train["year"].max() != 2008 or train["year"].nunique() != 18:
        raise ValueError("Unexpected training time range.")
    audit = {
        "train_records": int(len(train)),
        "train_countries": int(train["country"].nunique()),
        "train_crops": int(train["crop"].nunique()),
        "train_years": [int(train.year.min()), int(train.year.max())],
        "train_distinct_recorded_years": int(train["year"].nunique()),
        "held_out_records_discarded_before_thresholds": int(len(joined) - len(train)),
    }
    return train, audit


def build_discretization(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold_rows = []
    for spec in ENV_SPECS:
        low = float(train[spec["variable"]].quantile(QUANTILES[0]))
        high = float(train[spec["variable"]].quantile(QUANTILES[1]))
        low_count = int(train[spec["variable"]].le(low).sum())
        high_count = int(train[spec["variable"]].gt(high).sum())
        mid_count = int(len(train) - low_count - high_count)
        threshold_rows.append(
            {
                "variable": spec["variable"],
                "item_prefix": spec["prefix"],
                "field_name": spec["name"],
                "unit": spec["unit"],
                "lower_quantile": QUANTILES[0],
                "upper_quantile": QUANTILES[1],
                "lower_threshold": low,
                "upper_threshold": high,
                "low_rule": f"x <= {low}",
                "mid_rule": f"{low} < x <= {high}",
                "high_rule": f"x > {high}",
                "train_records": len(train),
                "train_count_low": low_count,
                "train_count_mid": mid_count,
                "train_count_high": high_count,
                "scope": "train only",
            }
        )
    thresholds = pd.DataFrame(threshold_rows)
    thresholds.loc[
        thresholds.variable.eq("pesticides_tonnes"), "log1p_lower_threshold"
    ] = np.log1p(
        thresholds.loc[
            thresholds.variable.eq("pesticides_tonnes"), "lower_threshold"
        ].iloc[0]
    )
    thresholds.loc[
        thresholds.variable.eq("pesticides_tonnes"), "log1p_upper_threshold"
    ] = np.log1p(
        thresholds.loc[
            thresholds.variable.eq("pesticides_tonnes"), "upper_threshold"
        ].iloc[0]
    )
    thresholds.to_csv(THRESHOLDS_PATH, index=False, encoding="utf-8")

    yield_rows = []
    for crop, group in train.groupby("crop", sort=True):
        low_values = group["threshold_hg_per_ha"].drop_duplicates()
        if len(low_values) != 1:
            raise ValueError(f"More than one frozen threshold for {crop}.")
        low = float(low_values.iloc[0])
        recomputed_q25 = float(group["yield_hg_per_ha"].quantile(0.25))
        if not np.isclose(low, recomputed_q25, rtol=0, atol=1e-12):
            raise ValueError(f"Frozen P25 differs from training recomputation for {crop}.")
        high = float(group["yield_hg_per_ha"].quantile(0.75))
        low_count = int(group["yield_hg_per_ha"].le(low).sum())
        high_count = int(group["yield_hg_per_ha"].ge(high).sum())
        if low_count != int(group["low_yield_risk"].sum()):
            raise ValueError(f"Low-yield count mismatch for {crop}.")
        yield_rows.append(
            {
                "crop": crop,
                "train_records": len(group),
                "low_quantile": 0.25,
                "low_threshold_hg_per_ha": low,
                "high_quantile": 0.75,
                "high_threshold_hg_per_ha": high,
                "train_count_low": low_count,
                "train_count_middle": int(len(group) - low_count - high_count),
                "train_count_high": high_count,
                "low_rule": "yield <= frozen training P25",
                "high_rule": "yield >= training P75",
                "scope": "train only",
            }
        )
    yield_thresholds = pd.DataFrame(yield_rows).sort_values("crop").reset_index(drop=True)
    yield_thresholds.to_csv(YIELD_THRESHOLDS_PATH, index=False, encoding="utf-8")
    return thresholds, yield_thresholds


def make_transactions(
    train: pd.DataFrame, thresholds: pd.DataFrame, yield_thresholds: pd.DataFrame
) -> tuple[list[frozenset[str]], pd.DataFrame]:
    env_values = {
        row.item_prefix: (float(row.lower_threshold), float(row.upper_threshold))
        for row in thresholds.itertuples(index=False)
    }
    yield_high = dict(
        zip(yield_thresholds.crop, yield_thresholds.high_threshold_hg_per_ha.astype(float))
    )
    rows = []
    transactions: list[frozenset[str]] = []
    for row in train.itertuples(index=False):
        # itertuples is safe for these ASCII column names.
        items: list[str] = []
        for prefix, variable in [
            ("R", "rainfall_mm_per_year"),
            ("P", "pesticides_tonnes"),
            ("T", "avg_temp"),
        ]:
            value = float(getattr(row, variable))
            low, high = env_values[prefix]
            level = "LOW" if value <= low else "HIGH" if value > high else "MID"
            items.append(f"{prefix}_{level}")
        low_yield = int(row.low_yield_risk) == 1
        high_yield = float(row.yield_hg_per_ha) >= yield_high[row.crop]
        if low_yield:
            items.append("Y_LOW")
        if high_yield:
            items.append("Y_HIGH")
        if low_yield and high_yield:
            raise ValueError("Low-yield and high-yield definitions overlap.")
        transaction = frozenset(items)
        transactions.append(transaction)
        rows.append(";".join(sorted(transaction)))
    wide = pd.DataFrame({"transaction_items": rows})
    return transactions, wide


def apriori(transactions: list[frozenset[str]], min_support: float) -> tuple[dict[frozenset[str], int], int]:
    n = len(transactions)
    min_count = math.ceil(n * min_support)
    items = sorted(set().union(*transactions))
    level_one = {frozenset([item]): sum(item in tx for tx in transactions) for item in items}
    frequent = {itemset: count for itemset, count in level_one.items() if count >= min_count}
    k = 2
    while True:
        previous = list(frequent)
        previous_set = set(previous)
        candidates: set[frozenset[str]] = set()
        for left, right in combinations(previous, 2):
            union = left | right
            if len(union) != k:
                continue
            if all(frozenset(part) in previous_set for part in combinations(union, k - 1)):
                candidates.add(union)
        newly_frequent: dict[frozenset[str], int] = {}
        for candidate in sorted(candidates, key=lambda x: tuple(sorted(x))):
            count = sum(candidate.issubset(tx) for tx in transactions)
            if count >= min_count:
                newly_frequent[candidate] = count
        if not newly_frequent:
            break
        frequent.update(newly_frequent)
        k += 1
    return frequent, min_count


def generate_yield_rules(
    frequent: dict[frozenset[str], int], n: int
) -> list[dict[str, object]]:
    rules = []
    for itemset, count in frequent.items():
        if len(itemset) < 2:
            continue
        for outcome in ["Y_LOW", "Y_HIGH"]:
            consequent = frozenset([outcome])
            if not consequent.issubset(itemset):
                continue
            antecedent = itemset - consequent
            antecedent_count = frequent[antecedent]
            consequent_count = frequent[consequent]
            support = count / n
            antecedent_support = antecedent_count / n
            consequent_support = consequent_count / n
            confidence = count / antecedent_count
            lift = confidence / consequent_support
            leverage = support - antecedent_support * consequent_support
            conviction = (
                (1 - consequent_support) / (1 - confidence)
                if confidence < 1
                else math.inf
            )
            rules.append(
                {
                    "antecedent": antecedent,
                    "antecedent_items": "+".join(sorted(antecedent)),
                    "consequent_item": outcome,
                    "outcome": "低产" if outcome == "Y_LOW" else "高产",
                    "support": support,
                    "confidence": confidence,
                    "lift": lift,
                    "leverage": leverage,
                    "conviction": conviction,
                    "antecedent_support": antecedent_support,
                    "consequent_support": consequent_support,
                    "support_count": int(count),
                    "antecedent_count": int(antecedent_count),
                    "consequent_count": int(consequent_count),
                    "antecedent_size": len(antecedent),
                }
            )
    return rules


def build_item_descriptions(thresholds: pd.DataFrame) -> dict[str, str]:
    descriptions = {
        "Y_LOW": "低产（单产≤该作物训练期P25）",
        "Y_HIGH": "高产（单产≥该作物训练期P75）",
    }
    for row in thresholds.itertuples(index=False):
        low_text = f"{row.lower_threshold:,.3f}".rstrip("0").rstrip(".")
        high_text = f"{row.upper_threshold:,.3f}".rstrip("0").rstrip(".")
        descriptions[f"{row.item_prefix}_LOW"] = f"{row.field_name}低（≤{low_text}）"
        descriptions[f"{row.item_prefix}_MID"] = f"{row.field_name}中（{low_text}–{high_text}）"
        descriptions[f"{row.item_prefix}_HIGH"] = f"{row.field_name}高（>{high_text}）"
    return descriptions


def select_rules(
    rules: list[dict[str, object]], descriptions: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, object]]:
    candidates = pd.DataFrame(rules)
    candidates["positive_lift"] = candidates["lift"].gt(1.0)
    candidates["redundant_superset"] = False
    candidates["redundancy_reason"] = ""
    positive = candidates[candidates.positive_lift].copy()
    for index, row in candidates.loc[candidates.positive_lift].iterrows():
        dominators = positive[
            positive["consequent_item"].eq(row["consequent_item"])
            & positive["antecedent"].map(lambda ant: ant < row["antecedent"])
            & positive["confidence"].ge(row["confidence"] - 1e-12)
            & positive["lift"].ge(row["lift"] - 1e-12)
        ].sort_values(["lift", "confidence", "support"], ascending=False)
        if len(dominators):
            dom = dominators.iloc[0]
            candidates.at[index, "redundant_superset"] = True
            candidates.at[index, "redundancy_reason"] = (
                f"更一般规则 {dom.antecedent_items} → {dom.consequent_item} 的置信度与提升度均不低"
            )
    candidates["eligible"] = candidates["positive_lift"] & ~candidates["redundant_superset"]
    ranked = candidates[candidates.eligible].sort_values(
        ["lift", "confidence", "support", "antecedent_items", "consequent_item"],
        ascending=[False, False, False, True, True],
    )
    selected_keys = list(
        zip(
            ranked.head(MAX_RULES)["antecedent_items"],
            ranked.head(MAX_RULES)["consequent_item"],
        )
    )
    candidates["selected_top15_by_lift"] = [
        (ant, out) in selected_keys
        for ant, out in zip(candidates["antecedent_items"], candidates["consequent_item"])
    ]
    candidates["rule_id"] = ""
    candidates["rank_by_lift"] = pd.Series([pd.NA] * len(candidates), dtype="Int64")
    candidates["rule_text"] = candidates.apply(
        lambda r: " ∧ ".join(descriptions[x] for x in r["antecedent_items"].split("+"))
        + " → "
        + descriptions[r["consequent_item"]],
        axis=1,
    )
    candidates["short_rule"] = candidates.apply(
        lambda r: " · ".join(
            descriptions[x].split("（")[0] for x in r["antecedent_items"].split("+")
        )
        + " → "
        + ("低产" if r["consequent_item"] == "Y_LOW" else "高产"),
        axis=1,
    )
    final = ranked.head(MAX_RULES).copy().reset_index(drop=True)
    final.insert(0, "rank", range(1, len(final) + 1))
    final.insert(1, "rule_id", [f"R{i:02d}" for i in range(1, len(final) + 1)])
    final["rule_text"] = final.apply(
        lambda r: " ∧ ".join(descriptions[x] for x in r["antecedent_items"].split("+"))
        + " → "
        + descriptions[r["consequent_item"]],
        axis=1,
    )
    final["short_rule"] = final.apply(
        lambda r: " · ".join(
            descriptions[x].split("（")[0] for x in r["antecedent_items"].split("+")
        )
        + " → "
        + ("低产" if r["consequent_item"] == "Y_LOW" else "高产"),
        axis=1,
    )
    for i, (ant, out) in enumerate(selected_keys, start=1):
        mask = candidates["antecedent_items"].eq(ant) & candidates["consequent_item"].eq(out)
        candidates.loc[mask, "rule_id"] = f"R{i:02d}"
        candidates.loc[mask, "rank_by_lift"] = i
    summary = {
        "total_yield_consequent_rules": int(len(candidates)),
        "positive_lift_rules": int(candidates.positive_lift.sum()),
        "redundant_superset_rules": int(candidates.redundant_superset.sum()),
        "nonredundant_positive_rules": int(candidates.eligible.sum()),
        "selected_rules": int(len(final)),
        "selected_low_yield": int(final.consequent_item.eq("Y_LOW").sum()),
        "selected_high_yield": int(final.consequent_item.eq("Y_HIGH").sum()),
    }
    return final, {"candidates": candidates, "summary": summary}


def draw_rule_lift(rules: pd.DataFrame) -> None:
    width, height = 2100, 1160
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        1,
        "高提升度规则同时覆盖低产与高产条件组合",
        "仅训练集 10,193 条记录 · 15 条非冗余规则（低产 7、高产 8）· 提升度越高，结果相对其基准越常见",
    )
    panel(draw, (60, 186, 2040, 1038))
    legend_y = 222
    draw.rounded_rectangle((1450, legend_y - 11, 1474, legend_y + 11), radius=7, fill=ORANGE)
    txt(draw, (1486, legend_y), "→ 低产", 23, TEXT, bold=True, anchor="lm")
    draw.rounded_rectangle((1640, legend_y - 11, 1664, legend_y + 11), radius=7, fill=TEAL)
    txt(draw, (1676, legend_y), "→ 高产", 23, TEXT, bold=True, anchor="lm")
    txt(draw, (100, 216), "规则（前件 → 后件）", 24, MUTED, bold=True)
    txt(draw, (1015, 216), "提升度 Lift（基准 = 1）", 24, MUTED, bold=True)

    first_y, step = 292, 47
    plot_left, plot_right = 1015, 1975
    domain_min, domain_max = 1.0, 3.2
    x_of = lambda value: plot_left + (value - domain_min) / (domain_max - domain_min) * (plot_right - plot_left)
    x_base = x_of(1.0)
    draw.line((x_base, 252, x_base, 985), fill="#64748B", width=3)
    txt(draw, (x_base, 244), "Lift=1", 20, MUTED, bold=True, anchor="mb")
    for tick in [1.0, 1.5, 2.0, 2.5, 3.0]:
        x = x_of(tick)
        draw.line((x, 276, x, 985), fill=GRID, width=2)
        txt(draw, (x, 1001), f"{tick:.1f}", 21, MUTED, anchor="ma")
    for row in rules.itertuples(index=False):
        y = first_y + (int(row.rank) - 1) * step
        color = ORANGE if row.consequent_item == "Y_LOW" else TEAL
        txt(draw, (92, y), str(row.rule_id), 21, color, True, "lm")
        txt(draw, (142, y), str(row.short_rule), 23, TEXT, False, "lm")
        x_end = x_of(float(row.lift))
        draw.rounded_rectangle((x_base, y - 13, x_end, y + 13), radius=9, fill=color)
        txt(draw, (x_end + 13, y), f"{row.lift:.3f}", 22, color, True, "lm")
    footer(
        draw,
        width,
        height,
        "提升度 = 置信度 ÷ 后件支持度；三条以上条件的高提升规则仍需看支持度（绝对覆盖）与置信度，不能只凭排序作因果解释。",
    )
    save_png(image, "rules_lift.png")


def draw_rule_scatter(rules: pd.DataFrame) -> None:
    width, height = 1900, 1080
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        2,
        "高提升规则的支持度约为 3%–16%，置信度最高约 78%",
        "每个点是一条入选规则；横轴为规则的联合支持度，纵轴为置信度，点越大表示提升度越高；编号对应 association_rules.csv",
    )
    panel(draw, (60, 186, 1840, 972))
    plot_left, plot_right, plot_top, plot_bottom = 170, 1690, 270, 834
    xmin, xmax = 0.03, 0.17
    ymin, ymax = 0.25, 0.80
    x_of = lambda value: plot_left + (value - xmin) / (xmax - xmin) * (plot_right - plot_left)
    y_of = lambda value: plot_bottom - (value - ymin) / (ymax - ymin) * (plot_bottom - plot_top)
    for tick in [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17]:
        x = x_of(tick)
        draw.line((x, plot_top, x, plot_bottom), fill=GRID, width=2)
        txt(draw, (x, plot_bottom + 17), f"{tick:.0%}", 21, MUTED, anchor="ma")
    for tick in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        y = y_of(tick)
        draw.line((plot_left, y, plot_right, y), fill=GRID, width=2)
        txt(draw, (plot_left - 15, y), f"{tick:.2f}", 21, MUTED, anchor="rm")
    txt(draw, ((plot_left + plot_right) / 2, bottom := 920), "规则支持度（覆盖的训练记录占比）", 24, TEXT, True, "ma")
    txt(draw, (95, 222), "置信度", 23, TEXT, True)
    # Group legend.
    draw.ellipse((1370, 207, 1394, 231), fill=ORANGE)
    txt(draw, (1404, 219), "后件 = 低产", 22, TEXT, True, "lm")
    draw.ellipse((1580, 207, 1604, 231), fill=TEAL)
    txt(draw, (1614, 219), "后件 = 高产", 22, TEXT, True, "lm")
    offsets = {
        "R01": (10, -17), "R02": (10, -17), "R03": (-12, -17), "R04": (12, 11),
        "R05": (10, -16), "R06": (10, -16), "R07": (10, 10), "R08": (10, -16),
        "R09": (-10, -18), "R10": (10, -15), "R11": (-10, 10), "R12": (10, -15),
        "R13": (-10, -15), "R14": (10, 9), "R15": (-10, 12),
    }
    for row in rules.itertuples(index=False):
        x, y = x_of(float(row.support)), y_of(float(row.confidence))
        color = ORANGE if row.consequent_item == "Y_LOW" else TEAL
        radius = 9 + (float(row.lift) - 1.4) * 4.0
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=WHITE, width=2)
        dx, dy = offsets[row.rule_id]
        txt(draw, (x + dx, y + dy), row.rule_id, 19, color, True, "ra" if dx < 0 else "la")
    footer(
        draw,
        width,
        height,
        "支持度=同时包含前件与后件的记录数÷10,193；置信度=在前件出现时后件出现的比例；支持度小的高提升规则覆盖有限。",
    )
    save_png(image, "rules_support_confidence.png")


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    train, audit = load_training_only()
    thresholds, yield_thresholds = build_discretization(train)
    transactions, wide = make_transactions(train, thresholds, yield_thresholds)
    if len(transactions) != 10_193:
        raise ValueError("Transaction count differs from training row count.")
    if not all(sum(item[0] in {"R", "P", "T"} for item in tx) == 3 for tx in transactions):
        raise ValueError("Each transaction must contain exactly three environmental items.")
    frequent, min_count = apriori(transactions, MIN_SUPPORT)
    selected, selection_bundle = select_rules(
        generate_yield_rules(frequent, len(transactions)),
        build_item_descriptions(thresholds),
    )
    candidates = selection_bundle["candidates"]
    selection_summary = selection_bundle["summary"]
    itemsets = pd.DataFrame(
        [
            {
                "itemset": "+".join(sorted(itemset)),
                "item_count": len(itemset),
                "support_count": int(count),
                "support": count / len(transactions),
                "contains_yield_outcome": bool("Y_LOW" in itemset or "Y_HIGH" in itemset),
            }
            for itemset, count in sorted(
                frequent.items(), key=lambda pair: (len(pair[0]), tuple(sorted(pair[0])))
            )
        ]
    )
    itemsets.to_csv(ITEMSETS_PATH, index=False, encoding="utf-8")
    candidate_columns = [
        "antecedent_items", "consequent_item", "outcome", "rule_text", "short_rule",
        "support_count", "antecedent_count", "consequent_count", "support",
        "confidence", "lift", "leverage", "conviction", "antecedent_support",
        "consequent_support", "antecedent_size", "positive_lift",
        "redundant_superset", "redundancy_reason", "eligible", "rule_id",
        "rank_by_lift", "selected_top15_by_lift",
    ]
    candidates[candidate_columns].to_csv(CANDIDATES_PATH, index=False, encoding="utf-8")
    final_columns = [
        "rank", "rule_id", "antecedent_items", "consequent_item", "outcome",
        "rule_text", "short_rule", "support", "confidence", "lift", "leverage",
        "conviction", "antecedent_support", "consequent_support", "support_count",
        "antecedent_count", "consequent_count", "antecedent_size",
    ]
    selected[final_columns].to_csv(RULES_PATH, index=False, encoding="utf-8")

    # Independent item and outcome counts used by figures/notes.
    item_counts = Counter(item for tx in transactions for item in tx)
    if len(selected) != 15 or len(selected) > MAX_RULES or len(selected) < 10:
        raise ValueError("Selected rule count violates 10-15 requirement.")
    if selected["lift"].min() <= 1 or selected["redundant_superset"].any():
        raise ValueError("Selected rule has non-positive lift or is redundant.")
    if set(selected["consequent_item"]) != {"Y_LOW", "Y_HIGH"}:
        raise ValueError("Selected rules must cover both low and high yield.")
    draw_rule_lift(selected)
    draw_rule_scatter(selected)

    manifest = {
        "rules_version": VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "owner": "成员 B",
        "algorithm": ALGORITHM,
        "input_clean_file": str(CLEAN_DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "input_clean_sha256": sha256_file(CLEAN_DATA_PATH),
        "input_labels_file": str(MODELING_LABELS_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "input_labels_sha256": sha256_file(MODELING_LABELS_PATH),
        "scope": audit,
        "validation_test_used": False,
        "training_carveout": "Rows with split != train discarded immediately after frozen-key validation; no held-out metric is computed.",
        "environment_discretization": thresholds.to_dict(orient="records"),
        "yield_discretization": {
            "low": "frozen low_yield_risk: yield <= per-crop training P25",
            "high": "yield >= per-crop training P75; low and high are disjoint",
            "thresholds_by_crop": yield_thresholds.to_dict(orient="records"),
        },
        "transactions": {
            "records": len(transactions),
            "items": sorted(item_counts),
            "item_counts": {key: int(value) for key, value in sorted(item_counts.items())},
            "items_per_transaction": "exactly three environmental items; optionally one yield item (Y_LOW xor Y_HIGH)",
        },
        "apriori": {
            "min_support": MIN_SUPPORT,
            "min_support_count": int(min_count),
            "frequent_itemset_count": int(len(itemsets)),
            "max_itemset_length": int(itemsets.item_count.max()),
        },
        "rule_generation": {
            "consequents_only": ["Y_LOW", "Y_HIGH"],
            "metrics": ["support", "confidence", "lift", "leverage", "conviction"],
            "lift_filter": "strictly greater than 1",
        },
        "redundancy_rule": {
            "definition": "A positive-lift rule A -> Y is a redundant superset when another positive-lift rule B -> Y has B a proper subset of A, confidence(B) >= confidence(A), and lift(B) >= lift(A).",
            "why": "The more general rule covers at least as many records and is no weaker by confidence or lift.",
            "selection": "Among remaining nonredundant positive-lift rules, sort by lift descending, confidence descending, support descending; retain first 15.",
        },
        "selection": selection_summary,
        "selected_metrics": {
            "support_range": [float(selected.support.min()), float(selected.support.max())],
            "confidence_range": [float(selected.confidence.min()), float(selected.confidence.max())],
            "lift_range": [float(selected.lift.min()), float(selected.lift.max())],
            "outcome_counts": selected.outcome.value_counts().to_dict(),
        },
        "outputs": {
            "rules": "reports/tables/association_rules.csv",
            "candidates_audit": "reports/tables/association_candidates.csv",
            "frequent_itemsets": "reports/tables/association_frequent_itemsets.csv",
            "environment_thresholds": "reports/tables/association_thresholds.csv",
            "yield_thresholds": "reports/tables/association_yield_thresholds.csv",
            "figures": ["rules_lift.png", "rules_support_confidence.png"],
        },
        "validation": {
            "frozen_labels_13130_reproduce": True,
            "only_train_10193_used_for_thresholds_transactions_mining": True,
            "each_transaction_has_three_environment_items": True,
            "low_outcome_count_matches_frozen_positive_count_2568": bool(item_counts["Y_LOW"] == 2568),
            "high_outcome_count_2552": bool(item_counts["Y_HIGH"] == 2552),
            "frequent_itemsets_92_at_min_support_0_03": bool(len(itemsets) == 92),
            "selected_between_10_and_15": bool(10 <= len(selected) <= 15),
            "selected_are_nonredundant_positive_lift": bool(selected.lift.gt(1).all() and not candidates.loc[candidates.selected_top15_by_lift, "redundant_superset"].any()),
            "selected_cover_low_and_high": bool(selection_summary["selected_low_yield"] > 0 and selection_summary["selected_high_yield"] > 0),
            "no_validation_or_test_rows_in_transactions": bool(len(transactions) == audit["train_records"]),
        },
    }
    manifest["deterministic_rules_sha256"] = sha256_json(
        selected[["antecedent_items", "consequent_item", "support", "confidence", "lift"]].round(12).to_dict(orient="records")
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "version": VERSION,
        "algorithm": ALGORITHM,
        "train_records": len(transactions),
        "frequent_itemsets": len(itemsets),
        "min_support_count": min_count,
        "selection": selection_summary,
        "selected_metrics": manifest["selected_metrics"],
        "rules": selected[["rule_id", "antecedent_items", "consequent_item", "support", "confidence", "lift"]].round(4).to_dict(orient="records"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
