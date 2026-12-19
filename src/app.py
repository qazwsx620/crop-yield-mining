"""Single-page Streamlit prototype for crop low-yield risk decision support."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from application_logic import (
    APP_VERSION,
    NON_CAUSAL_STATEMENT,
    evaluate_record,
    get_supported_options,
    load_cluster_lookup,
    load_metadata,
    make_record,
)


st.set_page_config(
    page_title="作物低产风险决策支持",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CSS = """
<style>
:root {
  --ink: #132238;
  --muted: #5f6f84;
  --line: #dbe3ec;
  --blue: #2563eb;
  --teal: #0f766e;
  --amber: #b45309;
  --red: #b42318;
}
.stApp {
  background:
    radial-gradient(circle at 12% 4%, rgba(37,99,235,.08), transparent 26rem),
    radial-gradient(circle at 92% 8%, rgba(13,148,136,.08), transparent 24rem),
    #f5f7fa;
}
[data-testid="stHeader"] { background: transparent; }
.block-container {
  max-width: 1460px;
  padding: 1.35rem 2.3rem 3.2rem;
}
.hero {
  position: relative;
  overflow: hidden;
  padding: 2rem 2.25rem 1.9rem;
  border-radius: 26px;
  color: #fff;
  background: linear-gradient(122deg, #0f2742 0%, #123d5a 56%, #0d655e 100%);
  box-shadow: 0 18px 50px rgba(15, 39, 66, .18);
  margin-bottom: 1.25rem;
}
.hero:after {
  content: "";
  position: absolute;
  width: 310px; height: 310px; right: -90px; top: -170px;
  border-radius: 50%;
  background: rgba(255,255,255,.07);
}
.hero-kicker {
  font-size: .78rem;
  letter-spacing: .12em;
  text-transform: uppercase;
  color: #9de5dd;
  font-weight: 750;
  margin-bottom: .55rem;
}
.hero h1 {
  margin: 0;
  max-width: 920px;
  font-size: clamp(1.75rem, 3vw, 2.55rem);
  line-height: 1.22;
  letter-spacing: -.02em;
  font-weight: 790;
}
.hero p {
  max-width: 980px;
  margin: .72rem 0 1.05rem;
  color: #d7e5f2;
  font-size: 1rem;
  line-height: 1.65;
}
.badges { display: flex; flex-wrap: wrap; gap: .5rem; }
.badge {
  display: inline-flex; align-items: center;
  padding: .3rem .68rem;
  border: 1px solid rgba(255,255,255,.18);
  border-radius: 999px;
  background: rgba(255,255,255,.09);
  color: #f2f8ff;
  font-size: .78rem;
  font-weight: 650;
}
.section-title {
  color: var(--ink);
  font-size: 1.22rem;
  font-weight: 780;
  margin: .1rem 0 .22rem;
}
.section-sub {
  color: var(--muted);
  font-size: .89rem;
  line-height: 1.55;
  margin-bottom: .85rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,.91);
  border: 1px solid var(--line);
  border-radius: 20px;
  box-shadow: 0 10px 28px rgba(15, 39, 66, .055);
}
div[data-testid="stForm"] {
  border: 0;
  padding: 0;
  background: transparent;
}
.stButton > button, .stFormSubmitButton > button {
  min-height: 2.75rem;
  border-radius: 12px;
  font-weight: 740;
}
.stFormSubmitButton > button {
  background: linear-gradient(90deg, #1d4ed8, #0f766e);
  color: white;
  border: 0;
  box-shadow: 0 8px 20px rgba(29,78,216,.22);
}
.result-top {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 1rem; margin-bottom: .65rem;
}
.result-title { color: var(--ink); font-size: 1.18rem; font-weight: 780; }
.status-pill {
  display: inline-block; border-radius: 999px; padding: .28rem .65rem;
  font-size: .76rem; font-weight: 740; white-space: nowrap;
}
.status-ok { color: #065f46; background: #dff5ea; border: 1px solid #a7e1c4; }
.status-warn { color: #8a4b08; background: #fff1d6; border: 1px solid #f4c779; }
.cluster-card {
  margin: .85rem 0 .55rem;
  padding: 1rem 1.1rem;
  border-radius: 16px;
  border: 1px solid #bfdedb;
  background: linear-gradient(135deg, #f0fdfa, #eff6ff);
}
.cluster-code { color: #0f766e; font-size: .76rem; font-weight: 800; letter-spacing: .08em; }
.cluster-name { color: #12324a; font-size: 1.15rem; font-weight: 790; margin: .18rem 0 .3rem; }
.cluster-desc { color: #45596d; font-size: .87rem; line-height: 1.55; }
.tip-box {
  padding: .15rem .15rem .05rem;
}
.tip-box ul { margin: .35rem 0 .45rem; padding-left: 1.15rem; }
.tip-box li { margin: .45rem 0; line-height: 1.62; color: #2d4055; }
.ethics {
  padding: .85rem 1rem;
  border-radius: 14px;
  background: #eef4ff;
  border: 1px solid #cadbff;
  color: #26446d;
  font-size: .86rem;
  line-height: 1.55;
  margin-top: .55rem;
}
.empty-state {
  min-height: 390px;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; padding: 2rem;
}
.empty-icon {
  width: 58px; height: 58px; border-radius: 18px;
  display: flex; align-items: center; justify-content: center;
  color: #1d4ed8; background: #e7efff; font-size: 1.65rem; margin-bottom: .8rem;
}
.empty-title { color: var(--ink); font-size: 1.15rem; font-weight: 780; margin-bottom: .35rem; }
.empty-copy { color: var(--muted); max-width: 480px; line-height: 1.65; font-size: .9rem; }
.empty-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: .65rem;
  width: 100%; max-width: 580px; margin-top: 1.1rem;
}
.empty-item {
  border: 1px solid var(--line); border-radius: 14px; padding: .75rem .6rem;
  color: #40556d; background: #f9fbfd; font-size: .8rem; line-height: 1.4;
}
.footer-note {
  color: #6b7b8f; font-size: .78rem; text-align: center;
  margin-top: 1.15rem; line-height: 1.6;
}
@media (max-width: 780px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .hero { padding: 1.45rem 1.2rem; border-radius: 20px; }
  .empty-grid { grid-template-columns: 1fr; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def safe(value: Any) -> str:
    return html.escape(str(value))


def render_header() -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="hero-kicker">CROP YIELD · DECISION SUPPORT PROTOTYPE</div>
          <h1>全球主要作物低产风险决策支持</h1>
          <p>输入国家、作物、年份与环境投入条件，在同一页查看低产风险分数、国家历史群体、匹配关联规则与风险提示。结果用于历史模式复盘和研究演示。</p>
          <div class="badges">
            <span class="badge">main_model_v1</span>
            <span class="badge">阈值 0.68</span>
            <span class="badge">cluster_v1</span>
            <span class="badge">association_v1</span>
            <span class="badge">历史统计 · 非因果</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def rule_frame(rules: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "编号": rule["rule_id"],
                "方向": rule["outcome"],
                "规则": rule["short_rule"],
                "支持度": f"{rule['support']:.2%}",
                "置信度": f"{rule['confidence']:.2%}",
                "提升度": f"{rule['lift']:.3f}",
                "覆盖/前件": f"{rule['support_count']:,} / {rule['support_count'] / rule['confidence']:,.0f}",
            }
            for rule in rules
        ]
    )


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="empty-state">
          <div class="empty-icon">◎</div>
          <div class="empty-title">等待一次条件评估</div>
          <div class="empty-copy">在左侧确认支持范围内的国家、作物、年份和环境数值，然后点击“评估低产风险”。页面会调用 A 冻结的预测接口，并整合 B 的国家群体与训练期规则。</div>
          <div class="empty-grid">
            <div class="empty-item"><b>01 风险分数</b><br>原始、未校准</div>
            <div class="empty-item"><b>02 国家群体</b><br>历史相似结构</div>
            <div class="empty-item"><b>03 条件规则</b><br>共现而非因果</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rejected(result: dict[str, Any]) -> None:
    error = result["error"]
    st.markdown(
        """
        <div class="result-top">
          <div class="result-title">综合评估结果</div>
          <span class="status-pill status-warn">输入被拒绝</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(f"未生成预测 · {error['code']}")
    st.write(error["message"])
    st.info("请修正输入后重新提交。被拒绝的请求不会显示风险分数、国家群体或适用规则，也不会走降级预测。")


def render_valid(result: dict[str, Any]) -> None:
    prediction = result["prediction"]
    cluster = result["cluster"]
    probability = float(prediction["low_yield_probability"])
    threshold = float(prediction["decision_threshold"])
    warnings = prediction["warnings"]
    status_text = "支持范围内" if not warnings else "含外推警告"
    status_class = "status-ok" if not warnings else "status-warn"
    st.markdown(
        f"""
        <div class="result-top">
          <div class="result-title">综合评估结果</div>
          <span class="status-pill {status_class}">{status_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if warnings:
        st.warning(
            f"该输入包含 {len(warnings)} 项超出训练支持范围的有限数值；仍给出冻结模型输出，但只能作为敏感性示意，不能当作可靠历史支持范围内结论。"
        )
    else:
        st.success("国家、作物、年份与数值均位于冻结模型声明或训练数值支持范围内。")

    metric_cols = st.columns([1.35, 1, 1], gap="small")
    with metric_cols[0]:
        st.metric("低产风险分数（未校准）", f"{probability:.1%}")
    with metric_cols[1]:
        st.metric("冻结决策阈值", f"{threshold:.2f}")
    with metric_cols[2]:
        st.metric(
            "模型识别结果",
            "低产风险相对较高" if prediction["predicted_low_yield"] else "未识别为低产风险",
        )
    st.progress(min(max(probability, 0.0), 1.0), text=f"风险分数 {probability:.4f}")
    st.caption(
        f"模型版本 {prediction['model_version']} · probability_calibrated=false · "
        "分数是模型原始输出，未做概率校准；低于阈值不等于零风险或保证高产。"
    )

    st.markdown(
        f"""
        <div class="cluster-card">
          <div class="cluster-code">国家历史群体 · CLUSTER C{cluster['cluster_id']}</div>
          <div class="cluster-name">{safe(cluster['cluster_name'])}</div>
          <div class="cluster-desc">{safe(cluster['application_meaning'])}<br>
          训练期画像依据 {cluster['training_records']} 条记录、{cluster['country_years']} 个年份构造；
          该簇国家在训练期的记录加权低产率约 {cluster['cluster_training_low_yield_rate_pct']:.1f}%。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">适用的入选规则</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-sub">当前环境项：{" · ".join(result["active_environment_items"])}。'
        "只展示前件被完整满足、且结果方向与模型识别一致的规则。</div>",
        unsafe_allow_html=True,
    )
    aligned = result["aligned_rules"]
    if aligned:
        st.dataframe(
            rule_frame(aligned),
            hide_index=True,
            width="stretch",
            height=min(82 + 38 * len(aligned), 270),
        )
    else:
        st.info("当前环境条件未匹配到方向一致的已保留规则；系统不会强行推荐弱规则。")
    opposite = result["opposite_direction_rules"]
    if opposite:
        with st.expander(f"另有 {len(opposite)} 条反向共现规则也匹配（仅供透明查看）"):
            st.caption("这些规则的后件方向与模型当前识别不同，未纳入本次风险提示，说明同一条件组合并不具有确定性。")
            st.dataframe(
                rule_frame(opposite),
                hide_index=True,
                width="stretch",
                height=min(82 + 38 * len(opposite), 230),
            )

    st.markdown('<div class="section-title">风险提示</div>', unsafe_allow_html=True)
    tips_html = "".join(f"<li>{safe(tip)}</li>" for tip in result["risk_tips"])
    st.markdown(f'<div class="tip-box"><ul>{tips_html}</ul></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ethics"><b>使用边界</b>　{safe(result["non_causal_statement"])}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def cached_options() -> dict[str, list[Any]]:
    return get_supported_options()


def main() -> None:
    render_header()
    try:
        metadata = load_metadata()
        options = cached_options()
        load_cluster_lookup()
    except Exception as error:  # pragma: no cover - visible startup guard
        st.error(f"应用资产加载失败：{error}")
        st.stop()

    left, right = st.columns([0.92, 1.55], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">输入条件</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">下拉列表直接来自冻结元数据；数值输入允许演示非法负值，'
                "调用 A 的接口统一校验。</div>",
                unsafe_allow_html=True,
            )
            with st.form("assessment_form", border=False):
                row1 = st.columns(2, gap="small")
                with row1[0]:
                    country = st.selectbox(
                        "国家或地区",
                        options["countries"],
                        index=options["countries"].index("Eritrea"),
                        key="country",
                        help="仅包含模型支持的 100 个国家或地区；Sudan 不在支持范围。",
                    )
                with row1[1]:
                    crop = st.selectbox(
                        "作物",
                        options["crops"],
                        index=options["crops"].index("Maize"),
                        key="crop",
                    )
                year = st.selectbox(
                    "参考年份",
                    options["years"],
                    index=options["years"].index(2009),
                    key="year",
                    help="支持 1990–2002、2004–2011 的 21 个有记录年份；2003 缺失，2012 以后外推未开放。",
                )
                st.markdown("**环境与投入条件**")
                row2 = st.columns(2, gap="small")
                with row2[0]:
                    rainfall = st.number_input(
                        "年平均降雨量（mm/year）",
                        value=383.0,
                        step=10.0,
                        format="%.2f",
                        key="rainfall",
                    )
                with row2[1]:
                    pesticides = st.number_input(
                        "农药使用总量（tonnes）",
                        value=27.63,
                        step=10.0,
                        format="%.2f",
                        key="pesticides",
                    )
                avg_temp = st.number_input(
                    "平均气温（原始单位待核）",
                    value=25.3,
                    step=0.1,
                    format="%.2f",
                    key="avg_temp",
                    help="原始数据卡未可靠说明温度单位，界面不标摄氏度。",
                )
                submitted = st.form_submit_button(
                    "评估低产风险", type="primary", width="stretch"
                )

            if submitted:
                record = make_record(
                    country=country,
                    crop=crop,
                    year=year,
                    rainfall_mm_per_year=rainfall,
                    pesticides_tonnes=pesticides,
                    avg_temp=avg_temp,
                )
                try:
                    st.session_state["assessment_result"] = evaluate_record(record)
                except Exception as error:
                    st.session_state["assessment_result"] = {
                        "status": "rejected",
                        "error": {
                            "code": "UNEXPECTED_RUNTIME_ERROR",
                            "field": None,
                            "message": f"运行时错误：{error}",
                        },
                        "risk_tips": [],
                    }

            st.markdown(
                f"""
                <div class="footer-note" style="text-align:left; margin-top:.8rem">
                支持范围：{len(options['countries'])} 个国家或地区 · {len(options['crops'])} 种作物 · {len(options['years'])} 个有记录年份<br>
                模型阈值 {metadata['decision_threshold']:.2f} · 概率未校准 · 平均气温单位未核实
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right:
        with st.container(border=True):
            result = st.session_state.get("assessment_result")
            if result is None:
                render_empty_state()
            elif result.get("status") == "rejected":
                render_rejected(result)
            else:
                render_valid(result)

    st.markdown(
        f"""
        <div class="footer-note">
        演示版本 {APP_VERSION} · 冻结资产 main_model_v1 / cluster_v1 / association_v1 ·
        数据范围 1990–2013，实际 23 个有记录年份（2003 缺失）<br>
        {safe(NON_CAUSAL_STATEMENT)}
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
