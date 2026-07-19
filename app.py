"""HormoneXAI — research-only benchmark explorer and live base-model test."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_runtime import (
    MODEL_SHA256,
    PHASES,
    REQUIRED_COLUMNS,
    InputValidationError,
    LiveInference,
    ModelIntegrityError,
    available_segments,
    load_benchmark,
    load_model,
    predict_live,
    read_and_validate_csv,
    sample_csv_bytes,
    segment_label,
    verify_model,
)


st.set_page_config(page_title="HormoneXAI | Research workspace", page_icon="✦", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "Design" / "stitch_hormonal_state_analytics" / "images"
MODEL_PATH = ROOT / "weight" / "final_catboost.cbm"
BENCHMARK_PATH = ROOT / "data" / "benchmark" / "oof_reference.parquet"
ROUTES = ("Dashboard", "Analyze", "Explainability", "Cohort Insights", "Methodology")


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&family=Playfair+Display:wght@500;600;700&display=swap');
        :root { --hx-indigo:#5a45cb; --hx-rose:#974066; --hx-ink:#191c1d; --hx-muted:#5c5a69; }
        .stApp { background:#f8f9fa; color:var(--hx-ink); } #MainMenu,footer { visibility:hidden; }
        [data-testid="stHeader"] { background:rgba(248,249,250,.84); }
        .block-container { max-width:1280px; padding-top:2.75rem; padding-bottom:4rem; } [data-testid="stSidebar"] { background:rgba(255,255,255,.94); border-right:1px solid #e7e8e9; }
        h1,h2,h3 { font-family:'Playfair Display',Georgia,serif !important; color:var(--hx-ink) !important; } p,div,span,button,input { font-family:'Inter',sans-serif; }
        [data-testid="stMetric"] { background:#fff; border-radius:14px; padding:1.1rem 1.2rem; min-height:126px; box-shadow:0 4px 20px rgba(33,29,79,.045); }
        [data-testid="stMetricLabel"] { color:var(--hx-muted); font-size:.77rem; letter-spacing:.07em; text-transform:uppercase; } [data-testid="stMetricValue"] { font-family:'Playfair Display',Georgia,serif; color:var(--hx-indigo); }
        [data-testid="stVerticalBlockBorderWrapper"] { border:0 !important; border-radius:14px !important; box-shadow:0 4px 20px rgba(33,29,79,.055); background:#fff; }
        .hx-brand { font-family:'Playfair Display',Georgia,serif; font-size:1.55rem; font-weight:700; color:var(--hx-indigo); } .hx-kicker { color:var(--hx-indigo); font-family:'JetBrains Mono',monospace; font-size:.72rem; letter-spacing:.11em; text-transform:uppercase; }
        .hx-subtitle { color:var(--hx-muted); font-size:1.05rem; line-height:1.7; max-width:790px; } .hx-pill { display:inline-block; color:#442bb5; background:#e5deff; border-radius:999px; padding:.3rem .65rem; font:500 .68rem 'JetBrains Mono',monospace; letter-spacing:.06em; text-transform:uppercase; }
        .hx-card-title { font-family:'Playfair Display',Georgia,serif; font-size:1.35rem; color:var(--hx-ink); margin:.15rem 0 .3rem; } .hx-small { color:var(--hx-muted); font-size:.87rem; line-height:1.55; } .hx-warning { border-left:3px solid var(--hx-rose); background:#fff6f9; padding:.8rem 1rem; border-radius:0 8px 8px 0; color:#5f2440; line-height:1.55; }
        .hx-feature { border-bottom:1px solid #eef0f2; padding:.58rem 0; } .hx-feature-name { color:#303036; font-weight:600; font-size:.91rem; overflow-wrap:anywhere; } .stButton>button,[data-testid="stDownloadButton"]>button { border-radius:8px; min-height:44px; font-weight:600; } .stButton>button[kind="primary"] { background:#5a45cb; border-color:#5a45cb; }
        @media(max-width:768px) { .block-container { padding:1.2rem 1rem 5rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    for key, value in {
        "route":"Dashboard", "sidebar_route":"Dashboard", "quick_route":"Dashboard", "tour_complete":False,
        "guide_step":0, "analysis_mode":None, "live_result":None, "benchmark_selection":None,
    }.items():
        st.session_state.setdefault(key, value)
    route = st.session_state.pop("pending_route", None)
    if route in ROUTES:
        st.session_state.route = st.session_state.sidebar_route = st.session_state.quick_route = route
    if st.session_state.pop("pending_clear_live", False):
        for key in ("live_result", "live_upload", "live_consent", "live_segment", "live_day"):
            st.session_state.pop(key, None)
        if st.session_state.analysis_mode == "live":
            st.session_state.analysis_mode = None


def navigate(route: str) -> None:
    st.session_state.pending_route = route


def sync_sidebar() -> None:
    st.session_state.route = st.session_state.sidebar_route
    st.session_state.quick_route = st.session_state.route


def sync_quick() -> None:
    st.session_state.route = st.session_state.quick_route
    st.session_state.sidebar_route = st.session_state.route


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def benchmark() -> pd.DataFrame:
    return load_benchmark(BENCHMARK_PATH)


def model_status() -> tuple[bool, str]:
    try:
        return True, verify_model(MODEL_PATH)[:12]
    except ModelIntegrityError as error:
        return False, str(error)


def nav() -> None:
    with st.sidebar:
        logo = ASSET_DIR / "logo.png"
        if logo.exists():
            st.image(str(logo), width=56)
        st.markdown("<div class='hx-brand'>HormoneXAI</div>", unsafe_allow_html=True)
        st.caption("Clinical Humanism Portal · Research prototype")
        st.divider()
        st.radio("Research workspace", ROUTES, key="sidebar_route", on_change=sync_sidebar)
        st.divider()
        ready, _ = model_status()
        st.markdown(f"<span class='hx-pill'>{'Base CatBoost available' if ready else 'Base model unavailable'}</span>", unsafe_allow_html=True)
        st.caption("Live testing is research-only. Full fertility, HSMM, and conformal components are pending.")
        if st.button("Replay guide", width="stretch"):
            st.session_state.guide_step = 0
            st.session_state.tour_complete = False
    st.radio("Quick navigation", ROUTES, horizontal=True, key="quick_route", on_change=sync_quick, label_visibility="collapsed")


def header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f"<p class='hx-kicker'>{escape(kicker)}</p>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<p class='hx-subtitle'>{escape(subtitle)}</p>", unsafe_allow_html=True)


def probability_chart(values: list[float] | tuple[float, ...], title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(PHASES), y=list(values), marker_color=["#5a45cb", "#726ea5", "#974066", "#5c47cd"], text=[f"{v:.0%}" for v in values], textposition="auto"))
    fig.update_layout(title={"text":title,"font":{"family":"Playfair Display, Georgia, serif","size":18}}, height=300, margin={"l":10,"r":10,"t":45,"b":15}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={"range":[0,1],"tickformat":".0%","gridcolor":"#ececf0"}, font={"family":"Inter, sans-serif","color":"#474554"}, showlegend=False)
    return fig


def render_dashboard() -> None:
    header("Research workspace", "Research Dashboard", "Explore the colleague’s held-out benchmark cohort or test the supplied base CatBoost model against a consented, non-identifying daily research CSV.")
    ready, detail = model_status()
    data = benchmark()
    metrics = st.columns(4)
    with metrics[0]: st.metric("Benchmark participants", data["id"].nunique())
    with metrics[1]: st.metric("Held-out days", f"{len(data):,}")
    with metrics[2]: st.metric("Live base model", "Available" if ready else "Unavailable")
    with metrics[3]: st.metric("Live model classes", "4", "phase states")
    st.write("")
    live, cohort = st.columns(2, gap="large")
    with live:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Individual research test</p><div class='hx-card-title'>Test live base model</div><p class='hx-small'>Upload a non-identifying, multi-day research CSV. HormoneXAI derives source-aligned rolling and anchor features, then returns raw base-model probabilities and local TreeSHAP.</p>", unsafe_allow_html=True)
            if st.button("Open Live Model Test", type="primary", width="stretch"):
                navigate("Analyze"); st.rerun()
    with cohort:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Published evaluation</p><div class='hx-card-title'>Explore benchmark cohort</div><p class='hx-small'>Inspect precomputed leave-one-subject-out phase predictions, benchmark labels, probability trajectories, and aggregate evaluation outcomes from 42 participants.</p>", unsafe_allow_html=True)
            if st.button("Open Cohort Insights", width="stretch"):
                navigate("Cohort Insights"); st.rerun()
    st.write("")
    with st.container(border=True):
        status = "The model checksum is verified." if ready else escape(detail)
        st.markdown("<p class='hx-kicker'>Research-use reminder</p><div class='hx-warning'><strong>Not for diagnosis or treatment.</strong> The live route serves only the supplied base CatBoost model; it does not include the full fertility-detector, HSMM temporal decoder, or conformal no-call layer. " + status + "</div>", unsafe_allow_html=True)


def live_summary(result: LiveInference) -> None:
    with st.container(border=True):
        st.markdown("<p class='hx-kicker'>Live base-model result</p>", unsafe_allow_html=True)
        summary, chart = st.columns((0.8, 1.6), gap="large")
        with summary:
            st.markdown(f"<div class='hx-card-title'>{escape(result.predicted_phase)}</div>", unsafe_allow_html=True)
            st.metric("Highest raw probability", f"{max(result.probabilities):.0%}")
            st.caption(f"Participant {result.participant_id} · interval {result.study_interval} · day {result.day_in_study}")
        with chart:
            st.plotly_chart(probability_chart(result.probabilities, "Phase probabilities"), width="stretch", config={"displaylogo":False})
        st.markdown("<div class='hx-warning'><strong>Interpretation boundary.</strong> This is a raw base-model classification. It does not include the upstream fertility-detector blend, temporal HSMM decoder, or conformal no-call threshold.</div>", unsafe_allow_html=True)
        if st.button("Inspect local SHAP explanation", type="primary"):
            navigate("Explainability"); st.rerun()


def render_analyze() -> None:
    header("Individual record analysis", "Live Base Model Test", "Run the supplied four-class base CatBoost model against a consented, non-identifying daily-timeseries CSV. No uploaded data is written to disk or reused in cohort metrics.")
    ready, detail = model_status()
    if not ready:
        st.error(detail); return
    left, right = st.columns((1.1, 1), gap="large")
    with left:
        st.download_button("Download synthetic CSV template", data=sample_csv_bytes(), file_name="hormonexai_live_model_template.csv", mime="text/csv", width="stretch")
    with right:
        if st.button("Clear live session data", width="stretch"):
            st.session_state.pending_clear_live = True; st.rerun()
    st.markdown("<p class='hx-small'><strong>Required fields:</strong> non-identifying <code>id</code>, <code>study_interval</code>, <code>day_in_study</code>, nine symptom columns, and ten wearable/CGM columns. HormoneXAI derives days since the latest flow episode from <code>flow_volume</code>. Each participant interval needs at least 10 daily rows.</p>", unsafe_allow_html=True)
    consent = st.checkbox("I confirm I am authorized to process this research data, it contains no direct identifiers, and I understand it is processed only for this browser session.", key="live_consent")
    if not consent:
        st.info("Confirm research-data consent to enable the live test. You can still explore the public benchmark cohort.")
        if st.session_state.live_result is not None: live_summary(st.session_state.live_result)
        return
    upload = st.file_uploader("Daily research CSV", type=["csv"], key="live_upload")
    if upload is None:
        st.info("Upload a CSV or download the synthetic template to begin.")
        if st.session_state.live_result is not None: live_summary(st.session_state.live_result)
        return
    try:
        data = read_and_validate_csv(upload.getvalue())
    except InputValidationError as error:
        st.error(str(error)); return
    st.success(f"Schema valid: {len(data):,} daily observations across {data[['id','study_interval']].drop_duplicates().shape[0]} participant intervals.")
    segment = st.selectbox("Participant interval", available_segments(data), format_func=lambda item:segment_label(*item), key="live_segment")
    days = data.loc[(data["id"] == segment[0]) & (data["study_interval"] == segment[1]), "day_in_study"].tolist()
    day = st.selectbox("Analysis day", days, key="live_day")
    with st.expander("Inspect selected raw daily row"):
        st.dataframe(data.loc[(data["id"] == segment[0]) & (data["study_interval"] == segment[1]) & (data["day_in_study"] == day), list(REQUIRED_COLUMNS)], width="stretch", hide_index=True)
    if st.button("Run live base-model test", type="primary", width="stretch"):
        try:
            with st.spinner("Loading verified CatBoost model and computing local explanations…"):
                result = predict_live(cached_model(), data, segment[0], segment[1], day)
            st.session_state.live_result = result
            st.session_state.analysis_mode = "live"
            st.session_state.benchmark_selection = None
            st.rerun()
        except (InputValidationError, ModelIntegrityError, RuntimeError) as error:
            st.error(str(error))
    if st.session_state.live_result is not None:
        live_summary(st.session_state.live_result)


def shap_chart(result: LiveInference) -> go.Figure:
    positions = np.argsort(np.max(np.abs(result.shap_values), axis=0))[::-1][:20]
    matrix = result.shap_values[:, positions].T
    limit = float(max(np.max(np.abs(matrix)), 0.01))
    fig = go.Figure(go.Heatmap(z=matrix, x=list(PHASES), y=[result.feature_names[i] for i in positions], zmid=0, zmin=-limit, zmax=limit, colorscale=[[0,"#4269a9"],[.48,"#dbe5f3"],[.5,"#fbfbfd"],[.52,"#f4dbe5"],[1,"#974066"]], colorbar={"title":"SHAP value"}, hovertemplate="<b>%{y}</b><br>%{x}<br>SHAP value: %{z:.4f}<extra></extra>"))
    fig.update_layout(height=610, margin={"l":12,"r":16,"t":10,"b":12}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family":"Inter, sans-serif","color":"#474554"}, xaxis={"side":"top","showgrid":False}, yaxis={"autorange":"reversed","showgrid":False})
    return fig


def render_live_explanation(result: LiveInference) -> None:
    header("Local interpretability", "Explainability analysis", "These are genuine local TreeSHAP contributions from the supplied base CatBoost model. They explain raw class probabilities, not a causal biological mechanism or the unavailable full reference pipeline.")
    st.markdown(f"<span class='hx-pill'>Live result · {escape(result.participant_id)} · day {escape(str(result.day_in_study))}</span>", unsafe_allow_html=True)
    details, matrix = st.columns((0.9, 1.7), gap="large")
    predicted_index = PHASES.index(result.predicted_phase)
    with details:
        with st.container(border=True):
            st.markdown(f"<p class='hx-kicker'>Raw base-model outcome</p><div class='hx-card-title'>{escape(result.predicted_phase)}</div>", unsafe_allow_html=True)
            st.metric("Highest probability", f"{max(result.probabilities):.0%}")
            st.caption("No conformal no-call or temporal decoding is applied.")
            st.markdown("<p class='hx-kicker'>Strongest selected-class contributions</p>", unsafe_allow_html=True)
            for index in np.argsort(np.abs(result.shap_values[predicted_index]))[::-1][:8]:
                value = float(result.shap_values[predicted_index, index])
                colour = "#974066" if value >= 0 else "#4269a9"
                direction = "supports" if value >= 0 else "opposes"
                st.markdown(f"<div class='hx-feature'><div class='hx-feature-name'>{escape(result.feature_names[index])}</div><div style='color:{colour};font-family:JetBrains Mono,monospace;font-size:.81rem'>{value:+.4f} · {direction}</div></div>", unsafe_allow_html=True)
    with matrix:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>SHAP feature-weight matrix</p>", unsafe_allow_html=True)
            st.plotly_chart(shap_chart(result), width="stretch", config={"displaylogo":False})
            st.caption("Rose supports a phase probability; blue opposes it. Values are local to the selected daily row.")
    st.markdown("<div class='hx-warning'><strong>Interpretation boundary.</strong> SHAP describes how this base CatBoost model used engineered symptom, wearable, and history features. It is associative, not causal, and is not evidence of an individual’s endocrine condition.</div>", unsafe_allow_html=True)


def render_benchmark_explanation(selection: tuple[int, int]) -> None:
    row = benchmark().loc[lambda frame:(frame["id"] == selection[0]) & (frame["day_in_study"] == selection[1])]
    if len(row) != 1:
        st.error("The selected benchmark observation is unavailable."); return
    record = row.iloc[0]
    header("Published result detail", "Explainability analysis", "This screen presents a published held-out prediction. The released result row contains phase probabilities but not the original engineered inputs or local SHAP values.")
    st.markdown(f"<span class='hx-pill'>Benchmark participant {int(record['id'])} · study day {int(record['day_in_study'])}</span>", unsafe_allow_html=True)
    summary, chart = st.columns((0.9, 1.6), gap="large")
    with summary:
        with st.container(border=True):
            st.markdown(f"<p class='hx-kicker'>Held-out evaluation</p><div class='hx-card-title'>{escape(str(record['pred']))}</div>", unsafe_allow_html=True)
            st.metric("Reference label", str(record["phase"]))
            st.caption("Correct" if record["pred"] == record["phase"] else "Incorrect held-out prediction")
            st.markdown(f"<p class='hx-small'>Single-stage comparator: <strong>{escape(str(record['pred_single_stage']))}</strong></p>", unsafe_allow_html=True)
    with chart:
        with st.container(border=True):
            st.plotly_chart(probability_chart([record[f"proba_{phase}"] for phase in PHASES], "Published reference probabilities"), width="stretch", config={"displaylogo":False})
    st.info("Local SHAP cannot be reconstructed from this OOF Parquet row. It would require the original daily features and the model weights used for that held-out fold. Use Live Base Model Test for genuine local SHAP.", icon="ℹ")


def render_explainability() -> None:
    if st.session_state.analysis_mode == "live" and st.session_state.live_result is not None:
        render_live_explanation(st.session_state.live_result); return
    if st.session_state.analysis_mode == "benchmark" and st.session_state.benchmark_selection is not None:
        render_benchmark_explanation(st.session_state.benchmark_selection); return
    header("Local interpretability", "Explainability analysis", "Run a live base-model test to inspect local CatBoost TreeSHAP, or select a published benchmark day to review its available probability evidence.")
    left, right = st.columns(2, gap="large")
    with left:
        if st.button("Open Live Model Test", type="primary", width="stretch"): navigate("Analyze"); st.rerun()
    with right:
        if st.button("Open Cohort Insights", width="stretch"): navigate("Cohort Insights"); st.rerun()


def confusion_chart(frame: pd.DataFrame) -> go.Figure:
    matrix = pd.crosstab(frame["phase"], frame["pred"]).reindex(index=PHASES, columns=PHASES, fill_value=0)
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=list(PHASES), y=list(PHASES), colorscale=[[0,"#f7f5ff"],[1,"#5a45cb"]], text=matrix.to_numpy(), texttemplate="%{text}", hovertemplate="Reference: %{y}<br>Prediction: %{x}<br>Days: %{z}<extra></extra>"))
    fig.update_layout(height=370, margin={"l":10,"r":10,"t":20,"b":10}, paper_bgcolor="rgba(0,0,0,0)", font={"family":"Inter, sans-serif","color":"#474554"}, xaxis_title="Reference-model prediction", yaxis_title="Benchmark label")
    return fig


def render_cohort() -> None:
    header("Published held-out results", "Cohort Insights", "Explore the colleague’s 42-participant leave-one-subject-out benchmark. These fixed evaluation outputs are never combined with a researcher’s uploaded CSV.")
    data = benchmark()
    accuracy = float((data["phase"] == data["pred"]).mean())
    single = float((data["phase"] == data["pred_single_stage"]).mean())
    metrics = st.columns(4)
    with metrics[0]: st.metric("Participants", data["id"].nunique())
    with metrics[1]: st.metric("Held-out days", f"{len(data):,}")
    with metrics[2]: st.metric("Reference accuracy", f"{accuracy:.1%}")
    with metrics[3]: st.metric("Single-stage accuracy", f"{single:.1%}")
    agreement, distribution = st.columns((1.25, 1), gap="large")
    with agreement:
        with st.container(border=True): st.plotly_chart(confusion_chart(data), width="stretch", config={"displaylogo":False})
    with distribution:
        with st.container(border=True):
            counts = data["phase"].value_counts().reindex(PHASES, fill_value=0)
            fig = go.Figure(go.Bar(x=list(PHASES), y=counts.tolist(), marker_color=["#5a45cb", "#726ea5", "#974066", "#5c47cd"]))
            fig.update_layout(title={"text":"Benchmark label distribution","font":{"family":"Playfair Display, Georgia, serif","size":18}}, height=370, margin={"l":10,"r":10,"t":40,"b":10}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"family":"Inter, sans-serif","color":"#474554"}, yaxis={"gridcolor":"#ececf0"})
            st.plotly_chart(fig, width="stretch", config={"displaylogo":False})
    st.write("")
    with st.container(border=True):
        st.markdown("<p class='hx-kicker'>Participant-day drill-down</p>", unsafe_allow_html=True)
        participant = st.selectbox("Benchmark participant", sorted(data["id"].unique().tolist()), key="benchmark_participant")
        participant_days = data.loc[data["id"] == participant]
        day = st.selectbox("Study day", participant_days["day_in_study"].tolist(), key="benchmark_day")
        record = participant_days.loc[participant_days["day_in_study"] == day].iloc[0]
        summary, trajectory = st.columns((0.85, 1.75), gap="large")
        with summary:
            st.markdown(f"<div class='hx-card-title'>{escape(str(record['pred']))}</div>", unsafe_allow_html=True)
            st.metric("Benchmark label", str(record["phase"]))
            st.caption("Correct" if record["pred"] == record["phase"] else "Incorrect held-out prediction")
            if st.button("Open published detail", type="primary", width="stretch"):
                st.session_state.analysis_mode = "benchmark"
                st.session_state.benchmark_selection = (int(participant), int(day))
                navigate("Explainability"); st.rerun()
        with trajectory:
            fig = go.Figure()
            for phase, colour in zip(PHASES, ("#5a45cb", "#726ea5", "#974066", "#5c47cd")):
                fig.add_trace(go.Scatter(x=participant_days["day_in_study"], y=participant_days[f"proba_{phase}"], name=phase, mode="lines", line={"color":colour}))
            fig.add_vline(x=day, line_dash="dot", line_color="#191c1d")
            fig.update_layout(title={"text":"Published probability trajectory","font":{"family":"Playfair Display, Georgia, serif","size":18}}, height=330, margin={"l":10,"r":10,"t":40,"b":10}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis={"range":[0,1],"tickformat":".0%","gridcolor":"#ececf0"}, font={"family":"Inter, sans-serif","color":"#474554"}, legend={"orientation":"h","y":-0.2})
            st.plotly_chart(fig, width="stretch", config={"displaylogo":False})
    directory = data[["id","day_in_study","phase","pred","pred_single_stage"]].copy()
    directory["correct"] = directory["phase"] == directory["pred"]
    st.dataframe(directory, width="stretch", hide_index=True)


def render_methodology() -> None:
    header("Transparency & reproducibility", "Methodology", "HormoneXAI separates a published held-out benchmark explorer from a local live test of the supplied base CatBoost classifier.")
    cards = (
        ("Live base classifier", "CatBoost multiclass model with 500 trees, four encoded classes, source-aligned daily rolling features, and past-only temperature/resting-HR anchors.", "SHA-256 " + MODEL_SHA256[:12] + "…"),
        ("Benchmark source", "The bundled OOF reference results contain 3,110 held-out daily predictions from 42 participants. They are evaluation outputs, not a model or input dataset.", "LOSO benchmark release"),
        ("Known boundaries", "The current weight does not include a fertility-detector model, HSMM duration priors, conformal calibration, or hormone-regression branch.", "Interim base model only"),
    )
    for column, (title, copy, label) in zip(st.columns(3, gap="large"), cards):
        with column:
            with st.container(border=True):
                st.markdown(f"<p class='hx-kicker'>Documentation</p><div class='hx-card-title'>{escape(title)}</div><p class='hx-small'>{escape(copy)}</p><span class='hx-pill'>{escape(label)}</span>", unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        st.markdown("<p class='hx-kicker'>Live CSV contract</p>", unsafe_allow_html=True)
        st.code("Required keys: id, study_interval, day_in_study\nSymptoms: flow_volume, cramps, bloating, moodswing, sorebreasts, fatigue, headaches, appetite, stress\nWearables/CGM: rhr_value, sleep_resting_heart_rate, hr_bpm_mean, hrv_rmssd_mean,\nresp_full_sleep_breathing_rate, temp_nightly_temperature,\nwtemp_temperature_diff_from_baseline, stress_stress_score, sleep_overall_score,\ncgm_glucose_value_mean\nDerived: days_since_bleed from flow_volume", language="text")
        st.markdown("<div class='hx-warning'><strong>Research and privacy boundary.</strong> Only upload data you are authorized to process, remove direct identifiers, and do not use outputs for diagnosis, treatment, or fertility decisions. Uploaded data remains in the active Streamlit session only.</div>", unsafe_allow_html=True)


@st.dialog("Welcome to HormoneXAI")
def welcome() -> None:
    steps = (
        ("happy.png", "Explore two research paths", "Use Cohort Insights to inspect published held-out benchmark outcomes, or open Live Base Model Test to evaluate a consented, non-identifying daily CSV."),
        ("insightful.png", "Test the supplied base model", "HormoneXAI derives source-aligned rolling and anchor features from daily symptoms, wearable signals, and flow history before returning raw four-phase probabilities."),
        ("thoughtful.png", "Read the evidence carefully", "Live results include genuine local TreeSHAP. Benchmark rows contain published probabilities only. Neither route is diagnostic or a substitute for clinical judgement."),
    )
    step = st.session_state.guide_step
    image_name, title, copy = steps[step]
    image, text = st.columns((1, 1.45), gap="large")
    with image:
        path = ASSET_DIR / image_name
        if path.exists(): st.image(str(path), width="stretch")
    with text:
        st.markdown(f"<p class='hx-kicker'>A quick orientation · {step + 1} / 3</p><div class='hx-card-title'>{escape(title)}</div><p class='hx-small'>{escape(copy)}</p>", unsafe_allow_html=True)
        st.progress((step + 1) / 3)
    previous, skip, next_step = st.columns(3)
    with previous:
        if step and st.button("Back", width="stretch"):
            st.session_state.guide_step -= 1; st.rerun()
    with skip:
        if st.button("Skip tour", width="stretch"):
            st.session_state.tour_complete = True; st.session_state.guide_step = 0; navigate("Dashboard"); st.rerun()
    with next_step:
        label = "Start exploring" if step == len(steps) - 1 else "Next"
        if st.button(label, type="primary", width="stretch"):
            if step == len(steps) - 1:
                st.session_state.tour_complete = True; st.session_state.guide_step = 0; navigate("Dashboard")
            else:
                st.session_state.guide_step += 1
            st.rerun()


def main() -> None:
    init_state()
    inject_css()
    nav()
    {
        "Dashboard": render_dashboard,
        "Analyze": render_analyze,
        "Explainability": render_explainability,
        "Cohort Insights": render_cohort,
        "Methodology": render_methodology,
    }[st.session_state.route]()
    if not st.session_state.tour_complete:
        welcome()


if __name__ == "__main__":
    main()
