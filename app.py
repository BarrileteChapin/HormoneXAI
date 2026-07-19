"""HormoneXAI — a synthetic, research-use-only Streamlit prototype.

The app deliberately separates the presentation layer from ``generate_preview``.
When the validated model is available, replace that adapter while keeping the UI
contract (label, confidence, SHAP matrix, version, and provenance) intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Final

import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="HormoneXAI | Research workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


ROOT: Final = Path(__file__).resolve().parent
ASSET_DIR: Final = ROOT / "Design" / "stitch_hormonal_state_analytics" / "images"

ROUTES: Final = (
    "Dashboard",
    "Analyze",
    "Explainability",
    "Cohort Insights",
    "Methodology",
)
TIME_WINDOWS: Final = ("Current 24 h", "Next 7 d", "Next 30 d")
FEATURES: Final = (
    "Cortisol awakening rise",
    "Cortisol rhythm variability",
    "Heart-rate variability",
    "Skin-temperature deviation",
    "Sleep regularity",
    "Electrodermal activity",
)


@dataclass(frozen=True)
class SyntheticRecord:
    """A privacy-safe record representing the future model-input contract."""

    record_id: str
    study_arm: str
    collection_window: str
    summary: str
    values: dict[str, str]
    state_label: str
    confidence: float
    shift: float
    review_note: str


@dataclass(frozen=True)
class PredictionPreview:
    """The shape the eventual model adapter must return to the UI."""

    state_label: str
    confidence: float
    narrative: str
    shap_matrix: tuple[tuple[float, ...], ...]
    model_version: str
    provenance: str


RECORDS: Final = (
    SyntheticRecord(
        "HX-ALPHA-014",
        "Circadian baseline",
        "72 h wearable stream",
        "A regular sleep-wake rhythm with a clear morning activation pattern.",
        {
            "Cortisol awakening rise": "+17% from baseline",
            "Cortisol rhythm variability": "Low variation",
            "Heart-rate variability": "61 ms",
            "Skin-temperature deviation": "+0.1 °C",
            "Sleep regularity": "92%",
            "Electrodermal activity": "Within reference band",
        },
        "Regulated circadian pattern",
        0.91,
        -0.24,
        "No data-quality review suggested.",
    ),
    SyntheticRecord(
        "HX-ALPHA-021",
        "Stress-response observation",
        "72 h wearable stream",
        "More variable overnight recovery signals and a delayed morning rhythm.",
        {
            "Cortisol awakening rise": "+4% from baseline",
            "Cortisol rhythm variability": "Elevated variation",
            "Heart-rate variability": "38 ms",
            "Skin-temperature deviation": "+0.4 °C",
            "Sleep regularity": "68%",
            "Electrodermal activity": "Elevated overnight",
        },
        "Elevated stress-response pattern",
        0.84,
        0.31,
        "Review the overnight wearable segment before interpretation.",
    ),
    SyntheticRecord(
        "HX-BETA-006",
        "Recovery observation",
        "72 h wearable stream",
        "A stable waking rhythm with reduced recovery consistency across two nights.",
        {
            "Cortisol awakening rise": "+11% from baseline",
            "Cortisol rhythm variability": "Moderate variation",
            "Heart-rate variability": "45 ms",
            "Skin-temperature deviation": "+0.3 °C",
            "Sleep regularity": "74%",
            "Electrodermal activity": "Mildly elevated",
        },
        "Reduced recovery signal",
        0.78,
        0.17,
        "One short signal gap was interpolated for this demo.",
    ),
    SyntheticRecord(
        "HX-BETA-019",
        "Circadian baseline",
        "72 h wearable stream",
        "A low-variance rhythm with consistent sleep timing and recovery markers.",
        {
            "Cortisol awakening rise": "+15% from baseline",
            "Cortisol rhythm variability": "Low variation",
            "Heart-rate variability": "58 ms",
            "Skin-temperature deviation": "0.0 °C",
            "Sleep regularity": "89%",
            "Electrodermal activity": "Within reference band",
        },
        "Regulated circadian pattern",
        0.88,
        -0.15,
        "No data-quality review suggested.",
    ),
    SyntheticRecord(
        "HX-GAMMA-004",
        "Stress-response observation",
        "72 h wearable stream",
        "A compressed overnight recovery period and variable autonomic signal.",
        {
            "Cortisol awakening rise": "Not collected",
            "Cortisol rhythm variability": "Elevated variation",
            "Heart-rate variability": "35 ms",
            "Skin-temperature deviation": "+0.5 °C",
            "Sleep regularity": "61%",
            "Electrodermal activity": "Elevated overnight",
        },
        "Elevated stress-response pattern",
        0.73,
        0.43,
        "Cortisol awakening feature is unavailable in this synthetic record.",
    ),
    SyntheticRecord(
        "HX-GAMMA-011",
        "Recovery observation",
        "72 h wearable stream",
        "Mild sleep-timing variation with otherwise steady autonomic biosignals.",
        {
            "Cortisol awakening rise": "+10% from baseline",
            "Cortisol rhythm variability": "Moderate variation",
            "Heart-rate variability": "49 ms",
            "Skin-temperature deviation": "+0.2 °C",
            "Sleep regularity": "79%",
            "Electrodermal activity": "Within reference band",
        },
        "Reduced recovery signal",
        0.76,
        0.08,
        "No data-quality review suggested.",
    ),
)

RECORD_BY_ID: Final = {record.record_id: record for record in RECORDS}


def inject_css() -> None:
    """Apply the local Clinical Humanism interpretation of the design reference."""

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&family=Playfair+Display:wght@500;600;700&display=swap');
        :root { --hx-indigo: #5a45cb; --hx-rose: #974066; --hx-ink: #191c1d; --hx-muted: #5c5a69; --hx-line: #dfe0e5; --hx-paper: #f8f9fa; }
        .stApp { background: #f8f9fa; color: var(--hx-ink); }
        #MainMenu, footer, [data-testid="stHeader"] { visibility: hidden; }
        .block-container { max-width: 1280px; padding-top: 2.75rem; padding-bottom: 4rem; }
        [data-testid="stSidebar"] { background: rgba(255,255,255,.94); border-right: 1px solid #e7e8e9; }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.75rem; }
        h1, h2, h3 { font-family: 'Playfair Display', Georgia, serif !important; color: var(--hx-ink) !important; }
        p, div, span, button, input { font-family: 'Inter', sans-serif; }
        [data-testid="stMetric"] { background: #fff; border-radius: 14px; padding: 1.1rem 1.2rem; min-height: 126px; box-shadow: 0 4px 20px rgba(33,29,79,.045); }
        [data-testid="stMetricLabel"] { color: var(--hx-muted); font-size: .77rem; letter-spacing: .07em; text-transform: uppercase; }
        [data-testid="stMetricValue"] { font-family: 'Playfair Display', Georgia, serif; color: var(--hx-indigo); }
        [data-testid="stVerticalBlockBorderWrapper"] { border: 0 !important; border-radius: 14px !important; box-shadow: 0 4px 20px rgba(33,29,79,.055); background: #fff; }
        [data-testid="stSidebar"] .stRadio label { padding: .32rem 0; color: #474554; }
        [data-testid="stSidebar"] .stRadio label:has(input:checked) { color: var(--hx-indigo); font-weight: 700; }
        .hx-brand { font-family: 'Playfair Display', Georgia, serif; font-size: 1.55rem; font-weight: 700; color: var(--hx-indigo); line-height: 1.1; }
        .hx-kicker { color: var(--hx-indigo); font-family: 'JetBrains Mono', monospace; font-size: .72rem; font-weight: 500; letter-spacing: .11em; text-transform: uppercase; }
        .hx-subtitle { color: var(--hx-muted); font-size: 1.05rem; line-height: 1.7; max-width: 760px; }
        .hx-pill { display: inline-block; color: #442bb5; background: #e5deff; border-radius: 999px; padding: .3rem .65rem; font: 500 .68rem 'JetBrains Mono', monospace; letter-spacing: .06em; text-transform: uppercase; }
        .hx-warning { border-left: 3px solid #974066; background: #fff6f9; padding: .8rem 1rem; border-radius: 0 8px 8px 0; color: #5f2440; line-height: 1.55; }
        .hx-card-title { font-family: 'Playfair Display', Georgia, serif; font-size: 1.35rem; color: var(--hx-ink); margin: .15rem 0 .3rem; }
        .hx-small { color: var(--hx-muted); font-size: .87rem; line-height: 1.55; }
        .hx-divider { height: 1px; background: #ececf0; margin: .6rem 0 1rem; }
        .hx-feature { border-bottom: 1px solid #eef0f2; padding: .58rem 0; }
        .hx-feature:last-child { border-bottom: 0; }
        .hx-feature-name { color: #303036; font-weight: 600; font-size: .91rem; }
        .hx-feature-value { color: #5c47cd; font-family: 'JetBrains Mono', monospace; font-size: .81rem; }
        .stButton > button, [data-testid="stDownloadButton"] > button { border-radius: 8px; min-height: 44px; font-weight: 600; }
        .stButton > button[kind="primary"] { background: #5a45cb; border-color: #5a45cb; }
        .stButton > button[kind="primary"]:hover { background: #442bb5; border-color: #442bb5; }
        .stSelectbox [data-baseweb="select"] > div { border-radius: 8px; border-color: #c9c4d6; }
        [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
        @media (max-width: 768px) {
            .block-container { padding: 1.2rem 1rem 5rem; }
            .hx-subtitle { font-size: .96rem; }
            [data-testid="stSidebar"] { min-width: 17.5rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_route(route: str, record_id: str | None = None) -> None:
    """Schedule a route change before the next run creates its navigation widgets."""

    st.session_state.pending_route = route
    if record_id:
        st.session_state.pending_record_id = record_id


def initialise_session() -> None:
    defaults = {
        "route": "Dashboard",
        "sidebar_route": "Dashboard",
        "mobile_route": "Dashboard",
        "selected_record_id": RECORDS[0].record_id,
        "analysis_selector": RECORDS[0].record_id,
        "analysis_record_id": None,
        "tour_complete": False,
        "guide_step": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    pending_route = st.session_state.pop("pending_route", None)
    if pending_route in ROUTES:
        st.session_state.route = pending_route
        st.session_state.sidebar_route = pending_route
        st.session_state.mobile_route = pending_route

    pending_record = st.session_state.pop("pending_record_id", None)
    if pending_record in RECORD_BY_ID:
        st.session_state.selected_record_id = pending_record
        st.session_state.analysis_selector = pending_record
        st.session_state.analysis_record_id = None


def sidebar_changed() -> None:
    route = st.session_state.sidebar_route
    st.session_state.route = route
    st.session_state.mobile_route = route


def mobile_changed() -> None:
    route = st.session_state.mobile_route
    st.session_state.route = route
    st.session_state.sidebar_route = route


def render_navigation() -> None:
    with st.sidebar:
        logo = ASSET_DIR / "logo.png"
        if logo.exists():
            st.image(str(logo), width=56)
        st.markdown("<div class='hx-brand'>HormoneXAI</div>", unsafe_allow_html=True)
        st.caption("Clinical Humanism Portal · Research prototype")
        st.divider()
        st.radio(
            "Research workspace",
            ROUTES,
            key="sidebar_route",
            on_change=sidebar_changed,
            label_visibility="visible",
        )
        st.divider()
        st.markdown("<span class='hx-pill'>Synthetic data only</span>", unsafe_allow_html=True)
        st.caption("No clinical decision support. Model outputs are simulated.")
        if st.button("✦  Replay guide", use_container_width=True):
            st.session_state.guide_step = 0
            st.session_state.tour_complete = False

    # This compact control remains usable on narrow screens when the sidebar
    # collapses into Streamlit's mobile menu, while also acting as a compact
    # visible route switcher on desktop.
    st.radio(
        "Quick navigation",
        ROUTES,
        horizontal=True,
        key="mobile_route",
        on_change=mobile_changed,
        label_visibility="collapsed",
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f"<p class='hx-kicker'>{kicker}</p>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<p class='hx-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


def record_label(record_id: str) -> str:
    record = RECORD_BY_ID[record_id]
    return f"{record.record_id} · {record.study_arm}"


def selected_record() -> SyntheticRecord:
    return RECORD_BY_ID[st.session_state.selected_record_id]


def generate_preview(record: SyntheticRecord) -> PredictionPreview:
    """Mock adapter; replace its body with the validated model integration later."""

    base = (
        (-0.47, -0.29, -0.14),
        (0.18, 0.33, 0.44),
        (-0.19, -0.28, -0.34),
        (0.05, 0.12, 0.20),
        (-0.33, -0.40, -0.48),
        (0.13, 0.24, 0.31),
    )
    matrix = tuple(
        tuple(round(value + record.shift * (0.58 if col == 2 else 0.34), 2) for col, value in enumerate(row))
        for row in base
    )
    local_weights = [row[2] for row in matrix]
    positive_index = max(range(len(local_weights)), key=lambda index: local_weights[index])
    negative_index = min(range(len(local_weights)), key=lambda index: local_weights[index])
    narrative = (
        f"For this simulated preview, {FEATURES[positive_index].lower()} contributes most toward "
        f"the displayed pattern, while {FEATURES[negative_index].lower()} contributes in the opposite direction. "
        "These feature attributions describe the mock model behaviour only; they do not establish physiology or causation."
    )
    return PredictionPreview(
        state_label=record.state_label,
        confidence=record.confidence,
        narrative=narrative,
        shap_matrix=matrix,
        model_version="Preview adapter · v0.1",
        provenance="Bundled synthetic wearable biosignal dataset · 72 h observation window",
    )


def preview_for_selected_record() -> PredictionPreview | None:
    record_id = st.session_state.analysis_record_id
    if record_id is None or record_id not in RECORD_BY_ID:
        return None
    return generate_preview(RECORD_BY_ID[record_id])


def render_dashboard() -> None:
    render_page_header(
        "Research workspace",
        "Research Dashboard",
        "Begin with a privacy-safe demonstration record, then trace every simulated prediction back to the biosignal features that shaped it.",
    )
    st.markdown("<span class='hx-pill'>Synthetic demonstration dataset</span>", unsafe_allow_html=True)
    st.write("")

    metrics = st.columns(4)
    with metrics[0]:
        st.metric("Representative records", "6", "of 186 synthetic")
    with metrics[1]:
        st.metric("Biosignal features", "6", "wearable-derived")
    with metrics[2]:
        st.metric("Observation window", "72 h", "per record")
    with metrics[3]:
        st.metric("Model status", "Preview", "integration pending")

    st.write("")
    main, context = st.columns((1.65, 1), gap="large")
    with main:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Suggested next step</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-card-title'>Explore one biosignal record</div>", unsafe_allow_html=True)
            st.markdown(
                "<p class='hx-small'>Select a synthetic wearable record, generate a transparent preview, and inspect its signed SHAP feature weights.</p>",
                unsafe_allow_html=True,
            )
            if st.button("Analyze a demo record  →", type="primary"):
                set_route("Analyze")
                st.rerun()
        st.write("")
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Research-use reminder</p>", unsafe_allow_html=True)
            st.markdown(
                "<div class='hx-warning'><strong>Not for diagnosis or treatment.</strong> This prototype uses fabricated records and generated outputs to demonstrate the workflow before model integration.</div>",
                unsafe_allow_html=True,
            )

    with context:
        record = selected_record()
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Current workspace</p>", unsafe_allow_html=True)
            st.markdown(f"<div class='hx-card-title'>{record.record_id}</div>", unsafe_allow_html=True)
            st.markdown(f"<p class='hx-small'>{record.summary}</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-divider'></div>", unsafe_allow_html=True)
            st.markdown(f"<p class='hx-small'><strong>Arm:</strong> {record.study_arm}<br><strong>Window:</strong> {record.collection_window}</p>", unsafe_allow_html=True)
            if st.button("Open selected record", use_container_width=True):
                set_route("Analyze")
                st.rerun()


def render_analyze() -> None:
    render_page_header(
        "Individual record analysis",
        "Select a biosignal record",
        "Choose a representative synthetic record to inspect the available wearable-derived features before generating a research preview.",
    )

    record_id = st.selectbox(
        "Synthetic record",
        options=tuple(RECORD_BY_ID),
        format_func=record_label,
        key="analysis_selector",
    )
    if record_id != st.session_state.selected_record_id:
        st.session_state.selected_record_id = record_id
        st.session_state.analysis_record_id = None

    record = selected_record()
    left, right = st.columns((1.15, 1), gap="large")
    with left:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Record context</p>", unsafe_allow_html=True)
            st.markdown(f"<div class='hx-card-title'>{record.record_id}</div>", unsafe_allow_html=True)
            st.markdown(f"<p class='hx-small'>{record.summary}</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-divider'></div>", unsafe_allow_html=True)
            st.markdown(
                f"<p class='hx-small'><strong>Study arm:</strong> {record.study_arm}<br><strong>Collection window:</strong> {record.collection_window}<br><strong>Record status:</strong> Synthetic / privacy-safe</p>",
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Input availability</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-card-title'>6 wearable biosignals</div>", unsafe_allow_html=True)
            missing = sum(value == "Not collected" for value in record.values.values())
            st.markdown(
                f"<p class='hx-small'>{'All features are present.' if not missing else f'{missing} feature is unavailable and will be displayed as missing.'} The preview adapter can tolerate missing values, but the eventual model must document its own handling.</p>",
                unsafe_allow_html=True,
            )

    st.write("")
    with st.container(border=True):
        st.markdown("<p class='hx-kicker'>Available feature snapshot</p>", unsafe_allow_html=True)
        feature_columns = st.columns(2, gap="large")
        midpoint = (len(record.values) + 1) // 2
        for column, items in zip(feature_columns, (list(record.values.items())[:midpoint], list(record.values.items())[midpoint:])):
            with column:
                for feature, value in items:
                    display = "— unavailable" if value == "Not collected" else value
                    st.markdown(
                        f"<div class='hx-feature'><div class='hx-feature-name'>{feature}</div><div class='hx-feature-value'>{display}</div></div>",
                        unsafe_allow_html=True,
                    )

    st.write("")
    action, note = st.columns((1, 1.7), gap="large")
    with action:
        if st.button("Generate research preview  ✦", type="primary", use_container_width=True):
            st.session_state.analysis_record_id = record.record_id
            st.rerun()
    with note:
        st.markdown(
            "<div class='hx-warning'><strong>Simulated until model integration.</strong> Clicking this creates a deterministic mock prediction and SHAP explanation from the selected synthetic record.</div>",
            unsafe_allow_html=True,
        )

    preview = preview_for_selected_record()
    if preview and st.session_state.analysis_record_id == record.record_id:
        st.write("")
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Research preview · simulated output</p>", unsafe_allow_html=True)
            result, interpretation = st.columns((0.8, 1.7), gap="large")
            with result:
                st.markdown(f"<div class='hx-card-title'>{preview.state_label}</div>", unsafe_allow_html=True)
                st.metric("Mock confidence", f"{preview.confidence:.0%}")
            with interpretation:
                st.markdown("<p class='hx-small'><strong>Interpretation:</strong> " + preview.narrative + "</p>", unsafe_allow_html=True)
                if st.button("Inspect SHAP feature weights  →", type="primary"):
                    set_route("Explainability")
                    st.rerun()


def heatmap_figure(preview: PredictionPreview) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=preview.shap_matrix,
            x=TIME_WINDOWS,
            y=FEATURES,
            zmid=0,
            zmin=-0.75,
            zmax=0.75,
            colorscale=[
                [0.0, "#4269a9"],
                [0.46, "#dbe5f3"],
                [0.50, "#fbfbfd"],
                [0.54, "#f4dbe5"],
                [1.0, "#974066"],
            ],
            colorbar={"title": "SHAP weight", "tickvals": [-0.75, 0, 0.75], "ticktext": ["Opposes", "Neutral", "Supports"]},
            hovertemplate="<b>%{y}</b><br>%{x}<br>SHAP weight: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=420,
        margin={"l": 12, "r": 18, "t": 12, "b": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#474554"},
        xaxis={"side": "top", "showgrid": False, "zeroline": False},
        yaxis={"showgrid": False, "zeroline": False, "autorange": "reversed"},
    )
    return fig


def render_explainability() -> None:
    render_page_header(
        "Local interpretability",
        "Explainability analysis",
        "Inspect the signed SHAP feature-weight matrix for the selected synthetic record. Positive and negative values show a direction within this mock model—not a causal biological relationship.",
    )
    preview = preview_for_selected_record()
    if preview is None:
        st.info("Generate a research preview for a synthetic record before opening its SHAP explanation.", icon="ℹ")
        if st.button("Choose a demo record  →", type="primary"):
            set_route("Analyze")
            st.rerun()
        return

    record = RECORD_BY_ID[st.session_state.analysis_record_id]
    st.markdown(f"<span class='hx-pill'>{record.record_id} · {record.collection_window}</span>", unsafe_allow_html=True)
    st.write("")
    narrative, confidence = st.columns((2.1, 1), gap="large")
    with narrative:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Predicted hormonal state · simulated</p>", unsafe_allow_html=True)
            st.markdown(f"<div class='hx-card-title'>{preview.state_label}</div>", unsafe_allow_html=True)
            st.markdown(f"<p class='hx-small'>{preview.narrative}</p>", unsafe_allow_html=True)
    with confidence:
        with st.container(border=True):
            st.metric("Mock confidence", f"{preview.confidence:.0%}")
            st.caption("Preview adapter only · not a clinical assessment")

    st.write("")
    primary, details = st.columns((1.7, 1), gap="large")
    local_weights = [row[2] for row in preview.shap_matrix]
    with primary:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>SHAP feature-weight matrix</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-card-title'>Signed local contributions</div>", unsafe_allow_html=True)
            st.plotly_chart(heatmap_figure(preview), use_container_width=True, config={"displaylogo": False})
            st.markdown(
                "<p class='hx-small'><strong>How to read it:</strong> rose values support the displayed pattern; blue values oppose it; values nearer white have less local influence. Hover each cell for its numeric SHAP weight.</p>",
                unsafe_allow_html=True,
            )
    with details:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Next 30 days · ranked impact</p>", unsafe_allow_html=True)
            ranked = sorted(zip(FEATURES, local_weights), key=lambda item: abs(item[1]), reverse=True)
            for feature, weight in ranked:
                direction = "supports" if weight > 0 else "opposes"
                color = "#974066" if weight > 0 else "#4269a9"
                st.markdown(
                    f"<div class='hx-feature'><div class='hx-feature-name'>{feature}</div><div style='color:{color};font-family:JetBrains Mono,monospace;font-size:.81rem'>{weight:+.2f} · {direction}</div></div>",
                    unsafe_allow_html=True,
                )
    st.write("")
    st.markdown(
        f"<div class='hx-warning'><strong>Interpretation boundary.</strong> SHAP describes how {preview.model_version} weighted this synthetic input. It is associative, not causal, and is not evidence of an individual’s endocrine condition.</div>",
        unsafe_allow_html=True,
    )


def render_cohort_insights() -> None:
    render_page_header(
        "Aggregate demonstration data",
        "Cohort Insights",
        "Compare the representative synthetic records at a glance, then open one record for transparent, individual-level inspection.",
    )
    confidences = [record.confidence for record in RECORDS]
    metrics = st.columns(3)
    with metrics[0]:
        st.metric("Synthetic cohort", "186", "6 representative records")
    with metrics[1]:
        st.metric("Average mock confidence", f"{mean(confidences):.0%}")
    with metrics[2]:
        st.metric("Data-review notes", str(sum("No data" not in r.review_note for r in RECORDS)))

    left, right = st.columns((1.25, 1), gap="large")
    with left:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Representative mock confidence</p>", unsafe_allow_html=True)
            fig = go.Figure(
                go.Bar(
                    x=[record.record_id for record in RECORDS],
                    y=[round(record.confidence * 100) for record in RECORDS],
                    marker_color=["#5a45cb" if record.confidence >= .8 else "#974066" for record in RECORDS],
                    text=[f"{record.confidence:.0%}" for record in RECORDS],
                    textposition="auto",
                    hovertemplate="%{x}<br>Mock confidence: %{y}%<extra></extra>",
                )
            )
            fig.update_layout(
                height=330,
                margin={"l": 8, "r": 8, "t": 8, "b": 8},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis={"range": [0, 100], "title": "Percent", "gridcolor": "#ececf0"},
                xaxis={"title": None},
                font={"family": "Inter, sans-serif", "color": "#474554"},
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    with right:
        with st.container(border=True):
            st.markdown("<p class='hx-kicker'>Use this view responsibly</p>", unsafe_allow_html=True)
            st.markdown("<div class='hx-card-title'>Research context, not clinical impact</div>", unsafe_allow_html=True)
            st.markdown(
                "<p class='hx-small'>These aggregate values are fabricated examples for testing navigation and interpretation. They are not trial outcomes, prevalence estimates, or clinical performance measurements.</p>",
                unsafe_allow_html=True,
            )
            st.markdown("<div class='hx-divider'></div>", unsafe_allow_html=True)
            st.markdown("<p class='hx-small'>Open a record below to update the active analysis workspace.</p>", unsafe_allow_html=True)

    rows = [
        {
            "Record": r.record_id,
            "Study arm": r.study_arm,
            "Simulated state": r.state_label,
            "Mock confidence": f"{r.confidence:.0%}",
            "Data note": r.review_note,
        }
        for r in RECORDS
    ]
    st.write("")
    st.markdown("<p class='hx-kicker'>Representative record directory</p>", unsafe_allow_html=True)
    st.dataframe(rows, use_container_width=True, hide_index=True)
    selected_id = st.selectbox("Open a record in Analyze", tuple(RECORD_BY_ID), format_func=record_label, key="cohort_selector")
    if st.button("Open selected cohort record  →", type="primary"):
        set_route("Analyze", selected_id)
        st.rerun()


def render_methodology() -> None:
    render_page_header(
        "Transparency & reproducibility",
        "Methodology",
        "The workflow is designed to make its data, model status, and explanatory limits legible before a production model is connected.",
    )
    columns = st.columns(3, gap="large")
    content = (
        (
            "Dataset provenance",
            "Bundled records are synthetic wearable-biosignal examples. They contain no patient data and exist only to demonstrate the product flow.",
            "Synthetic biosignal set · demo release 0.1",
        ),
        (
            "Preprocessing placeholder",
            "A validated integration must declare sampling rate, cleaning, missing-value handling, normalization, and feature-windowing before an inference is shown.",
            "Integration specification pending",
        ),
        (
            "Model & SHAP status",
            "Predictions and SHAP weights currently come from a deterministic preview adapter. The UI already expects a model version and provenance field.",
            "Preview adapter · v0.1",
        ),
    )
    for column, (title, copy, label) in zip(columns, content):
        with column:
            with st.container(border=True):
                st.markdown("<p class='hx-kicker'>Documentation</p>", unsafe_allow_html=True)
                st.markdown(f"<div class='hx-card-title'>{title}</div>", unsafe_allow_html=True)
                st.markdown(f"<p class='hx-small'>{copy}</p>", unsafe_allow_html=True)
                st.markdown(f"<span class='hx-pill'>{label}</span>", unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        st.markdown("<p class='hx-kicker'>Model adapter contract</p>", unsafe_allow_html=True)
        st.code(
            "PredictionPreview(\n"
            "    state_label: str,\n"
            "    confidence: float,\n"
            "    narrative: str,\n"
            "    shap_matrix: feature × time-window weights,\n"
            "    model_version: str,\n"
            "    provenance: str,\n"
            ")",
            language="python",
        )
        st.markdown(
            "<div class='hx-warning'><strong>Required before deployment.</strong> Replace the preview adapter only with a validated research model, documented evaluation results, access controls, and an approved policy for handling real biosignal data.</div>",
            unsafe_allow_html=True,
        )


@st.dialog("Welcome to HormoneXAI", width="large")
def render_welcome_dialog() -> None:
    steps = (
        (
            "happy.png",
            "Start with a synthetic record",
            "Choose one privacy-safe wearable-biosignal example. The current workspace is intentionally limited to demonstration data while model integration is pending.",
        ),
        (
            "insightful.png",
            "Review a transparent preview",
            "Generate a deterministic mock hormonal-state prediction. Every result is visibly labelled as simulated and is not a clinical assessment.",
        ),
        (
            "thoughtful.png",
            "Trace the feature weights",
            "Open Explainability to see the signed SHAP matrix. It shows which biosignal features support or oppose the mock model output across time windows.",
        ),
    )
    step = st.session_state.guide_step
    image_name, title, body = steps[step]
    image_col, copy_col = st.columns((0.8, 1.7), gap="large")
    with image_col:
        image_path = ASSET_DIR / image_name
        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
    with copy_col:
        st.markdown(f"<p class='hx-kicker'>A quick orientation · {step + 1} / 3</p>", unsafe_allow_html=True)
        st.markdown(f"<div class='hx-card-title'>{title}</div>", unsafe_allow_html=True)
        st.markdown(f"<p class='hx-small'>{body}</p>", unsafe_allow_html=True)
        st.progress((step + 1) / 3)

    previous, skip, next_step = st.columns((1, 1, 1))
    with previous:
        if step and st.button("Back", use_container_width=True):
            st.session_state.guide_step -= 1
            st.rerun()
    with skip:
        if st.button("Skip tour", use_container_width=True):
            st.session_state.tour_complete = True
            st.session_state.guide_step = 0
            set_route("Dashboard")
            st.rerun()
    with next_step:
        label = "Start exploring" if step == len(steps) - 1 else "Next"
        if st.button(label, type="primary", use_container_width=True):
            if step == len(steps) - 1:
                st.session_state.tour_complete = True
                st.session_state.guide_step = 0
                set_route("Dashboard")
            else:
                st.session_state.guide_step += 1
            st.rerun()


def main() -> None:
    initialise_session()
    inject_css()
    render_navigation()

    routes = {
        "Dashboard": render_dashboard,
        "Analyze": render_analyze,
        "Explainability": render_explainability,
        "Cohort Insights": render_cohort_insights,
        "Methodology": render_methodology,
    }
    routes[st.session_state.route]()

    if not st.session_state.tour_complete:
        render_welcome_dialog()


if __name__ == "__main__":
    main()
