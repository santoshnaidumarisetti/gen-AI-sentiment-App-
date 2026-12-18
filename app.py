"""
Societal Sentiment Towards Generative AI  -  Streamlit front end
================================================================
Front end for the notebook pipeline:
  RoBERTa sentiment  ->  BERTopic themes  ->  weekly sentiment index
  ->  PELT breakpoints  ->  Prophet 6-month forecast

It reads the files the notebook saves in OUTPUT_DIR:
  genai_sentiment_results.csv, weekly_sentiment_index.csv,
  six_month_sentiment_forecast.csv, bertopic_topic_analysis.csv,
  structural_breakpoints.csv, roberta_sentiment_model/, bertopic_model/,
  prophet_model.json
"""
import ast
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="GenAI Media Sentiment",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Look & feel
# --------------------------------------------------------------------------
POS, NEU, NEG = "#1E8E6E", "#8A97A6", "#D1495B"
SENT_COLORS = {"positive": POS, "neutral": NEU, "negative": NEG}
SENT_ORDER = ["negative", "neutral", "positive"]
ACCENT = "#3B4CCA"
HF_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Newsreader', Georgia, serif !important; letter-spacing: -0.01em; }
h1 { font-size: 2.4rem !important; line-height: 1.1 !important; }
.block-container { padding-top: 2.2rem; max-width: 1250px; }
.lede { font-size: 1.05rem; color: #4A5868; max-width: 62ch; margin: -0.4rem 0 1.4rem 0; }
div[data-testid="stMetric"] {
    background: #fff; border: 1px solid #DCE3EB; border-radius: 6px; padding: 14px 16px;
}
div[data-testid="stMetricLabel"] p { color: #5B6B7B; font-size: 0.85rem; }
.verdict {
    border-left: 6px solid var(--c); background: #fff; padding: 16px 20px;
    border-radius: 4px; border-top: 1px solid #DCE3EB; border-right: 1px solid #DCE3EB;
    border-bottom: 1px solid #DCE3EB; margin-bottom: 8px;
}
.verdict .big { font-family: 'Newsreader', Georgia, serif; font-size: 2rem; color: var(--c); line-height: 1.1; }
.verdict .sub { color: #5B6B7B; font-size: 0.92rem; margin-top: 4px; }
.note { color: #5B6B7B; font-size: 0.85rem; }
button[data-baseweb="tab"] { font-weight: 500; }
</style>
""",
    unsafe_allow_html=True,
)


def show(fig):
    """plotly_chart that works on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style(fig, height=380, legend=True):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(family="IBM Plex Sans, sans-serif", size=13, color="#17212C"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=legend,
        legend=dict(orientation="h", y=1.12, x=0),
        title=dict(font=dict(family="Newsreader, Georgia, serif", size=18), x=0),
    )
    fig.update_xaxes(gridcolor="#E4EAF0")
    fig.update_yaxes(gridcolor="#E4EAF0")
    return fig


# --------------------------------------------------------------------------
# Data location + loading
# --------------------------------------------------------------------------
DEFAULT_DIR = os.environ.get("GENAI_OUTPUT_DIR", str(Path(__file__).parent / "outputs"))

FILES = {
    "results": "genai_sentiment_results.csv",
    "weekly": "weekly_sentiment_index.csv",
    "forecast": "six_month_sentiment_forecast.csv",
    "topics": "bertopic_topic_analysis.csv",
    "breaks": "structural_breakpoints.csv",
}


def make_demo_data():
    """Synthetic stand-in so the UI can be explored before the real outputs are wired in."""
    rng = np.random.default_rng(42)
    weeks = pd.date_range("2023-01-02", "2025-06-30", freq="W-MON")
    n = len(weeks)
    base = 0.05 * np.sin(np.arange(n) / 7) - 0.12 + np.linspace(0, 0.1, n)
    base += np.where(np.arange(n) > 60, -0.08, 0)
    topic_names = {
        0: "0_chatgpt_openai_model_launch",
        1: "1_jobs_workers_automation_labor",
        2: "2_copyright_artists_lawsuit_training",
        3: "3_students_education_schools_teachers",
        4: "4_enterprise_productivity_copilot_software",
        5: "5_regulation_eu_safety_act",
    }
    rows = []
    for w, b in zip(weeks, base):
        for _ in range(rng.integers(2, 7)):
            t = int(rng.integers(0, 6))
            shift = {1: -0.25, 2: -0.2, 5: -0.1, 4: 0.2, 0: 0.1}.get(t, 0.0)
            p = np.clip(rng.normal(0.28 + b + shift / 2, 0.12), 0.02, 0.9)
            ng = np.clip(rng.normal(0.28 - b - shift / 2, 0.12), 0.02, 0.9)
            nu = max(1e-3, 1 - p - ng)
            s = np.array([ng, nu, p])
            s = s / s.sum()
            lab = SENT_ORDER[int(s.argmax())]
            rows.append(
                dict(
                    title=f"Demo headline about {topic_names[t].split('_', 1)[1].replace('_', ' ')}",
                    date=w + pd.Timedelta(days=int(rng.integers(0, 7))),
                    domain=rng.choice(["techcrunch.com", "theverge.com", "reuters.com", "wired.com", "bbc.com", "forbes.com"]),
                    url="https://example.com/demo",
                    sentiment=lab,
                    sentiment_confidence=float(s.max()),
                    positive_prob=s[2], neutral_prob=s[1], negative_prob=s[0],
                    topic=t,
                    clean_text="demo article text",
                )
            )
    res = pd.DataFrame(rows)
    res["week"] = res["date"].dt.to_period("W").dt.start_time
    weekly = (
        res.groupby("week")
        .agg(positive=("positive_prob", "mean"), neutral=("neutral_prob", "mean"),
             negative=("negative_prob", "mean"), article_count=("title", "count"))
        .reset_index()
    )
    weekly["sentiment_index"] = weekly["positive"] - weekly["negative"]
    weekly["rolling_median"] = weekly["sentiment_index"].rolling(4, min_periods=1).median()
    fut_dates = pd.date_range(weekly["week"].max() + pd.Timedelta(weeks=1), periods=26, freq="W-MON")
    all_dates = list(weekly["week"]) + list(fut_dates)
    yhat = np.r_[weekly["sentiment_index"].rolling(6, min_periods=1).mean().values,
                 np.linspace(weekly["sentiment_index"].tail(6).mean(), -0.02, 26)]
    width = np.r_[np.full(len(weekly), 0.08), np.linspace(0.1, 0.3, 26)]
    fc = pd.DataFrame({"ds": all_dates, "yhat": yhat, "yhat_lower": yhat - width, "yhat_upper": yhat + width})
    topics = pd.DataFrame(
        {
            "Topic": [-1] + list(topic_names),
            "Count": [int((res.topic == -1).sum())] + [int((res.topic == k).sum()) for k in topic_names],
            "Name": ["-1_outliers"] + list(topic_names.values()),
            "Representation": [str(["misc"])] + [str(v.split("_")[1:]) for v in topic_names.values()],
        }
    )
    breaks = pd.DataFrame({"breakpoint_date": [weekly["week"].iloc[i] for i in (22, 61, 95)]})
    return dict(results=res, weekly=weekly, forecast=fc, topics=topics, breaks=breaks)


@st.cache_data(show_spinner=False)
def load_tables(out_dir: str, demo: bool):
    if demo:
        return make_demo_data(), []
    data, missing = {}, []
    for key, fname in FILES.items():
        p = Path(out_dir) / fname
        if p.exists():
            data[key] = pd.read_csv(p)
        else:
            missing.append(fname)
    if "results" in data:
        r = data["results"]
        r["date"] = pd.to_datetime(r["date"], errors="coerce")
        r["sentiment"] = r["sentiment"].astype(str).str.lower()
    if "weekly" in data:
        data["weekly"]["week"] = pd.to_datetime(data["weekly"]["week"])
        if "rolling_median" not in data["weekly"]:
            data["weekly"]["rolling_median"] = data["weekly"]["sentiment_index"].rolling(4, min_periods=1).median()
    if "forecast" in data:
        data["forecast"]["ds"] = pd.to_datetime(data["forecast"]["ds"])
    if "breaks" in data:
        data["breaks"]["breakpoint_date"] = pd.to_datetime(data["breaks"]["breakpoint_date"])
    return data, missing


@st.cache_resource(show_spinner="Loading RoBERTa sentiment model…")
def load_roberta(out_dir: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

    local = Path(out_dir) / "roberta_sentiment_model"
    name = str(local) if local.exists() else HF_MODEL
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name)
    return pipeline("sentiment-analysis", model=mdl, tokenizer=tok, device=-1), name


@st.cache_resource(show_spinner="Loading BERTopic model…")
def load_bertopic(out_dir: str):
    from bertopic import BERTopic

    p = Path(out_dir) / "bertopic_model"
    if not p.exists():
        return None
    return BERTopic.load(str(p))


@st.cache_resource(show_spinner="Loading Prophet model…")
def load_prophet(out_dir: str):
    p = Path(out_dir) / "prophet_model.json"
    if not p.exists():
        return None
    from prophet.serialize import model_from_json

    raw = json.load(open(p))
    if not isinstance(raw, str):  # notebook dumps a JSON string, so it is double-encoded
        raw = json.dumps(raw)
    return model_from_json(raw)


# --------------------------------------------------------------------------
# Helpers that mirror the notebook
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def score_texts(pipe, texts):
    """Return a DataFrame of negative/neutral/positive probabilities, same settings as the notebook."""
    out = pipe(list(texts), batch_size=16, truncation=True, max_length=512, top_k=None)
    rows = []
    for r in out:
        if isinstance(r, dict):
            r = [r]
        rows.append({i["label"].lower(): i["score"] for i in r})
    df = pd.DataFrame(rows)[SENT_ORDER]
    df["label"] = df.idxmax(axis=1)
    df["confidence"] = df[SENT_ORDER].max(axis=1)
    df["sentiment_index"] = df["positive"] - df["negative"]
    return df


def parse_keywords(v):
    try:
        out = ast.literal_eval(v) if isinstance(v, str) else list(v)
        return ", ".join(map(str, out[:8]))
    except Exception:
        return str(v)


def topic_label(name: str) -> str:
    parts = str(name).split("_", 1)
    return parts[1].replace("_", " ") if len(parts) > 1 else str(name)


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Data source")
    out_dir = st.text_input("Notebook outputs folder", DEFAULT_DIR, help="The OUTPUT_DIR from the notebook.")
    demo = st.toggle("Use synthetic demo data", value=False,
                     help="Fake numbers only, for exploring the layout. Not real results.")
    st.markdown("---")
    st.markdown(
        "**Pipeline**\n\n"
        "RoBERTa sentiment → BERTopic themes → weekly index → PELT breakpoints → Prophet forecast"
    )
    st.markdown(
        "<span class='note'>Sentiment reflects <b>media coverage</b>, not public opinion. "
        "Forecasts are exploratory: small sample, short history.</span>",
        unsafe_allow_html=True,
    )

data, missing = load_tables(out_dir, demo)
if demo:
    st.warning("Demo mode: every chart below uses synthetic data.", icon="🧪")

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.title("How the media talks about generative AI")
st.markdown(
    "<p class='lede'>Article-level sentiment, discussion themes, a weekly sentiment index and a "
    "six-month outlook, produced by the RoBERTa, BERTopic and Prophet models from the research notebook.</p>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["Try the model", "Overview", "Trend & breakpoints", "Topics", "Forecast", "Articles"])

# ==========================================================================
# TAB 1 - live model
# ==========================================================================
with tabs[0]:
    st.subheader("Score any text")
    st.caption("Runs the same RoBERTa model and input handling as the notebook (title + body, up to 512 tokens).")

    EXAMPLES = {
        "Optimistic": "New AI copilot cuts report writing time in half. Early adopters say the tool boosts productivity and frees teams for creative work.",
        "Critical": "Artists sue over AI training data. Writers fear job losses as companies replace staff with generative AI, raising copyright and misinformation concerns.",
        "Neutral": "The committee will review a draft framework on generative AI next month. A public consultation is scheduled to follow.",
    }
    if "txt" not in st.session_state:
        st.session_state.txt = EXAMPLES["Optimistic"]

    cols = st.columns(len(EXAMPLES) + 1)
    for c, (k, v) in zip(cols, EXAMPLES.items()):
        if c.button(k, key=f"ex_{k}"):
            st.session_state.txt = v

    title_in = st.text_input("Headline (optional)", "")
    body_in = st.text_area("Article text", key="txt", height=160)
    run = st.button("Analyse sentiment", type="primary")

    if run:
        if not body_in.strip():
            st.error("Please enter some text first.")
        else:
            try:
                pipe, used = load_roberta(out_dir)
            except Exception as e:
                st.error(
                    "Could not load the RoBERTa model. Install `torch` and `transformers`, and either put the "
                    f"`roberta_sentiment_model` folder in the outputs folder or allow internet access.\n\n`{e}`"
                )
                pipe = None
            if pipe is not None:
                text = (title_in.strip() + ". " if title_in.strip() else "") + body_in[:2500]
                sc = score_texts(pipe, [text]).iloc[0]
                label = sc["label"]
                st.markdown(
                    f"<div class='verdict' style='--c:{SENT_COLORS[label]}'>"
                    f"<div class='big'>{label.capitalize()}</div>"
                    f"<div class='sub'>confidence {sc['confidence']:.1%} &nbsp;|&nbsp; "
                    f"sentiment index (positive − negative) {sc['sentiment_index']:+.2f}</div></div>",
                    unsafe_allow_html=True,
                )
                left, right = st.columns([3, 2])
                with left:
                    fig = go.Figure(
                        go.Bar(
                            x=[sc[k] for k in SENT_ORDER], y=[k.capitalize() for k in SENT_ORDER],
                            orientation="h", marker_color=[SENT_COLORS[k] for k in SENT_ORDER],
                            text=[f"{sc[k]:.1%}" for k in SENT_ORDER], textposition="outside",
                        )
                    )
                    fig.update_xaxes(range=[0, 1.1], tickformat=".0%")
                    show(style(fig, 240, legend=False))
                with right:
                    try:
                        tm = load_bertopic(out_dir)
                    except Exception as e:
                        tm = None
                        st.caption(f"Topic model unavailable ({type(e).__name__}).")
                    if tm is not None:
                        try:
                            tid = int(tm.transform([clean_text(text)])[0][0])
                            info = tm.get_topic_info().set_index("Topic")
                            nm = info.loc[tid, "Name"] if tid in info.index else "outlier"
                            st.markdown("**Closest discussion theme**")
                            st.markdown(f"### {topic_label(nm) if tid != -1 else 'No clear theme'}")
                            if tid != -1:
                                st.caption(f"Topic {tid}")
                        except Exception as e:
                            st.caption(f"Could not assign a topic: {e}")
                    else:
                        st.caption("Add the `bertopic_model` folder to the outputs folder to also see the discussion theme.")

    st.markdown("---")
    with st.expander("Score a whole CSV"):
        up = st.file_uploader("CSV with a text column", type="csv")
        if up is not None:
            df_up = pd.read_csv(up)
            col = st.selectbox("Text column", df_up.columns)
            nmax = st.slider("Rows to score", 5, min(500, len(df_up)), min(50, len(df_up))) if len(df_up) > 5 else len(df_up)
            if st.button("Score file"):
                try:
                    pipe, _ = load_roberta(out_dir)
                    texts = df_up[col].astype(str).str[:2500].head(nmax).tolist()
                    with st.spinner("Scoring…"):
                        sc = score_texts(pipe, texts)
                    res = pd.concat([df_up.head(nmax).reset_index(drop=True), sc], axis=1)
                    show_df(res)
                    st.download_button("Download scored CSV", res.to_csv(index=False).encode(), "scored.csv", "text/csv")
                except Exception as e:
                    st.error(f"Scoring failed: {e}")

# --------------------------------------------------------------------------
# Guard: tabs below need the notebook outputs
# --------------------------------------------------------------------------
def need(*keys):
    miss = [FILES[k] for k in keys if k not in data]
    if miss:
        st.info(
            f"Missing in `{out_dir}`: {', '.join(miss)}. Run the notebook's final "
            "“Save the analytical datasets” cell, or switch on demo data in the sidebar."
        )
        return False
    return True


# ==========================================================================
# TAB 2 - overview
# ==========================================================================
with tabs[1]:
    if need("results", "weekly"):
        r, w = data["results"], data["weekly"]
        share = r["sentiment"].value_counts(normalize=True)
        k = st.columns(5)
        k[0].metric("Articles analysed", f"{len(r):,}")
        k[1].metric("Positive", f"{share.get('positive', 0):.1%}")
        k[2].metric("Neutral", f"{share.get('neutral', 0):.1%}")
        k[3].metric("Negative", f"{share.get('negative', 0):.1%}")
        k[4].metric("Latest weekly index", f"{w['sentiment_index'].iloc[-1]:+.2f}",
                    f"{w['sentiment_index'].iloc[-1] - w['sentiment_index'].iloc[-2]:+.2f} vs prior week" if len(w) > 1 else None)

        a, b = st.columns([2, 3])
        with a:
            cnt = r["sentiment"].value_counts().reindex(SENT_ORDER).fillna(0)
            fig = go.Figure(go.Pie(labels=[s.capitalize() for s in cnt.index], values=cnt.values, hole=0.58,
                                   marker_colors=[SENT_COLORS[s] for s in cnt.index], sort=False))
            fig.update_layout(title="Sentiment mix")
            show(style(fig, 340))
        with b:
            m = r.dropna(subset=["date"]).copy()
            m["month"] = m["date"].dt.to_period("M").dt.start_time
            mm = m.groupby(["month", "sentiment"]).size().reset_index(name="articles")
            fig = px.bar(mm, x="month", y="articles", color="sentiment", color_discrete_map=SENT_COLORS,
                         category_orders={"sentiment": SENT_ORDER}, title="Articles per month")
            fig.update_xaxes(title=None)
            show(style(fig, 340))

        c1, c2 = st.columns(2)
        with c1:
            dom = r["domain"].value_counts().head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=dom.values, y=dom.index, orientation="h", marker_color=ACCENT))
            fig.update_layout(title="Top publishing sources")
            show(style(fig, 380, legend=False))
        with c2:
            dd = r.groupby("domain")["sentiment"].agg(
                articles="size", negative_share=lambda s: (s == "negative").mean()
            ).query("articles >= 5").sort_values("articles", ascending=False).head(12)
            if len(dd):
                dd = dd.sort_values("negative_share")
                fig = go.Figure(go.Bar(x=dd["negative_share"], y=dd.index, orientation="h", marker_color=NEG))
                fig.update_xaxes(tickformat=".0%")
                fig.update_layout(title="Share of negative coverage (sources with 5+ articles)")
                show(style(fig, 380, legend=False))
            else:
                st.caption("Not enough articles per source for a comparison.")

# ==========================================================================
# TAB 3 - trend & breakpoints
# ==========================================================================
with tabs[2]:
    if need("weekly"):
        w = data["weekly"]
        st.markdown("The weekly index is the average positive probability minus the average negative probability. "
                    "Above zero means more favourable coverage.")
        o1, o2, o3 = st.columns(3)
        show_raw = o1.checkbox("Raw weekly values", True)
        show_med = o2.checkbox("4-week rolling median", True)
        show_brk = o3.checkbox("Structural breakpoints", "breaks" in data)

        fig = go.Figure()
        if show_raw:
            fig.add_trace(go.Scatter(x=w["week"], y=w["sentiment_index"], mode="lines+markers", name="Weekly index",
                                     line=dict(color="#9AA7B6", width=1.5), marker=dict(size=4), opacity=0.8))
        if show_med:
            fig.add_trace(go.Scatter(x=w["week"], y=w["rolling_median"], mode="lines", name="4-week median",
                                     line=dict(color=ACCENT, width=3)))
        fig.add_hline(y=0, line_dash="dot", line_color="#5B6B7B")
        if show_brk and "breaks" in data:
            for d in data["breaks"]["breakpoint_date"]:
                fig.add_vline(x=d, line_dash="dash", line_color=NEG, opacity=0.8)
        fig.update_layout(title="Weekly societal sentiment index")
        fig.update_yaxes(title="Index")
        show(style(fig, 440))

        if "breaks" in data and len(data["breaks"]):
            st.markdown("#### Detected regimes")
            st.caption("PELT (RBF cost, min segment 3 weeks, penalty 3). A breakpoint marks a statistical shift, not a proven cause.")
            bd = sorted(data["breaks"]["breakpoint_date"])
            edges = [w["week"].min()] + bd + [w["week"].max() + pd.Timedelta(days=1)]
            seg = []
            for i in range(len(edges) - 1):
                s = w[(w["week"] >= edges[i]) & (w["week"] < edges[i + 1])]
                if len(s):
                    seg.append({"From": edges[i].date(), "To": s["week"].max().date(), "Weeks": len(s),
                                "Mean index": round(s["sentiment_index"].mean(), 3),
                                "Articles": int(s["article_count"].sum()) if "article_count" in s else None})
            show_df(pd.DataFrame(seg))

        with st.expander("Weekly data"):
            show_df(w)

        if "article_count" in w:
            fig = go.Figure(go.Bar(x=w["week"], y=w["article_count"], marker_color="#B8C2CF"))
            fig.update_layout(title="Articles per week (thin weeks give noisy estimates)")
            show(style(fig, 240, legend=False))

# ==========================================================================
# TAB 4 - topics
# ==========================================================================
with tabs[3]:
    if need("topics"):
        ti = data["topics"].copy()
        ti["Theme"] = ti["Name"].map(topic_label)
        if "Representation" in ti:
            ti["Keywords"] = ti["Representation"].map(parse_keywords)
        valid = ti[ti["Topic"] != -1].sort_values("Count", ascending=False)

        l, rt = st.columns([3, 2])
        with l:
            d = valid.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=d["Count"], y=d["Theme"], orientation="h", marker_color=ACCENT))
            fig.update_layout(title="Largest discussion themes (BERTopic)")
            show(style(fig, 460, legend=False))
        with rt:
            n_out = int(ti.loc[ti["Topic"] == -1, "Count"].sum())
            st.metric("Themes found", len(valid))
            st.metric("Outlier documents", f"{n_out:,}")
            st.caption("Outliers are articles BERTopic could not place in any theme.")

        if "results" in data and "topic" in data["results"]:
            r = data["results"]
            names = dict(zip(ti["Topic"], ti["Theme"]))
            tt = r[r["topic"] != -1].groupby(["topic", "sentiment"]).size().reset_index(name="n")
            tt["share"] = tt["n"] / tt.groupby("topic")["n"].transform("sum")
            tt["Theme"] = tt["topic"].map(names)
            top_ids = valid.head(12)["Topic"].tolist()
            tt = tt[tt["topic"].isin(top_ids)]
            order = tt[tt["sentiment"] == "negative"].sort_values("share")["Theme"].tolist()
            fig = px.bar(tt, y="Theme", x="share", color="sentiment", orientation="h",
                         color_discrete_map=SENT_COLORS, category_orders={"sentiment": SENT_ORDER, "Theme": order},
                         title="Sentiment by theme")
            fig.update_xaxes(tickformat=".0%", title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 440))

            st.markdown("#### Explore a theme")
            pick = st.selectbox("Theme", valid["Topic"].tolist(), format_func=lambda t: f"{t}: {names.get(t, t)}")
            row = ti[ti["Topic"] == pick].iloc[0]
            if "Keywords" in row:
                st.markdown(f"**Keywords:** {row['Keywords']}")
            sub = r[r["topic"] == pick].sort_values("sentiment_confidence", ascending=False)
            show_df(sub[["title", "date", "domain", "sentiment", "sentiment_confidence"]].head(15))
        with st.expander("Full topic table"):
            show_df(ti.drop(columns=[c for c in ["Representative_Docs"] if c in ti]))

# ==========================================================================
# TAB 5 - forecast
# ==========================================================================
with tabs[4]:
    if need("weekly", "forecast"):
        w, fc = data["weekly"], data["forecast"]
        last = w["week"].max()
        horizon = st.slider("Weeks ahead", 4, 26, 26)

        fut = fc[fc["ds"] > last].head(horizon)
        hist = fc[fc["ds"] <= last]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat_lower"], fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(59,76,202,0.16)", name="95% interval"))
        fig.add_trace(go.Scatter(x=w["week"], y=w["sentiment_index"], mode="markers", name="Observed",
                                 marker=dict(color="#6B7A8C", size=5)))
        fig.add_trace(go.Scatter(x=hist["ds"], y=hist["yhat"], mode="lines", name="Model fit",
                                 line=dict(color="#9AA7B6", width=2)))
        fig.add_trace(go.Scatter(x=fut["ds"], y=fut["yhat"], mode="lines", name="Forecast",
                                 line=dict(color=ACCENT, width=3)))
        fig.add_vline(x=last, line_dash="dot", line_color="#5B6B7B")
        fig.add_hline(y=0, line_dash="dot", line_color="#C4CDD8")
        fig.update_layout(title=f"{horizon}-week outlook for the sentiment index")
        show(style(fig, 460))

        if len(fut):
            recent = w["sentiment_index"].tail(8).mean()
            fmean = fut["yhat"].mean()
            delta = fmean - recent
            m1, m2, m3 = st.columns(3)
            m1.metric("Last 8 weeks (mean)", f"{recent:+.3f}")
            m2.metric("Forecast mean", f"{fmean:+.3f}", f"{delta:+.3f}")
            m3.metric("Interval width at end", f"{(fut['yhat_upper'] - fut['yhat_lower']).iloc[-1]:.2f}")
            direction = "slightly more favourable" if delta > 0.02 else "slightly less favourable" if delta < -0.02 else "about the same"
            st.markdown(f"Over the next {horizon} weeks the model expects coverage to be **{direction}** than the last two months. "
                        "Where the shaded band spans zero, the model cannot tell whether coverage will lean positive or negative.")
            st.caption("Exploratory only: Prophet was fit on a small weekly series and has not been benchmarked against a naive baseline.")
            with st.expander("Forecast table"):
                ft = fut.rename(columns={"ds": "Week", "yhat": "Forecast", "yhat_lower": "Lower", "yhat_upper": "Upper"})
                num = ["Forecast", "Lower", "Upper"]
                ft[num] = ft[num].round(4)
                show_df(ft)
                st.download_button("Download forecast CSV", fut.to_csv(index=False).encode(), "forecast.csv", "text/csv")

# ==========================================================================
# TAB 6 - articles
# ==========================================================================
with tabs[5]:
    if need("results"):
        r = data["results"].copy()
        f1, f2, f3 = st.columns([2, 2, 3])
        sel = f1.multiselect("Sentiment", SENT_ORDER, default=SENT_ORDER)
        doms = f2.multiselect("Source", sorted(r["domain"].dropna().unique()))
        q = f3.text_input("Search title")
        if r["date"].notna().any():
            dmin, dmax = r["date"].min().date(), r["date"].max().date()
            rng = st.slider("Date range", dmin, dmax, (dmin, dmax)) if dmin < dmax else (dmin, dmax)
            r = r[(r["date"].dt.date >= rng[0]) & (r["date"].dt.date <= rng[1])]
        r = r[r["sentiment"].isin(sel)]
        if doms:
            r = r[r["domain"].isin(doms)]
        if q:
            r = r[r["title"].astype(str).str.contains(q, case=False, na=False)]

        st.caption(f"{len(r):,} articles match")
        cols = [c for c in ["title", "date", "domain", "sentiment", "sentiment_confidence",
                            "positive_prob", "neutral_prob", "negative_prob", "topic", "url"] if c in r]
        cfg = {}
        if "url" in cols:
            cfg["url"] = st.column_config.LinkColumn("link", display_text="open")
        if "sentiment_confidence" in cols:
            cfg["sentiment_confidence"] = st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")
        show_df(r[cols].sort_values("date", ascending=False), column_config=cfg)
        st.download_button("Download filtered CSV", r[cols].to_csv(index=False).encode(), "filtered_articles.csv", "text/csv")
