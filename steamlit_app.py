"""Twitter bot detection on TwiBot-20: results dashboard and bot checker (Streamlit).

Two pages:
  Dashboard    the group's models (summary, data, logistic regression, PCA + KNN, k-means)
  Bot checker  enter a profile, and optionally tweets, and three of the models score it

The results are read straight from the static dashboard pages in
ML_Project_Dashboard_and_Presentation/ (index.html and app.html carry them inline), so the
app and the pages show the same numbers. The bot checker scores in Python; the tweet model
reuses PCA-KNN_Model/src/tweet_patterns.py.

Run from the repo root:
  pip install -r requirements.txt
  streamlit run steamlit_app.py
"""
# AI-assisted: written with Claude Code (Anthropic). See "AI Disclosure" in the main README.

import html
import json
import math
import re
import sys
import unicodedata
from datetime import date, datetime, time, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
PAGES = HERE / "ML_Project_Dashboard_and_Presentation"
sys.path.insert(0, str(HERE / "PCA-KNN_Model" / "src"))
from tweet_patterns import (  # noqa: E402  (the group's tweet code)
    ENGLISH_STOP_WORDS, HANDLE, MIN_TWEETS, RETWEET, SCAN_LIMIT, TWEET_LIMIT, URL, WORD, summarize,
)

# Colors match the static dashboard: bots are rust, humans are slate.
BOT, HUMAN, INK, MUTED, LINE, PANEL = "#c4532d", "#3d5a6c", "#1f1e1c", "#6f6b63", "#e4dfd5", "#fffdf9"
GOLD, PURPLE = "#b08d57", "#7a6c8f"
CLUSTER_COLORS = ["#3d5a6c", "#c4532d", "#8a9a5b", "#b08d57", "#7a6c8f"]
DIVERGING = [[0, "#7b3294"], [0.25, "#c2a5cf"], [0.5, "#f7f7f7"], [0.75, "#a6dba0"], [1, "#008837"]]
PLOT_CONFIG = {"displayModeBar": False}
# Decision thresholds searched for the "lowest cost" cutoff, as in the logistic notebook.
THRESHOLDS = np.round(0.05 + 0.01 * np.arange(91), 2)
# Count features shown on a log(1 + x) scale in the Data tab.
LOG_COLS = {"followers_count", "friends_count", "listed_count", "favourites_count", "statuses_count",
            "n_tweets", "follower_friend_ratio", "tweets_per_day"}
COUNT_COLS = ["followers_count", "friends_count", "listed_count", "favourites_count", "statuses_count", "n_tweets"]

CSS = """<style>
[data-testid="stMainBlockContainer"]{max-width:1220px}
.stats{display:flex;flex-wrap:wrap;border-top:1px solid rgba(128,128,128,.3);border-bottom:1px solid rgba(128,128,128,.3);margin:6px 0 18px}
.stat{padding:10px 28px 10px 0}
.stat b{display:block;font-size:24px;font-weight:500;line-height:1.15}
.stat span{font-size:13px;opacity:.7}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:6px;margin:6px 0 10px;font-size:13px}
.cm div{padding:12px;border-radius:6px;text-align:center}
.cm .h{padding:6px;opacity:.7}
.cm .ok{background:#e8eee9;color:#1f1e1c}.cm .no{background:#f4e4dc;color:#1f1e1c}
.cm b{display:block;font-size:22px;font-weight:500}
.bot{color:#c4532d}.human{color:#3d5a6c}.maybe{color:#a8673f}.na{opacity:.6}
.verdict{margin:2px 0 10px}
.verdict b{display:block;font-size:26px;font-weight:600;line-height:1.15}
.verdict span{display:block;font-size:14px;opacity:.75;margin-top:2px}
.meter{position:relative;height:8px;background:rgba(128,128,128,.22);border-radius:4px;margin-top:4px}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.meter u{position:absolute;top:-4px;bottom:-4px;width:2px;background:currentColor}
.ticks{position:relative;height:20px;font-size:12px;opacity:.7;margin:3px 0 8px}
.ticks span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.ticks .l{left:0;transform:none}.ticks .r{right:0;transform:none}
.split{display:flex;height:14px;border-radius:3px;overflow:hidden;margin:4px 0 10px}
.tally{font-size:24px;font-weight:600;margin:0}
</style>"""


# ---------------------------------------------------------------- data and small helpers
# Each static page carries its results inline as one line of JSON.
SOURCES = {"dashboard": ("index.html", "BOT"), "checker": ("app.html", "APP")}


@st.cache_data
def load(name):
    """Read the results object from a dashboard page: `const BOT = {...};` or `const APP = {...};`."""
    page, variable = SOURCES[name]
    text = (PAGES / page).read_text(encoding="utf-8")
    match = re.search(rf"^const {variable} = (\{{.*\}});$", text, flags=re.MULTILINE)
    if not match:
        raise ValueError(f"No `const {variable} = {{...}};` line in {page}.")
    return json.loads(match.group(1))


def pct(x, digits=0):
    """Format a share as a percentage, or a dash when it is missing."""
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.{digits}f}%"


def f3(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.3f}"


def num(x):
    return f"{int(x):,}"


def counts(y, p, threshold, available=None):
    """Confusion counts and rates when scores at or above `threshold` are called bots."""
    y = np.asarray(y, dtype=bool)
    flagged = np.asarray(p, dtype=float) >= threshold
    if available is not None:  # accounts without a score are never flagged
        flagged &= np.asarray(available, dtype=bool)
    tp, fn = int((y & flagged).sum()), int((y & ~flagged).sum())
    fp, tn = int((~y & flagged).sum()), int((~y & ~flagged).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "acc": (tp + tn) / len(y),
            "prec": ratio(tp, tp + fp), "rec": ratio(tp, tp + fn), "fpr": ratio(fp, fp + tn)}


def roc(y, p):
    """ROC curve points (false-positive rate, true-positive rate), one per distinct score."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    last = np.r_[p[1:] != p[:-1], True]
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    return np.r_[0, fp / (~y).sum()], np.r_[0, tp / y.sum()]


def best_threshold(y, p):
    """Lowest-cost threshold, cost = false positives + false negatives.

    Same tie-break as the logistic notebook: lowest cost, then closest to 0.5, then the
    smaller threshold. Returns (threshold, cost at every threshold, index of the best).
    """
    y = np.asarray(y, dtype=bool)
    flagged = np.asarray(p, dtype=float)[None, :] >= THRESHOLDS[:, None]
    cost = (flagged & ~y).sum(axis=1) + (~flagged & y).sum(axis=1)
    lowest = np.flatnonzero(cost == cost.min())
    best = min(lowest, key=lambda i: (round(abs(THRESHOLDS[i] - 0.5), 9), THRESHOLDS[i]))
    return float(THRESHOLDS[best]), cost, int(best)


def styled(fig, height=340, **layout):
    """Apply the dashboard's chart style. Charts keep a light background in either theme."""
    fig.update_layout(height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      font=dict(family="IBM Plex Sans, system-ui, sans-serif", size=12, color=INK),
                      margin=dict(l=50, r=16, t=36, b=42), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                      hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_layout(**layout)
    return fig


def show(fig, key):
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key)


def card(title, caption=None):
    """A bordered box with a bold title and an optional caption. Use it with `with`."""
    box = st.container(border=True)
    box.markdown(f"**{title}**")
    if caption:
        box.caption(caption)
    return box


def stats_row(items):
    cells = "".join(f'<div class="stat"><b>{value}</b><span>{label}</span></div>' for value, label in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def confusion(s):
    st.markdown(
        '<div class="cm"><div class="h"></div><div class="h">Predicted human</div><div class="h">Predicted bot</div>'
        f'<div class="h">Real human</div><div class="ok"><b>{num(s["tn"])}</b>cleared</div>'
        f'<div class="no"><b>{num(s["fp"])}</b>wrongly flagged</div>'
        f'<div class="h">Real bot</div><div class="no"><b>{num(s["fn"])}</b>missed</div>'
        f'<div class="ok"><b>{num(s["tp"])}</b>caught</div></div>', unsafe_allow_html=True)


def roc_figure(curves, dot=None):
    """ROC chart for (name, color, (x, y)) curves, with an optional dot at the chosen threshold."""
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=LINE, dash="dot"),
                               hoverinfo="skip", showlegend=False))
    for name, color, (x, y) in curves:
        fig.add_scatter(x=x, y=y, mode="lines", name=name, line=dict(color=color, width=2))
    if dot:
        fig.add_scatter(x=[dot["fpr"]], y=[dot["rec"]], mode="markers", marker=dict(color=INK, size=10),
                        showlegend=False, hovertemplate="threshold point<extra></extra>")
    return styled(fig, xaxis=dict(title="Humans wrongly flagged", range=[0, 1], tickformat=".0%"),
                  yaxis=dict(title="Bots caught", range=[0, 1.02], tickformat=".0%"), showlegend=len(curves) > 1,
                  margin=dict(l=50, r=16, t=10, b=42),
                  legend=dict(orientation="v", x=0.98, y=0.04, xanchor="right", yanchor="bottom",
                              bgcolor="rgba(255,253,249,0.85)"))


def vline(x):
    return dict(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper", line=dict(color=MUTED, dash="dot"))


# ---------------------------------------------------------------- dashboard tabs
def summary_tab(B):
    L0, K, KM, M = B["logit"], B["knn"], B["kmeans"], B["meta"]
    lm = L0["models"]["none"]
    lt, _, _ = best_threshold(L0["y"], lm["p"])
    ls, lts = counts(L0["y"], lm["p"], lt), counts(L0["y_test"], lm["test"]["p"], lt)
    lw = L0["tweet"]["models"]["none"]
    lwt, _, _ = best_threshold(L0["tweet"]["y"], lw["p"])
    lws = counts(L0["tweet"]["y"], lw["p"], lwt)
    km = K["models"]["full"]
    ks = counts(K["y"], km["p"], 0.5, km["avail"])
    # (model, branch, accuracy, ROC AUC, scored on, test accuracy, test ROC AUC)
    rows = [
        ("Verified = human, else bot", "k-means notebook (baseline)", KM["verified_rule"], None,
         f"all {num(M['accounts'])} training accounts", KM["test"]["verified_rule"], None),
        ("K-means, k = 3", "k-means", KM["cv_acc"][1], None, "5-fold CV", KM["test"]["acc"], None),
        ("Logistic regression", "Logistic_Regression", ls["acc"], lm["auc"],
         f"{num(L0['n_valid'])} validation accounts, threshold {lt:.2f}", lts["acc"], lm["test"]["auc"]),
        ("Logistic + tweet PCA score", "our addition (tweet_pca.py)", lws["acc"], lw["auc"],
         f"same {num(L0['n_valid'])} validation accounts, threshold {lwt:.2f}", None, None),
        ("PCA + KNN (tweets)", "KNN-Tweets", ks["acc"], km["auc"],
         f"{num(K['n_valid'])} validation accounts (fold 1), threshold 0.50", None, None),
    ]
    order = sorted(rows, key=lambda r: r[2])
    left, right = st.columns(2)
    with left, card("Accuracy", 'Dashed line = always guess "bot"'):
        fig = go.Figure([
            go.Bar(orientation="h", name="Validation / CV", y=[r[0] for r in order], x=[r[2] for r in order],
                   text=[pct(r[2], 1) for r in order], textposition="outside", cliponaxis=False, marker_color=INK,
                   hovertemplate="%{y}: %{x:.1%}<extra>validation / CV</extra>"),
            go.Bar(orientation="h", name="Test", y=[r[0] for r in order], x=[r[5] for r in order],
                   text=["" if r[5] is None else pct(r[5], 1) for r in order], textposition="outside",
                   cliponaxis=False, marker_color=GOLD, hovertemplate="%{y}: %{x:.1%}<extra>test</extra>"),
        ])
        show(styled(fig, barmode="group", margin=dict(l=190, r=44, t=36, b=36),
                    xaxis=dict(range=[0.4, 1], tickformat=".0%"),
                    shapes=[dict(type="line", x0=KM["always_bot"], x1=KM["always_bot"], y0=-0.5,
                                 y1=len(rows) - 0.5, line=dict(color=MUTED, dash="dash"))]), "s_acc")
    with right, card("ROC curves", "Validation accounts, models that output a probability"):
        show(roc_figure([(f"Logistic (AUC {f3(lm['auc'])})", INK, roc(L0["y"], lm["p"])),
                         (f"+ tweet score (AUC {f3(lw['auc'])})", GOLD, roc(L0["tweet"]["y"], lw["p"])),
                         (f"PCA + KNN (AUC {f3(km['auc'])})", PURPLE, roc(K["y"], km["p"]))]), "s_roc")
    table = pd.DataFrame([{
        "Model": r[0], "Branch": r[1], "Accuracy": pct(r[2], 1), "ROC AUC": f3(r[3]) if r[3] else "—",
        "Scored on": r[4], "Test accuracy": "not scored" if r[5] is None else pct(r[5], 1),
        "Test ROC AUC": f3(r[6]) if r[6] else "—"} for r in rows])
    st.dataframe(table, hide_index=True)
    st.caption(f"Test = {num(M['test'])} test accounts, scored only where a branch notebook does. "
               "Logistic uses the threshold chosen on validation.")


@st.cache_data
def shuffled_sample(n, size=2500, seed=6021):
    """The dashboard's fixed random sample: a seeded shuffle, then the first `size` accounts."""
    idx, s = list(range(n)), seed
    for i in range(n - 1, 0, -1):
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        j = s % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx[:size]


def data_tab(B):
    E = B["explore"]
    cols, names = E["cols"], E["names"]
    values = {c: np.asarray(E["values"][c], dtype=float) for c in cols}
    bot = np.asarray(E["bot"], dtype=bool)
    c1, c2, c3 = st.columns(3)
    f = c1.selectbox("Feature", cols, index=cols.index("followers_count"), format_func=names.get, key="d_f")
    x = c2.selectbox("Scatter x", cols, index=cols.index("friends_count"), format_func=names.get, key="d_x")
    y = c3.selectbox("Scatter y", cols, index=cols.index("followers_count"), format_func=names.get, key="d_y")

    def log_note(c, paren=False):
        if c not in LOG_COLS:
            return ""
        return " · log(1 + x)" if paren else "log(1 + x)"

    left, right = st.columns(2)
    with left, card(names[f], "Bots vs humans"):
        fig = go.Figure([go.Box(y=values[f][~bot], name="Humans", marker_color=HUMAN, boxpoints=False),
                         go.Box(y=values[f][bot], name="Bots", marker_color=BOT, boxpoints=False)])
        show(styled(fig, showlegend=False, yaxis=dict(title=log_note(f))), "d_box")
    with right, card("Verified accounts", "Share that are bots"):
        share = [bot[values["verified"] == v].mean() for v in (0, 1)]
        fig = go.Figure(go.Bar(x=["Not verified", "Verified"], y=share, text=[pct(v, 1) for v in share],
                               textposition="outside", cliponaxis=False, marker_color=INK))
        show(styled(fig, showlegend=False, yaxis=dict(range=[0, 1], tickformat=".0%")), "d_ver")
    sample = np.array(shuffled_sample(len(bot)))
    with card(f"{names[y]} vs {names[x]}", "2,500 random accounts"):
        fig = go.Figure([go.Scattergl(x=values[x][sample[bot[sample] == b]], y=values[y][sample[bot[sample] == b]],
                                      mode="markers", name="Bots" if b else "Humans",
                                      marker=dict(color=BOT if b else HUMAN, size=5, opacity=0.5))
                         for b in (False, True)])
        show(styled(fig, height=420, xaxis=dict(title=names[x] + log_note(x, True)),
                    yaxis=dict(title=names[y] + log_note(y, True))), "d_sc")


def logistic_tab(B):
    L0 = B["logit"]
    TS = L0["tweet_score"]
    st.subheader("Logistic regression")
    c1, c2, c3 = st.columns([1.1, 1.5, 1])
    feature_set = c1.selectbox("Features", ["profile", "tweet"], key="l_fs",
                               format_func={"profile": "21 profile features",
                                            "tweet": "+ tweet PCA score (our addition)"}.get)
    L = L0["tweet"] if feature_set == "tweet" else L0
    names = {"none": "None (all 21 features)", "ridge": "Ridge", "lasso": "Lasso"}
    penalty = c2.selectbox("Model", list(names), key="l_pen", format_func=lambda k: names[k] if k == "none"
                           else f"{names[k]} (C = {L['models'][k]['C']:.3g}, chosen by CV)")
    m = L["models"][penalty]
    best, cost, best_i = best_threshold(L["y"], m["p"])
    choice = c3.radio("Threshold", ["half", "best"], index=1, horizontal=True, key="l_t",
                      format_func=lambda v: "0.50" if v == "half" else f"Lowest cost ({best:.2f})")
    t = best if choice == "best" else 0.5
    lead = (f"21 profile features + the tweet PCA score (component {TS['component']} of the "
            f"{TS['group'].replace('_', ' ')} descriptors, from tweet_pca.py). Our addition: not in a notebook, "
            "validation only." if feature_set == "tweet" else "21 profile features.")
    st.caption(f"{lead} {num(L['n_train'])} training, {num(L['n_valid'])} validation accounts (75/25 split).")
    s = counts(L["y"], m["p"], t)
    stats_row([(pct(s["acc"], 1), "accuracy"), (pct(s["prec"], 1), "precision"), (pct(s["rec"], 1), "bots caught"),
               (pct(s["fpr"], 1), "humans flagged"), (f3(m["auc"]), "ROC AUC"), (f3(m["logloss"]), "log loss"),
               (f"{m['nonzero']}/{len(m['coef'])}", "features used")])

    left, right = st.columns(2)
    with left, card("Confusion matrix", f"{num(L['n_valid'])} validation accounts, threshold {t:.2f}"):
        confusion(s)
    test = m.get("test")
    with right:
        if test:
            st_ = counts(L["y_test"], test["p"], t)
            with card("Test set", f"{num(len(L['y_test']))} test accounts, same model and threshold"):
                confusion(st_)
                st.caption(f"Accuracy {pct(st_['acc'], 1)} · ROC AUC {f3(test['auc'])} · log loss {f3(test['logloss'])}")
        else:
            with card("Test set", "Not scored"):
                st.caption("No notebook scores this model on the test set, so it has validation results only.")
    left, right = st.columns(2)
    with left, card("ROC curve", "Dot = chosen threshold on validation"):
        curves = [(f"Validation (AUC {f3(m['auc'])})", INK, roc(L["y"], m["p"]))]
        if test:
            curves.append((f"Test (AUC {f3(test['auc'])})", GOLD, roc(L["y_test"], test["p"])))
        show(roc_figure(curves, s), "l_roc")
    with right, card("Cost by threshold", "Validation accounts. Cost = false positives + false negatives"):
        fig = go.Figure([go.Scatter(x=THRESHOLDS, y=cost, mode="lines", line=dict(color=INK),
                                    hovertemplate="t=%{x}: cost %{y}<extra></extra>"),
                         go.Scatter(x=[THRESHOLDS[best_i]], y=[cost[best_i]], mode="markers+text",
                                    text=[f"lowest: {THRESHOLDS[best_i]:g}"], textposition="top center",
                                    marker=dict(color=INK, size=10))])
        show(styled(fig, showlegend=False, xaxis=dict(title="Threshold"), yaxis=dict(title="Cost"),
                    shapes=[vline(t)]), "l_cost")
    left, right = st.columns(2)
    with left, card("Coefficients", "Right = more bot-like"):
        coef = np.asarray(m["coef"], dtype=float)
        order = np.argsort(coef, kind="stable")
        fig = go.Figure(go.Bar(orientation="h", y=[L["features"][i] for i in order], x=coef[order],
                               marker_color=[BOT if coef[i] > 0 else HUMAN for i in order],
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        show(styled(fig, height=420, margin=dict(l=140, r=16, t=10, b=40), showlegend=False,
                    xaxis=dict(title="Log-odds of bot")), "l_coef")
    with right, card("Choosing C", "5-fold CV log loss on the training split"):
        fig = go.Figure([go.Scatter(x=L["grid"], y=L["cv"][p], mode="lines", name=names[p],
                                    line=dict(color=INK if p == "ridge" else GOLD)) for p in ("ridge", "lasso")])
        show(styled(fig, height=420, xaxis=dict(type="log", title="C (smaller = stronger penalty)"),
                    yaxis=dict(title="Log loss")), "l_cv")
    path_penalty = "lasso" if penalty == "none" else penalty
    with card("Coefficient path", "How each coefficient shrinks as C falls. Dotted line = chosen C"):
        fig = go.Figure([go.Scatter(x=L["grid"], y=col, mode="lines", name=L["features"][j], line=dict(width=1.3),
                                    hovertemplate=L["features"][j] + ": %{y:.2f}<extra></extra>")
                         for j, col in enumerate(L["paths"][path_penalty])])
        show(styled(fig, height=280, showlegend=False, yaxis=dict(title="Coefficient"),
                    xaxis=dict(type="log", title=f"C · {names[path_penalty]}"),
                    shapes=[vline(L["best_C"][path_penalty])]), "l_path")


def knn_tab(B):
    K = B["knn"]
    st.subheader("PCA + KNN on tweets")
    st.caption("14 tweet descriptors → PCA (8 components) → 35 nearest neighbors. Validation = fold 1 of 5. "
               "No notebook scores this model on the test set.")
    c1, c2 = st.columns(2)
    key = c1.selectbox("Model", list(K["models"]), format_func=lambda k: K["models"][k]["name"], key="k_m")
    m = K["models"][key]
    labels = {"half": "0.50", "strict": f"Strict ({m['strict']:.2f})", "screening": f"Screening ({m['screening']:.2f})"}
    choice = c2.radio("Threshold", list(labels), horizontal=True, key="k_t", format_func=labels.get)
    t = 0.5 if choice == "half" else m[choice]
    s = counts(K["y"], m["p"], t, m["avail"])
    stats_row([(pct(s["prec"], 1), "precision"), (pct(s["rec"], 1), "bots caught"), (pct(s["fpr"], 1), "humans flagged"),
               (pct(s["acc"], 1), "accuracy"), (f3(m["auc"]), "ROC AUC")])
    left, right = st.columns(2)
    with left, card("Confusion matrix", "Validation accounts"):
        confusion(s)
    with right, card("ROC curve", "Dot = chosen threshold"):
        show(roc_figure([("", INK, roc(K["y"], m["p"]))], s), "k_roc")
    left, right = st.columns(2)
    with left, card("Variance kept by each component", "Bars kept by the model are dark"):
        explained = K["explained"]
        fig = go.Figure(go.Bar(x=list(range(1, len(explained) + 1)), y=explained,
                               marker_color=[INK if i < 8 else LINE for i in range(len(explained))],
                               hovertemplate="PC%{x}: %{y:.1%}<extra></extra>"))
        show(styled(fig, height=280, showlegend=False, xaxis=dict(title="Component", dtick=1),
                    yaxis=dict(tickformat=".0%")), "k_scree")
    with right, card("What the first components measure", "PCA loadings"):
        z = [[K["loadings"][pc][j] for pc in range(3)] for j in range(len(K["features"]))]
        fig = go.Figure(go.Heatmap(z=z, x=["PC1", "PC2", "PC3"], y=K["features"], zmid=0, colorscale=DIVERGING,
                                   hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
        show(styled(fig, height=280, margin=dict(l=130, r=10, t=10, b=30)), "k_load")
    left, right = st.columns(2)
    with left, card("Accounts on PC1 and PC2", "Validation accounts"):
        S = K["scatter"]
        x, y, b = np.asarray(S["x"]), np.asarray(S["y"]), np.asarray(S["bot"], dtype=bool)
        fig = go.Figure([go.Scattergl(x=x[b == g], y=y[b == g], mode="markers", name="Bots" if g else "Humans",
                                      marker=dict(color=BOT if g else HUMAN, size=5, opacity=0.5)) for g in (False, True)])
        show(styled(fig, xaxis=dict(title="PC1"), yaxis=dict(title="PC2")), "k_sc")
    with right, card("ROC AUC on each fold", "All five development folds"):
        shown = {"PCA + KNN (14 descriptors)": ("14 descriptors", INK),
                 "PCA + KNN (six suggested cues)": ("6 cues", GOLD), "Course PCA score": ("PCA score only", MUTED)}
        fig = go.Figure([go.Bar(name=label, x=[f"Fold {i}" for i in range(1, 6)], y=K["folds"][model], marker_color=color)
                         for model, (label, color) in shown.items()])
        show(styled(fig, barmode="group", yaxis=dict(range=[0.4, 0.8], title="ROC AUC")), "k_folds")


def kmeans_tab(B):
    KM = B["kmeans"]
    k3, te = KM["k3"], KM["test"]
    st.subheader("K-means")
    st.caption("k = 3. 21 profile features, standardized. Each cluster takes the label of its majority.")
    stats_row([(pct(KM["cv_acc"][1], 1), "CV accuracy"), (pct(te["acc"], 1), "test accuracy"),
               (pct(te["tp"] / (te["tp"] + te["fn"])), "bots caught (test)"),
               (pct(te["tn"] / (te["tn"] + te["fp"])), "humans cleared (test)")])

    def mix(bots, humans, key):
        """Stacked bars of humans and bots in each cluster, labeled with the cluster's majority."""
        labels = [f"{i + 1}<br><span style='font-size:11px'>{k3['names'][i]}</span>" for i in range(len(bots))]
        fig = go.Figure([go.Bar(x=labels, y=humans, name="Humans", marker_color=HUMAN),
                         go.Bar(x=labels, y=bots, name="Bots", marker_color=BOT)])
        show(styled(fig, barmode="stack", yaxis=dict(title="Accounts")), key)

    left, right = st.columns(2)
    with left, card("Choosing k", "5-fold CV accuracy. The model uses k = 3"):
        fig = go.Figure(go.Scatter(x=KM["ks"], y=KM["cv_acc"], mode="lines+markers", line=dict(color=INK),
                                   marker=dict(size=[12 if k == 3 else 6 for k in KM["ks"]], color=INK),
                                   hovertemplate="k = %{x}: %{y:.1%}<extra></extra>"))
        lines = [(KM["verified_rule"], "dash", "verified rule"), (KM["always_bot"], "dot", "always bot")]
        show(styled(fig, showlegend=False, xaxis=dict(title="k", dtick=1), yaxis=dict(tickformat=".0%", range=[0.5, 0.85]),
                    shapes=[dict(type="line", x0=2, x1=10, y0=v, y1=v, line=dict(color=MUTED, dash=d)) for v, d, _ in lines],
                    annotations=[dict(x=10, y=v, text=text, showarrow=False, xanchor="right", yanchor="bottom",
                                      font=dict(color=MUTED)) for v, _, text in lines]), "m_cv")
    with right, card("Who is in each cluster", "Training accounts. Label shown under each bar"):
        mix(k3["bots"], k3["humans"], "m_mix")
    S = KM["scatter"]
    x, y = np.asarray(S["x"]), np.asarray(S["y"])
    cluster, is_bot = np.asarray(k3["labels"]), np.asarray(S["bot"], dtype=bool)
    total = sum(k3["bots"]) + sum(k3["humans"])
    left, right = st.columns(2)
    with left, card("K-means clusters", f"Random sample of {num(len(x))} of {num(total)} training accounts on two "
                                        f"principal components ({pct(KM['pca_var'])} of the variance). X = cluster center"):
        traces = [go.Scattergl(x=x[cluster == c], y=y[cluster == c], mode="markers",
                               name=f"Cluster {c + 1} ({k3['names'][c]})",
                               marker=dict(color=CLUSTER_COLORS[c], size=5, opacity=0.5)) for c in range(len(k3["bots"]))]
        centers = np.asarray(k3["centers"])
        traces.append(go.Scattergl(x=centers[:, 0], y=centers[:, 1], mode="markers", name="Centers",
                                   marker=dict(symbol="x", size=16, color=INK, line=dict(color="#ffffff", width=2))))
        show(styled(go.Figure(traces), xaxis=dict(title="PC1"), yaxis=dict(title="PC2")), "m_sc")
    with right, card("Actual account type", "Same sampled accounts, colored by real label"):
        # Humans first, bots on top (as in the notebook's plot).
        fig = go.Figure([go.Scattergl(x=x[is_bot == g], y=y[is_bot == g], mode="markers", name=name,
                                      marker=dict(color=color, size=5, opacity=0.5))
                         for g, name, color in ((False, "Humans", HUMAN), (True, "Bots", BOT))])
        show(styled(fig, xaxis=dict(title="PC1"), yaxis=dict(title="PC2")), "m_lab")
    with card("Cluster profiles", "Cluster center, in standard deviations from the average account"):
        fig = go.Figure(go.Heatmap(z=k3["profile"], x=KM["features"],
                                   y=[f"{c + 1} · {k3['names'][c]}" for c in range(len(k3["bots"]))],
                                   zmid=0, zmin=-2.5, zmax=2.5, colorscale=DIVERGING,
                                   hovertemplate="Cluster %{y} · %{x}: %{z:.2f} SD<extra></extra>"))
        show(styled(fig, height=420, margin=dict(l=80, r=10, t=10, b=120), xaxis=dict(tickangle=-40)), "m_prof")
    left, right = st.columns(2)
    with left, card("Test set", f"{num(te['n'])} test accounts. Scaler and clusters from training, not refit"):
        confusion(te)
        st.caption(f"Accuracy {pct(te['acc'], 1)}. On the same accounts: verified rule {pct(te['verified_rule'], 1)}, "
                   f"always guessing bot {pct(te['always_bot'], 1)}.")
    with right, card("Test accounts in each cluster", "Cluster labels come from the training accounts"):
        mix(te["bots"], te["humans"], "m_test_mix")


def dashboard():
    B = load("dashboard")
    M = B["meta"]
    st.title("Can we tell a bot from a human?")
    st.markdown(f"TwiBot-20 · {num(M['accounts'])} training accounts · <span class='bot'>{num(M['bots'])} bots</span> · "
                f"<span class='human'>{num(M['accounts'] - M['bots'])} humans</span> · {num(M['test'])} test accounts",
                unsafe_allow_html=True)
    st.page_link(CHECKER_PAGE, label="Try the bot checker →")
    tabs = st.tabs(["Summary", "Data", "Logistic regression", "PCA + KNN", "K-means"])
    for tab, render in zip(tabs, (summary_tab, data_tab, logistic_tab, knn_tab, kmeans_tab)):
        with tab:
            render(B)
    st.caption("TwiBot-20 (Feng et al., 2021). Models are fit on the training split. Test results appear only where a "
               "branch notebook scores the test set (Logistic_Regression and k-means). Each tab reproduces its branch "
               "in the group repo: Logistic_Regression, KNN-Tweets, k-means.")


# ---------------------------------------------------------------- bot checker
NUMS = [("followers_count", "Followers"), ("friends_count", "Following"), ("statuses_count", "Total tweets"),
        ("favourites_count", "Likes given"), ("listed_count", "On public lists"), ("n_tweets", "Tweets sampled (0–200)")]
FLAGS = [("verified", "Verified"), ("description", "Has a bio"), ("location", "Has a location"), ("url", "Has a link"),
         ("default_profile", "Default theme"), ("default_profile_image", "Default photo"),
         ("geo_enabled", "Location tagging on")]
MORE = [("profile_use_background_image", "Background image"), ("profile_background_tile", "Tiled background"),
        ("has_extended_profile", "Extended profile"), ("is_translation_enabled", "Translation on")]
TOPICS = [("domain_politics", "Politics"), ("domain_business", "Business"),
          ("domain_entertainment", "Entertainment"), ("domain_sports", "Sports")]
BOXES = FLAGS + MORE + TOPICS
LABEL = {k: label.replace(" (0–200)", "") for k, label in NUMS + BOXES}


def fill_example(kind):
    """Button callback: load the median bot or human profile from the training split."""
    example = load("checker")["examples"][kind]
    for k, _ in NUMS:
        st.session_state[k] = int(example[k])
    for k, _ in BOXES:
        st.session_state[k] = bool(example[k])
    st.session_state["created_at"] = date.fromisoformat(example["created_at"])


def logit_score(a, L):
    """Logistic_Regression branch: unpenalized model on 21 profile features.

    Returns the bot probability and each feature's contribution to the log-odds.
    """
    z, parts = L["intercept"], []
    for term in L["terms"]:
        if "eq" in term:  # one-hot yes/no feature
            x = 1.0 if int(a[term["col"]]) == term["eq"] else 0.0
        else:  # standardized count
            x = (float(a[term["col"]]) - term["mean"]) / term["sd"]
        parts.append((LABEL.get(term["col"], term["name"]), term["w"] * x))
        z += term["w"] * x
    p = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    return p, parts


def kmeans_score(a, K):
    """k-means branch: the notebook's feature prep, standardize, then the nearest of 3 centers."""
    ref = datetime.fromisoformat(K["ref_date"])
    made = datetime.combine(a["created_at"], time(), tzinfo=timezone.utc)
    age = max(1, (ref - made).days)
    raw = dict(a, account_age_days=age,
               follower_friend_ratio=math.log1p(a["followers_count"] / (a["friends_count"] + 1)),
               tweets_per_day=math.log1p(a["statuses_count"] / age))
    for c in COUNT_COLS:
        raw[c] = math.log1p(a[c])
    z = (np.array([float(raw[c]) for c in K["cols"]]) - np.asarray(K["mean"])) / np.asarray(K["sd"])
    dist = np.sqrt(((np.asarray(K["centers"]) - z) ** 2).sum(axis=1))
    c = int(np.argmin(dist))
    return {"cluster": c, "label": K["names"][c], "dist": dist, "share": K["bots"][c] / (K["bots"][c] + K["humans"][c])}


def eligible_posts(lines):
    """How many lines pass tweet_patterns.summarize's English filter (same rules, same order)."""
    count = 0
    for raw in lines[:SCAN_LIMIT]:
        text = unicodedata.normalize("NFKC", html.unescape(raw)).strip().casefold()
        body = " ".join(HANDLE.sub(" ", URL.sub(" ", RETWEET.sub("", text))).split())
        words = WORD.findall(body)
        if len(words) < 3 or sum(w in ENGLISH_STOP_WORDS for w in words) < 2:
            continue
        if sum(w.isascii() for w in words) < 0.85 * len(words):
            continue
        count += 1
        if count == TWEET_LIMIT:
            break
    return count


def knn_score(lines, K):
    """KNN-Tweets branch: tweet descriptors -> standardize -> 8 PCA components -> 35 nearest accounts.

    Distance-weighted vote, as in tweet_pca_knn.py. Returns None when there is too little English text.
    """
    values = summarize(dict(enumerate(lines)))
    if not np.isfinite(values).all():
        return None
    center, scale = np.asarray(K["center"]), np.asarray(K["scale"])
    q = np.asarray(K["basis"]) @ ((values - center) / scale - np.asarray(K["pca_center"]))
    dist = np.sqrt(((np.asarray(K["reference"]) - q) ** 2).sum(axis=1))
    nearest = np.argsort(dist, kind="stable")[: K["k"]]
    d, bots = dist[nearest], np.asarray(K["labels"])[nearest].astype(bool)
    weights = (d == 0).astype(float) if (d == 0).any() else 1 / d
    return {"p": float(weights[bots].sum() / weights.sum()), "bots": int(bots.sum()), "k": K["k"],
            "z": (values - center) / scale}


def verdict(cls, word, note):
    st.markdown(f'<div class="verdict"><b class="{cls}">{word}</b><span>{note}</span></div>', unsafe_allow_html=True)


def meter(p, ticks):
    """A 0–100% bar for the bot score with tick marks at the cutoffs."""
    hot = p >= min(at for at, _ in ticks)
    marks = "".join(f'<u style="left:calc({100 * at:.1f}% - 1px)"></u>' for at, _ in ticks)
    labels = "".join(f'<span style="left:{100 * at:.1f}%">{text}</span>' for at, text in ticks)
    st.markdown(f'<div class="meter"><i style="width:{100 * p:.1f}%;background:{BOT if hot else HUMAN}"></i>{marks}</div>'
                f'<div class="ticks"><span class="l">0%</span>{labels}<span class="r">100%</span></div>',
                unsafe_allow_html=True)


def contribution_chart(items, key):
    """Horizontal bars, largest first: right (rust) pushes toward bot, left (slate) toward human."""
    items = items[::-1]
    fig = go.Figure(go.Bar(orientation="h", y=[name for name, _ in items], x=[v for _, v in items],
                           text=[f"{v:+.2f}" for _, v in items], textposition="outside", cliponaxis=False,
                           marker_color=[BOT if v >= 0 else HUMAN for _, v in items],
                           hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    show(styled(fig, height=40 + 34 * len(items), margin=dict(l=150, r=50, t=6, b=24), showlegend=False), key)


def checker():
    A = load("checker")
    if "followers_count" not in st.session_state:
        fill_example("human")
    st.title("Is this account a bot?")
    st.markdown("Enter a profile and three of the group's models score it.")
    st.page_link(DASHBOARD_PAGE, label="Open the dashboard →")
    left, right = st.columns([5, 6], gap="large")

    with left, st.container(border=True):
        st.caption("Try an example:")
        b1, b2, _ = st.columns([1, 1, 1])
        b1.button("Typical bot", on_click=fill_example, args=("bot",), width="stretch")
        b2.button("Typical human", on_click=fill_example, args=("human",), width="stretch")
        st.markdown("**Numbers**")
        cols = st.columns(2)
        for i, (k, label) in enumerate(NUMS):
            cols[i % 2].number_input(label, min_value=0, max_value=200 if k == "n_tweets" else None, step=1, key=k)
        st.caption("Tweets sampled: how many recent tweets the dataset kept, up to 200.")
        st.date_input("Account created", min_value=date(2006, 3, 21), max_value=date.today(), key="created_at")
        st.markdown("**Profile**")
        cols = st.columns(2)
        for i, (k, label) in enumerate(FLAGS):
            cols[i % 2].checkbox(label, key=k)
        with st.expander("More profile settings"):
            cols = st.columns(2)
            for i, (k, label) in enumerate(MORE):
                cols[i % 2].checkbox(label, key=k)
        st.markdown("**Topic area (tick any)**")
        cols = st.columns(2)
        for i, (k, label) in enumerate(TOPICS):
            cols[i % 2].checkbox(label, key=k)
        st.text_area("Tweets (optional, one per line)", key="tweets", height=150,
                     placeholder="Paste 8 or more English tweets to run the tweet model")
        tweet_hint = st.empty()

    # Read the form. Counts are whole numbers; a missing date falls back to the median human's.
    a = {k: int(st.session_state[k] or 0) for k, _ in NUMS}
    a.update({k: int(bool(st.session_state[k])) for k, _ in BOXES})
    a["created_at"] = st.session_state.get("created_at") or date.fromisoformat(A["examples"]["human"]["created_at"])
    lines = [line.strip() for line in (st.session_state.get("tweets") or "").split("\n") if line.strip()]

    with right, st.container(border=True):
        votes = []
        L = A["logit"]
        p, parts = logit_score(a, L)
        lt = L["threshold"]
        logit_bot = p >= lt
        votes.append(logit_bot)

        km = kmeans_score(a, A["kmeans"])
        kmeans_bot = km["label"] == "bot"
        votes.append(kmeans_bot)

        KN = A["knn"]
        knn = knn_score(lines, KN)
        if lines:
            used, ok = min(len(lines), KN["scan"]), eligible_posts(lines)
            hint = f"{ok} of {used} lines used."
            if ok < used:
                hint += " The rest were too short or not English."
            if ok < KN["min"]:
                hint += f" Need {KN['min'] - ok} more."
            tweet_hint.caption(hint)
        if knn:
            votes.append(knn["p"] >= KN["screening"])

        bots = sum(votes)
        cls = "bot" if 2 * bots > len(votes) else "human"
        st.markdown(f'<p class="tally {cls}">{bots} of {len(votes)} models say bot</p>', unsafe_allow_html=True)
        if len(votes) < 3:
            st.caption("The tweet model needs tweets to run.")

        st.divider()
        st.markdown("**Logistic regression** · profile")
        verdict("bot" if logit_bot else "human", "Bot" if logit_bot else "Human",
                f"bot score {pct(p)}, {'over' if logit_bot else 'under'} the {pct(lt)} cutoff")
        meter(p, [(lt, f"cutoff {pct(lt)}")])
        with st.expander("What moved the score"):
            contribution_chart(sorted(parts, key=lambda kv: -abs(kv[1]))[:6], "c_logit")
            st.caption("Right pushes toward bot, left toward human.")

        st.divider()
        st.markdown("**K-means** · groups similar profiles")
        verdict("bot" if kmeans_bot else "human", "Bot" if kmeans_bot else "Human",
                f"closest to group {km['cluster'] + 1}, where {pct(km['share'])} of accounts are bots")
        st.markdown(f'<div class="split"><i style="width:{100 * km["share"]:.1f}%;background:{BOT}"></i>'
                    f'<i style="flex:1;background:{HUMAN}"></i></div>', unsafe_allow_html=True)
        with st.expander("Distance to each group"):
            K = A["kmeans"]
            fig = go.Figure(go.Bar(
                orientation="h", x=km["dist"][::-1], text=[f"{d:.2f}" for d in km["dist"][::-1]], textposition="outside",
                cliponaxis=False, y=[f"Group {i + 1} · {pct(K['bots'][i] / (K['bots'][i] + K['humans'][i]))} bots"
                                     for i in range(len(km["dist"]))][::-1],
                marker_color=[INK if i == km["cluster"] else LINE for i in range(len(km["dist"]))][::-1],
                hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            show(styled(fig, height=150, margin=dict(l=150, r=50, t=6, b=24), showlegend=False), "c_kmeans")
            st.caption("Shorter bar = closer. The account joins the closest group.")

        st.divider()
        st.markdown("**PCA + KNN** · compares tweets")
        if not knn:
            verdict("na", "Not run", f"needs {KN['min']} or more English tweets")
        else:
            strong, maybe = knn["p"] >= KN["strict"], knn["p"] >= KN["screening"]
            verdict("bot" if strong else "maybe" if maybe else "human",
                    "Bot" if strong else "Possible bot" if maybe else "Human",
                    f"bot score {pct(knn['p'])} · {knn['bots']} of the {knn['k']} most similar accounts are bots")
            meter(knn["p"], [(KN["screening"], f"possible {pct(KN['screening'])}"), (KN["strict"], f"bot {pct(KN['strict'])}")])
            st.caption(f"Tweet-only model. Validation AUC {A['auc']['knn']:.2f}, "
                       f"against {A['auc']['logit']:.2f} for logistic regression.")
            with st.expander("How these tweets compare"):
                z = sorted(zip(KN["names"], knn["z"]), key=lambda kv: -abs(kv[1]))[:6]
                contribution_chart(z, "c_knn")
                st.caption("Standard deviations from the average training account.")

    st.caption("Models from the group's Logistic_Regression, k-means and KNN-Tweets branches, trained on the TwiBot-20 "
               "training split. Your entries are scored in Python on the app's server and are not saved.")


# ---------------------------------------------------------------- app
st.set_page_config(page_title="Twitter Bot Detection", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
DASHBOARD_PAGE = st.Page(dashboard, title="Dashboard", default=True)
CHECKER_PAGE = st.Page(checker, title="Bot checker", url_path="bot-checker")
st.navigation([DASHBOARD_PAGE, CHECKER_PAGE], position="top").run()
