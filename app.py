import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, auc, f1_score
)
from sklearn.preprocessing import LabelEncoder
import pickle
import io
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FlightGuard · Churn Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Terminal CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
    }

    .stApp {
        background: #0a0e1a;
        color: #c9d1e0;
    }

    .stApp > header { background: transparent !important; }

    section[data-testid="stSidebar"] {
        background: #0d1120 !important;
        border-right: 1px solid #1e2d3d;
    }

    /* Hero banner */
    .hero {
        background: linear-gradient(135deg, #0d2137 0%, #0a1628 50%, #071020 100%);
        border: 1px solid #1b3a5c;
        border-radius: 16px;
        padding: 36px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -60px; right: -60px;
        width: 280px; height: 280px;
        background: radial-gradient(circle, rgba(0,210,150,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -1px;
        margin: 0;
    }
    .hero-badge {
        display: inline-block;
        background: #00d296;
        color: #071020;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 4px;
        margin-left: 14px;
        vertical-align: middle;
        letter-spacing: 1px;
    }
    .hero-sub {
        color: #5a7a9a;
        font-size: 0.95rem;
        margin-top: 8px;
        font-family: 'Space Mono', monospace;
    }

    /* KPI cards */
    .kpi-card {
        background: #0d1626;
        border: 1px solid #1b2e45;
        border-radius: 12px;
        padding: 20px 24px;
        position: relative;
    }
    .kpi-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 4px; height: 100%;
        background: #00d296;
        border-radius: 12px 0 0 12px;
    }
    .kpi-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #4a6a8a;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-family: 'Syne', sans-serif;
        font-size: 2.1rem;
        font-weight: 800;
        color: #00d296;
    }
    .kpi-delta {
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem;
        color: #3a5a7a;
        margin-top: 4px;
    }

    /* Section headings */
    .sec-head {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        color: #00d296;
        border-bottom: 1px solid #1a2e42;
        padding-bottom: 8px;
        margin: 28px 0 18px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        background: #0d1626;
        border-radius: 10px;
        padding: 4px;
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #4a6a8a;
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 1px;
        border-radius: 8px;
        padding: 10px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: #1b3a5c !important;
        color: #00d296 !important;
    }

    /* Predict result cards */
    .pred-churn {
        background: linear-gradient(135deg, #2a0a0a, #1a0505);
        border: 1px solid #8b1a1a;
        border-radius: 12px;
        padding: 22px 26px;
        text-align: center;
    }
    .pred-safe {
        background: linear-gradient(135deg, #0a2a1a, #051a0d);
        border: 1px solid #1a6b3a;
        border-radius: 12px;
        padding: 22px 26px;
        text-align: center;
    }
    .pred-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 2px;
        margin-bottom: 6px;
    }
    .pred-text {
        font-family: 'Syne', sans-serif;
        font-size: 1.6rem;
        font-weight: 800;
    }

    /* Sidebar config */
    .sidebar-head {
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 2px;
        color: #00d296;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    /* Dataframe */
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* Buttons */
    .stButton > button {
        background: #00d296;
        color: #071020;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 1px;
        border: none;
        border-radius: 8px;
        padding: 12px 20px;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: #00ffb3;
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0,210,150,0.25);
    }

    /* Sliders */
    .stSlider [data-baseweb="slider"] { padding: 8px 0; }

    /* Download button */
    .stDownloadButton > button {
        background: transparent;
        border: 1px solid #1b3a5c;
        color: #00d296;
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ── MATPLOTLIB DARK THEME ─────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0d1626",
    "axes.facecolor":    "#0d1626",
    "axes.edgecolor":    "#1b2e45",
    "axes.labelcolor":   "#7a9ab8",
    "text.color":        "#c9d1e0",
    "xtick.color":       "#4a6a8a",
    "ytick.color":       "#4a6a8a",
    "grid.color":        "#1a2c40",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
})

TEAL   = "#00d296"
RED    = "#ff4d6d"
BLUE   = "#3a8fd9"
MUTED  = "#1b3a5c"
DARK   = "#0d1626"

# ── HERO BANNER ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <p class="hero-title">🛡️ FlightGuard <span class="hero-badge">GBM v2</span></p>
  <p class="hero-sub">// CUSTOMER RETENTION INTELLIGENCE · GRADIENT BOOSTING CLASSIFIER · TRAVEL DATASET</p>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-head">⚙ Model Config</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Dataset (CSV)", type="csv")
    st.markdown("---")
    n_estimators = st.slider("Boosting Rounds",  50, 400, 150, 50)
    max_depth    = st.slider("Tree Depth",         1,   8,   4,  1)
    lr           = st.slider("Learning Rate",   0.01, 0.30, 0.10, 0.01)
    test_size    = st.slider("Test Split %",      10,  40,  25,  5) / 100
    random_state = st.number_input("Seed", value=7, step=1)
    train_button = st.button("▶ RUN TRAINING", use_container_width=True)
    st.markdown("---")
    st.markdown("""
    <div style='font-family:Space Mono,monospace;font-size:0.68rem;color:#2a4a6a;line-height:1.8'>
    MODEL: GradientBoostingClassifier<br>
    TASK: Binary Classification<br>
    TARGET: Customer Churn<br><br>
    B.Tech Gen AI · Sem 2 · Final
    </div>
    """, unsafe_allow_html=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file:
    df_raw = load_data(uploaded_file)
else:
    sample_path = os.path.join(os.path.dirname(__file__), "Customertravel.csv")
    if os.path.exists(sample_path):
        df_raw = pd.read_csv(sample_path)
    else:
        np.random.seed(0)
        n = 300
        df_raw = pd.DataFrame({
            "Age": np.random.randint(27, 45, n),
            "FrequentFlyer": np.random.choice(["Yes","No","No Record"], n),
            "AnnualIncomeClass": np.random.choice(["Low Income","Middle Income","High Income"], n),
            "ServicesOpted": np.random.randint(1, 7, n),
            "AccountSyncedToSocialMedia": np.random.choice(["Yes","No"], n),
            "BookedHotelOrNot": np.random.choice(["Yes","No"], n),
            "Target": np.random.choice([0,1], n, p=[0.77,0.23]),
        })
    st.info("📂 Using bundled Customertravel.csv — upload your own in the sidebar to override.")

df = df_raw.copy()

# ── PREPROCESSING ─────────────────────────────────────────────────────────────
@st.cache_data
def preprocess(data):
    d = data.copy().dropna()
    cat_cols = d.select_dtypes(include="object").columns.tolist()
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        d[col] = le.fit_transform(d[col].astype(str))
        encoders[col] = le
    return d, encoders

df_clean, encoders = preprocess(df)
X = df_clean.drop(columns=["Target"])
y = df_clean["Target"]
feature_names = X.columns.tolist()

# ── TRAIN MODEL ───────────────────────────────────────────────────────────────
@st.cache_resource
def train_model(n_est, depth, learning_rate, t_size, r_state):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=t_size, random_state=r_state, stratify=y
    )
    clf = GradientBoostingClassifier(
        n_estimators=n_est,
        max_depth=depth,
        learning_rate=learning_rate,
        random_state=r_state,
        subsample=0.8,
    )
    clf.fit(X_tr, y_tr)
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring="f1")
    return clf, X_tr, X_te, y_tr, y_te, cv_scores

if "model" not in st.session_state or train_button:
    with st.spinner("Training Gradient Boosting model…"):
        model, X_train, X_test, y_train, y_test, cv_scores = train_model(
            n_estimators, max_depth, lr, test_size, int(random_state)
        )
    st.session_state.update({
        "model": model, "X_test": X_test, "y_test": y_test, "cv_scores": cv_scores
    })
    if train_button:
        st.success(f"✅ Training complete! CV F1: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
else:
    model    = st.session_state["model"]
    X_test   = st.session_state["X_test"]
    y_test   = st.session_state["y_test"]
    cv_scores = st.session_state["cv_scores"]

y_pred       = model.predict(X_test)
y_prob       = model.predict_proba(X_test)[:, 1]
acc          = accuracy_score(y_test, y_pred)
f1           = f1_score(y_test, y_pred)
fpr, tpr, _  = roc_curve(y_test, y_prob)
roc_auc      = auc(fpr, tpr)
cm           = confusion_matrix(y_test, y_pred)
report       = classification_report(y_test, y_pred, output_dict=True)

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "◈ OVERVIEW", "◈ EXPLORER", "◈ EVALUATION", "◈ IMPORTANCE", "◈ PREDICT"
])

# ── TAB 1 – OVERVIEW ──────────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="sec-head">// Live Metrics</p>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        ("RECORDS",    f"{len(df):,}",           "training samples"),
        ("FEATURES",   str(len(feature_names)),  "input variables"),
        ("CHURN RATE", f"{y.mean()*100:.1f}%",   "positive class"),
        ("ACCURACY",   f"{acc*100:.1f}%",         "test set"),
        ("ROC-AUC",    f"{roc_auc:.3f}",          "discriminative power"),
    ]
    for col, (label, val, sub) in zip([c1, c2, c3, c4, c5], metrics):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-delta">{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<p class="sec-head">// Dataset Preview</p>', unsafe_allow_html=True)
    st.dataframe(df.head(15), use_container_width=True, height=320)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="sec-head">// Summary Stats</p>', unsafe_allow_html=True)
        st.dataframe(df.describe(include="all").T, use_container_width=True)
    with col_b:
        st.markdown('<p class="sec-head">// Data Quality</p>', unsafe_allow_html=True)
        quality = pd.DataFrame({
            "Column": df.columns,
            "Dtype": df.dtypes.values.astype(str),
            "Nulls": df.isnull().sum().values,
            "Unique": df.nunique().values,
        })
        st.dataframe(quality, use_container_width=True, hide_index=True)

# ── TAB 2 – EXPLORER ──────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="sec-head">// Feature Explorer</p>', unsafe_allow_html=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.patch.set_facecolor(DARK)
    fig.suptitle("FEATURE DISTRIBUTIONS  ·  CHURN vs RETENTION",
                 fontsize=11, color="#5a8aaa", fontfamily="monospace", y=1.02, x=0.01, ha="left")

    def style_ax(ax):
        ax.spines[["top","right","left","bottom"]].set_visible(False)
        ax.tick_params(colors="#3a5a7a", labelsize=8)
        ax.set_facecolor(DARK)

    # 1. Donut chart – churn split
    churn_counts = df["Target"].value_counts()
    wedges, texts, autotexts = axes[0,0].pie(
        churn_counts, labels=["Retained","Churned"],
        autopct="%1.0f%%", colors=[BLUE, RED],
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor=DARK, linewidth=3),
        textprops=dict(color="#7a9ab8", fontsize=9, fontfamily="monospace"),
    )
    for at in autotexts:
        at.set_color("#ffffff"); at.set_fontsize(10); at.set_fontweight("bold")
    axes[0,0].set_title("CHURN SPLIT", fontsize=9, color=TEAL, fontfamily="monospace", pad=14)

    # 2. Age histogram
    for val, clr, lbl in [(0, BLUE, "Retained"), (1, RED, "Churned")]:
        axes[0,1].hist(df[df["Target"]==val]["Age"], bins=12, alpha=0.7,
                       color=clr, label=lbl, edgecolor=DARK, linewidth=0.5)
    axes[0,1].set_title("AGE DISTRIBUTION", fontsize=9, color=TEAL, fontfamily="monospace")
    axes[0,1].legend(fontsize=8)
    style_ax(axes[0,1])
    axes[0,1].grid(True, axis="y")

    # 3. Frequent Flyer grouped bar
    ff_ct = df.groupby(["FrequentFlyer","Target"]).size().unstack(fill_value=0)
    x = np.arange(len(ff_ct)); w = 0.38
    axes[0,2].bar(x - w/2, ff_ct[0], w, color=BLUE, label="Retained", edgecolor=DARK)
    axes[0,2].bar(x + w/2, ff_ct[1], w, color=RED,  label="Churned",  edgecolor=DARK)
    axes[0,2].set_xticks(x); axes[0,2].set_xticklabels(ff_ct.index, fontsize=8)
    axes[0,2].set_title("FREQUENT FLYER", fontsize=9, color=TEAL, fontfamily="monospace")
    axes[0,2].legend(fontsize=8); style_ax(axes[0,2]); axes[0,2].grid(True, axis="y")

    # 4. Income stacked bar (normalized)
    inc_ct = df.groupby(["AnnualIncomeClass","Target"]).size().unstack(fill_value=0)
    inc_pct = inc_ct.div(inc_ct.sum(axis=1), axis=0) * 100
    x2 = np.arange(len(inc_pct))
    axes[1,0].bar(x2, inc_pct[0], color=BLUE, label="Retained", edgecolor=DARK)
    axes[1,0].bar(x2, inc_pct[1], bottom=inc_pct[0], color=RED, label="Churned", edgecolor=DARK)
    axes[1,0].set_xticks(x2); axes[1,0].set_xticklabels(inc_pct.index, fontsize=7, rotation=20)
    axes[1,0].set_title("INCOME CLASS (% STACKED)", fontsize=9, color=TEAL, fontfamily="monospace")
    axes[1,0].legend(fontsize=8); style_ax(axes[1,0])

    # 5. Services opted violin-like hist
    for val, clr, lbl in [(0, BLUE, "Retained"), (1, RED, "Churned")]:
        axes[1,1].hist(df[df["Target"]==val]["ServicesOpted"], bins=6, alpha=0.7,
                       color=clr, label=lbl, edgecolor=DARK)
    axes[1,1].set_title("SERVICES OPTED", fontsize=9, color=TEAL, fontfamily="monospace")
    axes[1,1].legend(fontsize=8); style_ax(axes[1,1]); axes[1,1].grid(True, axis="y")

    # 6. Hotel booked
    hotel_ct = df.groupby(["BookedHotelOrNot","Target"]).size().unstack(fill_value=0)
    x3 = np.arange(len(hotel_ct))
    axes[1,2].bar(x3 - w/2, hotel_ct[0], w, color=BLUE, label="Retained", edgecolor=DARK)
    axes[1,2].bar(x3 + w/2, hotel_ct[1], w, color=RED,  label="Churned",  edgecolor=DARK)
    axes[1,2].set_xticks(x3); axes[1,2].set_xticklabels(hotel_ct.index, fontsize=9)
    axes[1,2].set_title("BOOKED HOTEL", fontsize=9, color=TEAL, fontfamily="monospace")
    axes[1,2].legend(fontsize=8); style_ax(axes[1,2]); axes[1,2].grid(True, axis="y")

    plt.tight_layout()
    st.pyplot(fig)

    # Correlation heatmap
    st.markdown('<p class="sec-head">// Correlation Matrix</p>', unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    fig2.patch.set_facecolor(DARK); ax2.set_facecolor(DARK)
    corr = df_clean.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 150, s=80, l=35, as_cmap=True)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap,
                linewidths=1, linecolor=DARK, ax=ax2, square=True,
                annot_kws={"size": 9, "color": "#c9d1e0"},
                cbar_kws={"shrink": 0.8})
    ax2.set_title("FEATURE CORRELATION MATRIX",
                  fontsize=10, color=TEAL, fontfamily="monospace", pad=14)
    ax2.tick_params(colors="#5a7a9a", labelsize=9)
    fig2.tight_layout()
    st.pyplot(fig2)

# ── TAB 3 – EVALUATION ────────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="sec-head">// Performance Dashboard</p>', unsafe_allow_html=True)

    e1, e2, e3, e4 = st.columns(4)
    eval_metrics = [
        ("ACCURACY",        f"{acc*100:.2f}%"),
        ("F1 SCORE",        f"{f1:.3f}"),
        ("ROC-AUC",         f"{roc_auc:.3f}"),
        ("CV F1 (5-fold)",  f"{cv_scores.mean():.3f}"),
    ]
    for col, (label, val) in zip([e1, e2, e3, e4], eval_metrics):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")
    col_cm, col_roc = st.columns(2)

    with col_cm:
        st.markdown('<p class="sec-head">// Confusion Matrix</p>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(5, 4))
        fig3.patch.set_facecolor(DARK); ax3.set_facecolor(DARK)
        cmap_cm = sns.light_palette(TEAL, as_cmap=True, n_colors=6)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap_cm,
                    xticklabels=["Retained","Churned"],
                    yticklabels=["Retained","Churned"],
                    linewidths=2, linecolor=DARK, ax=ax3,
                    annot_kws={"size": 14, "weight": "bold", "color": "#ffffff"})
        ax3.set_xlabel("PREDICTED", color="#5a7a9a", fontsize=9)
        ax3.set_ylabel("ACTUAL",    color="#5a7a9a", fontsize=9)
        ax3.set_title("CONFUSION MATRIX", color=TEAL, fontsize=10)
        ax3.tick_params(colors="#5a7a9a")
        fig3.tight_layout()
        st.pyplot(fig3)

    with col_roc:
        st.markdown('<p class="sec-head">// ROC Curve</p>', unsafe_allow_html=True)
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        fig4.patch.set_facecolor(DARK); ax4.set_facecolor(DARK)
        ax4.plot(fpr, tpr, color=TEAL, lw=2.5, label=f"GBM  AUC = {roc_auc:.3f}")
        ax4.fill_between(fpr, tpr, alpha=0.07, color=TEAL)
        ax4.plot([0,1],[0,1], "--", color="#2a4a6a", lw=1, label="Random Baseline")
        ax4.set_xlabel("FALSE POSITIVE RATE", color="#5a7a9a", fontsize=8)
        ax4.set_ylabel("TRUE POSITIVE RATE",  color="#5a7a9a", fontsize=8)
        ax4.set_title("RECEIVER OPERATING CHARACTERISTIC", color=TEAL, fontsize=10)
        ax4.spines[["top","right","left","bottom"]].set_visible(False)
        ax4.legend(fontsize=9, facecolor="#0a1628", labelcolor="#c9d1e0",
                   edgecolor="#1b3a5c")
        ax4.grid(True, alpha=0.2)
        fig4.tight_layout()
        st.pyplot(fig4)

    st.markdown('<p class="sec-head">// Classification Report</p>', unsafe_allow_html=True)
    cr_df = pd.DataFrame(report).T.iloc[:-1].round(3)
    st.dataframe(
        cr_df.style
             .format("{:.3f}")
             .background_gradient(cmap="YlGn", axis=0, subset=["precision","recall","f1-score"]),
        use_container_width=True
    )

    st.markdown('<p class="sec-head">// Cross-Validation F1 Scores</p>', unsafe_allow_html=True)
    fig_cv, ax_cv = plt.subplots(figsize=(7, 2.5))
    fig_cv.patch.set_facecolor(DARK); ax_cv.set_facecolor(DARK)
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    bars_cv = ax_cv.bar(folds, cv_scores, color=[TEAL if s >= cv_scores.mean() else BLUE for s in cv_scores],
                        edgecolor=DARK, width=0.5)
    ax_cv.axhline(cv_scores.mean(), color=RED, lw=1.5, linestyle="--", label=f"Mean = {cv_scores.mean():.3f}")
    for bar, val in zip(bars_cv, cv_scores):
        ax_cv.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                   f"{val:.3f}", ha="center", fontsize=9, color="#c9d1e0")
    ax_cv.set_title("5-FOLD CROSS VALIDATION  ·  F1 SCORE", fontsize=9, color=TEAL)
    ax_cv.spines[["top","right","left","bottom"]].set_visible(False)
    ax_cv.tick_params(colors="#3a5a7a"); ax_cv.legend(fontsize=9, facecolor=DARK, labelcolor="#c9d1e0", edgecolor=MUTED)
    fig_cv.tight_layout()
    st.pyplot(fig_cv)

    # Download
    st.markdown('<p class="sec-head">// Export Model</p>', unsafe_allow_html=True)
    buf = io.BytesIO()
    pickle.dump(model, buf)
    buf.seek(0)
    st.download_button("⬇ Download model.pkl", data=buf,
                       file_name="flightguard_gbm.pkl", mime="application/octet-stream",
                       use_container_width=True)

# ── TAB 4 – IMPORTANCE ────────────────────────────────────────────────────────
with tab4:
    st.markdown('<p class="sec-head">// Feature Importance — Gradient Boosting</p>', unsafe_allow_html=True)

    importances = model.feature_importances_
    fi_df = pd.DataFrame({"Feature": feature_names, "Score": importances})\
              .sort_values("Score", ascending=True)

    fig5, ax5 = plt.subplots(figsize=(9, 5))
    fig5.patch.set_facecolor(DARK); ax5.set_facecolor(DARK)

    colors = [TEAL if s == fi_df["Score"].max() else BLUE for s in fi_df["Score"]]
    bars5 = ax5.barh(fi_df["Feature"], fi_df["Score"],
                     color=colors, edgecolor=DARK, height=0.55)
    for bar, val in zip(bars5, fi_df["Score"]):
        ax5.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height()/2,
                 f"{val:.4f}", va="center", fontsize=9, color="#c9d1e0",
                 fontfamily="monospace")
    ax5.set_title("FEATURE IMPORTANCE SCORES  ·  GRADIENT BOOSTING",
                  fontsize=10, color=TEAL, pad=14)
    ax5.set_xlabel("IMPORTANCE", color="#5a7a9a", fontsize=9)
    ax5.spines[["top","right","left","bottom"]].set_visible(False)
    ax5.tick_params(colors="#5a7a9a")
    ax5.grid(True, axis="x", alpha=0.2)
    fig5.tight_layout()
    st.pyplot(fig5)

    # Ranked table
    fi_table = fi_df.sort_values("Score", ascending=False).reset_index(drop=True)
    fi_table["Rank"]  = range(1, len(fi_table)+1)
    fi_table["Share"] = (fi_table["Score"] / fi_table["Score"].sum() * 100).round(1)
    fi_table["Share"] = fi_table["Share"].astype(str) + "%"
    st.dataframe(
        fi_table[["Rank","Feature","Score","Share"]]
          .style.format({"Score": "{:.4f}"}),
        use_container_width=True, hide_index=True
    )

    top = fi_table.iloc[0]
    st.markdown(f"""
    <div style='background:#071b2e;border:1px solid #1b3a5c;border-radius:10px;padding:16px 20px;
                font-family:Space Mono,monospace;font-size:0.82rem;color:#5a8aaa;margin-top:12px'>
        🔑 &nbsp;<span style='color:{TEAL};font-weight:700'>{top['Feature']}</span> &nbsp;is the top predictor —
        contributing <span style='color:#ffffff'>{top['Share']}</span> of the model's decision weight.
    </div>
    """, unsafe_allow_html=True)

# ── TAB 5 – PREDICT ───────────────────────────────────────────────────────────
with tab5:
    st.markdown('<p class="sec-head">// Single Customer Inference</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        age    = st.slider("Age", int(df["Age"].min()), int(df["Age"].max()), 32)
        ff     = st.selectbox("Frequent Flyer", ["No", "Yes", "No Record"])
        income = st.selectbox("Annual Income Class", ["Low Income", "Middle Income", "High Income"])
    with col2:
        services = st.slider("Services Opted", 1, 6, 3)
        social   = st.selectbox("Social Media Sync", ["No", "Yes"])
        hotel    = st.selectbox("Hotel Booking", ["No", "Yes"])

    if st.button("▶ RUN PREDICTION", use_container_width=True):
        input_data = {
            "Age": age, "FrequentFlyer": ff, "AnnualIncomeClass": income,
            "ServicesOpted": services, "AccountSyncedToSocialMedia": social,
            "BookedHotelOrNot": hotel,
        }
        input_df = pd.DataFrame([input_data])
        for c in input_df.select_dtypes(include="object").columns:
            if c in encoders:
                le = encoders[c]
                v  = input_df[c].astype(str).values[0]
                input_df[c] = le.transform([v])[0] if v in le.classes_ else 0

        pred  = model.predict(input_df[feature_names])[0]
        proba = model.predict_proba(input_df[feature_names])[0]

        r1, r2 = st.columns(2)
        if pred == 1:
            r1.markdown(f"""
            <div class="pred-churn">
                <div class="pred-label" style="color:#ff4d6d">⚠ CHURN RISK DETECTED</div>
                <div class="pred-text" style="color:#ff4d6d">WILL CHURN</div>
            </div>""", unsafe_allow_html=True)
        else:
            r1.markdown(f"""
            <div class="pred-safe">
                <div class="pred-label" style="color:#00d296">✓ RETENTION PREDICTED</div>
                <div class="pred-text" style="color:#00d296">WILL STAY</div>
            </div>""", unsafe_allow_html=True)

        r2.markdown(f"""
        <div class="kpi-card" style="text-align:center">
            <div class="kpi-label">CHURN PROBABILITY</div>
            <div class="kpi-value" style="color:{'#ff4d6d' if pred==1 else '#00d296'};font-size:2.4rem">
                {proba[1]*100:.1f}%
            </div>
            <div class="kpi-delta">Confidence band: ±{abs(proba[1]-0.5)*10:.1f}pp</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("")
        # Mini probability bar chart
        fig_pred, ax_pred = plt.subplots(figsize=(5, 1.2))
        fig_pred.patch.set_facecolor(DARK); ax_pred.set_facecolor(DARK)
        ax_pred.barh(["Retained","Churned"], [proba[0]*100, proba[1]*100],
                     color=[BLUE, RED], edgecolor=DARK, height=0.45)
        for i, v in enumerate([proba[0]*100, proba[1]*100]):
            ax_pred.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=10, color="#ffffff")
        ax_pred.set_xlim(0, 110)
        ax_pred.spines[["top","right","left","bottom"]].set_visible(False)
        ax_pred.tick_params(colors="#4a6a8a")
        fig_pred.tight_layout()
        st.pyplot(fig_pred)

    # Batch section
    st.markdown('<p class="sec-head">// Batch Inference — Upload CSV</p>', unsafe_allow_html=True)
    batch_file = st.file_uploader("Upload CSV for batch scoring", type="csv", key="batch")
    if batch_file:
        batch_df = pd.read_csv(batch_file)
        batch_proc = batch_df.copy()
        for col in batch_proc.select_dtypes(include="object").columns:
            if col in encoders:
                le = encoders[col]
                batch_proc[col] = batch_proc[col].astype(str).apply(
                    lambda v: le.transform([v])[0] if v in le.classes_ else 0
                )
        available = [f for f in feature_names if f in batch_proc.columns]
        if available:
            batch_preds = model.predict(batch_proc[available])
            batch_proba = model.predict_proba(batch_proc[available])[:, 1]
            batch_df["Churn_Prediction"] = batch_preds
            batch_df["Churn_Probability_%"] = (batch_proba * 100).round(2)
            batch_df["Risk_Label"] = batch_df["Churn_Prediction"].map({0: "RETAIN", 1: "AT RISK"})
            st.success(f"✅ Scored {len(batch_df)} records — {batch_preds.sum()} flagged as churn risk.")
            st.dataframe(batch_df, use_container_width=True)
            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇ Download Scored CSV", csv_out,
                               "flightguard_batch_results.csv", "text/csv",
                               use_container_width=True)
        else:
            st.error("Column mismatch — ensure the CSV contains the same features as training data.")

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center;font-family:Space Mono,monospace;font-size:0.68rem;color:#1e3a5a;padding:8px 0'>
    FLIGHTGUARD · CUSTOMER RETENTION INTELLIGENCE · GRADIENT BOOSTING CLASSIFIER ·
    B.TECH GEN AI · SEMESTER II · FINAL PROJECT
</div>
""", unsafe_allow_html=True)