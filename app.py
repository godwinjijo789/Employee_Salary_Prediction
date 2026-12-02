import warnings
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from statistical_analysis import analyze_correlation, compare_salary_groups
from advanced_analytics import render_advanced_analytics, render_employee_insights
from model_evaluation_report import build_model_evaluation_pdf

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="SalaryScope",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="auto",
)

EXPECTED = ["Age", "Experience", "Department", "Education", "Gender", "Salary"]
CATEGORICAL_FEATURES = ["Department", "Education", "Gender"]
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "employee_salary_cleaned.csv"
CHART_COLORS = ["#7C3AED", "#06B6D4", "#F97316", "#A855F7", "#EC4899", "#10B981", "#EF4444", "#6366F1"]
px.defaults.color_discrete_sequence = CHART_COLORS

st.markdown("""
<style>
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: .75rem;
        margin: .2rem 0 1.1rem;
        padding: .2rem .15rem 1rem;
        border-bottom: 1px solid rgba(148,163,184,.2);
    }
    .sidebar-brand-mark {
        display: flex;
        align-items: end;
        gap: 3px;
        height: 2.3rem;
        padding: .48rem;
        border-radius: 11px;
        background: linear-gradient(145deg, #7C3AED, #4F46E5);
        box-shadow: 0 6px 14px rgba(124,58,237,.22);
    }
    .sidebar-brand-mark span {
        display: block;
        width: 4px;
        border-radius: 4px;
        background: linear-gradient(180deg, #C4B5FD, #67E8F9);
    }
    .sidebar-brand-mark span:nth-child(1) { height: 9px; }
    .sidebar-brand-mark span:nth-child(2) { height: 15px; }
    .sidebar-brand-mark span:nth-child(3) { height: 11px; }
    .sidebar-brand-name {
        display: block;
        font-size: 1.02rem;
        font-weight: 800;
        letter-spacing: -.025em;
        line-height: 1.25;
    }
    .sidebar-brand-subtitle {
        display: block;
        margin-top: .16rem;
        color: #7C3AED;
        font-size: .6rem;
        font-weight: 750;
        letter-spacing: .11em;
    }
    .sidebar-section-label {
        margin: .85rem .25rem .35rem;
        color: #94A3B8;
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .topbar-dataset {
        display: flex;
        align-items: center;
        gap: .5rem;
        color: inherit;
        font-size: .72rem;
        line-height: 1.35;
    }
    .topbar-dataset__dot {
        flex: 0 0 .52rem;
        width: .52rem;
        height: .52rem;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 0 3px rgba(16,185,129,.12);
    }
    .topbar-dataset__name {
        display: block;
        font-weight: 700;
    }
    .topbar-dataset__detail {
        display: block;
        font-size: .66rem;
        opacity: .68;
    }
    .page-hero {
        padding: .2rem 0 1rem;
        margin: 0 0 1rem;
        border-bottom: 1px solid rgba(148,163,184,.22);
    }
    .page-hero h1 {
        margin: 0;
        color: inherit;
        font-size: clamp(1.55rem, 2.5vw, 2rem);
        font-weight: 700;
        letter-spacing: -.03em;
        line-height: 1.2;
    }
    .page-hero p {
        max-width: 800px;
        margin: .45rem 0 0;
        color: inherit;
        font-size: 1rem;
        line-height: 1.6;
        opacity: .72;
    }
    .stApp p,
    .stApp li {
        font-size: .8em;
    }
    .stApp p > strong:only-child {
        font-size: 1.1em;
    }
    [class*="st-key-sidebar_navigation_"] p {
        font-size: .9rem;
    }
    .stApp [data-testid="stMetricLabel"] p {
        font-size: .85rem;
    }
    .stApp [data-testid="stMetricValue"] {
        zoom: 1.03;
    }
    hr {
        margin: .5rem 0 !important;
    }
    .insight-banner {
        margin: .75rem 0;
        padding: .9rem 1rem;
        font-size: .8em;
        border-left: 4px solid #7C3AED;
        border-radius: 0 12px 12px 0;
        background: linear-gradient(90deg, rgba(124,58,237,.1), rgba(6,182,212,.05));
    }
    .st-key-dashboard-total-employees,
    .st-key-dashboard-average-salary,
    .st-key-dashboard-median-salary,
    .st-key-dashboard-average-experience,
    [class*="st-key-viz-"],
    [class*="st-key-card-"] {
        border-radius: 14px;
        transition: box-shadow 180ms ease;
    }
    .st-key-dashboard-total-employees:hover,
    .st-key-dashboard-average-salary:hover,
    .st-key-dashboard-median-salary:hover,
    .st-key-dashboard-average-experience:hover,
    .st-key-dashboard-total-employees:focus-within,
    .st-key-dashboard-average-salary:focus-within,
    .st-key-dashboard-median-salary:focus-within,
    .st-key-dashboard-average-experience:focus-within,
    [class*="st-key-viz-"]:hover,
    [class*="st-key-viz-"]:focus-within,
    [class*="st-key-card-"]:hover,
    [class*="st-key-card-"]:focus-within {
        box-shadow: 0 8px 20px rgba(124,58,237,.14);
    }
    @media (prefers-reduced-motion: reduce) {
        .st-key-dashboard-total-employees,
        .st-key-dashboard-average-salary,
        .st-key-dashboard-median-salary,
        .st-key-dashboard-average-experience,
        [class*="st-key-card-"] {
            transition: none;
        }
        [class*="st-key-viz-"] {
            transition: none;
        }
    }
    .stButton button {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        min-height: 42px;
        font-size: 0.84rem;
        font-weight: 600;
        line-height: 1.1;
    }
    .stButton button p {
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        min-height: 2.55rem;
        justify-content: flex-start;
        border-radius: 10px;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button > div {
        width: 100%;
        justify-content: flex-start !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] [data-testid="stMarkdownContainer"] {
        width: 100%;
        text-align: left;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        gap: .6rem;
        width: 100%;
        margin: 0;
        text-align: left;
    }
    @media (max-width: 640px) {
        .sidebar-brand { margin-bottom: .75rem; }
        .page-hero { padding-bottom: .75rem; }
    }
</style>
""", unsafe_allow_html=True)

def money(v):
    if pd.isna(v):
        return "—"
    return f"₹{v:,.0f}"

def r2_value(v):
    if pd.isna(v):
        return "—"
    return f"{v:.5f}"

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

@st.cache_data(show_spinner="Loading employee dataset...")
def load_default_dataset(path, modified_at_ns):
    return normalize_columns(pd.read_csv(path))

def validate_dataset(df):
    missing = [c for c in EXPECTED if c not in df.columns]
    return missing

def select_page(page_name):
    if st.session_state["active_dashboard_page"] != page_name:
        st.session_state["active_dashboard_page"] = page_name
        st.session_state["scroll_to_page_top"] = True

def get_feature_types(df, features):
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical

def make_preprocessor(numeric, categorical, scale_numeric=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline(cat_steps), categorical),
    ], remainder="drop")

def make_regression_models(random_state):
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state, min_samples_leaf=2),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, random_state=random_state, min_samples_leaf=2, n_jobs=-1
        ),
    }

def train_regressors(df, target, features, test_size, random_state):
    work = df[features + [target]].copy()
    work[target] = pd.to_numeric(work[target], errors="coerce")
    work = work.dropna(subset=[target])
    X, y = work[features], work[target]
    if len(work) < 10:
        raise ValueError("At least 10 rows with a valid salary target are needed for model training.")
    if y.nunique() < 2:
        raise ValueError("Salary must contain at least two different numeric values.")
    numeric, categorical = get_feature_types(X, features)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    models = make_regression_models(random_state)
    fitted, rows, predictions = {}, [], {}
    for name, model in models.items():
        pipe = Pipeline([
            ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=True)),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        fitted[name] = pipe
        predictions[name] = pred
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R² Score": r2_score(y_test, pred),
        })
    return fitted, pd.DataFrame(rows), X_test, y_test, predictions, work

@st.cache_data(show_spinner=False, max_entries=6)
def cross_validate_regressors(df, target, features, folds, random_state):
    if folds < 2:
        raise ValueError("Cross-validation needs at least two folds.")
    work = df[features + [target]].copy()
    work[target] = pd.to_numeric(work[target], errors="coerce")
    work = work.dropna(subset=[target])
    if len(work) < max(10, folds * 2):
        raise ValueError("There are too few valid salary rows for the selected fold count.")
    X, y = work[features], work[target]
    if y.nunique() < 2:
        raise ValueError("Salary must contain at least two different numeric values.")
    numeric, categorical = get_feature_types(X, features)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2",
    }
    rows = []
    for name, model in make_regression_models(random_state).items():
        pipeline = Pipeline([
            ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=True)),
            ("model", model),
        ])
        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        rows.append({
            "Model": name,
            "MAE mean (₹)": float(-scores["test_MAE"].mean()),
            "MAE std (₹)": float(scores["test_MAE"].std()),
            "RMSE mean (₹)": float(-scores["test_RMSE"].mean()),
            "RMSE std (₹)": float(scores["test_RMSE"].std()),
            "R² mean": float(scores["test_R2"].mean()),
            "R² std": float(scores["test_R2"].std()),
        })
    return pd.DataFrame(rows)

@st.cache_data(show_spinner=False, max_entries=4)
def cached_model_evaluation_pdf(metrics, diagnostics, selected_model, cv_results):
    return build_model_evaluation_pdf(metrics, diagnostics, selected_model, cv_results)

def run_clustering(df, features, k, random_state):
    X = df[features].copy()
    numeric, categorical = get_feature_types(X, features)
    prep = make_preprocessor(numeric, categorical, scale_numeric=True)
    transformed = prep.fit_transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = model.fit_predict(transformed)
    result = df.copy()
    result["Cluster"] = labels
    sil = None
    if k > 1 and len(result) > k and len(np.unique(labels)) > 1:
        # Sampling keeps silhouette computation responsive on larger datasets.
        if len(result) > 4000:
            sil = silhouette_score(transformed, labels, sample_size=4000, random_state=random_state)
        else:
            sil = silhouette_score(transformed, labels)
    return result, model, prep, sil

def is_dark_mode():
    theme_context = getattr(getattr(st, "context", None), "theme", None)
    return getattr(theme_context, "type", "light") == "dark"

def fig_theme(fig, title=None):
    dark_mode = is_dark_mode()
    grid_color = "rgba(148, 163, 184, 0.18)" if dark_mode else "rgba(100, 116, 139, 0.16)"
    fig.update_layout(
        title=title,
        template="plotly_dark" if dark_mode else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=CHART_COLORS,
        margin=dict(l=72, r=52, t=48, b=96),
        font=dict(family="Inter, sans-serif", size=12, color="#E8EEF8" if dark_mode else "#26384A"),
        title_font_size=15,
        legend_title_text="",
        legend_font_size=10,
        hoverlabel=dict(bgcolor="#16243A" if dark_mode else "#FFFFFF", font_color="#E8EEF8" if dark_mode else "#172033"),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        automargin=True,
        side="bottom",
        ticks="outside",
        ticklabelposition="outside",
        ticklabelstandoff=6,
        tickfont=dict(size=10),
        title_font=dict(size=11),
        title_standoff=60,
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        automargin=True,
        ticks="outside",
        ticklabelposition="outside",
        ticklabelstandoff=6,
        tickfont=dict(size=10),
        title_font=dict(size=11),
        title_standoff=22,
    )
    fig.for_each_yaxis(
        lambda axis: axis.update(side="right" if axis.overlaying else "left")
    )
    fig.for_each_scene(
        lambda scene: scene.update(
            xaxis=dict(ticks="outside", tickfont=dict(size=10), title_font=dict(size=11)),
            yaxis=dict(ticks="outside", tickfont=dict(size=10), title_font=dict(size=11)),
            zaxis=dict(ticks="outside", tickfont=dict(size=10), title_font=dict(size=11)),
        )
    )
    for trace in fig.data:
        values = getattr(trace, "x", None)
        if values is None:
            continue
        try:
            labels = list(values)
        except TypeError:
            continue
        if labels and all(isinstance(value, (str, np.str_)) for value in labels):
            if len(set(labels)) > 4 or max(map(len, labels)) > 12:
                fig.update_xaxes(tickangle=-30)
                break
    return fig

def page_header(title, description=None):
    description_html = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(
        f'<section class="page-hero"><h1>{escape(title)}</h1>{description_html}</section>',
        unsafe_allow_html=True,
    )

def numeric_range_slider(series, label, key, step):
    values = series.dropna()
    if values.empty:
        st.caption(f"{label}: no numeric values available.")
        return None
    lower, upper = float(values.min()), float(values.max())
    if lower == upper:
        st.caption(f"{label}: only {lower:.1f} is present.")
        return (lower, upper)
    return st.slider(
        label,
        min_value=lower,
        max_value=upper,
        value=(lower, upper),
        step=min(step, upper - lower),
        format="%.1f",
        key=key,
    )

# ---------- Sidebar ----------
navigation_pages = [
    "Dashboard",
    "Data Explorer",
    "Preprocessing",
    "Statistical Analysis",
    "Salary Predictor",
    "Pattern",
    "Advanced Unsupervised Learning Analytics",
    "Employee Insights",
    "Model Evaluation",
    "Smart Insights",
    "About Project",
]
navigation_labels = {
    "Dashboard": ":material/dashboard: Dashboard",
    "Data Explorer": ":material/query_stats: Data Explorer",
    "Preprocessing": ":material/rule: Preprocessing",
    "Statistical Analysis": ":material/analytics: Statistics",
    "Salary Predictor": ":material/payments: Salary Predictor",
    "Pattern": ":material/hub: Pattern",
    "Advanced Unsupervised Learning Analytics": ":material/science: Advanced Analytics",
    "Employee Insights": ":material/insights: Employee Insights",
    "Model Evaluation": ":material/monitoring: Models",
    "Smart Insights": ":material/lightbulb: Smart Insights",
    "About Project": ":material/menu_book: About",
}
if "active_dashboard_page" not in st.session_state:
    st.session_state["active_dashboard_page"] = st.session_state.get(
        "dashboard_navigation", "Dashboard"
    )
if st.session_state["active_dashboard_page"] == "Overview":
    st.session_state["active_dashboard_page"] = "Dashboard"
if st.session_state["active_dashboard_page"] not in navigation_pages:
    st.session_state["active_dashboard_page"] = "Dashboard"

st.sidebar.markdown(
    '<div class="sidebar-brand">'
    '<span class="sidebar-brand-mark"><span></span><span></span><span></span></span>'
    '<div><span class="sidebar-brand-name">SalaryScope</span>'
    '<span class="sidebar-brand-subtitle">EMPLOYEE ANALYTICS</span></div></div>',
    unsafe_allow_html=True,
)
run_button = st.sidebar.button(
    ":material/refresh: Train / refresh analysis",
    key="train_refresh_button",
    type="primary",
    width="stretch",
)
st.sidebar.markdown(
    '<div class="sidebar-section-label">Workspace</div>',
    unsafe_allow_html=True,
)
for option in navigation_pages:
    st.sidebar.button(
        navigation_labels[option],
        key=f"sidebar_navigation_{option}",
        type="primary" if st.session_state["active_dashboard_page"] == option else "tertiary",
        width="stretch",
        on_click=select_page,
        args=(option,),
    )
page = st.session_state["active_dashboard_page"]
should_scroll_to_top = st.session_state.pop("scroll_to_page_top", False)
st.html(
    f"""
    <script>
    (() => {{
        const scrollMainToTop = () => {{
            const main = document.querySelector("main, section.main");
            if (main) main.scrollTop = 0;
            window.scrollTo(0, 0);
        }};

        if (!window.__salaryScopeScrollHandlerInstalled) {{
            window.__salaryScopeScrollHandlerInstalled = true;
            const findTab = (event) => {{
                const target = event.target instanceof Element
                    ? event.target
                    : event.target?.parentElement;
                return target?.closest('[role="tab"]');
            }};

            document.addEventListener("click", (event) => {{
                const tab = findTab(event);
                if (tab && tab.getAttribute("aria-selected") !== "true") {{
                    requestAnimationFrame(scrollMainToTop);
                }}
            }}, true);

            document.addEventListener("keydown", (event) => {{
                const tab = findTab(event);
                if (!tab) return;
                const tabs = Array.from(
                    tab.closest('[role="tablist"]')?.querySelectorAll('[role="tab"]') || []
                );
                const selectedIndex = tabs.findIndex(
                    item => item.getAttribute("aria-selected") === "true"
                );
                if (selectedIndex < 0) return;

                let nextIndex = selectedIndex;
                if (event.key === "ArrowRight") nextIndex = (selectedIndex + 1) % tabs.length;
                if (event.key === "ArrowLeft") nextIndex = (selectedIndex - 1 + tabs.length) % tabs.length;
                if (event.key === "Home") nextIndex = 0;
                if (event.key === "End") nextIndex = tabs.length - 1;
                if (event.key === "Enter" || event.key === " ") nextIndex = tabs.indexOf(tab);
                if (nextIndex !== selectedIndex) requestAnimationFrame(scrollMainToTop);
            }}, true);
        }}

        if ({str(should_scroll_to_top).lower()}) {{
            requestAnimationFrame(scrollMainToTop);
        }}
    }})();
    </script>
    """,
    unsafe_allow_javascript=True,
)

try:
    df = load_default_dataset(
        str(DEFAULT_DATASET_PATH),
        DEFAULT_DATASET_PATH.stat().st_mtime_ns,
    )
except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
    st.error(f"Could not load employee dataset `{DEFAULT_DATASET_PATH}`: {e}")
    st.stop()

st.session_state["raw_df"] = df

missing = validate_dataset(df)
if missing:
    st.error("The employee dataset is missing required columns: " + ", ".join(missing))
    st.write("Available columns:", list(df.columns))
    st.warning(f"Check the column names in `{DEFAULT_DATASET_PATH}`.")
    st.stop()

# Numeric coercion for expected numeric fields.
for col in ["Age", "Experience", "Salary"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

data_fingerprint = str(int(pd.util.hash_pandas_object(df, index=True).sum()))

# Model controls and cached-in-session results.
with st.sidebar.expander("Model settings", expanded=False):
    test_fraction = st.slider("Test data (%)", 10, 40, 20, 5) / 100
    random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)
    st.caption("Employee behavior clustering excludes names, IDs, and salary.")
cluster_k = 2

if "analysis_signature" not in st.session_state:
    st.session_state["analysis_signature"] = None

signature = (
    data_fingerprint, tuple(df.columns), test_fraction, cluster_k,
    int(random_state),
)
if run_button or st.session_state.get("analysis_signature") != signature:
    try:
        with st.spinner("Training salary models and discovering employee clusters..."):
            features = ["Age", "Experience", "Department", "Education", "Gender"]
            fitted, metrics, X_test, y_test, preds, modelling_df = train_regressors(
                df, "Salary", features, test_fraction, int(random_state)
            )
            cluster_features = features.copy()
            cluster_source = df.copy()
            cluster_source = cluster_source.reset_index(drop=True)
            clustered, km, cluster_prep, sil = run_clustering(
                cluster_source, cluster_features, cluster_k, int(random_state)
            )
            st.session_state.update({
                "models": fitted, "metrics": metrics, "X_test": X_test, "y_test": y_test,
                "preds": preds, "modelling_df": modelling_df, "clustered": clustered,
                "cluster_model": km, "cluster_preprocessor": cluster_prep, "silhouette": sil,
                "cluster_features": cluster_features, "analysis_signature": signature,
            })
    except Exception as e:
        st.error(f"Analysis could not be completed: {e}")
        st.stop()

models = st.session_state["models"]
metrics = st.session_state["metrics"]
clustered = st.session_state["clustered"]
sil = st.session_state["silhouette"]
best_model_name = metrics.sort_values("MAE").iloc[0]["Model"]
best_model = models[best_model_name]

# ---------- Workspace toolbar ----------
with st.container(border=True, key="card-workspace-toolbar"):
    search_input_col, dataset_col = st.columns(
        [5, 1.75],
        gap="small",
        vertical_alignment="center",
    )
    search_query = search_input_col.text_input(
        "Search employee records",
        key="global_employee_search",
        placeholder="Search employees, IDs, or departments...",
        label_visibility="collapsed",
    )
    dataset_col.markdown(
        '<div class="topbar-dataset">'
        '<span class="topbar-dataset__dot"></span>'
        f'<span><span class="topbar-dataset__name">{escape(DEFAULT_DATASET_PATH.name)}</span>'
        f'<span class="topbar-dataset__detail">{len(df):,} employee records · ready</span></span>'
        '</div>',
        unsafe_allow_html=True,
    )

if search_query.strip():
    search_columns = [
        column
        for column in ("Name", "EmployeeID", "Department", "Education", "Gender")
        if column in df.columns
    ]
    if not search_columns:
        st.info("This dataset has no searchable employee identity or category columns.")
    else:
        matches_mask = pd.Series(False, index=df.index)
        for column in search_columns:
            matches_mask |= df[column].astype("string").str.contains(
                search_query.strip(),
                case=False,
                regex=False,
                na=False,
            )
        search_results = df.loc[matches_mask]
        result_columns = [
            column
            for column in ("EmployeeID", "Name", "Department", "Salary", "Experience")
            if column in search_results.columns
        ]
        with st.container(border=True, key="card-employee-search-results"):
            st.markdown(f"**Employee search · {len(search_results):,} matches**")
            if search_results.empty:
                st.caption("No matches found. Try a name, employee ID, or department.")
            else:
                st.dataframe(
                    search_results[result_columns].head(10),
                    hide_index=True,
                    width="stretch",
                    alt="Employee search results",
                )
                if len(search_results) > 10:
                    st.caption("Showing the first 10 matches.")

# ---------- Pages ----------
if page == "Dashboard":
    page_header("Workforce dashboard")
    department_options = sorted(df["Department"].fillna("Missing").astype(str).unique().tolist())
    valid_salary = df["Salary"].dropna()
    experience = df["Experience"].dropna()
    with st.grid(4, min_column_width=160, gap="small"):
        with st.container(key="dashboard-total-employees"):
            st.metric(":material/groups: Total employees", f"{len(df):,}", border=True)
        with st.container(key="dashboard-average-salary"):
            st.metric(
                ":material/payments: Average salary",
                money(valid_salary.mean()) if len(valid_salary) else "—",
                border=True,
            )
        with st.container(key="dashboard-median-salary"):
            st.metric(
                ":material/vertical_align_center: Median salary",
                money(valid_salary.median()) if len(valid_salary) else "—",
                border=True,
            )
        with st.container(key="dashboard-average-experience"):
            st.metric(
                ":material/work_history: Avg. experience",
                f"{experience.mean():.1f} yrs" if len(experience) else "—",
                border=True,
            )
    st.divider()
    filter_columns = st.columns(2, gap="small")
    with filter_columns[0]:
        selected_departments = st.multiselect(
            "Departments",
            department_options,
            default=department_options,
            key=f"overview_departments_{data_fingerprint}",
        )
    with filter_columns[1]:
        salary_view = st.selectbox(
            "Salary chart",
            ["Salary distribution", "By department", "By experience", "3D salary landscape"],
            key="overview_salary_view",
        )
    overview_df = df[df["Department"].fillna("Missing").astype(str).isin(selected_departments)]
    overview_salary = overview_df["Salary"].dropna()
    st.subheader("Explore salary patterns")
    if overview_df.empty:
        st.info("Choose at least one department to show overview charts.")
    else:
        chart_columns = st.columns(2, gap="small")
        with chart_columns[0]:
            with st.container(border=True, key="viz-dashboard-salary-distribution"):
                st.markdown(f"**{salary_view}**")
                if salary_view == "Salary distribution":
                    fig = px.histogram(
                        overview_df.dropna(subset=["Salary"]),
                        x="Salary",
                        nbins=30,
                        marginal="violin",
                        color_discrete_sequence=[CHART_COLORS[0]],
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    if not overview_salary.empty:
                        fig.add_vline(
                            x=overview_salary.mean(),
                            line_dash="dash",
                            line_color=CHART_COLORS[1],
                        )
                        fig.add_vline(
                            x=overview_salary.median(),
                            line_dash="dot",
                            line_color=CHART_COLORS[2],
                        )
                    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
                elif salary_view == "By department":
                    salary_by_department = (
                        overview_df.groupby("Department", dropna=False)["Salary"]
                        .mean().reset_index()
                    ).dropna(subset=["Salary"]).sort_values("Salary")
                    fig = px.bar(
                        salary_by_department,
                        x="Salary",
                        y="Department",
                        orientation="h",
                        color="Salary",
                        color_continuous_scale=["#C4B5FD", "#7C3AED", "#312E81"],
                        text_auto=".2s",
                        labels={"Salary": "Average monthly salary (₹)"},
                    )
                    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
                elif salary_view == "By experience":
                    fig = px.scatter(
                        overview_df.dropna(subset=["Experience", "Salary"]),
                        x="Experience",
                        y="Salary",
                        color="Department",
                        hover_data=["Age", "Education"],
                        opacity=0.78,
                        render_mode="webgl",
                        labels={
                            "Experience": "Experience (years)",
                            "Salary": "Monthly salary (₹)",
                        },
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                else:
                    plot_df = overview_df.dropna(
                        subset=["Age", "Experience", "Salary"]
                    )
                    if len(plot_df) > 5000:
                        plot_df = plot_df.sample(5000, random_state=42)
                    fig = px.scatter_3d(
                        plot_df,
                        x="Age",
                        y="Experience",
                        z="Salary",
                        color="Department",
                        hover_data=["Education", "Gender"],
                        opacity=0.78,
                        labels={
                            "Age": "Age (years)",
                            "Experience": "Experience (years)",
                            "Salary": "Monthly salary (₹)",
                        },
                    )
                    fig.update_traces(marker=dict(size=4))
                    fig.update_layout(
                        scene=dict(
                            xaxis_title="Age (years)",
                            yaxis_title="Experience (years)",
                            zaxis_title="Monthly salary (₹)",
                        )
                    )
                st.plotly_chart(fig_theme(fig), width="stretch")
                if salary_view == "Salary distribution" and not overview_salary.empty:
                    st.caption(
                        f"Dashed line: mean {money(overview_salary.mean())} · "
                        f"dotted line: median {money(overview_salary.median())}."
                    )
        with chart_columns[1]:
            with st.container(border=True, key="viz-dashboard-team-composition"):
                st.markdown("**Team composition**")
                counts = (
                    overview_df["Department"].fillna("Missing")
                    .value_counts().rename_axis("Department")
                    .reset_index(name="Employees")
                )
                fig = px.pie(
                    counts,
                    names="Department",
                    values="Employees",
                    hole=0.66,
                    color_discrete_sequence=CHART_COLORS,
                )
                fig.update_traces(textposition="inside", textinfo="percent")
                fig.add_annotation(
                    text=f"<b>{len(overview_df):,}</b><br>employees",
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    font=dict(size=16, color="#E8EEF8" if is_dark_mode() else "#26384A"),
                )
                st.plotly_chart(fig_theme(fig), width="stretch")
    st.subheader("Model snapshot")
    snapshot = metrics.sort_values("MAE").copy()
    st.dataframe(
        snapshot.style.format({
            "MAE": "₹{:,.2f}",
            "MSE": "{:,.2f}",
            "RMSE": "₹{:,.2f}",
            "R² Score": "{:.5f}",
        }),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Lowest test MAE: {best_model_name} ({money(metrics['MAE'].min())}). "
        "Treat results as exploratory."
    )

elif page == "Data Explorer":
    page_header("Exploratory data analysis")
    department_options = sorted(df["Department"].fillna("Missing").astype(str).unique().tolist())
    gender_options = sorted(df["Gender"].fillna("Missing").astype(str).unique().tolist())
    education_options = sorted(df["Education"].fillna("Missing").astype(str).unique().tolist())
    with st.container(border=True, key="card-eda-filters"):
        st.subheader("Refine the records", anchor=False)
        st.caption("Choose categories to narrow the results. Leave a category blank to include all.")
        with st.grid("auto", min_column_width=240, gap="small"):
            selected_departments = st.multiselect(
                "Department", department_options,
                placeholder="All departments",
                key=f"eda_departments_{data_fingerprint}",
            )
            selected_genders = st.multiselect(
                "Gender", gender_options,
                placeholder="All genders",
                key=f"eda_genders_{data_fingerprint}",
            )
            selected_education = st.multiselect(
                "Education level", education_options,
                placeholder="All education levels",
                key=f"eda_education_{data_fingerprint}",
            )
        age_col, experience_col = st.columns(2)
        with age_col:
            age_range = numeric_range_slider(
                df["Age"], "Age range (years)", f"eda_age_{data_fingerprint}", 1.0
            )
        with experience_col:
            experience_range = numeric_range_slider(
                df["Experience"], "Experience range (years)",
                f"eda_experience_{data_fingerprint}", 0.5,
            )
        salary_range = numeric_range_slider(
            df["Salary"], "Salary range (₹)",
            f"eda_salary_{data_fingerprint}", 1000.0,
        )
    filtered = df.copy()
    for column, selected in (
        ("Department", selected_departments),
        ("Gender", selected_genders),
        ("Education", selected_education),
    ):
        if selected:
            filtered = filtered[
                filtered[column].fillna("Missing").astype(str).isin(selected)
            ]
    if age_range is not None:
        filtered = filtered[
            filtered["Age"].between(*age_range) | filtered["Age"].isna()
        ]
    if experience_range is not None:
        filtered = filtered[
            filtered["Experience"].between(*experience_range)
            | filtered["Experience"].isna()
        ]
    if salary_range is not None:
        filtered = filtered[
            filtered["Salary"].between(*salary_range)
            | filtered["Salary"].isna()
        ]
    salary_values = filtered["Salary"].dropna()
    experience_values = filtered["Experience"].dropna()
    record_metric, salary_metric, experience_metric = st.columns(3)
    record_metric.metric("Matching records", f"{len(filtered):,}")
    salary_metric.metric(
        "Median monthly salary",
        money(salary_values.median()) if not salary_values.empty else "—",
    )
    experience_metric.metric(
        "Median experience",
        f"{experience_values.median():.1f} years" if not experience_values.empty else "—",
    )
    st.divider()
    st.caption(
        f"From {len(df):,} total records. Rows with missing age or experience remain "
        "included when those ranges are used."
    )
    if filtered.empty:
        st.info("No records match these filters. Expand one or more selections to continue.")
    else:
        compensation_tab, workforce_tab, three_d_tab = st.tabs(
            ["Salary patterns", "Workforce patterns", "3D salary explorer"]
        )
        with compensation_tab:
            salary_records = filtered.dropna(subset=["Salary"]).copy()
            histogram_col, salary_box_col = st.columns(2)
            with histogram_col.container(border=True, key="viz-eda-salary-distribution"):
                st.markdown("**Salary distribution**")
                if salary_records.empty:
                    st.info("No numeric salary values match these filters.")
                else:
                    fig = px.histogram(
                        salary_records,
                        x="Salary",
                        nbins=30,
                        marginal="violin",
                        color_discrete_sequence=[CHART_COLORS[0]],
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")
            with salary_box_col.container(border=True, key="viz-eda-salary-spread"):
                st.markdown("**Salary spread and outliers**")
                if salary_records.empty:
                    st.info("No numeric salary values match these filters.")
                else:
                    fig = px.box(
                        salary_records,
                        y="Salary",
                        points="outliers",
                        color_discrete_sequence=[CHART_COLORS[1]],
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")

            department_salary = (
                salary_records.assign(
                    Department=salary_records["Department"].fillna("Missing").astype(str)
                )
                .groupby("Department", dropna=False)["Salary"]
                .agg(Mean="mean", Median="median")
                .reset_index()
                .melt(
                    id_vars="Department",
                    value_vars=["Mean", "Median"],
                    var_name="Measure",
                    value_name="Salary",
                )
            )
            dept_col, education_col = st.columns(2)
            with dept_col.container(border=True, key="viz-eda-department-salary"):
                st.markdown("**Salary by department**")
                if department_salary.empty:
                    st.info("No department salary values match these filters.")
                else:
                    fig = px.bar(
                        department_salary,
                        x="Salary",
                        y="Department",
                        color="Measure",
                        barmode="group",
                        orientation="h",
                        color_discrete_sequence=CHART_COLORS,
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")
            with education_col.container(border=True, key="viz-eda-education-salary"):
                st.markdown("**Salary by education level**")
                education_salary = salary_records.assign(
                    Education=salary_records["Education"].fillna("Missing").astype(str)
                )
                if education_salary.empty:
                    st.info("No education-level salary values match these filters.")
                else:
                    fig = px.box(
                        education_salary,
                        x="Education",
                        y="Salary",
                        color="Education",
                        points="outliers",
                        color_discrete_sequence=CHART_COLORS,
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")
            with st.container(border=True, key="viz-eda-gender-salary"):
                st.markdown("**Salary by gender**")
                gender_salary = salary_records.assign(
                    Gender=salary_records["Gender"].fillna("Missing").astype(str)
                )
                if gender_salary.empty:
                    st.info("No gender salary values match these filters.")
                else:
                    fig = px.box(
                        gender_salary,
                        x="Gender",
                        y="Salary",
                        color="Gender",
                        points="outliers",
                        color_discrete_sequence=CHART_COLORS,
                        labels={"Salary": "Monthly salary (₹)"},
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")
        with workforce_tab:
            age_salary_col, experience_salary_col = st.columns(2)
            with age_salary_col.container(border=True, key="viz-eda-age-salary"):
                st.markdown("**Age vs. salary**")
                age_salary = filtered.dropna(subset=["Age", "Salary"])
                if age_salary.empty:
                    st.info("No age and salary pairs match these filters.")
                else:
                    fig = px.scatter(
                        age_salary,
                        x="Age",
                        y="Salary",
                        color="Department",
                        hover_data=["Experience", "Education", "Gender"],
                        opacity=0.78,
                        render_mode="webgl",
                        labels={"Age": "Age (years)", "Salary": "Monthly salary (₹)"},
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")
            with experience_salary_col.container(border=True, key="viz-eda-experience-salary"):
                st.markdown("**Experience vs. salary**")
                experience_salary = filtered.dropna(
                    subset=["Experience", "Salary"]
                )
                if experience_salary.empty:
                    st.info("No experience and salary pairs match these filters.")
                else:
                    fig = px.scatter(
                        experience_salary,
                        x="Experience",
                        y="Salary",
                        color="Department",
                        hover_data=["Age", "Education", "Gender"],
                        opacity=0.78,
                        render_mode="webgl",
                        labels={
                            "Experience": "Experience (years)",
                            "Salary": "Monthly salary (₹)",
                        },
                    )
                    fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                    st.plotly_chart(fig_theme(fig), width="stretch")

            density_col, department_count_col = st.columns(2)
            with density_col.container(border=True, key="viz-eda-age-experience-density"):
                st.markdown("**Age vs. experience distribution**")
                age_experience = filtered.dropna(subset=["Age", "Experience"])
                if age_experience.empty:
                    st.info("No age and experience pairs match these filters.")
                else:
                    fig = px.density_heatmap(
                        age_experience,
                        x="Age",
                        y="Experience",
                        nbinsx=20,
                        nbinsy=20,
                        color_continuous_scale=["#EDE9FE", "#7C3AED", "#312E81"],
                        labels={"Age": "Age (years)", "Experience": "Experience (years)"},
                    )
                    st.plotly_chart(fig_theme(fig), width="stretch")
            with department_count_col.container(border=True, key="viz-eda-department-count"):
                st.markdown("**Employees by department**")
                department_counts = (
                    filtered["Department"].fillna("Missing").astype(str)
                    .value_counts().rename_axis("Department")
                    .reset_index(name="Employees")
                )
                fig = px.bar(
                    department_counts,
                    x="Department",
                    y="Employees",
                    color="Department",
                    text="Employees",
                    color_discrete_sequence=CHART_COLORS,
                    labels={"Employees": "Employee records"},
                )
                fig.update_traces(textposition="outside", cliponaxis=False)
                st.plotly_chart(fig_theme(fig), width="stretch")

            with st.container(border=True, key="viz-eda-correlation"):
                st.markdown("**Numeric feature correlation**")
                numeric_data = filtered[["Age", "Experience", "Salary"]]
                numeric_data = numeric_data.dropna(axis=1, how="all")
                numeric_data = numeric_data.loc[:, numeric_data.nunique(dropna=True) > 1]
                correlation_data = numeric_data.dropna()
                if len(correlation_data) < 2 or correlation_data.shape[1] < 2:
                    st.info("At least two varying numeric fields with paired values are needed for a correlation heatmap.")
                else:
                    correlation = correlation_data.corr()
                    fig = px.imshow(
                        correlation,
                        text_auto=".2f",
                        zmin=-1,
                        zmax=1,
                        color_continuous_scale=["#EF4444", "#F8FAFC", "#7C3AED"],
                        labels={"color": "Correlation"},
                    )
                    st.plotly_chart(
                        fig_theme(fig),
                        width="stretch",
                    )
        with three_d_tab:
            st.markdown("**Rotate, zoom, and hover to inspect the salary landscape.**")
            plot_3d = filtered.dropna(
                subset=["Age", "Experience", "Salary"]
            )
            if len(plot_3d) > 5000:
                plot_3d = plot_3d.sample(5000, random_state=42)
            if plot_3d.empty:
                st.info("At least one complete age, experience, and salary record is needed for this view.")
            else:
                fig = px.scatter_3d(
                    plot_3d,
                    x="Age",
                    y="Experience",
                    z="Salary",
                    color="Department",
                    hover_data=["Education", "Gender"],
                    opacity=0.8,
                    labels={
                        "Age": "Age (years)",
                        "Experience": "Experience (years)",
                        "Salary": "Monthly salary (₹)",
                    },
                )
                fig.update_traces(marker=dict(size=4))
                fig.update_layout(
                    scene=dict(
                        xaxis_title="Age (years)",
                        yaxis_title="Experience (years)",
                        zaxis_title="Monthly salary (₹)",
                    )
                )
                st.plotly_chart(
                    fig_theme(fig),
                    width="stretch",
                    key="viz-eda-salary-landscape",
                )

    with st.expander("Filtered employee records"):
        table_search = st.text_input("Search employee records", key=f"eda_search_{data_fingerprint}")
        table_df = filtered
        if table_search.strip():
            search = table_search.strip().lower()
            table_df = filtered[
                filtered.astype(str).apply(
                    lambda column: column.str.lower().str.contains(search, regex=False, na=False)
                ).any(axis=1)
            ]
        st.caption(f"{len(table_df):,} matching records")
        st.dataframe(table_df.head(500), width="stretch", hide_index=True)
        st.download_button(
            "Download filtered data (CSV)",
            filtered.to_csv(index=False).encode("utf-8"),
            "filtered_employee_data.csv",
            "text/csv",
        )

elif page == "Statistical Analysis":
    page_header(
        "Statistical analysis"
    )
    correlation_tab, group_test_tab = st.tabs(
        ["Correlation analysis", "Salary group tests"]
    )

    with correlation_tab:
        numeric_columns = ["Age", "Experience", "Salary"]
        numeric_data = (
            df[numeric_columns]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        numeric_columns = [
            column for column in numeric_columns
            if numeric_data[column].nunique(dropna=True) > 1
        ]
        if len(numeric_columns) < 2:
            st.info("At least two varying numeric fields are needed for correlation analysis.")
        else:
            method_column, confidence_column = st.columns(2)
            method = method_column.selectbox(
                "Correlation method",
                ["Pearson", "Spearman"],
                help="Pearson measures linear association; Spearman measures monotonic rank association.",
                key="stat_correlation_method",
            )
            confidence_percent = confidence_column.selectbox(
                "Pearson confidence interval",
                [90, 95, 99],
                index=1,
                format_func=lambda value: f"{value}%",
                key="stat_correlation_confidence",
            )
            correlation_matrix = numeric_data.corr(
                method=method.lower(),
                min_periods=3,
            )
            matrix_figure = px.imshow(
                correlation_matrix,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale=["#EF4444", "#F8FAFC", "#7C3AED"],
                labels={"color": "Correlation"},
            )
            st.plotly_chart(
                fig_theme(matrix_figure),
                alt=f"{method} correlation matrix for age, experience, and salary",
                key="viz-statistics-correlation-matrix",
            )

            st.markdown("#### Test a selected variable pair")
            first_column, second_column = st.columns(2)
            first_default = (
                numeric_columns.index("Experience")
                if "Experience" in numeric_columns else 0
            )
            first_variable = first_column.selectbox(
                "First variable",
                numeric_columns,
                index=first_default,
                key="stat_correlation_first",
            )
            second_options = [
                column for column in numeric_columns if column != first_variable
            ]
            second_default = (
                second_options.index("Salary")
                if "Salary" in second_options else 0
            )
            second_variable = second_column.selectbox(
                "Second variable",
                second_options,
                index=second_default,
                key="stat_correlation_second",
            )
            try:
                correlation_result = analyze_correlation(
                    numeric_data[first_variable],
                    numeric_data[second_variable],
                    method,
                    confidence_percent / 100,
                )
            except ValueError as error:
                st.info(f"Correlation is unavailable: {error}")
            else:
                coefficient_label = "Pearson r" if method == "Pearson" else "Spearman ρ"
                with st.grid(3, min_column_width=160, gap="small"):
                    with st.container(key="card-statistics-correlation-coefficient"):
                        st.metric(
                            coefficient_label,
                            f"{correlation_result.coefficient:.3f}",
                            border=True,
                        )
                    with st.container(key="card-statistics-correlation-pvalue"):
                        st.metric(
                            "p-value",
                            "<0.001" if correlation_result.p_value < 0.001
                            else f"{correlation_result.p_value:.3f}",
                            border=True,
                        )
                    with st.container(key="card-statistics-correlation-sample"):
                        st.metric(
                            "Paired records",
                            f"{correlation_result.sample_size:,}",
                            border=True,
                        )
                st.divider()
                if correlation_result.confidence_interval is not None:
                    lower, upper = correlation_result.confidence_interval
                    st.caption(
                        f"{confidence_percent}% confidence interval for Pearson r: "
                        f"[{lower:.3f}, {upper:.3f}]."
                    )
                else:
                    st.caption(
                        "A confidence interval is shown for Pearson only. "
                        "The Spearman p-value is an approximation for large samples."
                    )
                st.caption(
                    "The p-value tests for zero association; correlation does not imply causation. "
                    "The calculation uses paired, non-missing observations."
                )

    with group_test_tab:
        st.markdown(
            "Compare salary across Gender, Education, or Department. "
            "Two groups use Welch's t-test; three or more use Kruskal-Wallis."
        )
        group_column = st.selectbox(
            "Group employees by",
            ["Gender", "Education", "Department"],
            key="stat_salary_group_column",
        )
        confidence_percent = st.selectbox(
            "Confidence level",
            [90, 95, 99],
            index=1,
            format_func=lambda value: f"{value}%",
            key="stat_group_confidence",
        )
        try:
            group_summary, group_test = compare_salary_groups(
                df,
                group_column,
                confidence_level=confidence_percent / 100,
            )
        except ValueError as error:
            st.info(f"Group comparison is unavailable: {error}")
        else:
            st.dataframe(
                group_summary,
                hide_index=True,
                alt=f"Salary summaries and confidence intervals by {group_column.lower()}",
            )
            with st.grid(3, min_column_width=220, gap="small"):
                with st.container(key="card-statistics-test-name"):
                    st.metric("Test", group_test.method, border=True)
                with st.container(key="card-statistics-test-statistic"):
                    st.metric(
                        "Test statistic",
                        f"{group_test.statistic:.3f}",
                        border=True,
                    )
                with st.container(key="card-statistics-test-pvalue"):
                    st.metric(
                        "p-value",
                        "<0.001" if group_test.p_value < 0.001
                        else f"{group_test.p_value:.3f}",
                        border=True,
                    )
            st.divider()
            alpha = 1 - confidence_percent / 100
            st.caption(
                f"{group_test.sample_size:,} complete records across "
                f"{group_test.group_count} groups; significance level α = {alpha:.2f}."
            )
            if group_test.p_value < alpha:
                if group_test.mean_difference is not None:
                    st.info(
                        "The test found evidence of a difference in group mean salaries "
                        f"at the selected confidence level."
                    )
                else:
                    st.info(
                        "The test found evidence that salary distributions differ across "
                        "at least some groups. It does not identify which pairs differ."
                    )
            if (
                group_test.mean_difference is not None
                and group_test.difference_confidence_interval is not None
            ):
                first_group, second_group = group_summary["Group"].tolist()
                lower, upper = group_test.difference_confidence_interval
                st.caption(
                    f"Mean difference ({first_group} − {second_group}): "
                    f"{money(group_test.mean_difference)}; "
                    f"{confidence_percent}% CI [{money(lower)}, {money(upper)}]."
                )
            st.caption(
                "Tests assume independent rows; repeated EmployeeID values or duplicate rows "
                "can violate this assumption. Missing group labels and salaries are excluded. "
                "Repeated comparisons can inflate false positives. "
                "These associations are not causal and should not be used alone for "
                "employment or compensation decisions."
            )

elif page == "Preprocessing":
    page_header(
        "Data preparation",
        "Review dataset quality, outliers, and the transformations used by the fitted models.",
    )
    modeling_rows = len(st.session_state["modelling_df"])
    test_rows = len(st.session_state["y_test"])
    train_rows = modeling_rows - test_rows
    fitted_preprocessor = best_model.named_steps["preprocess"]
    fitted_columns = {
        name: list(columns)
        for name, _, columns in fitted_preprocessor.transformers_
    }
    numeric_columns = fitted_columns["num"]
    categorical_columns = fitted_columns["cat"]
    feature_columns = [column for column in EXPECTED if column != "Salary"]
    transformed_shape = fitted_preprocessor.transform(
        st.session_state["modelling_df"][feature_columns]
    ).shape
    missing_cells = int(df.isna().sum().sum())
    quality_score = 100 * (1 - missing_cells / max(df.size, 1))

    with st.grid(4, min_column_width=200, gap="small"):
        with st.container(key="card-preprocessing-dataset-rows"):
            st.metric("Dataset rows", f"{len(df):,}", border=True)
        with st.container(key="card-preprocessing-usable-salary"):
            st.metric("Rows with usable salary", f"{modeling_rows:,}", border=True)
        with st.container(key="card-preprocessing-train-test"):
            st.metric("Training / test rows", f"{train_rows:,} / {test_rows:,}", border=True)
        with st.container(key="card-preprocessing-encoded-features"):
            st.metric("Encoded feature columns", f"{transformed_shape[1]:,}", border=True)
    st.divider()
    missing_by_column = pd.DataFrame({
        "Column": df.columns,
        "Missing values": [int(df[column].isna().sum()) for column in df.columns],
        "Missing (%)": [float(df[column].isna().mean() * 100) for column in df.columns],
    }).sort_values("Missing (%)", ascending=False)
    missing_col, duplicate_col = st.columns([1.3, 1])
    with missing_col.container(border=True, key="viz-preprocessing-missing-values"):
        st.markdown("**Missing values before model preprocessing**")
        if missing_cells == 0:
            st.success("No missing cells found in the employee dataset.")
        else:
            fig = px.bar(
                missing_by_column[missing_by_column["Missing values"] > 0],
                x="Missing (%)",
                y="Column",
                orientation="h",
                color="Missing (%)",
                color_continuous_scale=["#EDE9FE", "#7C3AED", "#312E81"],
                text_auto=".1f",
                labels={"Missing (%)": "Missing values (%)"},
            )
            st.plotly_chart(fig_theme(fig), width="stretch")
        st.caption(f"Raw dataset completeness: {quality_score:.1f}%.")
    with duplicate_col.container(border=True, key="card-preprocessing-duplicates"):
        st.markdown("**Duplicate detection**")
        st.metric("Exact duplicate rows", f"{int(df.duplicated().sum()):,}")
        st.write(
            "Duplicates are reported, not removed, to preserve the existing input and modeling behavior."
        )
        st.dataframe(missing_by_column, width="stretch", hide_index=True)

    st.subheader("Numerical outlier review")
    outlier_rows = []
    for column in ["Age", "Experience", "Salary"]:
        values = df[column].dropna()
        if values.empty:
            outlier_rows.append({
                "Field": column, "Valid values": 0, "IQR lower bound": np.nan,
                "IQR upper bound": np.nan, "Flagged values": 0,
            })
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower_bound, upper_bound = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = int(((values < lower_bound) | (values > upper_bound)).sum())
        outlier_rows.append({
            "Field": column,
            "Valid values": int(values.size),
            "IQR lower bound": lower_bound,
            "IQR upper bound": upper_bound,
            "Flagged values": flagged,
        })
    outlier_summary = pd.DataFrame(outlier_rows)
    outlier_left, outlier_right = st.columns([1, 1.2])
    with outlier_left.container(border=True, key="card-preprocessing-outlier-table"):
        st.dataframe(
            outlier_summary.style.format({
                "IQR lower bound": "{:,.2f}",
                "IQR upper bound": "{:,.2f}",
            }),
            width="stretch",
            hide_index=True,
        )
        st.caption("IQR flags use Q1 − 1.5×IQR and Q3 + 1.5×IQR; flagged records remain in the analysis.")
    with outlier_right.container(border=True, key="viz-preprocessing-outlier-review"):
        plot_outliers = outlier_summary.copy()
        fig = px.bar(
            plot_outliers,
            x="Field",
            y="Flagged values",
            color="Field",
            text="Flagged values",
            color_discrete_sequence=CHART_COLORS,
            labels={"Flagged values": "Values outside IQR bounds"},
        )
        st.plotly_chart(fig_theme(fig), width="stretch")

    st.subheader("Fitted feature transformations")
    categorical_pipeline = fitted_preprocessor.named_transformers_["cat"]
    encoder = categorical_pipeline.named_steps["onehot"]
    category_summary = pd.DataFrame({
        "Feature": categorical_columns,
        "Observed training categories": [
            ", ".join(str(value) for value in categories)
            for categories in encoder.categories_
        ],
        "Encoded columns": [len(categories) for categories in encoder.categories_],
    })
    transform_col, category_col = st.columns([1, 1.3])
    with transform_col.container(border=True, key="card-preprocessing-numeric-transform"):
        st.markdown("**Numerical feature processing**")
        numeric_feature_text = ", ".join(numeric_columns) if numeric_columns else "No numeric features"
        st.write(f"{numeric_feature_text} → median imputation → StandardScaler.")
        st.write("Salary is the prediction target and is not included in the numeric feature scaling.")
        st.markdown("**Categorical feature processing**")
        categorical_feature_text = ", ".join(categorical_columns) if categorical_columns else "No categorical features"
        st.write(f"{categorical_feature_text} → most-frequent imputation → one-hot encoding.")
        st.metric("Transformed feature matrix", f"{transformed_shape[0]:,} rows × {transformed_shape[1]:,} columns")
    with category_col.container(border=True, key="card-preprocessing-categories"):
        st.markdown("**One-hot categories learned from training data**")
        st.dataframe(category_summary, width="stretch", hide_index=True)

    with st.expander("Preview original employee rows"):
        st.dataframe(df.head(20), width="stretch", hide_index=True)

elif page == "Salary Predictor":
    page_header("Salary prediction")
    selected_model = st.selectbox("Prediction model", list(models.keys()), index=list(models.keys()).index(best_model_name))
    with st.container(border=True, key="card-predictor-profile"):
        st.markdown("**Build an employee profile**")
        st.caption("Choose the closest profile values, then estimate monthly pay.")
        with st.form("prediction_form"):
            x1,x2,x3 = st.columns(3)
            age = x1.number_input("Age", min_value=16, max_value=100, value=30)
            exp = x2.number_input("Experience (years)", min_value=0.0, max_value=80.0, value=5.0, step=0.5)
            dept_opts = sorted(df["Department"].dropna().unique().tolist(), key=str)
            edu_opts = sorted(df["Education"].dropna().unique().tolist(), key=str)
            gender_opts = sorted(df["Gender"].dropna().unique().tolist(), key=str)
            department = x3.selectbox("Department", dept_opts)
            x4,x5 = st.columns(2)
            education = x4.selectbox("Education level", edu_opts)
            gender = x5.selectbox("Gender", gender_opts)
            submitted = st.form_submit_button("Estimate salary", type="primary", width="stretch")
    if submitted:
        sample = pd.DataFrame([{
            "Age": age, "Experience": exp, "Department": department,
            "Education": education, "Gender": gender
        }])
        value = float(models[selected_model].predict(sample)[0])
        with st.container(border=True, key="viz-predictor-estimate"):
            st.markdown("#### Estimated monthly salary")
            st.metric("Model estimate", money(value))
            st.markdown("**Input employee profile**")
            st.dataframe(
                pd.DataFrame([{
                    "Age": age,
                    "Experience (years)": exp,
                    "Department": department,
                    "Education level": education,
                    "Gender": gender,
                    "Model": selected_model,
                }]),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                f"{selected_model} estimate for the selected profile. This is exploratory, "
                "not an official salary recommendation."
            )
            salary_data = df["Salary"].dropna()
            fig = px.histogram(
                salary_data,
                x="Salary",
                nbins=28,
                color_discrete_sequence=[CHART_COLORS[0]],
                labels={"Salary": "Monthly salary (₹)"},
            )
            fig.add_vline(
                x=value,
                line_width=3,
                line_dash="dash",
                line_color=CHART_COLORS[4],
            )
            fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
            st.caption(f"Dashed line marks the prediction: {money(value)}.")
    st.subheader("Prediction reliability")
    chosen = metrics[metrics["Model"] == selected_model].iloc[0]
    with st.grid(3, min_column_width=220, gap="small"):
        with st.container(key="card-predictor-mae"):
            st.metric("Test MAE", money(chosen["MAE"]), border=True)
        with st.container(key="card-predictor-rmse"):
            st.metric("Test RMSE", money(chosen["RMSE"]), border=True)
        with st.container(key="card-predictor-r2"):
            st.metric("Test R²", r2_value(chosen["R² Score"]), border=True)
    st.divider()
    if chosen["R² Score"] < 0:
        st.warning(
            "Negative R²: this model underperforms the test-set mean. "
            "Treat estimates as exploratory."
        )
    with st.container(border=True, key="viz-predictor-error-comparison"):
        st.markdown("**Compare test-set error**")
        error_comparison = metrics.sort_values("MAE")
        fig = px.bar(
            error_comparison,
            x="Model",
            y="MAE",
            color="Model",
            text_auto=".2s",
            labels={"MAE": "Mean absolute error (₹)"},
        )
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(fig_theme(fig), width="stretch")

elif page == "Pattern":
    page_header(
        "Employee cluster analysis"
    )
    cluster_count = clustered["Cluster"].nunique()
    st.caption(
        f"K = {cluster_count} · Features used: {', '.join(st.session_state['cluster_features'])}"
    )
    with st.grid(3, min_column_width=220, gap="small"):
        with st.container(key="card-pattern-employees"):
            st.metric("Clustered employees", f"{len(clustered):,}", border=True)
        with st.container(key="card-pattern-silhouette"):
            st.metric(
                "Silhouette score",
                f"{sil:.3f}" if sil is not None else "Not available",
                border=True,
            )
        with st.container(key="card-pattern-cluster-count"):
            st.metric("Clusters", f"{cluster_count:,}", border=True)
    st.divider()
    sizes = (
        clustered["Cluster"].value_counts().sort_index()
        .rename_axis("Cluster").reset_index(name="Employees")
    )
    sizes["Cluster label"] = sizes["Cluster"].map(lambda value: f"Cluster {value}")
    distribution_col, map_col = st.columns([0.85, 1.5])
    with distribution_col.container(border=True, key="viz-clusters-distribution"):
        st.markdown("**Cluster distribution**")
        fig = px.pie(
            sizes,
            names="Cluster label",
            values="Employees",
            hole=0.58,
            color="Cluster label",
            color_discrete_sequence=CHART_COLORS,
        )
        fig.update_traces(textposition="inside", textinfo="label+value+percent")
        st.plotly_chart(fig_theme(fig), width="stretch")
    with map_col.container(border=True, key="viz-clusters-map"):
        st.markdown("**Employee map**")
        map_view = st.radio(
            "Choose a view",
            ["3D salary landscape", "2D age vs. experience"],
            horizontal=True,
            key="cluster_map_view",
        )
        cluster_plot = clustered.copy()
        cluster_plot["Cluster label"] = cluster_plot["Cluster"].map(
            lambda value: f"Cluster {value}"
        )
        if map_view == "3D salary landscape":
            cluster_plot = cluster_plot.dropna(
                subset=["Age", "Experience", "Salary"]
            )
            if len(cluster_plot) > 5000:
                cluster_plot = cluster_plot.sample(5000, random_state=42)
            if cluster_plot.empty:
                st.info("No complete age, experience, and salary records are available for the 3D map.")
            else:
                fig = px.scatter_3d(
                    cluster_plot,
                    x="Age",
                    y="Experience",
                    z="Salary",
                    color="Cluster label",
                    hover_data=["Department", "Education", "Gender"],
                    opacity=0.78,
                    color_discrete_sequence=CHART_COLORS,
                    labels={
                        "Age": "Age (years)",
                        "Experience": "Experience (years)",
                        "Salary": "Monthly salary (₹)",
                    },
                )
                fig.update_traces(marker=dict(size=4))
                fig.update_layout(scene=dict(
                    xaxis_title="Age (years)",
                    yaxis_title="Experience (years)",
                    zaxis=dict(title="Monthly salary (₹)", tickprefix="₹", tickformat=",.0f"),
                ))
                st.plotly_chart(fig_theme(fig), width="stretch")
        else:
            cluster_plot = cluster_plot.dropna(subset=["Age", "Experience"])
            if cluster_plot.empty:
                st.info("No complete age and experience records are available for the 2D map.")
            else:
                fig = px.scatter(
                    cluster_plot,
                    x="Age",
                    y="Experience",
                    color="Cluster label",
                    hover_data=["Salary", "Department", "Education", "Gender"],
                    opacity=0.78,
                    render_mode="webgl",
                    color_discrete_sequence=CHART_COLORS,
                    labels={
                        "color": "Cluster",
                        "Age": "Age (years)",
                        "Experience": "Experience (years)",
                    },
                )
                st.plotly_chart(fig_theme(fig), width="stretch")

    profile = clustered.groupby("Cluster", dropna=False).agg(
        Employees=("Cluster", "size"),
        Mean_age=("Age", "mean"),
        Median_age=("Age", "median"),
        Mean_experience=("Experience", "mean"),
        Median_experience=("Experience", "median"),
        Mean_salary=("Salary", "mean"),
        Median_salary=("Salary", "median"),
    ).reset_index()
    profile_display = profile.rename(columns={
        "Cluster": "Cluster label",
        "Mean_age": "Average age",
        "Median_age": "Median age",
        "Mean_experience": "Average experience",
        "Median_experience": "Median experience",
        "Mean_salary": "Average salary",
        "Median_salary": "Median salary",
    })
    st.subheader("Cluster profiles")
    profile_table_col, salary_plot_col = st.columns([1.2, 1])
    with profile_table_col.container(border=True, key="card-pattern-profile-table"):
        st.dataframe(
            profile_display.style.format({
                "Average age": "{:.1f}",
                "Median age": "{:.1f}",
                "Average experience": "{:.1f}",
                "Median experience": "{:.1f}",
                "Average salary": "₹{:,.0f}",
                "Median salary": "₹{:,.0f}",
            }),
            width="stretch",
            hide_index=True,
        )
    with salary_plot_col.container(border=True, key="viz-clusters-salary-profile"):
        st.markdown("**Salary distribution by cluster**")
        salary_profile = clustered.dropna(subset=["Salary"]).copy()
        salary_profile["Cluster label"] = salary_profile["Cluster"].map(
            lambda value: f"Cluster {value}"
        )
        if salary_profile.empty:
            st.info("No numeric salary values are available for cluster comparison.")
        else:
            fig = px.violin(
                salary_profile,
                x="Cluster label",
                y="Salary",
                color="Cluster label",
                box=True,
                points="outliers",
                color_discrete_sequence=CHART_COLORS,
                labels={"Salary": "Monthly salary (₹)"},
            )
            fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
    st.subheader("Observed cluster characteristics")
    category_descriptions = {
        "Department": "most common department",
        "Education": "most common education level",
        "Gender": "most common gender",
    }
    with st.grid("auto", min_column_width=260, gap="medium"):
        for _, row in profile.iterrows():
            members = clustered[clustered["Cluster"] == row["Cluster"]]
            characteristics = [f"{int(row['Employees']):,} employees"]
            if pd.notna(row["Mean_age"]):
                characteristics.append(f"Average age: {row['Mean_age']:.1f} years")
            if pd.notna(row["Mean_experience"]):
                characteristics.append(f"Average experience: {row['Mean_experience']:.1f} years")
            if pd.notna(row["Mean_salary"]):
                characteristics.append(f"Average salary: {money(row['Mean_salary'])}")
            for column, description in category_descriptions.items():
                common_values = members[column].dropna().astype(str).value_counts()
                if not common_values.empty:
                    characteristics.append(f"{description.capitalize()}: {common_values.index[0]}")
            with st.container(border=True, key=f"card-pattern-profile-{int(row['Cluster'])}"):
                st.markdown(f"**Cluster {int(row['Cluster'])}**")
                st.caption(" · ".join(characteristics))
    composition_col, profile_distribution_col = st.columns([1.1, 1])
    with composition_col.container(border=True, key="viz-clusters-workforce-mix"):
        st.markdown("**Workforce mix by cluster**")
        category_choice = st.selectbox(
            "Compare category",
            CATEGORICAL_FEATURES,
            key="cluster_category_choice",
        )
        composition = (
            clustered.assign(
                Category=clustered[category_choice].fillna("Missing").astype(str),
                Cluster_label=clustered["Cluster"].map(lambda value: f"Cluster {value}"),
            )
            .groupby(["Cluster_label", "Category"], dropna=False)
            .size()
            .reset_index(name="Employees")
        )
        fig = px.bar(
            composition,
            x="Category",
            y="Employees",
            color="Cluster_label",
            barmode="relative",
            color_discrete_sequence=CHART_COLORS,
            labels={"Employees": "Share of cluster (%)", "Category": category_choice},
        )
        fig.update_layout(barnorm="percent")
        fig.update_yaxes(ticksuffix="%")
        st.plotly_chart(fig_theme(fig), width="stretch")
    with profile_distribution_col.container(border=True, key="viz-clusters-profile-distribution"):
        st.markdown("**Choose a profile distribution**")
        profile_metric = st.selectbox(
            "Profile field",
            ["Age", "Experience", "Salary"],
            format_func=lambda value: {
                "Age": "Age",
                "Experience": "Experience",
                "Salary": "Monthly salary",
            }[value],
            key="cluster_profile_metric",
        )
        distribution_data = clustered.dropna(subset=[profile_metric]).copy()
        distribution_data["Cluster label"] = distribution_data["Cluster"].map(
            lambda value: f"Cluster {value}"
        )
        if distribution_data.empty:
            st.info("No values are available for this profile field.")
        else:
            fig = px.box(
                distribution_data,
                x="Cluster label",
                y=profile_metric,
                color="Cluster label",
                points="outliers",
                color_discrete_sequence=CHART_COLORS,
                labels={
                    profile_metric: "Monthly salary (₹)"
                    if profile_metric == "Salary"
                    else profile_metric.replace("_", " "),
                },
            )
            if profile_metric == "Salary":
                fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
    st.download_button(
        "Download clustered dataset (CSV)",
        clustered.to_csv(index=False).encode("utf-8"),
        "employee_clusters.csv",
        "text/csv",
    )

elif page == "Advanced Unsupervised Learning Analytics":
    page_header(
        "Advanced Unsupervised Learning Analytics",
    )
    render_advanced_analytics(df, fig_theme, money)

elif page == "Employee Insights":
    page_header(
        "Employee insights",
    )
    render_employee_insights(df, clustered, fig_theme, money)

elif page == "Smart Insights":
    page_header(
        "Business insights"  
    )
    department_data = df.assign(
        Department=df["Department"].fillna("Missing").astype(str)
    )
    department_summary = (
        department_data.groupby("Department", dropna=False)
        .agg(
            Employees=("Department", "size"),
            Salary_records=("Salary", "count"),
            Mean_salary=("Salary", "mean"),
            Median_salary=("Salary", "median"),
        )
        .reset_index()
    )
    valid_department_salary = department_summary.dropna(subset=["Mean_salary"])
    most_populous = department_summary.sort_values(
        ["Employees", "Department"], ascending=[False, True]
    ).iloc[0] if not department_summary.empty else None
    highest_department = (
        valid_department_salary.loc[valid_department_salary["Mean_salary"].idxmax()]
        if not valid_department_salary.empty else None
    )
    lowest_department = (
        valid_department_salary.loc[valid_department_salary["Mean_salary"].idxmin()]
        if not valid_department_salary.empty else None
    )

    experience_salary = df.dropna(subset=["Experience", "Salary"])
    experience_correlation = None
    if (
        len(experience_salary) > 1
        and experience_salary["Experience"].nunique() > 1
        and experience_salary["Salary"].nunique() > 1
    ):
        experience_correlation = float(
            experience_salary["Experience"].corr(experience_salary["Salary"])
        )
        if not np.isfinite(experience_correlation):
            experience_correlation = None

    with st.grid(4, min_column_width=200, gap="small"):
        with st.container(key="card-insight-highest-salary"):
            st.metric(
                "Highest mean salary",
                str(highest_department["Department"]) if highest_department is not None else "Not available",
                money(highest_department["Mean_salary"]) if highest_department is not None else None,
                border=True,
            )
        with st.container(key="card-insight-lowest-salary"):
            st.metric(
                "Lowest mean salary",
                str(lowest_department["Department"]) if lowest_department is not None else "Not available",
                money(lowest_department["Mean_salary"]) if lowest_department is not None else None,
                border=True,
            )
        with st.container(key="card-insight-most-employees"):
            st.metric(
                "Most employees",
                str(most_populous["Department"]) if most_populous is not None else "Not available",
                f"{int(most_populous['Employees']):,} records" if most_populous is not None else None,
                border=True,
            )
        with st.container(key="card-insight-correlation"):
            st.metric(
                "Experience / salary correlation",
                f"{experience_correlation:.2f}" if experience_correlation is not None else "Not available",
                "Pearson r; association only",
                border=True,
            )

    st.divider()
    generated_insights = []
    if highest_department is not None and lowest_department is not None:
        salary_gap = float(
            highest_department["Mean_salary"] - lowest_department["Mean_salary"]
        )
        generated_insights.append(
            f"Mean salary is highest in {highest_department['Department']} "
            f"({money(highest_department['Mean_salary'])}) and lowest in "
            f"{lowest_department['Department']} ({money(lowest_department['Mean_salary'])}); "
            f"the difference between these means is {money(salary_gap)}."
        )
    if most_populous is not None:
        generated_insights.append(
            f"{most_populous['Department']} has the largest headcount "
            f"({int(most_populous['Employees']):,} records)."
        )
    if experience_correlation is not None:
        direction = "positive" if experience_correlation > 0 else "negative" if experience_correlation < 0 else "near-zero"
        generated_insights.append(
            f"Experience and salary have a {direction} linear association "
            f"(Pearson r = {experience_correlation:.2f}, based on {len(experience_salary):,} complete records)."
        )
    if generated_insights:
        st.subheader("Highlights from this dataset")
        for insight in generated_insights:
            st.markdown(f"- {insight}")
    st.caption("These are descriptive statistics for employee records; association does not establish causation.")

    department_chart_col, education_chart_col = st.columns(2)
    with department_chart_col.container(border=True, key="viz-insights-department-salary"):
        st.markdown("**Department salary comparison**")
        if valid_department_salary.empty:
            st.info("No numeric salary values are available by department.")
        else:
            department_chart = valid_department_salary.melt(
                id_vars="Department",
                value_vars=["Mean_salary", "Median_salary"],
                var_name="Measure",
                value_name="Salary",
            )
            department_chart["Measure"] = department_chart["Measure"].map({
                "Mean_salary": "Mean",
                "Median_salary": "Median",
            })
            fig = px.bar(
                department_chart,
                x="Salary",
                y="Department",
                color="Measure",
                barmode="group",
                orientation="h",
                color_discrete_sequence=CHART_COLORS,
                labels={"Salary": "Monthly salary (₹)"},
            )
            fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
    with education_chart_col.container(border=True, key="viz-insights-education-salary"):
        st.markdown("**Salary differences by education level**")
        education_summary = (
            df.assign(Education=df["Education"].fillna("Missing").astype(str))
            .groupby("Education", dropna=False)["Salary"]
            .agg(Employees="count", Mean_salary="mean", Median_salary="median")
            .reset_index()
            .dropna(subset=["Mean_salary"])
            .sort_values("Mean_salary")
        )
        if education_summary.empty:
            st.info("No numeric salary values are available by education level.")
        else:
            fig = px.bar(
                education_summary,
                x="Mean_salary",
                y="Education",
                orientation="h",
                color="Mean_salary",
                color_continuous_scale=["#EDE9FE", "#7C3AED", "#312E81"],
                text_auto=".2s",
                hover_data=["Employees", "Median_salary"],
                labels={"Mean_salary": "Average monthly salary (₹)"},
            )
            fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
            high_education = education_summary.iloc[-1]
            low_education = education_summary.iloc[0]
            st.caption(
                f"Observed means range from {low_education['Education']} "
                f"({money(low_education['Mean_salary'])}) to {high_education['Education']} "
                f"({money(high_education['Mean_salary'])})."
            )

    if experience_salary.empty:
        st.info("No complete experience and salary records are available.")
    else:
        plot_experience = experience_salary
        if len(plot_experience) > 5000:
            plot_experience = plot_experience.sample(5000, random_state=42)
            st.caption("Showing a deterministic 5,000-record sample in the scatter plot; correlation uses all complete records.")
        fig = px.scatter(
            plot_experience,
            x="Experience",
            y="Salary",
            color="Department",
            hover_data=["Age", "Education", "Gender"],
            opacity=0.78,
            render_mode="webgl",
            labels={
                "Experience": "Experience (years)",
                "Salary": "Monthly salary (₹)",
            },
        )
        if (
            experience_salary["Experience"].nunique() > 1
            and experience_salary["Salary"].nunique() > 1
        ):
            slope, intercept = np.polyfit(
                experience_salary["Experience"],
                experience_salary["Salary"],
                1,
            )
            x_values = np.linspace(
                experience_salary["Experience"].min(),
                experience_salary["Experience"].max(),
                100,
            )
            fig.add_trace(go.Scatter(
                x=x_values,
                y=slope * x_values + intercept,
                mode="lines",
                name="Linear trend",
                line=dict(color="#F97316", width=3, dash="dash"),
            ))
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(
            fig_theme(fig),
            width="stretch",
            key="viz-insights-experience-salary",
        )

    cluster_summary = clustered.groupby("Cluster").agg(
        Employees=("Cluster", "size"),
        Mean_age=("Age", "mean"),
        Mean_experience=("Experience", "mean"),
        Mean_salary=("Salary", "mean"),
        Median_salary=("Salary", "median"),
    ).reset_index()
    if cluster_summary.empty:
        st.info("No cluster profiles are available.")
    else:
        st.dataframe(
            cluster_summary.style.format({
                "Mean_age": "{:.1f}",
                "Mean_experience": "{:.1f}",
                "Mean_salary": "₹{:,.0f}",
                "Median_salary": "₹{:,.0f}",
            }),
            width="stretch",
            hide_index=True,
        )
        salary_cluster_summary = cluster_summary.dropna(subset=["Mean_salary"])
        if len(salary_cluster_summary) >= 2:
            cluster_gap = (
                salary_cluster_summary["Mean_salary"].max()
                - salary_cluster_summary["Mean_salary"].min()
            )
            st.caption(
                f"Observed mean salary gap between clusters: {money(cluster_gap)}. "
                "Cluster numbers are arbitrary; interpret this alongside age, experience, and category mix."
            )

elif page == "Model Evaluation":
    page_header(
        "Model evaluation",
    )
    st.caption(
        "Lower MAE/RMSE is better. R² near 1 is better; negative R² is worse than the mean baseline."
    )
    with st.expander("Cross-validation · compare models across multiple splits"):
        st.caption(
            "Each fold fits its own preprocessing pipeline on its training rows, then evaluates on held-out rows. "
            "This complements the single test-set scorecard above."
        )
        folds = st.slider(
            "Number of folds",
            min_value=3,
            max_value=10,
            value=5,
            help="More folds take longer; the default is 5-fold cross-validation.",
            key="regression_cv_folds",
        )
        cv_signature = (data_fingerprint, folds, int(random_state))
        cv_state = st.session_state.get("salary_cross_validation")
        if cv_state is not None and cv_state["signature"] != cv_signature:
            st.session_state["salary_cross_validation"] = None
            cv_state = None
        if st.button("Run cross-validation", key="run_regression_cv"):
            try:
                with st.spinner(f"Evaluating regression models across {folds} folds..."):
                    cv_results = cross_validate_regressors(
                        df,
                        "Salary",
                        ["Age", "Experience", "Department", "Education", "Gender"],
                        folds,
                        int(random_state),
                    )
                cv_state = {"signature": cv_signature, "results": cv_results}
                st.session_state["salary_cross_validation"] = cv_state
            except ValueError as error:
                st.error(f"Cross-validation could not be completed: {error}")
        if cv_state is not None:
            st.dataframe(
                cv_state["results"].style.format({
                    "MAE mean (₹)": "₹{:,.2f}",
                    "MAE std (₹)": "₹{:,.2f}",
                    "RMSE mean (₹)": "₹{:,.2f}",
                    "RMSE std (₹)": "₹{:,.2f}",
                    "R² mean": "{:.4f}",
                    "R² std": "{:.4f}",
                }),
                hide_index=True,
                width="stretch",
                alt="Regression model cross-validation scores and fold variation",
            )
    metrics_col, error_col = st.columns([1, 1.3])
    with metrics_col.container(border=True, key="card-model-scorecard"):
        st.markdown("**Test-set scorecard**")
        evaluation_display = metrics.sort_values("MAE").rename(columns={
            "MAE": "MAE (₹)",
            "MSE": "MSE (₹²)",
            "RMSE": "RMSE (₹)",
            "R² Score": "R² Score",
        })
        st.dataframe(
            evaluation_display.style.format({
                "MAE (₹)": "₹{:,.2f}",
                "MSE (₹²)": "{:,.2f}",
                "RMSE (₹)": "₹{:,.2f}",
                "R² Score": "{:.5f}",
            }),
            width="stretch",
            hide_index=True,
        )
        best_evaluation = metrics.loc[metrics["MAE"].idxmin()]
        st.caption(
            f"Best model by MAE: {best_evaluation['Model']} "
            f"({money(best_evaluation['MAE'])})."
        )
    with error_col.container(border=True, key="viz-model-errors"):
        st.markdown("**Absolute and squared error**")
        error_metrics = metrics.melt(
            id_vars="Model",
            value_vars=["MAE", "RMSE"],
            var_name="Measure",
            value_name="Error",
        )
        fig = px.bar(
            error_metrics,
            x="Model",
            y="Error",
            color="Measure",
            barmode="group",
            text_auto=".2s",
            color_discrete_map={"MAE": CHART_COLORS[0], "RMSE": CHART_COLORS[1]},
            labels={"Error": "Error (₹)"},
        )
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
        st.plotly_chart(fig_theme(fig), width="stretch")
    r2_col, diagnostics_col = st.columns([1, 1.35])
    with r2_col.container(border=True, key="viz-model-r2"):
        st.markdown("**R² compared with baseline**")
        r2_chart = metrics.sort_values("R² Score").copy()
        fig = px.bar(
            r2_chart,
            x="R² Score",
            y="Model",
            orientation="h",
            color="R² Score",
            color_continuous_scale=["#EF4444", "#F59E0B", "#10B981"],
            text_auto=".5f",
            labels={"R² Score": "R² score"},
        )
        fig.add_vline(x=0, line_dash="dash", line_color=CHART_COLORS[2])
        st.plotly_chart(fig_theme(fig), width="stretch")
        st.caption("Dashed vertical line marks the mean-only baseline at R² = 0.")
    with diagnostics_col.container(border=True, key="viz-model-diagnostics"):
        st.markdown("**Prediction diagnostics**")
        chosen_name = st.selectbox("Model to inspect", list(models.keys()))
        y = st.session_state["y_test"]
        p = st.session_state["preds"][chosen_name]
        diag = pd.DataFrame({"Actual salary": y.values, "Predicted salary": p})
        diag["Absolute error"] = (diag["Actual salary"] - diag["Predicted salary"]).abs()
        fig = px.scatter(
            diag,
            x="Actual salary",
            y="Predicted salary",
            color="Absolute error",
            opacity=0.8,
            color_continuous_scale=["#14B8A6", "#F59E0B", "#EF4444"],
            labels={"Actual salary": "Actual salary (₹)", "Predicted salary": "Predicted salary (₹)"},
        )
        lo = float(min(diag["Actual salary"].min(), diag["Predicted salary"].min()))
        hi = float(max(diag["Actual salary"].max(), diag["Predicted salary"].max()))
        fig.add_trace(go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Perfect estimate",
            line=dict(color="#94A3B8", dash="dash"),
        ))
        fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
        fig.update_yaxes(tickprefix="₹", tickformat=",.0f", scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig_theme(fig), width="stretch")
    st.subheader("Residual diagnostics")
    diag["Residual"] = diag["Actual salary"] - diag["Predicted salary"]
    residual_col, spread_col = st.columns(2)
    with residual_col.container(border=True, key="viz-model-residuals"):
        st.markdown("**Error distribution**")
        fig = px.histogram(
            diag,
            x="Residual",
            nbins=35,
            color_discrete_sequence=[CHART_COLORS[3]],
            labels={"Residual": "Residual (₹)"},
        )
        fig.add_vline(x=0, line_dash="dash", line_color="#EF4444")
        fig.update_xaxes(tickprefix="₹", tickformat="~s", tickfont=dict(size=11))
        st.plotly_chart(fig_theme(fig), width="stretch")
    with spread_col.container(border=True, key="viz-model-residual-spread"):
        st.markdown("**Residuals vs. predicted salary**")
        fig = px.scatter(
            diag,
            x="Predicted salary",
            y="Residual",
            color="Absolute error",
            color_continuous_scale=["#14B8A6", "#F59E0B", "#EF4444"],
            opacity=0.78,
            labels={"Predicted salary": "Predicted salary (₹)", "Residual": "Residual (₹)"},
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#EF4444")
        fig.update_xaxes(tickprefix="₹", tickformat="~s", tickfont=dict(size=11))
        fig.update_yaxes(tickprefix="₹", tickformat="~s", tickfont=dict(size=11))
        st.plotly_chart(fig_theme(fig), width="stretch")
    download_metrics_col, download_bundle_col = st.columns(2)
    with download_metrics_col:
        st.download_button(
            "Download model metrics (CSV)",
            metrics.to_csv(index=False).encode("utf-8"),
            "model_metrics.csv",
            "text/csv",
            width="stretch",
        )
    with download_bundle_col:
        cv_results = cv_state["results"] if cv_state is not None else None
        st.download_button(
            "Download all page output (PDF)",
            cached_model_evaluation_pdf(metrics, diag, chosen_name, cv_results),
            "model_evaluation_report.pdf",
            "application/pdf",
            help="Includes model metrics, diagnostic charts, and cross-validation results if available.",
            width="stretch",
        )

elif page == "About Project":
    page_header(
        "About this project",
    )
    overview_tab, runtime_tab = st.tabs(["Project overview", "Current run"])
    with overview_tab:
        st.markdown("**Purpose**")
        st.write(
            "Explore salary distributions and workforce composition, compare salary "
            "regressors, and investigate employee patterns using the configured employee CSV."
        )
        st.code(
            "Load CSV → Validate fields → Inspect data quality\n"
            "  ├─ Regression: Linear Regression / Decision Tree / Random Forest\n"
            "  ├─ K-Means: behavior features, cluster profiles, and silhouette score\n"
            "  ├─ Advanced: hierarchical, DBSCAN, PCA, and anomaly detection\n"
            "  └─ Insights: department, education, age, experience, and salary comparisons",
            language="text",
        )
        st.write(
            f"The regression and clustering pipelines are fitted from `{DEFAULT_DATASET_PATH}` "
            "and held in the Streamlit session. The employee CSV is included with the project; "
            "trained-model artifacts are not serialized."
        )
        st.markdown(
            '<div class="insight-banner"><b>Explore:</b> Use the EDA filters to compare '
            'groups, then inspect the model diagnostics and cluster profiles before drawing conclusions.</div>',
            unsafe_allow_html=True,
        )
    with runtime_tab:
        st.markdown("**Results computed for the employee dataset**")
        st.caption(
            f"Training rows: {len(st.session_state['modelling_df']):,} before the train/test split · "
            f"Cluster count: {clustered['Cluster'].nunique()} · "
            f"Silhouette: {sil:.3f}" if sil is not None
            else f"Training rows: {len(st.session_state['modelling_df']):,} before the train/test split · "
            f"Cluster count: {clustered['Cluster'].nunique()} · Silhouette unavailable"
        )
        st.dataframe(
            metrics.sort_values("MAE").style.format({
                "MAE": "₹{:,.2f}",
                "MSE": "{:,.2f}",
                "RMSE": "₹{:,.2f}",
                "R² Score": "{:.5f}",
            }),
            width="stretch",
            hide_index=True,
        )
        negative_scores = metrics[metrics["R² Score"] < 0]
        if not negative_scores.empty:
            negative_labels = ", ".join(
                f"{row['Model']} ({r2_value(row['R² Score'])})"
                for _, row in negative_scores.iterrows()
            )
            st.warning(
                "Negative R² on this held-out split means the listed model(s) performed "
                f"worse than a mean-only baseline: {negative_labels}."
            )
        else:
            st.info("No negative R² values were found in this run's model comparison.")
    with st.container(border=True, key="card-about-run-locally"):
        st.markdown("**Run locally**")
        st.code(
            ".venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
            ".venv\\Scripts\\python.exe -m streamlit run app.py",
            language="powershell",
        )
