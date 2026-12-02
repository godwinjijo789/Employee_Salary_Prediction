"""Advanced unsupervised analysis and employee insights for SalaryScope."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BEHAVIOR_FEATURES = ("Age", "Experience", "Department", "Education", "Gender")
NUMERIC_BEHAVIOR_FEATURES = ("Age", "Experience")
CATEGORICAL_BEHAVIOR_FEATURES = ("Department", "Education", "Gender")
ANOMALY_NUMERIC_FEATURES = ("Age", "Experience", "Salary")
COLORS = ["#7C3AED", "#06B6D4", "#F97316", "#10B981", "#EC4899", "#6366F1"]
RANDOM_STATE = 42
HIERARCHICAL_SAMPLE_LIMIT = 1200
PLOT_SAMPLE_LIMIT = 5000


@st.cache_data(show_spinner=False, max_entries=12)
def prepare_behavior_features(data):
    """Encode employee behavior fields; identity and salary never enter X."""
    records = data.reset_index(drop=True).copy()
    columns = [column for column in BEHAVIOR_FEATURES if column in records.columns]
    if not columns:
        raise ValueError("No supported employee behavior features are available.")

    features = records[columns].copy()
    numeric = [column for column in NUMERIC_BEHAVIOR_FEATURES if column in columns]
    categorical = [
        column for column in CATEGORICAL_BEHAVIOR_FEATURES if column in columns
    ]
    for column in numeric:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        features[column] = features[column].replace([np.inf, -np.inf], np.nan)

    valid_rows = features.notna().any(axis=1)
    records = records.loc[valid_rows].reset_index(drop=True)
    features = features.loc[valid_rows].reset_index(drop=True)
    if features.empty:
        raise ValueError("No employee rows contain usable behavior features.")

    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        for column in categorical:
            features[column] = features[column].fillna("Missing").astype(str)
        transformers.append((
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical,
        ))

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    matrix = np.asarray(preprocessor.fit_transform(features), dtype=float)
    feature_names = tuple(preprocessor.get_feature_names_out().tolist())
    return records, matrix, feature_names


def _silhouette(matrix, labels):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return None
    sample_size = min(2000, len(labels))
    return float(silhouette_score(
        matrix,
        labels,
        sample_size=sample_size if sample_size < len(labels) else None,
        random_state=RANDOM_STATE,
    ))


def _davies_bouldin(matrix, labels):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(labels):
        return None
    return float(davies_bouldin_score(matrix, labels))


@st.cache_data(show_spinner=False, max_entries=12)
def kmeans_elbow(matrix):
    max_clusters = min(10, len(matrix) - 1)
    if max_clusters < 2:
        raise ValueError("At least three usable employees are needed for K-Means.")
    rows = []
    for count in range(1, max_clusters + 1):
        model = KMeans(
            n_clusters=count,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit(matrix)
        rows.append({
            "Clusters": count,
            "Inertia": float(model.inertia_),
            "Silhouette": _silhouette(matrix, model.labels_) if count > 1 else np.nan,
            "Davies-Bouldin": _davies_bouldin(matrix, model.labels_) if count > 1 else np.nan,
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False, max_entries=12)
def kmeans_sampling_stability(matrix, cluster_count):
    if len(matrix) < cluster_count + 2:
        return None, None
    sample_size = min(len(matrix), max(cluster_count + 1, int(len(matrix) * 0.8)))
    rng = np.random.default_rng(RANDOM_STATE)
    samples = []
    for _ in range(3):
        indices = np.sort(rng.choice(len(matrix), size=sample_size, replace=False))
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit(matrix[indices])
        samples.append((indices, model))

    agreements = []
    for first in range(len(samples)):
        for second in range(first + 1, len(samples)):
            common = np.intersect1d(samples[first][0], samples[second][0])
            if len(common) > cluster_count:
                first_labels = samples[first][1].predict(matrix[common])
                second_labels = samples[second][1].predict(matrix[common])
                agreements.append(adjusted_rand_score(first_labels, second_labels))
    if not agreements:
        return None, None
    return float(np.mean(agreements)), float(np.min(agreements))


@st.cache_data(show_spinner=False, max_entries=12)
def fit_kmeans(data, matrix, cluster_count):
    if cluster_count < 2 or cluster_count >= len(matrix):
        raise ValueError("Choose a cluster count between 2 and the employee count minus one.")
    model = KMeans(
        n_clusters=cluster_count,
        n_init=10,
        random_state=RANDOM_STATE,
    ).fit(matrix)
    records = data.copy().reset_index(drop=True)
    records["Cluster"] = model.labels_
    return (
        records,
        model.cluster_centers_,
        _silhouette(matrix, model.labels_),
        _davies_bouldin(matrix, model.labels_),
    )


@st.cache_data(show_spinner=False, max_entries=12)
def fit_hierarchical(data, matrix, cluster_count, method):
    sample_size = min(HIERARCHICAL_SAMPLE_LIMIT, len(matrix))
    if sample_size < max(4, cluster_count + 1):
        raise ValueError("More employee rows are needed for hierarchical clustering.")
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = np.sort(
        rng.choice(len(matrix), size=sample_size, replace=False)
    )
    sampled_matrix = matrix[sample_indices]
    model = AgglomerativeClustering(
        n_clusters=cluster_count,
        linkage=method,
    )
    labels = model.fit_predict(sampled_matrix)
    tree = linkage(sampled_matrix, method=method)
    sampled_records = data.iloc[sample_indices].copy().reset_index(drop=True)
    sampled_records["Cluster"] = labels
    return (
        sampled_records,
        sampled_matrix,
        labels,
        tree,
        sample_indices,
        _silhouette(sampled_matrix, labels),
        _davies_bouldin(sampled_matrix, labels),
    )


@st.cache_data(show_spinner=False, max_entries=12)
def fit_dbscan(data, matrix, eps, min_samples):
    labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(matrix)
    records = data.copy().reset_index(drop=True)
    records["Cluster"] = labels
    return records


@st.cache_data(show_spinner=False, max_entries=12)
def fit_pca(matrix):
    if min(matrix.shape) < 2:
        raise ValueError("PCA visualization requires at least two usable features and rows.")
    model = PCA(n_components=min(matrix.shape), random_state=RANDOM_STATE)
    scores = model.fit_transform(matrix)
    return scores, model.explained_variance_ratio_, model.components_


def cluster_profiles(records, labels):
    profiled = records.copy().reset_index(drop=True)
    profiled["Cluster"] = np.asarray(labels)
    rows = []
    for cluster, members in profiled.groupby("Cluster", sort=True, observed=True):
        row = {"Cluster": int(cluster), "Employees": len(members)}
        for column in ("Age", "Experience", "Salary"):
            if column in members:
                values = pd.to_numeric(members[column], errors="coerce")
                row[f"Average {column}"] = values.mean()
                if column == "Salary":
                    row["Median Salary"] = values.median()
        for column in CATEGORICAL_BEHAVIOR_FEATURES:
            if column in members:
                values = members[column].dropna().astype(str)
                row[f"Most common {column}"] = (
                    values.mode().iloc[0] if not values.empty else "Missing"
                )
        rows.append(row)
    return pd.DataFrame(rows)


def detect_iqr_outliers(data):
    rows = []
    flags = pd.DataFrame(False, index=data.index, columns=ANOMALY_NUMERIC_FEATURES)
    for column in ANOMALY_NUMERIC_FEATURES:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        valid = values.dropna()
        if valid.empty:
            continue
        q1, q3 = valid.quantile([0.25, 0.75])
        spread = q3 - q1
        lower = float(q1 - 1.5 * spread)
        upper = float(q3 + 1.5 * spread)
        column_flags = (values < lower) | (values > upper)
        flags[column] = column_flags.fillna(False)
        rows.append({
            "Feature": column,
            "Valid records": int(valid.size),
            "Lower boundary": lower,
            "Upper boundary": upper,
            "Flagged records": int(flags[column].sum()),
            "Flagged (%)": float(flags[column].sum() / valid.size * 100),
        })

    flagged = data.copy()
    flagged["IQR flagged fields"] = flags.apply(
        lambda row: ", ".join(row.index[row].tolist()),
        axis=1,
    )
    flagged = flagged[flagged["IQR flagged fields"] != ""]
    summary = pd.DataFrame(rows)
    return summary, flagged, flags


def detect_zscore_outliers(data, threshold=3.0):
    if threshold <= 0:
        raise ValueError("The Z-score threshold must be greater than zero.")
    rows = []
    flags = pd.DataFrame(False, index=data.index, columns=ANOMALY_NUMERIC_FEATURES)
    for column in ANOMALY_NUMERIC_FEATURES:
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        valid = values.dropna()
        if valid.empty:
            continue
        mean = float(valid.mean())
        standard_deviation = float(valid.std(ddof=0))
        lower = mean - threshold * standard_deviation
        upper = mean + threshold * standard_deviation
        column_flags = (
            (values < lower) | (values > upper)
            if standard_deviation > 0
            else pd.Series(False, index=values.index)
        )
        flags[column] = column_flags.fillna(False)
        rows.append({
            "Feature": column,
            "Valid records": int(valid.size),
            "Z-score threshold": float(threshold),
            "Lower boundary": lower,
            "Upper boundary": upper,
            "Flagged records": int(flags[column].sum()),
            "Flagged (%)": float(flags[column].sum() / valid.size * 100),
        })

    flagged = data.copy()
    flagged["Z-score flagged fields"] = flags.apply(
        lambda row: ", ".join(row.index[row].tolist()),
        axis=1,
    )
    flagged = flagged[flagged["Z-score flagged fields"] != ""]
    return pd.DataFrame(rows), flagged, flags


def _record_view(records):
    preferred = [
        column
        for column in ("EmployeeID", "Name", "Department", "Education", "Gender",
                       "Age", "Experience", "Salary", "Anomaly score", "Status")
        if column in records.columns
    ]
    return records[preferred]


@st.cache_data(show_spinner=False, max_entries=12)
def fit_isolation_forest(data, matrix, contamination):
    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_estimators=200,
        n_jobs=-1,
    )
    labels = model.fit_predict(matrix)
    records = data.copy().reset_index(drop=True)
    records["Status"] = np.where(labels == -1, "Investigate", "Typical")
    records["Anomaly score"] = -model.decision_function(matrix)
    return records


@st.cache_data(show_spinner=False, max_entries=12)
def fit_local_outlier_factor(data, matrix, contamination):
    if len(matrix) < 3:
        raise ValueError("LOF needs at least three usable employee records.")
    neighbors = min(20, len(matrix) - 1)
    model = LocalOutlierFactor(
        n_neighbors=neighbors,
        contamination=contamination,
        n_jobs=-1,
    )
    labels = model.fit_predict(matrix)
    records = data.copy().reset_index(drop=True)
    records["Status"] = np.where(labels == -1, "Investigate", "Typical")
    records["Anomaly score"] = -model.negative_outlier_factor_
    return records


def _plot_sample(records, limit=PLOT_SAMPLE_LIMIT):
    if len(records) <= limit:
        return records
    return records.sample(limit, random_state=RANDOM_STATE)


def _dataframe_card(data, card_key, **kwargs):
    with st.container(border=True, key=f"viz-advanced-{card_key}"):
        st.dataframe(data, **kwargs)


def _plot_card(fig, fig_theme, card_key):
    with st.container(border=True, key=f"viz-advanced-{card_key}"):
        themed_fig = fig_theme(fig)
        themed_fig.update_layout(font_size=12, title_font_size=15)
        themed_fig.update_xaxes(tickfont=dict(size=10), title_font=dict(size=11))
        themed_fig.update_yaxes(tickfont=dict(size=10), title_font=dict(size=11))
        st.plotly_chart(themed_fig, width="stretch")


def _metric_card(column, card_key, label, value, **kwargs):
    with column.container(border=True, key=f"viz-advanced-{card_key}"):
        st.metric(label, value, border=False, **kwargs)


def _profile_table(profile, money, card_key=None):
    formatted = profile.style.format({
        column: "{:.1f}"
        for column in profile.columns
        if column.startswith("Average ") and column != "Average Salary"
    })
    if "Average Salary" in profile:
        formatted = formatted.format({
            "Average Salary": lambda value: money(value) if pd.notna(value) else "—",
            "Median Salary": lambda value: money(value) if pd.notna(value) else "—",
        })
    if card_key:
        _dataframe_card(
            formatted,
            card_key,
            hide_index=True,
            width="stretch",
            alt="Employee cluster profiles",
        )
    else:
        st.dataframe(formatted, hide_index=True, width="stretch", alt="Employee cluster profiles")


def _render_cluster_explanations(profile, money):
    st.markdown("**What these groups look like**")
    for _, row in profile.iterrows():
        details = [f"{int(row['Employees']):,} employees"]
        for column, label in (
            ("Average Age", "average age"),
            ("Average Experience", "average experience"),
        ):
            if column in row and pd.notna(row[column]):
                details.append(f"{label} {row[column]:.1f} years")
        for column in CATEGORICAL_BEHAVIOR_FEATURES:
            profile_column = f"Most common {column}"
            if profile_column in row and pd.notna(row[profile_column]):
                details.append(f"most commonly {str(row[profile_column])} for {column.lower()}")
        if "Average Salary" in row and pd.notna(row["Average Salary"]):
            details.append(f"observed average salary {money(row['Average Salary'])}")
        st.caption(f"- **Cluster {int(row['Cluster'])}:** " + "; ".join(details) + ".")


def _cluster_scatter(records, scores, labels, fig_theme, title, card_key):
    plot = records.copy().reset_index(drop=True)
    plot["PC1"] = scores[:, 0]
    plot["PC2"] = scores[:, 1]
    plot["Cluster label"] = [
        "Noise" if int(label) == -1 else f"Cluster {int(label)}"
        for label in labels
    ]
    plot = _plot_sample(plot)
    hover = [
        column for column in ("Name", "EmployeeID", "Department", "Education",
                              "Age", "Experience", "Salary")
        if column in plot.columns
    ]
    fig = px.scatter(
        plot,
        x="PC1",
        y="PC2",
        color="Cluster label",
        hover_data=hover,
        opacity=0.78,
        render_mode="webgl",
        color_discrete_sequence=COLORS,
        labels={"PC1": "Principal component 1", "PC2": "Principal component 2"},
        title=title,
    )
    _plot_card(fig, fig_theme, card_key)


def _render_kmeans(records, matrix, feature_names, fig_theme, money):
    if len(matrix) < 3:
        st.info("At least three usable employee records are needed for K-Means.")
        return
    max_clusters = min(10, len(matrix) - 1)
    selected_k = st.slider(
        "Number of clusters (K)",
        min_value=2,
        max_value=max_clusters,
        value=min(4, max_clusters),
        help="Choose how many groups to form; compare this choice with the elbow and silhouette plots.",
        key="advanced_kmeans_k",
    )
    with st.spinner("Calculating the elbow curve and employee clusters..."):
        elbow = kmeans_elbow(matrix)
        result, centers, score, db_score = fit_kmeans(records, matrix, selected_k)
        stability_mean, stability_min = kmeans_sampling_stability(matrix, selected_k)
        scores, _, _ = fit_pca(matrix)

    chart_grid = st.grid("auto", min_column_width=320, gap="small")
    with chart_grid.cell():
        fig = px.line(
            elbow,
            x="Clusters",
            y="Inertia",
            markers=True,
            color_discrete_sequence=[COLORS[0]],
            title="Elbow method · inertia",
        )
        fig.add_vline(x=selected_k, line_dash="dash", line_color=COLORS[2])
        _plot_card(fig, fig_theme, "kmeans-elbow")
    with chart_grid.cell():
        silhouette_rows = elbow.dropna(subset=["Silhouette"])
        fig = px.line(
            silhouette_rows,
            x="Clusters",
            y="Silhouette",
            markers=True,
            color_discrete_sequence=[COLORS[1]],
            title="Silhouette by cluster count",
        )
        fig.add_vline(x=selected_k, line_dash="dash", line_color=COLORS[2])
        _plot_card(fig, fig_theme, "kmeans-silhouette")
    with chart_grid.cell():
        db_rows = elbow.dropna(subset=["Davies-Bouldin"])
        fig = px.line(
            db_rows,
            x="Clusters",
            y="Davies-Bouldin",
            markers=True,
            color_discrete_sequence=[COLORS[3]],
            title="Davies–Bouldin by cluster count",
        )
        fig.add_vline(x=selected_k, line_dash="dash", line_color=COLORS[2])
        _plot_card(fig, fig_theme, "kmeans-davies-bouldin")

    sizes = result["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(
        name="Employees"
    )
    metric_cols = st.columns(4)
    _metric_card(
        metric_cols[0],
        "kmeans-silhouette-metric",
        "Silhouette",
        f"{score:.3f}" if score is not None else "Unavailable",
        help="Higher values indicate better-separated groups.",
    )
    _metric_card(
        metric_cols[1],
        "kmeans-davies-bouldin-metric",
        "Davies–Bouldin",
        f"{db_score:.3f}" if db_score is not None else "Unavailable",
        help="Lower values indicate more distinct groups.",
    )
    _metric_card(
        metric_cols[2],
        "kmeans-stability-mean-metric",
        "Sampling stability · mean ARI",
        f"{stability_mean:.3f}" if stability_mean is not None else "Unavailable",
        help="Average agreement between three deterministic 80% samples.",
    )
    _metric_card(
        metric_cols[3],
        "kmeans-stability-min-metric",
        "Sampling stability · lowest ARI",
        f"{stability_min:.3f}" if stability_min is not None else "Unavailable",
        help="Lowest pairwise adjusted Rand agreement between the samples.",
    )
    first, second = st.columns([1, 1.5])
    with first:
        fig = px.pie(
            sizes.assign(Label=sizes["Cluster"].map(lambda value: f"Cluster {value}")),
            names="Label",
            values="Employees",
            hole=0.58,
            title="Cluster distribution",
            color_discrete_sequence=COLORS,
        )
        _plot_card(fig, fig_theme, "kmeans-distribution")
    with second:
        _cluster_scatter(
            result, scores, result["Cluster"].to_numpy(), fig_theme,
            "Employee groups projected onto the first two principal components",
            "kmeans-scatter",
        )
    st.subheader("Cluster profiles")
    profiles = cluster_profiles(result, result["Cluster"])
    _profile_table(profiles, money, card_key="kmeans-profiles")
    _render_cluster_explanations(profiles, money)
    with st.expander("Centroids in the scaled / encoded feature space"):
        centroid_table = pd.DataFrame(
            centers.T,
            index=feature_names,
            columns=[f"Cluster {index}" for index in range(selected_k)],
        ).rename_axis("Encoded feature")
        _dataframe_card(
            centroid_table.style.format("{:.3f}"),
            "kmeans-centroids",
            width="stretch",
            alt="K-Means cluster centroids in scaled feature space",
        )


def _render_hierarchical(records, matrix, fig_theme, money):
    if len(matrix) < 4:
        st.info("At least four usable employee records are needed for hierarchical clustering.")
        return
    method = st.selectbox(
        "Linkage method",
        ["ward", "complete", "average", "single"],
        format_func=str.title,
        help="Ward minimizes within-group variance; complete uses the farthest pair; average uses mean distance; single uses the nearest pair.",
        key="hierarchical_linkage",
    )
    max_clusters = min(8, HIERARCHICAL_SAMPLE_LIMIT - 1, len(matrix) - 1)
    cluster_count = st.slider(
        "Number of groups",
        min_value=2,
        max_value=max_clusters,
        value=min(4, max_clusters),
        key="hierarchical_k",
    )
    with st.spinner("Building the hierarchy on a deterministic employee sample..."):
        sampled, sampled_matrix, labels, tree, sample_indices, score, db_score = fit_hierarchical(
            records, matrix, cluster_count, method
        )
        km = KMeans(n_clusters=cluster_count, n_init=10, random_state=RANDOM_STATE)
        km_labels = km.fit_predict(sampled_matrix)
        projection, _, _ = fit_pca(matrix)
        sampled_scores = projection[sample_indices]

    left, right, third, fourth = st.columns(4)
    _metric_card(left, "hierarchical-employee-count", "Employees in hierarchy", f"{len(sampled):,}")
    _metric_card(
        right,
        "hierarchical-silhouette-metric",
        "Silhouette score",
        f"{score:.3f}" if score is not None else "Unavailable",
    )
    _metric_card(
        third,
        "hierarchical-davies-bouldin-metric",
        "Davies–Bouldin",
        f"{db_score:.3f}" if db_score is not None else "Unavailable",
        help="Lower values indicate more distinct groups.",
    )
    _metric_card(
        fourth,
        "hierarchical-agreement-metric",
        "Agreement with K-Means",
        f"{adjusted_rand_score(labels, km_labels):.3f}",
        help="Adjusted Rand index: 1 is identical grouping; values near 0 indicate chance-level agreement.",
    )

    plot_col, tree_col = st.columns(2)
    with plot_col:
        _cluster_scatter(
            sampled, sampled_scores, labels, fig_theme,
            f"Agglomerative groups · {method.title()} linkage",
            "hierarchical-scatter",
        )
    with tree_col:
        diagram = dendrogram(tree, truncate_mode="lastp", p=30, no_plot=True)
        fig = go.Figure()
        for x_values, y_values in zip(diagram["icoord"], diagram["dcoord"]):
            fig.add_trace(go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(color=COLORS[0], width=1.4),
                showlegend=False,
                hoverinfo="skip",
            ))
        fig.update_layout(title="Dendrogram · last 30 merged groups", xaxis_title="Sampled groups",
                          yaxis_title="Linkage distance")
        _plot_card(fig, fig_theme, "hierarchical-dendrogram")

    sizes = sampled["Cluster"].value_counts().sort_index().rename_axis(
        "Cluster"
    ).reset_index(name="Employees")
    sizes["Group"] = sizes["Cluster"].map(lambda value: f"Cluster {value}")
    fig = px.bar(
        sizes,
        x="Group",
        y="Employees",
        color="Group",
        title="Hierarchical cluster distribution",
        color_discrete_sequence=COLORS,
    )
    _plot_card(fig, fig_theme, "hierarchical-distribution")
    st.subheader("Employee profiles in the sample")
    profiles = cluster_profiles(sampled, labels)
    _profile_table(profiles, money, card_key="hierarchical-profiles")
    _render_cluster_explanations(profiles, money)
    if len(records) > len(sampled):
        st.caption(
            f"Hierarchical clustering and its dendrogram use a reproducible {len(sampled):,}-employee "
            f"sample of {len(records):,} usable rows to keep the quadratic-distance calculation responsive."
        )


def _render_dbscan(records, matrix, fig_theme, money):
    left, right = st.columns(2)
    eps = left.slider(
        "EPS · neighborhood radius",
        min_value=0.2,
        max_value=5.0,
        value=2.0,
        step=0.1,
        help="Smaller radii require closer employees to form a dense group.",
        key="dbscan_eps",
    )
    min_samples = right.slider(
        "Minimum samples",
        min_value=3,
        max_value=30,
        value=8,
        help="Minimum neighbors needed for a point to count as a core point.",
        key="dbscan_min_samples",
    )
    with st.spinner("Finding dense employee groups..."):
        result = fit_dbscan(records, matrix, eps, min_samples)
        scores, _, _ = fit_pca(matrix)

    labels = result["Cluster"].to_numpy()
    n_clusters = len(set(labels) - {-1})
    noise_count = int((labels == -1).sum())
    noise_percent = noise_count / len(labels) * 100
    visible_labels = labels[labels != -1]
    visible_matrix = matrix[labels != -1]
    score = _silhouette(visible_matrix, visible_labels) if len(visible_labels) else None
    db_score = _davies_bouldin(visible_matrix, visible_labels) if len(visible_labels) else None
    metric_cols = st.columns(3)
    _metric_card(metric_cols[0], "dbscan-dense-groups-metric", "Dense groups", f"{n_clusters:,}")
    _metric_card(metric_cols[1], "dbscan-noise-points-metric", "Noise points", f"{noise_count:,}")
    _metric_card(metric_cols[2], "dbscan-noise-share-metric", "Noise share", f"{noise_percent:.1f}%")
    evaluation_cols = st.columns(2)
    _metric_card(
        evaluation_cols[0],
        "dbscan-silhouette-metric",
        "Silhouette · clustered points only",
        f"{score:.3f}" if score is not None else "Unavailable",
        help="Noise points are excluded from this silhouette calculation; higher is better.",
    )
    _metric_card(
        evaluation_cols[1],
        "dbscan-davies-bouldin-metric",
        "Davies–Bouldin · clustered points only",
        f"{db_score:.3f}" if db_score is not None else "Unavailable",
        help="Noise points are excluded from this index; lower is better.",
    )
    chart_col, distribution_col = st.columns([1.5, 1])
    with chart_col:
        _cluster_scatter(
            result, scores, labels, fig_theme,
            "DBSCAN groups and noise projected onto principal components",
            "dbscan-scatter",
        )
    with distribution_col:
        sizes = result["Cluster"].value_counts().sort_index().rename_axis(
            "Cluster"
        ).reset_index(name="Employees")
        sizes["Group"] = sizes["Cluster"].map(
            lambda value: "Noise (-1)" if value == -1 else f"Cluster {value}"
        )
        fig = px.bar(sizes, x="Group", y="Employees", color="Group",
                     title="Group distribution", color_discrete_sequence=COLORS)
        _plot_card(fig, fig_theme, "dbscan-distribution")
    if n_clusters < 1:
        st.warning("These settings found no dense employee group. Try a larger EPS or a lower minimum sample count.")
    st.info(
        "Unlike K-Means, DBSCAN does not require a preset number of groups and can mark isolated "
        "records as noise. Its results depend on the neighborhood radius and minimum density."
    )
    if n_clusters:
        st.subheader("Dense-group employee profiles")
        members = result[result["Cluster"] != -1]
        profiles = cluster_profiles(members, members["Cluster"])
        _profile_table(profiles, money, card_key="dbscan-profiles")
        _render_cluster_explanations(profiles, money)
    noise = result[result["Cluster"] == -1]
    if not noise.empty:
        with st.expander(f"Review noise records ({len(noise):,})"):
            _dataframe_card(
                _record_view(noise).head(100),
                "dbscan-noise-records",
                hide_index=True,
                width="stretch",
                alt="DBSCAN noise employee records",
            )


def _render_pca(records, matrix, feature_names, fig_theme):
    with st.spinner("Projecting employee behavior features into principal components..."):
        scores, explained, components = fit_pca(matrix)
    cumulative = np.cumsum(explained)
    threshold = st.selectbox(
        "Variance target",
        [0.90, 0.95],
        format_func=lambda value: f"{value:.0%} explained variance",
        help="Select a practical variance target and see how many components reach it.",
        key="pca_variance_target",
    )
    required = int(np.searchsorted(cumulative, threshold, side="left") + 1)
    _metric_card(
        st,
        "pca-variance-target-metric",
        f"Components for {threshold:.0%} variance",
        f"{required} of {len(explained)}",
    )
    variance = pd.DataFrame({
        "Component": [f"PC{index}" for index in range(1, len(explained) + 1)],
        "Explained variance": explained,
        "Cumulative variance": cumulative,
    })
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=variance["Component"],
        y=variance["Explained variance"],
        name="Individual variance",
        marker_color=COLORS[0],
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=variance["Component"],
        y=variance["Cumulative variance"],
        name="Cumulative variance",
        mode="lines+markers",
        line=dict(color=COLORS[1], width=3),
    ), secondary_y=True)
    fig.add_hline(y=threshold, line_dash="dash", line_color=COLORS[2], secondary_y=True)
    fig.update_yaxes(title_text="Explained variance ratio", tickformat=".0%", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative variance", tickformat=".0%", secondary_y=True)
    fig.update_layout(title="PCA scree plot")
    _plot_card(fig, fig_theme, "pca-scree")

    plot = records.copy().reset_index(drop=True)
    plot["PC1"] = scores[:, 0]
    plot["PC2"] = scores[:, 1]
    plot = _plot_sample(plot)
    hover = [
        column for column in ("Name", "Department", "Education", "Age", "Experience", "Salary")
        if column in plot.columns
    ]
    fig = px.scatter(
        plot,
        x="PC1",
        y="PC2",
        color="Department" if "Department" in plot else None,
        hover_data=hover,
        opacity=0.75,
        render_mode="webgl",
        color_discrete_sequence=COLORS,
        title="Employee behavior in two dimensions",
    )
    _plot_card(fig, fig_theme, "pca-scatter")

    original_features = []
    for encoded_name in feature_names:
        original_features.append(next(
            (
                column for column in BEHAVIOR_FEATURES
                if encoded_name == column or encoded_name.startswith(f"{column}_")
            ),
            encoded_name,
        ))
    loading_rows = []
    for component_index, weights in enumerate(components[:required], start=1):
        contributions = pd.DataFrame({
            "Original feature": original_features,
            "Contribution": np.square(weights),
        }).groupby("Original feature", sort=False)["Contribution"].sum()
        for feature, contribution in contributions.items():
            loading_rows.append({
                "Principal component": f"PC{component_index}",
                "Original feature": feature,
                "Variance contribution": contribution,
            })
    st.subheader("Original features versus principal components")
    st.caption("Encoded category columns are grouped back to their original employee feature.")
    _dataframe_card(
        pd.DataFrame(loading_rows).pivot(
            index="Original feature",
            columns="Principal component",
            values="Variance contribution",
        ).fillna(0).style.format("{:.3f}"),
        "pca-loadings",
        width="stretch",
        alt="Principal component contributions grouped by original employee feature",
    )
    st.caption("PCA uses standardized age and experience plus one-hot encoded employee categories; salary and identity fields are excluded.")


def _render_anomalies(data, records, matrix, fig_theme):
    with st.spinner("Checking employee records for unusual patterns..."):
        summary, iqr_records, _ = detect_iqr_outliers(data)
    if summary.empty:
        st.info("No numeric age, experience, or salary values are available for IQR analysis.")
    else:
        st.subheader("IQR · unusual individual values")
        st.caption("IQR flags are review prompts only. No employee rows are removed.")
        _dataframe_card(
            summary.style.format({
                "Lower boundary": "{:,.2f}",
                "Upper boundary": "{:,.2f}",
                "Flagged (%)": "{:.2f}%",
            }),
            "anomaly-iqr-summary",
            hide_index=True,
            width="stretch",
            alt="IQR outlier boundaries and flagged counts",
        )
        box_data = data[[column for column in ANOMALY_NUMERIC_FEATURES if column in data]].melt(
            var_name="Feature", value_name="Value"
        )
        box_data["Value"] = pd.to_numeric(box_data["Value"], errors="coerce")
        fig = px.box(
            box_data.dropna(),
            x="Feature",
            y="Value",
            color="Feature",
            points="outliers",
            title="IQR review · age, experience, and salary",
            color_discrete_sequence=COLORS,
        )
        _plot_card(fig, fig_theme, "anomaly-iqr-boxplot")
        if not iqr_records.empty:
            with st.expander(f"Review IQR-flagged records ({len(iqr_records):,})"):
                _dataframe_card(
                    _record_view(iqr_records).head(200),
                    "anomaly-iqr-records",
                    hide_index=True,
                    width="stretch",
                    alt="IQR-flagged employee records",
                )

    with st.expander("Compare with a Z-score rule"):
        threshold = st.slider(
            "Absolute Z-score threshold",
            min_value=2.0,
            max_value=4.0,
            value=3.0,
            step=0.5,
            help="A common starting point is 3 standard deviations; this rule works best for roughly bell-shaped data.",
            key="zscore_threshold",
        )
        zscore_summary, zscore_records, _ = detect_zscore_outliers(data, threshold)
        if zscore_summary.empty:
            st.info("No numeric age, experience, or salary values are available for Z-score analysis.")
        else:
            _dataframe_card(
                zscore_summary.style.format({
                    "Lower boundary": "{:,.2f}",
                    "Upper boundary": "{:,.2f}",
                    "Flagged (%)": "{:.2f}%",
                }),
                "anomaly-zscore-summary",
                hide_index=True,
                width="stretch",
                alt="Z-score boundaries and flagged counts",
            )
            st.caption("Use Z-score flags as a comparison, not as ground truth; skewed fields are often better assessed with IQR.")
            if not zscore_records.empty:
                _dataframe_card(
                    _record_view(zscore_records).head(100),
                    "anomaly-zscore-records",
                    hide_index=True,
                    width="stretch",
                    alt="Z-score flagged employee records",
                )

    contamination = st.slider(
        "Expected anomalous share",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        format="%.0f%%",
        help="This is a model setting, not a confirmed error rate.",
        key="anomaly_contamination",
    )
    st.subheader("Isolation Forest · unusual combinations")
    with st.spinner("Scoring employee combinations with Isolation Forest and LOF..."):
        isolation = fit_isolation_forest(records, matrix, contamination)
        lof = fit_local_outlier_factor(records, matrix, contamination)
    outlier_col, lof_col = st.columns(2)
    _metric_card(
        outlier_col,
        "isolation-flagged-metric",
        "Isolation Forest flagged",
        f"{(isolation['Status'] == 'Investigate').sum():,}",
    )
    _metric_card(
        lof_col,
        "lof-flagged-metric",
        "Local Outlier Factor flagged",
        f"{(lof['Status'] == 'Investigate').sum():,}",
    )
    choice = st.radio(
        "Records to inspect",
        ["Investigate", "Typical"],
        horizontal=True,
        key="anomaly_record_status",
    )
    chosen = isolation[isolation["Status"] == choice].sort_values(
        "Anomaly score", ascending=False
    )
    st.caption(
        "The Isolation Forest score ranks unusual combinations of age, experience, department, "
        "education, and gender. Higher scores are more unusual."
    )
    _dataframe_card(
        _record_view(chosen).head(100),
        "anomaly-isolation-records",
        hide_index=True,
        width="stretch",
        alt=f"{choice} employee records ranked by Isolation Forest score",
    )

    st.subheader("Local Outlier Factor · unusual nearby profiles")
    st.caption(
        "LOF compares each employee's local density with nearby employees. Its score is relative "
        "to neighbors, so it can identify locally unusual profiles."
    )
    lof_plot = lof.copy()
    lof_plot["Anomaly label"] = lof_plot["Status"]
    unusual = lof_plot[lof_plot["Status"] == "Investigate"]
    typical = lof_plot[lof_plot["Status"] == "Typical"]
    if len(typical) > PLOT_SAMPLE_LIMIT:
        typical = typical.sample(PLOT_SAMPLE_LIMIT, random_state=RANDOM_STATE)
    lof_plot = pd.concat([typical, unusual]).drop_duplicates()
    hover = [
        column for column in ("Name", "Department", "Education", "Salary", "Anomaly score")
        if column in lof_plot.columns
    ]
    fig = px.scatter(
        lof_plot,
        x="Age" if "Age" in lof_plot else "Experience",
        y="Experience" if "Experience" in lof_plot else "Age",
        color="Anomaly label",
        hover_data=hover,
        opacity=0.75,
        render_mode="webgl",
        color_discrete_sequence=COLORS,
        title="LOF comparison · unusual profiles highlighted",
    )
    _plot_card(fig, fig_theme, "anomaly-lof-scatter")
    _dataframe_card(
        _record_view(lof[lof["Status"] == "Investigate"].sort_values(
            "Anomaly score", ascending=False
        )).head(100),
        "anomaly-lof-records",
        hide_index=True,
        width="stretch",
        alt="Local Outlier Factor employee records flagged for investigation",
    )

def render_advanced_analytics(data, fig_theme, money):
    st.html("""
    <style>
    .st-key-advanced-analytics-content {
        font-family: "Inter", sans-serif;
        letter-spacing: .005em;
    }
    .st-key-advanced-analytics-content p,
    .st-key-advanced-analytics-content li {
        font-size: .8em;
        line-height: 1.7;
    }
    .st-key-advanced-analytics-content .st-key-behavior-feature-note p {
        font-size: .8em;
        line-height: 1.5;
    }
    .st-key-advanced-analytics-content h2,
    .st-key-advanced-analytics-content h3,
    .st-key-advanced-analytics-content h4 {
        font-family: "Inter", sans-serif;
        font-weight: 650;
        letter-spacing: -.02em;
    }
    </style>
    """)
    with st.container(key="advanced-analytics-content"):
        _render_advanced_analytics_content(data, fig_theme, money)


def _render_advanced_analytics_content(data, fig_theme, money):
    section = st.segmented_control(
        "Advanced analysis",
        [
            "K-Means Analysis",
            "Hierarchical Clustering",
            "DBSCAN Analysis",
            "PCA Analysis",
            "Anomaly Detection",
        ],
        selection_mode="single",
        default="K-Means Analysis",
        key="advanced_analysis_section",
        help="Choose an analysis to view its employee results and visualizations.",
        width="stretch",
        wrap=True,
    )
    with st.container(key="behavior-feature-note"):
        st.caption("Behavior-based methods use Age, Experience, Department, Education, and Gender. Name, EmployeeID, and Salary are excluded from model inputs.")
    with st.spinner("Preparing employee behavior features..."):
        records, matrix, feature_names = prepare_behavior_features(data)

    if section == "K-Means Analysis":
        _render_kmeans(records, matrix, feature_names, fig_theme, money)
    elif section == "Hierarchical Clustering":
        _render_hierarchical(records, matrix, fig_theme, money)
    elif section == "DBSCAN Analysis":
        _render_dbscan(records, matrix, fig_theme, money)
    elif section == "PCA Analysis":
        _render_pca(records, matrix, feature_names, fig_theme)
    else:
        _render_anomalies(data, records, matrix, fig_theme)


def render_employee_insights(data, clustered, fig_theme, money):
    department_counts = (
        data.assign(Department=data["Department"].fillna("Missing").astype(str))
        .groupby("Department", observed=True)
        .size()
        .rename("Employees")
        .reset_index()
        .sort_values("Employees", ascending=False)
    )
    education_salary = data.dropna(subset=["Salary"]).copy()
    education_salary["Education"] = education_salary["Education"].fillna("Missing").astype(str)
    age_salary = data.dropna(subset=["Age", "Salary"]).copy()
    experience_salary = data.dropna(subset=["Experience", "Salary"]).copy()
    valid_salary = pd.to_numeric(data["Salary"], errors="coerce").dropna()

    insights = []
    if not department_counts.empty:
        top_department = department_counts.iloc[0]
        insights.append(
            f"{top_department['Department']} is the largest department with "
            f"{int(top_department['Employees']):,} records "
            f"({top_department['Employees'] / len(data):.1%} of the dataset)."
        )
    education_means = education_salary.groupby("Education", observed=True)["Salary"].mean().dropna()
    if not education_means.empty:
        high, low = education_means.idxmax(), education_means.idxmin()
        insights.append(
            f"Observed mean salary ranges from {high} ({money(education_means.max())}) "
            f"to {low} ({money(education_means.min())}) across education groups."
        )
    for label, relation, x_column in (
        ("Age", age_salary, "Age"),
        ("Experience", experience_salary, "Experience"),
    ):
        if len(relation) > 2 and relation[x_column].nunique() > 1 and relation["Salary"].nunique() > 1:
            correlation = relation[x_column].corr(relation["Salary"])
            if pd.notna(correlation):
                direction = "positive" if correlation > 0 else "negative" if correlation < 0 else "near-zero"
                insights.append(
                    f"{label} and salary show a {direction} linear association "
                    f"(r = {correlation:.2f}, {len(relation):,} complete records)."
                )
    if insights:
        with st.container(border=True, key="card-employee-insights-observations"):
            st.subheader("Observations from this dataset")
            for insight in insights:
                st.caption(f"- {insight}")

    department_col, education_col = st.columns(2)
    with department_col:
        with st.container(border=True, key="viz-employee-insights-department"):
            fig = px.bar(
                department_counts,
                x="Employees",
                y="Department",
                orientation="h",
                color="Employees",
                color_continuous_scale=["#DDD6FE", "#7C3AED"],
                title="Department-wise employee distribution",
            )
            st.plotly_chart(fig_theme(fig), width="stretch")
    with education_col:
        with st.container(border=True, key="viz-employee-insights-education"):
            if education_salary.empty:
                st.info("No numeric salaries are available for education comparison.")
            else:
                fig = px.box(
                    education_salary,
                    x="Education",
                    y="Salary",
                    color="Education",
                    points="outliers",
                    title="Salary by education level",
                )
                fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
                st.plotly_chart(fig_theme(fig), width="stretch")

    relation_col, experience_col = st.columns(2)
    with relation_col:
        with st.container(border=True, key="viz-employee-insights-age-salary"):
            plot = _plot_sample(age_salary)
            fig = px.scatter(
                plot,
                x="Age",
                y="Salary",
                color="Department",
                hover_data=[column for column in ("Name", "Education", "Experience") if column in plot],
                opacity=0.72,
                render_mode="webgl",
                title="Age versus monthly salary",
            )
            fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")
    with experience_col:
        with st.container(border=True, key="viz-employee-insights-experience-salary"):
            plot = _plot_sample(experience_salary)
            fig = px.scatter(
                plot,
                x="Experience",
                y="Salary",
                color="Department",
                hover_data=[column for column in ("Name", "Education", "Age") if column in plot],
                opacity=0.72,
                render_mode="webgl",
                title="Experience versus monthly salary",
            )
            fig.update_yaxes(tickprefix="₹", tickformat=",.0f")
            st.plotly_chart(fig_theme(fig), width="stretch")

    salary_col, cluster_col = st.columns(2)
    with salary_col:
        with st.container(border=True, key="viz-employee-insights-salary-distribution"):
            if valid_salary.empty:
                st.info("No numeric salaries are available for a distribution.")
            else:
                fig = px.histogram(
                    data.dropna(subset=["Salary"]),
                    x="Salary",
                    nbins=35,
                    marginal="box",
                    title="Monthly salary distribution",
                )
                fig.update_xaxes(tickprefix="₹", tickformat=",.0f")
                st.plotly_chart(fig_theme(fig), width="stretch")
    with cluster_col:
        with st.container(border=True, key="viz-employee-insights-clusters"):
            if clustered.empty:
                st.info("No K-Means cluster profiles are available.")
            else:
                st.markdown("**K-Means employee characteristics**")
                _profile_table(cluster_profiles(clustered, clustered["Cluster"]), money)
                st.caption("Salary is compared after clustering; it is not used to form these groups.")
