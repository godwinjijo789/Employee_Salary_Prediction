import unittest

import numpy as np
import pandas as pd

from advanced_analytics import (
    detect_iqr_outliers,
    detect_zscore_outliers,
    fit_dbscan,
    fit_hierarchical,
    fit_isolation_forest,
    fit_kmeans,
    fit_local_outlier_factor,
    fit_pca,
    kmeans_elbow,
    kmeans_sampling_stability,
    prepare_behavior_features,
)


def employee_records(size, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "EmployeeID": np.arange(size),
        "Name": [f"Employee {index}" for index in range(size)],
        "Age": rng.integers(20, 60, size=size),
        "Experience": rng.integers(0, 35, size=size),
        "Department": rng.choice(["Engineering", "Finance", "Sales"], size=size),
        "Education": rng.choice(["Bachelor", "Master"], size=size),
        "Gender": rng.choice(["Female", "Male"], size=size),
        "Salary": rng.integers(30000, 150000, size=size),
    })


class BehaviorFeatureTests(unittest.TestCase):
    def test_feature_matrix_excludes_identity_and_salary(self):
        data = employee_records(40)
        _, matrix, feature_names = prepare_behavior_features(data)

        self.assertEqual(matrix.shape[0], len(data))
        self.assertTrue(feature_names)
        self.assertFalse(any(
            field in feature_name
            for feature_name in feature_names
            for field in ("Name", "EmployeeID", "Salary")
        ))

    def test_changing_identity_or_salary_does_not_change_behavior_matrix(self):
        data = employee_records(40)
        changed = data.copy()
        changed["Name"] = "Different identity"
        changed["EmployeeID"] = -1
        changed["Salary"] = changed["Salary"] * 100

        _, original_matrix, original_names = prepare_behavior_features(data)
        _, changed_matrix, changed_names = prepare_behavior_features(changed)

        self.assertEqual(original_names, changed_names)
        np.testing.assert_allclose(original_matrix, changed_matrix)

    def test_missing_and_invalid_behavior_values_are_imputed(self):
        data = employee_records(12)
        data.loc[0, ["Age", "Experience", "Department", "Education", "Gender"]] = None
        data["Age"] = data["Age"].astype(object)
        data.loc[1, "Age"] = "not-a-number"

        _, matrix, _ = prepare_behavior_features(data)

        self.assertEqual(matrix.shape[0], len(data) - 1)
        self.assertTrue(np.isfinite(matrix).all())


class UnsupervisedModelTests(unittest.TestCase):
    def test_kmeans_elbow_and_selected_clusters(self):
        rng = np.random.default_rng(42)
        matrix = np.vstack([
            rng.normal(-2, 0.2, size=(20, 2)),
            rng.normal(2, 0.2, size=(20, 2)),
        ])
        records = employee_records(len(matrix))

        elbow = kmeans_elbow(matrix)
        result, centers, score, db_score = fit_kmeans(records, matrix, 2)
        stability_mean, stability_min = kmeans_sampling_stability(matrix, 2)

        self.assertEqual(elbow["Clusters"].tolist(), list(range(1, 11)))
        self.assertIn("Davies-Bouldin", elbow.columns)
        self.assertEqual(len(result["Cluster"].unique()), 2)
        self.assertEqual(centers.shape, (2, 2))
        self.assertIsNotNone(score)
        self.assertIsNotNone(db_score)
        self.assertGreaterEqual(stability_mean, 0)
        self.assertLessEqual(stability_mean, 1)
        self.assertGreaterEqual(stability_min, 0)
        self.assertLessEqual(stability_min, 1)

    def test_hierarchical_returns_profiles_labels_and_dendrogram_tree(self):
        rng = np.random.default_rng(7)
        matrix = np.vstack([
            rng.normal(-1, 0.3, size=(20, 2)),
            rng.normal(1, 0.3, size=(20, 2)),
        ])

        for method in ("ward", "complete", "average", "single"):
            result, sampled_matrix, labels, tree, indices, score, db_score = fit_hierarchical(
                employee_records(len(matrix)),
                matrix,
                2,
                method,
            )

            self.assertEqual(len(result), len(matrix))
            self.assertEqual(sampled_matrix.shape, matrix.shape)
            self.assertEqual(len(labels), len(matrix))
            self.assertEqual(tree.shape, (len(matrix) - 1, 4))
            self.assertEqual(len(indices), len(matrix))
            self.assertIsNotNone(score)
            self.assertIsNotNone(db_score)

    def test_dbscan_identifies_separated_groups_and_noise(self):
        rng = np.random.default_rng(42)
        matrix = np.vstack([
            rng.normal(0, 0.04, size=(20, 2)),
            rng.normal(2, 0.04, size=(20, 2)),
            [[10, 10]],
        ])

        result = fit_dbscan(employee_records(len(matrix)), matrix, 0.2, 4)

        self.assertIn(-1, result["Cluster"].values)
        self.assertEqual(len(set(result["Cluster"]) - {-1}), 2)

    def test_pca_and_anomaly_models_return_scores(self):
        rng = np.random.default_rng(12)
        matrix = rng.normal(size=(60, 4))
        records = employee_records(len(matrix))

        scores, explained, components = fit_pca(matrix)
        isolation = fit_isolation_forest(records, matrix, 0.1)
        lof = fit_local_outlier_factor(records, matrix, 0.1)

        self.assertEqual(scores.shape, matrix.shape)
        self.assertAlmostEqual(float(explained.sum()), 1.0)
        self.assertEqual(components.shape, (matrix.shape[1], matrix.shape[1]))
        self.assertIn("Anomaly score", isolation)
        self.assertIn("Anomaly score", lof)
        self.assertEqual(int((isolation["Status"] == "Investigate").sum()), 6)
        self.assertEqual(int((lof["Status"] == "Investigate").sum()), 6)


class IqrDetectionTests(unittest.TestCase):
    def test_iqr_flags_extremes_without_removing_records(self):
        data = pd.DataFrame({
            "Age": [25, 27, 28, 29, 30, 31, 32, 33, 100],
            "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 40],
            "Salary": [30000, 32000, 34000, 36000, 38000, 40000, 42000, 44000, 500000],
        })

        summary, flagged, flags = detect_iqr_outliers(data)

        self.assertEqual(len(data), 9)
        self.assertEqual(set(summary["Feature"]), {"Age", "Experience", "Salary"})
        self.assertEqual(len(flagged), 1)
        self.assertIn("Salary", flagged.iloc[0]["IQR flagged fields"])
        self.assertEqual(flags["Salary"].sum(), 1)

    def test_zscore_flags_extreme_numeric_values(self):
        data = pd.DataFrame({
            "Age": [30, 31, 32, 29, 33, 31, 30, 32, 100],
            "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 40],
            "Salary": [30000, 32000, 34000, 36000, 38000, 40000, 42000, 44000, 500000],
        })

        summary, flagged, flags = detect_zscore_outliers(data, threshold=2.0)

        self.assertEqual(set(summary["Feature"]), {"Age", "Experience", "Salary"})
        self.assertEqual(len(flagged), 1)
        self.assertIn("Salary", flagged.iloc[0]["Z-score flagged fields"])
        self.assertEqual(flags["Salary"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
