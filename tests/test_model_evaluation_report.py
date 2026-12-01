import unittest

import pandas as pd

from model_evaluation_report import build_model_evaluation_pdf


class ModelEvaluationReportTests(unittest.TestCase):
    def test_builds_pdf_with_diagnostics_and_cross_validation(self):
        metrics = pd.DataFrame([{
            "Model": "Linear Regression",
            "MAE": 100.0,
            "MSE": 15000.0,
            "RMSE": 122.47,
            "R² Score": 0.8,
        }])
        diagnostics = pd.DataFrame([{
            "Actual salary": 1000.0,
            "Predicted salary": 900.0,
            "Absolute error": 100.0,
            "Residual": 100.0,
        }])
        cv_results = pd.DataFrame([{
            "Model": "Linear Regression",
            "MAE mean (₹)": 110.0,
            "R² mean": 0.75,
        }])

        report = build_model_evaluation_pdf(
            metrics,
            diagnostics,
            "Linear Regression",
            cv_results,
        )

        self.assertTrue(report.startswith(b"%PDF-"))
        self.assertIn(b"%%EOF", report[-1024:])
        self.assertGreater(len(report), 2000)


if __name__ == "__main__":
    unittest.main()
