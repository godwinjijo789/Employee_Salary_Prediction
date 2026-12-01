from io import BytesIO

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PURPLE = colors.HexColor("#6D4AE8")
CYAN = colors.HexColor("#12A6B3")
INK = colors.HexColor("#223044")
MUTED = colors.HexColor("#64748B")
GRID = colors.HexColor("#DCE3EC")


def _compact(value):
    value = float(value)
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if abs(value) >= 1_000:
        return f"{value / 1_000:.0f}k"
    return f"{value:.0f}"


def _format_number(value, decimals=2):
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def _table(rows, widths, header=True):
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#F4F7FB")]),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
    table.setStyle(TableStyle(commands))
    return table


def _scatter_plot(x_values, y_values, x_label, y_label, diagonal=False, height=145):
    width = 700
    drawing = Drawing(width, height)
    left, bottom, right, top = 72, 34, width - 18, height - 20
    plot_width, plot_height = right - left, top - bottom
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    valid = np.isfinite(x_values) & np.isfinite(y_values)
    x_values, y_values = x_values[valid], y_values[valid]
    if not len(x_values):
        drawing.add(String(left, height / 2, "No valid diagnostic values", fontName="Helvetica", fontSize=9, fillColor=MUTED))
        return drawing
    if len(x_values) > 1600:
        indices = np.linspace(0, len(x_values) - 1, 1600, dtype=int)
        x_values, y_values = x_values[indices], y_values[indices]
    if diagonal:
        low = min(float(x_values.min()), float(y_values.min()))
        high = max(float(x_values.max()), float(y_values.max()))
        if low == high:
            low, high = low - 1, high + 1
        x_min = y_min = low
        x_max = y_max = high
    else:
        x_min, x_max = float(x_values.min()), float(x_values.max())
        y_min, y_max = float(y_values.min()), float(y_values.max())
        if x_min == x_max:
            x_min, x_max = x_min - 1, x_max + 1
        if y_min == y_max:
            y_min, y_max = y_min - 1, y_max + 1
        x_pad, y_pad = (x_max - x_min) * 0.04, (y_max - y_min) * 0.04
        x_min, x_max = x_min - x_pad, x_max + x_pad
        y_min, y_max = y_min - y_pad, y_max + y_pad

    def px(value):
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def py(value):
        return bottom + (value - y_min) / (y_max - y_min) * plot_height

    for fraction in np.linspace(0, 1, 5):
        x, y = left + fraction * plot_width, bottom + fraction * plot_height
        drawing.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.5))
        drawing.add(Line(x, bottom, x, top, strokeColor=GRID, strokeWidth=0.5))
        drawing.add(String(x - 10, bottom - 12, _compact(x_min + fraction * (x_max - x_min)), fontSize=7, fillColor=MUTED))
        drawing.add(String(left - 34, y - 2, _compact(y_min + fraction * (y_max - y_min)), fontSize=7, fillColor=MUTED))
    drawing.add(Line(left, bottom, right, bottom, strokeColor=MUTED, strokeWidth=0.8))
    drawing.add(Line(left, bottom, left, top, strokeColor=MUTED, strokeWidth=0.8))
    if diagonal:
        drawing.add(Line(px(x_min), py(y_min), px(x_max), py(y_max), strokeColor=MUTED, strokeWidth=1, strokeDashArray=[4, 3]))
    for x_value, y_value in zip(x_values, y_values):
        drawing.add(Circle(px(x_value), py(y_value), 1.35, fillColor=PURPLE, strokeColor=None))
    drawing.add(String((left + right) / 2 - len(x_label) * 2.2, 5, x_label, fontSize=8, fillColor=INK))
    drawing.add(String(7, height / 2 - len(y_label) * 2.2, y_label, fontSize=8, fillColor=INK, angle=90))
    return drawing


def _histogram(values, height=125):
    width = 700
    drawing = Drawing(width, height)
    left, bottom, right, top = 72, 32, width - 18, height - 18
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        drawing.add(String(left, height / 2, "No valid residual values", fontName="Helvetica", fontSize=9, fillColor=MUTED))
        return drawing
    counts, edges = np.histogram(values, bins=min(30, max(5, int(np.sqrt(len(values))))))
    max_count = max(int(counts.max()), 1)
    plot_width, plot_height = right - left, top - bottom
    for fraction in np.linspace(0, 1, 5):
        y = bottom + fraction * plot_height
        drawing.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.5))
        drawing.add(String(left - 27, y - 2, f"{fraction * max_count:.0f}", fontSize=7, fillColor=MUTED))
        x = left + fraction * plot_width
        edge = edges[0] + fraction * (edges[-1] - edges[0])
        drawing.add(String(x - 10, bottom - 12, _compact(edge), fontSize=7, fillColor=MUTED))
    bin_width = plot_width / len(counts)
    for index, count in enumerate(counts):
        bar_height = count / max_count * plot_height
        drawing.add(Rect(
            left + index * bin_width + 0.5,
            bottom,
            max(bin_width - 1, 0.5),
            bar_height,
            fillColor=PURPLE,
            strokeColor=None,
        ))
    drawing.add(String((left + right) / 2 - 25, 4, "Residual (INR)", fontSize=8, fillColor=INK))
    return drawing


def _error_comparison(metrics, height=165):
    width = 700
    drawing = Drawing(width, height)
    labels = [str(name) for name in metrics["Model"]]
    values = [
        pd.to_numeric(metrics["MAE"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(metrics["RMSE"], errors="coerce").to_numpy(dtype=float),
    ]
    max_value = max(float(np.nanmax(values)), 1.0)
    left, right = 155, width - 26
    plot_width = right - left
    row_height = (height - 35) / max(len(labels), 1)
    drawing.add(Rect(left, height - 15, 8, 8, fillColor=PURPLE, strokeColor=None))
    drawing.add(String(left + 12, height - 14, "MAE", fontSize=8, fillColor=INK))
    drawing.add(Rect(left + 65, height - 15, 8, 8, fillColor=CYAN, strokeColor=None))
    drawing.add(String(left + 77, height - 14, "RMSE", fontSize=8, fillColor=INK))
    for index, label in enumerate(labels):
        y_base = height - 40 - index * row_height
        drawing.add(String(4, y_base + 2, label[:24], fontSize=8, fillColor=INK))
        for offset, series, color in ((8, values[0], PURPLE), (-2, values[1], CYAN)):
            value = max(float(series[index]), 0.0)
            bar_width = value / max_value * plot_width
            drawing.add(Rect(left, y_base + offset, bar_width, 7, fillColor=color, strokeColor=None))
            drawing.add(String(left + bar_width + 4, y_base + offset, _compact(value), fontSize=7, fillColor=INK))
    drawing.add(String(left, 2, "Model error (INR)", fontSize=8, fillColor=INK))
    return drawing


def _r2_comparison(metrics, height=135):
    width = 700
    drawing = Drawing(width, height)
    labels = [str(name) for name in metrics["Model"]]
    values = pd.to_numeric(metrics["R² Score"], errors="coerce").to_numpy(dtype=float)
    values = np.nan_to_num(values, nan=0.0)
    lower, upper = min(float(values.min()), -0.1), max(float(values.max()), 0.1)
    padding = (upper - lower) * 0.04
    lower, upper = lower - padding, upper + padding
    left, right = 155, width - 26

    def px(value):
        return left + (value - lower) / (upper - lower) * (right - left)

    zero_x = px(0)
    row_height = (height - 24) / max(len(labels), 1)
    drawing.add(Line(zero_x, 8, zero_x, height - 12, strokeColor=MUTED, strokeWidth=0.8, strokeDashArray=[3, 2]))
    for index, (label, value) in enumerate(zip(labels, values)):
        y = height - 30 - index * row_height
        x_value = px(float(value))
        bar_color = CYAN if value >= 0 else colors.HexColor("#E56B6F")
        drawing.add(String(4, y + 2, label[:24], fontSize=8, fillColor=INK))
        drawing.add(Rect(min(zero_x, x_value), y, max(abs(x_value - zero_x), 1), 9, fillColor=bar_color, strokeColor=None))
        drawing.add(String(max(zero_x, x_value) + 4, y + 1, f"{value:.3f}", fontSize=7, fillColor=INK))
    drawing.add(String(left, 2, "R2 score (zero = mean-only baseline)", fontSize=8, fillColor=INK))
    return drawing


def _footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.line(document.leftMargin, 25, document.pagesize[0] - document.rightMargin, 25)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(document.leftMargin, 13, "SalaryScope | Model evaluation")
    canvas.drawRightString(document.pagesize[0] - document.rightMargin, 13, f"Page {document.page}")
    canvas.restoreState()


def build_model_evaluation_pdf(metrics, diagnostics, selected_model, cv_results=None):
    buffer = BytesIO()
    page_width, _ = landscape(letter)
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.5 * inch,
        title="SalaryScope model evaluation report",
        author="SalaryScope",
    )
    available_width = page_width - document.leftMargin - document.rightMargin
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=INK,
        alignment=TA_CENTER,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=PURPLE,
        spaceBefore=8,
        spaceAfter=5,
    ))

    best_model = metrics.loc[metrics["MAE"].idxmin()]
    residuals = pd.to_numeric(diagnostics["Residual"], errors="coerce")
    actual = pd.to_numeric(diagnostics["Actual salary"], errors="coerce")
    predicted = pd.to_numeric(diagnostics["Predicted salary"], errors="coerce")
    story = [
        Paragraph("Model Evaluation Report", styles["ReportTitle"]),
        Paragraph("Held-out model results and prediction diagnostics", styles["BodyText"]),
        Spacer(1, 10),
        Paragraph("Evaluation summary", styles["SectionHeading"]),
        _table([
            ["Measure", "Result"],
            ["Best model by MAE", str(best_model["Model"])],
            ["Best MAE (INR)", _format_number(best_model["MAE"])],
            ["Model shown in diagnostics", str(selected_model)],
            ["Held-out predictions", f"{len(diagnostics):,}"],
            ["Cross-validation", "Included" if cv_results is not None else "Not run"],
        ], [190, available_width - 190], header=True),
        Spacer(1, 8),
        Paragraph("Test-set model metrics", styles["SectionHeading"]),
    ]
    metric_headers = ["Model", "MAE (INR)", "MSE (INR^2)", "RMSE (INR)", "R2 score"]
    metric_rows = [metric_headers]
    for _, row in metrics.iterrows():
        metric_rows.append([
            str(row["Model"]),
            _format_number(row["MAE"]),
            _format_number(row["MSE"]),
            _format_number(row["RMSE"]),
            _format_number(row["R² Score"], 4),
        ])
    story.extend([
        _table(metric_rows, [180, 110, 125, 110, 100]),
        Spacer(1, 8),
        Paragraph("Absolute and squared error comparison", styles["SectionHeading"]),
        _error_comparison(metrics),
        Paragraph("R2 compared with baseline", styles["SectionHeading"]),
        _r2_comparison(metrics),
        PageBreak(),
        Paragraph("Prediction diagnostics", styles["ReportTitle"]),
        Paragraph(f"Selected model: {selected_model}", styles["BodyText"]),
        Paragraph("Actual salary vs. predicted salary", styles["SectionHeading"]),
        _scatter_plot(actual, predicted, "Actual salary (INR)", "Predicted salary (INR)", diagonal=True),
        Paragraph("Residual distribution", styles["SectionHeading"]),
        _histogram(residuals),
        Paragraph("Residuals vs. predicted salary", styles["SectionHeading"]),
        _scatter_plot(predicted, residuals, "Predicted salary (INR)", "Residual (INR)", height=140),
    ])
    if cv_results is not None:
        story.extend([
            PageBreak(),
            Paragraph("Cross-validation results", styles["ReportTitle"]),
            Paragraph("Fold-based scores complement the single held-out test-set metrics.", styles["BodyText"]),
            Spacer(1, 10),
        ])
        headers = [str(column).replace("₹", "INR").replace("R²", "R2") for column in cv_results.columns]
        cv_rows = [headers]
        for _, row in cv_results.iterrows():
            cv_rows.append([
                str(value) if column == "Model" else _format_number(value, 4)
                for column, value in row.items()
            ])
        widths = [110] + [(available_width - 110) / max(len(headers) - 1, 1)] * (len(headers) - 1)
        story.append(_table(cv_rows, widths))

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
