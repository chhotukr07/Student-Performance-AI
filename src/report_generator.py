from pathlib import Path
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle


def generate_student_report(output_path: str, title: str, student_info: dict,
                            predicted_grade: float, category: str, risk: str,
                            suggestions: list[str], model_metrics=None) -> str:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Student Information", styles["Heading2"]),
    ]

    student_rows = [["Field", "Value"]] + [[str(key), str(value)] for key, value in student_info.items()]
    table = Table(student_rows, colWidths=[180, 280])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF5FB")]),
    ]))
    story.append(table)
    story.extend([
        Spacer(1, 12),
        Paragraph("Academic Assessment", styles["Heading2"]),
        Paragraph(f"<b>Predicted Final Grade:</b> {predicted_grade:.2f} / 20", styles["Normal"]),
        Paragraph(f"<b>Performance Category:</b> {category}", styles["Normal"]),
        Paragraph(f"<b>Risk Assessment:</b> {risk}", styles["Normal"]),
        Paragraph("Predictions are model-based estimates and are not definitive judgments.", styles["Italic"]),
        Spacer(1, 12),
        Paragraph("Academic Improvement Suggestions", styles["Heading2"]),
    ])
    for suggestion in suggestions:
        story.append(Paragraph(f"- {suggestion}", styles["Normal"]))

    if model_metrics is not None and not model_metrics.empty:
        story.extend([Spacer(1, 12), Paragraph("Model Evaluation Summary", styles["Heading2"])])
        metric_rows = [["Model", "MAE", "RMSE", "R2"]]
        for _, row in model_metrics.iterrows():
            metric_rows.append([
                str(row["Model"]),
                f"{row['MAE']:.3f}",
                f"{row['RMSE']:.3f}",
                f"{row['R2']:.3f}",
            ])
        story.append(Table(metric_rows, repeatRows=1))

    document.build(story)
    return output_path
