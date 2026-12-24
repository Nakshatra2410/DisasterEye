"""ReportLab PDF disaster damage assessment report generator."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _build_severity_bar_chart(counts: dict[str, int]) -> Drawing:
    """Create a ReportLab bar chart of building counts across the 4 damage categories."""
    drawing = Drawing(440, 175)
    chart = VerticalBarChart()
    chart.x = 45
    chart.y = 30
    chart.height = 120
    chart.width = 360
    values = [
        counts.get("no-damage", 0),
        counts.get("minor-damage", 0),
        counts.get("major-damage", 0),
        counts.get("destroyed", 0),
    ]
    chart.data = [values]
    chart.categoryAxis.categoryNames = ["No Damage", "Minor", "Major", "Destroyed"]
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = max(max(values, default=0) + 2, 5)
    chart.bars[0].fillColor = colors.HexColor("#38bdf8")
    drawing.add(chart)
    return drawing


def generate_pdf_report(
    record: dict[str, Any],
    analyses_dir: Path,
    reports_dir: Path,
) -> Path:
    """Generate a structured PDF assessment report and return its output path."""
    analysis_id = record["analysis_id"]
    folder = analyses_dir / analysis_id
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = reports_dir / f"DisasterEye_Report_{analysis_id}.pdf"

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DETitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=8,
    )
    h2_style = ParagraphStyle(
        "DEH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle("DEBody", parent=styles["Normal"], fontSize=9.5, leading=13)
    warn_style = ParagraphStyle(
        "DEWarn",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#991b1b"),
        backColor=colors.HexColor("#fef2f2"),
        borderPadding=6,
    )

    story: list[Any] = []
    story.append(Paragraph("DisasterEye — Aerial Building Damage Assessment Report", title_style))
    story.append(
        Paragraph(
            f"<b>Analysis ID:</b> {analysis_id} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Model:</b> {record.get('model_type', 'N/A')} ({record.get('model_status', 'N/A')}) &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Dimensions:</b> {record['width']}x{record['height']} px",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Uploaded Files:</b> Pre: {record.get('pre_filename')} | Post: {record.get('post_filename')} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Georeferenced:</b> {'Yes (EPSG:4326)' if record.get('georeferenced') else 'No (Image-space only)'}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Completed At:</b> {record.get('completed_at', 'N/A')} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Inference Latency:</b> {record.get('inference_time_ms', 'N/A')} ms",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    if record.get("is_smoke_test"):
        story.append(
            Paragraph(
                "<b>NOTICE (SMOKE-TEST WEIGHTS):</b> This assessment was generated using unconverged "
                "smoke-test weights for pipeline verification only. Do not use for operational decisions.",
                warn_style,
            )
        )
        story.append(Spacer(1, 8))

    # 1. Visual Comparison (Pre, Post, Predicted Mask, Overlay)
    story.append(Paragraph("1. Before-and-After Imagery & Damage Segmentation", h2_style))
    img_specs = [
        ("Pre-Disaster", folder / "pre.png"),
        ("Post-Disaster", folder / "post.png"),
        ("Damage Mask", folder / "pred_mask.png"),
        ("Damage Overlay", folder / "overlay_blended.png"),
    ]
    img_cells: list[Any] = []
    cap_cells: list[Any] = []
    for caption, img_p in img_specs:
        if img_p.exists():
            # Downscale large PNGs into crisp JPEG thumbnails so PDFs stay compact (<300 KB)
            with PILImage.open(img_p) as pil_im:
                thumb = pil_im.convert("RGB")
                thumb.thumbnail((480, 480))
                buf = io.BytesIO()
                thumb.save(buf, format="JPEG", quality=85, optimize=True)
                buf.seek(0)
            img_cells.append(RLImage(buf, width=1.65 * inch, height=1.65 * inch))
            cap_cells.append(Paragraph(f"<b>{caption}</b>", body_style))
    if img_cells:
        img_table = Table([img_cells, cap_cells], colWidths=[1.75 * inch] * len(img_cells))
        img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        story.append(img_table)
        story.append(Spacer(1, 8))

    # 2. Damage Statistics Table & Bar Chart
    stats = record.get("statistics") or {}
    counts = stats.get("counts", {})
    pcts = stats.get("percentages", {})
    story.append(Paragraph("2. Building Damage Statistics", h2_style))
    summary_rows = [
        ["Category", "Color Indicator", "Building Count", "Percentage (%)"],
        ["No Damage", "Green", str(counts.get("no-damage", 0)), f"{pcts.get('no-damage', 0.0):.2f}%"],
        ["Minor Damage", "Yellow", str(counts.get("minor-damage", 0)), f"{pcts.get('minor-damage', 0.0):.2f}%"],
        ["Major Damage", "Orange", str(counts.get("major-damage", 0)), f"{pcts.get('major-damage', 0.0):.2f}%"],
        ["Destroyed", "Red", str(counts.get("destroyed", 0)), f"{pcts.get('destroyed', 0.0):.2f}%"],
        [
            "Total / Affected",
            "—",
            f"{stats.get('total_buildings', 0)} ({stats.get('affected_buildings', 0)} affected)",
            f"{stats.get('affected_percentage', 0.0):.2f}% affected",
        ],
    ]
    stat_table = Table(summary_rows, colWidths=[1.7 * inch, 1.3 * inch, 1.9 * inch, 1.7 * inch])
    stat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#f1f5f9")),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(stat_table)
    story.append(Spacer(1, 6))
    story.append(_build_severity_bar_chart(counts))
    story.append(Spacer(1, 6))

    # 3. Manual Inspection Recommendations
    buildings = record.get("buildings") or []
    flagged = [b for b in buildings if b.get("needs_manual_review")]
    story.append(
        Paragraph(
            f"3. Manual Inspection Recommendations ({len(flagged)} of {len(buildings)} buildings flagged)",
            h2_style,
        )
    )
    if flagged:
        flag_rows = [["ID", "Predicted Label", "Mean Conf.", "Entropy", "Review Reason"]]
        for b in flagged[:15]:
            flag_rows.append(
                [
                    str(b["building_id"]),
                    str(b["damage_label"]),
                    f"{b['mean_confidence']:.2f}",
                    f"{b['mean_entropy']:.2f}",
                    str(b.get("review_reason") or "ambiguous"),
                ]
            )
        flag_table = Table(flag_rows, colWidths=[0.5 * inch, 1.3 * inch, 0.9 * inch, 0.8 * inch, 3.1 * inch])
        flag_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(flag_table)
    else:
        story.append(Paragraph("No buildings exceeded manual-review uncertainty thresholds.", body_style))

    # 4. Limitations & Scope Disclaimer
    story.append(Paragraph("4. Important Limitations & Scope", h2_style))
    story.append(
        Paragraph(
            "1. DisasterEye evaluates <b>visible structural building damage</b> from overhead optical imagery only. "
            "It does <b>not</b> detect trapped people, survivors, casualties, or human life status.<br/>"
            "2. Softmax confidence and predictive entropy values are uncalibrated uncertainty indicators, not calibrated probabilities.<br/>"
            "3. Grad-CAM visualizations (when enabled) highlight image feature sensitivity and do not guarantee prediction correctness.<br/>"
            "4. Cloud cover, heavy shadows, oblique viewing angles, and non-registered uploads can degrade segmentation accuracy.",
            body_style,
        )
    )

    doc.build(story)
    return out_pdf
