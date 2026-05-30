from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                  Table, TableStyle, Image, HRFlowable,
                                  PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
import io, base64, datetime

# Color palette matching Augury theme (printed on white paper)
BLUE   = colors.HexColor('#3b82f6')
GREEN  = colors.HexColor('#10b981')
RED    = colors.HexColor('#ef4444')
DARK   = colors.HexColor('#0f172a')
GRAY   = colors.HexColor('#94a3b8')
LIGHT  = colors.HexColor('#f1f5f9')
WHITE  = colors.white

# Reusable styles
_sub_style  = ParagraphStyle('Sub', fontSize=10, textColor=GRAY,
                              spaceAfter=2, alignment=TA_LEFT)
_body_style = ParagraphStyle('Body', fontSize=10, textColor=DARK,
                              spaceAfter=6, leading=14)


def _section_header(title):
    """Create a styled section header with a left blue border."""
    t = Table([[title]], colWidths=[17*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), colors.HexColor('#eff6ff')),
        ('TEXTCOLOR',     (0,0), (-1,-1), BLUE),
        ('FONTNAME',      (0,0), (-1,-1), 'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 11),
        ('TOPPADDING',    (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING',   (0,0), (-1,-1), 10),
        ('LINEBEFORE',    (0,0), (0,-1), 4, BLUE),
    ]))
    return t


def _add_footer(canvas, doc):
    """Draw page footer on every page."""
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(GRAY)
    canvas.drawCentredString(
        A4[0]/2, 1.2*cm,
        f"Augury ML Analyst  |  Automated Machine Learning Report  |  Page {doc.page}"
    )
    canvas.restoreState()


def generate_report(report_data: dict) -> bytes:
    """
    Generate a PDF report and return it as bytes.

    report_data must contain:
      - dataset_name, n_rows, n_cols, task_type, target_column
      - best_model, best_score, score_label ('R²' or 'Accuracy')
      - all_scores: dict {model_name: score_or_'Skipped'}
      - prediction_input: dict {feature: value} or None
      - prediction_result: str or None
      - prediction_unit: str or None
      - graphs: list of base64 PNG strings (can be empty list)
      - model_explanation: str
      - timestamp: str
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    elements = []
    score_label = report_data.get('score_label', 'Score')

    # ── Header Banner ────────────────────────────────────────────────────
    header_data = [['AUGURY ML ANALYST']]
    header_table = Table(header_data, colWidths=[17*cm])
    header_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (-1,-1), BLUE),
        ('TEXTCOLOR',     (0,0), (-1,-1), WHITE),
        ('FONTNAME',      (0,0), (-1,-1), 'Helvetica-Bold'),
        ('FONTSIZE',      (0,0), (-1,-1), 18),
        ('TOPPADDING',    (0,0), (-1,-1), 14),
        ('BOTTOMPADDING', (0,0), (-1,-1), 14),
        ('LEFTPADDING',   (0,0), (-1,-1), 16),
    ]))
    elements.append(header_table)
    elements.append(Spacer(1, 0.3*cm))

    elements.append(Paragraph("Automated Machine Learning Analysis Report", _sub_style))
    elements.append(Paragraph(f"Generated: {report_data['timestamp']}", _sub_style))
    elements.append(Spacer(1, 0.3*cm))

    # ── Quick Metadata Strip ────────────────────────────────────────────
    meta_data = [
        ['Dataset',    report_data['dataset_name']],
        ['Task Type',  report_data['task_type']],
        ['Best Model', report_data['best_model']],
        [score_label,  f"{report_data['best_score']:.4f}"],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 13*cm])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND',    (0,0), (0,-1), colors.HexColor('#eff6ff')),
        ('BACKGROUND',    (1,0), (1,-1), colors.HexColor('#f8fafc')),
        ('TEXTCOLOR',     (0,0), (0,-1), BLUE),
        ('TEXTCOLOR',     (1,0), (1,-1), DARK),
        ('FONTNAME',      (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTNAME',      (1,0), (1,-1), 'Helvetica'),
        ('FONTSIZE',      (0,0), (-1,-1), 9),
        ('TOPPADDING',    (0,0), (-1,-1), 7),
        ('BOTTOMPADDING', (0,0), (-1,-1), 7),
        ('LEFTPADDING',   (0,0), (-1,-1), 10),
        ('RIGHTPADDING',  (0,0), (-1,-1), 10),
        ('BOX',           (0,0), (-1,-1), 0.5, GRAY),
        ('INNERGRID',     (0,0), (-1,-1), 0.5, GRAY),
        ('ROWBACKGROUNDS',(0,0), (-1,-1),
         [colors.HexColor('#f8fafc'), colors.white,
          colors.HexColor('#f8fafc'), colors.white]),
    ]))
    elements.append(meta_table)
    elements.append(Spacer(1, 0.4*cm))

    # ── Dataset Summary ──────────────────────────────────────────────────
    elements.append(_section_header("Dataset Summary"))
    elements.append(Spacer(1, 0.2*cm))

    summary_data = [
        ['Field', 'Value'],
        ['Dataset',       report_data['dataset_name']],
        ['Rows',          str(report_data['n_rows'])],
        ['Columns',       str(report_data['n_cols'])],
        ['Task Type',     report_data['task_type']],
        ['Target Column', report_data['target_column']],
    ]
    summary_table = Table(summary_data, colWidths=[5*cm, 11*cm])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0), BLUE),
        ('TEXTCOLOR',   (0,0), (-1,0), WHITE),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 9),
        ('BACKGROUND',  (0,1), (-1,-1), LIGHT),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [WHITE, LIGHT]),
        ('GRID',        (0,0), (-1,-1), 0.5, GRAY),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING',(0,0), (-1,-1), 8),
        ('TOPPADDING',  (0,0), (-1,-1), 5),
        ('BOTTOMPADDING',(0,0),(-1,-1), 5),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 0.4*cm))

    # ── Model Comparison ────────────────────────────────────────────────
    elements.append(_section_header("Model Comparison"))
    elements.append(Spacer(1, 0.2*cm))

    score_rows = [['Model', score_label, 'Status']]
    for model, score in report_data['all_scores'].items():
        is_best = (model == report_data['best_model'])
        status = 'BEST' if is_best else ('Skipped' if score == 'Skipped' else '')
        score_str = str(score) if score == 'Skipped' else f"{score:.4f}"
        score_rows.append([model, score_str, status])

    score_table = Table(score_rows, colWidths=[7*cm, 4*cm, 5*cm])
    # Find best model row index
    best_idx = next((i+1 for i, (m,s,st) in enumerate(score_rows[1:])
                     if st == 'BEST'), None)
    ts = [
        ('BACKGROUND',  (0,0), (-1,0), BLUE),
        ('TEXTCOLOR',   (0,0), (-1,0), WHITE),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 9),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [WHITE, LIGHT]),
        ('GRID',        (0,0), (-1,-1), 0.5, GRAY),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING',  (0,0), (-1,-1), 5),
        ('BOTTOMPADDING',(0,0),(-1,-1), 5),
    ]
    if best_idx:
        ts += [
            ('BACKGROUND', (0, best_idx), (-1, best_idx), BLUE),
            ('TEXTCOLOR',  (0, best_idx), (-1, best_idx), WHITE),
            ('FONTNAME',   (0, best_idx), (-1, best_idx), 'Helvetica-Bold'),
        ]
    score_table.setStyle(TableStyle(ts))
    elements.append(score_table)
    elements.append(Spacer(1, 0.4*cm))

    # ── Best Model Explanation ───────────────────────────────────────────
    elements.append(_section_header("Best Model"))
    elements.append(Spacer(1, 0.2*cm))

    elements.append(Paragraph(
        f"<b>{report_data['best_model']}</b> — "
        f"{score_label}: {report_data['best_score']:.4f}",
        _body_style
    ))
    elements.append(Paragraph(report_data['model_explanation'], _body_style))

    # ── Prediction Result (if available) ────────────────────────────────
    if report_data.get('prediction_result'):
        elements.append(_section_header("Prediction"))
        elements.append(Spacer(1, 0.2*cm))

        if report_data.get('prediction_input'):
            input_lines = ', '.join(
                f"{k} = {v}" for k, v in report_data['prediction_input'].items()
            )
            elements.append(Paragraph(f"Input: {input_lines}", _body_style))

        unit = report_data.get('prediction_unit', '')
        pred_data = [[
            f"Predicted {report_data['target_column']}",
            f"{report_data['prediction_result']} {unit}".strip()
        ]]
        pred_table = Table(pred_data, colWidths=[9*cm, 8*cm])
        pred_table.setStyle(TableStyle([
            ('BACKGROUND',    (0,0), (-1,-1), colors.HexColor('#f0fdf4')),
            ('TEXTCOLOR',     (0,0), (0,-1), DARK),
            ('TEXTCOLOR',     (1,0), (1,-1), GREEN),
            ('FONTNAME',      (0,0), (-1,-1), 'Helvetica-Bold'),
            ('FONTSIZE',      (0,0), (-1,-1), 13),
            ('TOPPADDING',    (0,0), (-1,-1), 14),
            ('BOTTOMPADDING', (0,0), (-1,-1), 14),
            ('LEFTPADDING',   (0,0), (-1,-1), 12),
            ('BOX',           (0,0), (-1,-1), 1.5, GREEN),
        ]))
        elements.append(pred_table)

    # ── Graphs ───────────────────────────────────────────────────────────
    if report_data.get('graphs'):
        elements.append(PageBreak())
        elements.append(_section_header("Visualizations"))
        elements.append(Spacer(1, 0.3*cm))

        caption_style = ParagraphStyle('Caption', fontSize=9, textColor=GRAY,
                                        alignment=TA_CENTER, spaceAfter=10)

        for i, b64_str in enumerate(report_data['graphs']):
            try:
                img_data = base64.b64decode(b64_str)
                img_buffer = io.BytesIO(img_data)
                img = Image(img_buffer, width=14*cm, height=8*cm,
                            kind='proportional')
                elements.append(img)
                elements.append(Paragraph(
                    f'Visualization {i+1}',
                    caption_style
                ))
            except Exception:
                elements.append(Paragraph(f"[Graph {i+1} could not be rendered]",
                                           _body_style))

    # ── Footer (inline spacer — actual footer drawn by canvas function) ─
    elements.append(Spacer(1, 1*cm))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=GRAY))

    doc.build(elements, onFirstPage=_add_footer, onLaterPages=_add_footer)
    return buffer.getvalue()
