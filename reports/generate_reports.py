"""Generate submission-ready PDF reports from repository Markdown sources."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_ROOT / "reports"
FINAL_DIR = REPORTS_DIR / "final"
PAGE_WIDTH, PAGE_HEIGHT = A4
CONTENT_WIDTH = PAGE_WIDTH - 28 * mm
INK = colors.HexColor("#1F2937")
BLUE = colors.HexColor("#2F5D8A")
GOLD = colors.HexColor("#C28E2C")
LIGHT_BLUE = colors.HexColor("#EAF1F7")
LIGHT_GREY = colors.HexColor("#E5E7EB")
MID_GREY = colors.HexColor("#6B7280")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=22,
            textColor=BLUE,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=12,
            textColor=INK,
            spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "Heading2Compact",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=14,
            textColor=BLUE,
            spaceBefore=6,
            spaceAfter=4,
        ),
        "h3": ParagraphStyle(
            "Heading3Compact",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=11,
            textColor=INK,
            spaceBefore=5,
            spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "BodyCompact",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=10.4,
            textColor=INK,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "BulletCompact",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            leftIndent=10,
            firstLineIndent=-6,
            textColor=INK,
            spaceAfter=2,
        ),
        "note": ParagraphStyle(
            "ReviewNote",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            leftIndent=8,
            rightIndent=8,
            borderColor=GOLD,
            borderWidth=0.8,
            borderPadding=5,
            backColor=colors.HexColor("#FFF8E8"),
            textColor=INK,
            spaceAfter=6,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=6.8,
            leading=8,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=6.6,
            leading=8,
            textColor=INK,
            alignment=TA_LEFT,
        ),
    }


def _inline_markup(text: str) -> str:
    escaped = html.escape(text.strip())
    escaped = re.sub(
        r"\[(.+?)\]\((https?://[^)]+)\)",
        r'<a href="\2" color="#2F5D8A">\1</a>',
        escaped,
    )
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', escaped)
    return escaped


def _table_flowable(rows: list[list[str]], styles: dict[str, ParagraphStyle]) -> Table:
    column_count = len(rows[0])
    weights = []
    for column in range(column_count):
        longest = max(len(row[column]) for row in rows)
        weights.append(min(max(longest, 16), 42))
    total_weight = sum(weights)
    widths = [CONTENT_WIDTH * weight / total_weight for weight in weights]
    formatted = []
    for row_number, row in enumerate(rows):
        style = styles["table_header"] if row_number == 0 else styles["table_cell"]
        formatted.append([Paragraph(_inline_markup(cell), style) for cell in row])
    table = Table(formatted, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("GRID", (0, 0), (-1, -1), 0.35, LIGHT_GREY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BLUE]),
            ]
        )
    )
    return table


def _image_flowable(markdown_path: Path, image_reference: str) -> Image:
    image_path = (markdown_path.parent / image_reference).resolve()
    with PILImage.open(image_path) as source:
        width, height = source.size
    display_width = min(CONTENT_WIDTH, 160 * mm)
    display_height = display_width * height / width
    if display_height > 85 * mm:
        display_height = 85 * mm
        display_width = display_height * width / height
    return Image(str(image_path), width=display_width, height=display_height, hAlign="CENTER")


def markdown_story(markdown_path: Path) -> list[object]:
    styles = _styles()
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    story: list[object] = []
    index = 0
    title_seen = False
    while index < len(lines):
        raw = lines[index].rstrip()
        stripped = raw.strip()
        if not stripped:
            index += 1
            continue
        if stripped == "<!-- PAGEBREAK -->":
            story.append(PageBreak())
            index += 1
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image_match:
            story.append(Spacer(1, 2))
            story.append(_image_flowable(markdown_path, image_match.group(2)))
            story.append(Spacer(1, 3))
            index += 1
            continue
        if stripped.startswith("# "):
            story.append(Paragraph(_inline_markup(stripped[2:]), styles["title"]))
            title_seen = True
            index += 1
            continue
        if stripped.startswith("## "):
            story.append(Paragraph(_inline_markup(stripped[3:]), styles["h2"]))
            index += 1
            continue
        if stripped.startswith("### "):
            story.append(Paragraph(_inline_markup(stripped[4:]), styles["h3"]))
            index += 1
            continue
        if stripped.startswith("> "):
            story.append(Paragraph(_inline_markup(stripped[2:]), styles["note"]))
            index += 1
            continue
        if stripped.startswith("- "):
            story.append(
                Paragraph("- " + _inline_markup(stripped[2:]), styles["bullet"])
            )
            index += 1
            continue
        if stripped.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = [
                [cell.strip() for cell in line.strip("|").split("|")]
                for line in table_lines
            ]
            rows = [
                row
                for row in rows
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in row)
            ]
            story.append(_table_flowable(rows, styles))
            story.append(Spacer(1, 4))
            continue
        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if (
                not candidate
                or candidate.startswith(("#", "- ", "> ", "|", "![", "<!--"))
            ):
                break
            paragraph_lines.append(candidate)
            index += 1
        style = styles["subtitle"] if title_seen and len(story) == 1 else styles["body"]
        story.append(Paragraph(_inline_markup(" ".join(paragraph_lines)), style))
    return story


def _page_frame(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LIGHT_GREY)
    canvas.setLineWidth(0.5)
    canvas.line(14 * mm, 13 * mm, PAGE_WIDTH - 14 * mm, 13 * mm)
    canvas.setFont("Helvetica", 6.8)
    canvas.setFillColor(MID_GREY)
    canvas.drawString(14 * mm, 8.5 * mm, "TEAM SOLACE | SUBMISSION-READY")
    canvas.drawRightString(
        PAGE_WIDTH - 14 * mm,
        8.5 * mm,
        f"Team Solace | Page {document.page}",
    )
    canvas.restoreState()


def _hcp_page_frame(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(LIGHT_GREY)
    canvas.setLineWidth(0.5)
    canvas.line(14 * mm, 13 * mm, PAGE_WIDTH - 14 * mm, 13 * mm)
    canvas.setFont("Helvetica", 6.8)
    canvas.setFillColor(MID_GREY)
    canvas.drawString(14 * mm, 8.5 * mm, "TEAM SOLACE | EXPLORATORY ASSOCIATION")
    canvas.drawRightString(
        PAGE_WIDTH - 14 * mm,
        8.5 * mm,
        f"Botswana HCP linkage | Page {document.page}",
    )
    canvas.restoreState()


def render_markdown_pdf(
    markdown_path: Path,
    pdf_path: Path,
    document_title: str = "Team Solace Analytical Report",
    page_frame=_page_frame,
) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=18 * mm,
        title=document_title,
        author="Team Solace",
        subject="Botswana monthly food-price inflation forecasting prototype",
    )
    document.build(
        markdown_story(markdown_path),
        onFirstPage=page_frame,
        onLaterPages=page_frame,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        choices=["feature-engineering", "model-comparison", "hcp"],
        default="feature-engineering",
    )
    args = parser.parse_args()
    if args.report == "feature-engineering":
        markdown_path = REPORTS_DIR / "feature_engineering_report.md"
        pdf_path = FINAL_DIR / "feature_engineering_report.pdf"
        document_title = "Team Solace Feature Engineering Report"
        render_markdown_pdf(markdown_path, pdf_path, document_title)
        print(f"Generated {pdf_path.relative_to(REPO_ROOT)}")
    elif args.report == "model-comparison":
        markdown_path = REPORTS_DIR / "model_comparison_report.md"
        pdf_path = FINAL_DIR / "model_comparison_report.pdf"
        document_title = "Team Solace Final Model Comparison"
        render_markdown_pdf(markdown_path, pdf_path, document_title)
        print(f"Generated {pdf_path.relative_to(REPO_ROOT)}")
    elif args.report == "hcp":
        markdown_path = REPORTS_DIR / "hcp_linkage_memo.md"
        pdf_path = FINAL_DIR / "hcp_linkage_memo.pdf"
        document_title = "Team Solace Botswana HCP Linkage Memo"
        render_markdown_pdf(
            markdown_path,
            pdf_path,
            document_title,
            page_frame=_hcp_page_frame,
        )
        print(f"Generated {pdf_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
