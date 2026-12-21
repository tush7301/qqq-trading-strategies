"""Assemble report/sections/*.md into one HTML page and print it to PDF.

    python scripts/build_report.py              # -> report/QQQ_Trading_Strategies_Report.{html,pdf}
    python scripts/build_report.py --html-only  # skip the PDF step

Requires the `markdown` package (in the dev extras) and Google Chrome or Chromium
for the PDF (headless "print to PDF"; no LaTeX needed).
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
SECTIONS = [
    "01_introduction.md", "02_data.md", "03_backtesting.md",
    "04_1_moving_average.md", "04_2_neural_network.md", "04_3_mean_reversion.md",
    "04_4_momentum.md", "04_5_ml_classifier.md", "04_6_ensemble.md",
    "05_results.md", "06_conclusions.md", "07_appendix.md",
]
OUT_STEM = "QQQ_Trading_Strategies_Report"

TITLE = "Development and Back-testing of Trading Strategies on QQQ"
SUBTITLE = "Invesco QQQ Trust (Nasdaq-100)"
COURSE = "Finance and Structuring for Data Science, Final Project"
TEAM = ["Tushar Mittal", "Akshat Bhandari", "Aisha Ahmad", "Prathamesh Patwardhan", "Aneesh Pamula"]
REPO = "https://github.com/tush7301/qqq-trading-strategies"

CSS = """
@page { size: Letter; margin: 2cm 1.8cm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.45;
       color: #1a1a1a; max-width: 17.5cm; margin: 0 auto; }
h1 { font-size: 22pt; margin: 0 0 6pt; }
h2 { font-size: 15pt; margin-top: 0; padding-bottom: 4pt; border-bottom: 1.5px solid #333;
     break-before: page; }
h3 { font-size: 11.5pt; margin: 16pt 0 6pt; break-after: avoid; }
p:has(+ table), p:has(+ ul), p:has(+ ol) { break-after: avoid; }
p, li { text-align: justify; hyphens: auto; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt; font-family: Helvetica, Arial,
        sans-serif; font-size: 7.6pt; line-height: 1.25; break-inside: avoid; }
th, td { border: 0.6px solid #bbb; padding: 3pt 4pt; vertical-align: top; }
th { background: #eef0f3; text-align: left; }
tr:nth-child(even) td { background: #fafafa; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.5pt; background: #f2f2f2;
       padding: 0 2px; border-radius: 2px; }
pre { background: #f5f5f5; padding: 8pt; font-size: 8pt; border-radius: 3px; break-inside: avoid;
      white-space: pre-wrap; }
pre code { background: none; padding: 0; }
img { display: block; max-width: 100%; max-height: 10cm; margin: 10pt auto 4pt; }
figure { margin: 0 0 10pt; break-inside: avoid; }
figcaption { font-family: Helvetica, Arial, sans-serif; font-size: 8.5pt; text-align: center;
             color: #333; }
.cover { height: 21cm; display: flex; flex-direction: column; justify-content: center; }
.cover .sub { font-size: 13pt; color: #444; margin-bottom: 28pt; }
.cover .meta { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.7; }
.toc { break-before: page; }
.toc h2 { break-before: avoid; }
.toc ol { font-size: 10.5pt; line-height: 1.8; }
"""


LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")


def github_to_python_markdown(text: str) -> str:
    """The sections use GitHub-flavoured list syntax (a list may follow a line of text
    directly; nested items are indented 2-3 spaces). Python-Markdown needs a blank line
    before a list and 4-space indents, so adapt the text without touching code blocks."""
    out, in_code, prev = [], False, ""
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        if not in_code:
            n = len(line) - len(line.lstrip(" "))
            if line.strip() and n in (2, 3):
                line = " " * 4 + line.lstrip(" ")
            elif line.strip() and n in (5, 6, 7):
                line = " " * 8 + line.lstrip(" ")
            if LIST_ITEM.match(line) and prev.strip() and not LIST_ITEM.match(prev) \
                    and not prev.startswith("    "):
                out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def section_html(text: str) -> str:
    # images and links in sections are written relative to report/sections/
    text = re.sub(r"\]\(\.\./\.\./", "](../", text)
    text = github_to_python_markdown(text)
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    # an image on its own line becomes a figure, with its alt text as the visible caption
    return re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
                  r'<figure><img alt="\1" src="\2"><figcaption>\1</figcaption></figure>', html)


def toc(texts: list[str]) -> str:
    items = []
    for t in texts:
        for line in t.splitlines():
            if line.startswith("## "):
                items.append(f"<li>{line[3:].strip()}</li>")
    return "<div class='toc'><h2>Contents</h2><ol style='list-style:none;padding-left:0'>" + \
        "".join(items) + "</ol></div>"


def build_html() -> Path:
    texts = [(REPORT / "sections" / s).read_text(encoding="utf-8") for s in SECTIONS]
    cover = (
        f"<div class='cover'><h1>{TITLE}</h1><div class='sub'>{SUBTITLE}</div>"
        f"<div class='meta'><b>{COURSE}</b><br>Team: {', '.join(TEAM)}<br>"
        f"{date.today():%B %Y}<br><br>Data and code: <a href='{REPO}'>{REPO}</a></div></div>"
    )
    body = cover + toc(texts) + "".join(section_html(t) for t in texts)
    html = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{TITLE}</title>"
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    out = REPORT / f"{OUT_STEM}.html"
    out.write_text(html, encoding="utf-8")
    return out


def find_chrome() -> str | None:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
    ]
    return next((c for c in candidates if c and Path(c).exists()), None)


def build_pdf(html: Path) -> Path:
    chrome = find_chrome()
    if chrome is None:
        sys.exit("Chrome/Chromium not found; open the HTML and use Print -> Save as PDF instead.")
    pdf = html.with_suffix(".pdf")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True, timeout=180)
    return pdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true")
    args = ap.parse_args()
    h = build_html()
    print(f"wrote {h}")
    if not args.html_only:
        print(f"wrote {build_pdf(h)}")
