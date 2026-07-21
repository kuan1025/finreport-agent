from typing import Optional

import pymupdf
from dataclasses import dataclass
import re

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Matches 10-K section headers like "Item 7." / "Item 7A." at line start
SECTION_RE = re.compile(r"^Item\s+(\d+[A-C]?)\.", re.MULTILINE | re.IGNORECASE)


@dataclass
class ParsedChunk:
    page: int  # physical page number (for evidence citation)
    content: str
    section: Optional[str] = None
    is_table: bool = False


def _clean(text: str) -> str:
    """Normalize whitespace artifacts from PDF extraction"""
    return (text.replace("\xa0", " ")
            .replace("\x00", ""))


def _detect_section(text: str) -> Optional[str]:
    """Return the last section header found on this page, if any."""
    matches = SECTION_RE.findall(text)
    if matches:
        return f"Item {matches[-1].upper()}"
    return None


def _table_to_markdown(table) -> str:
    """Convert a table into a markdown table string"""
    rows = table.extract()
    lines = []
    for row_idx, row in enumerate(rows):
        cells = [(c or "").strip().replace("\n", " ") for c in row]
        lines.append("| " + " | ".join(cells) + " |")
        if row_idx == 0:
            lines.append("|" + "---|" * len(cells))
    return "\n".join(lines)


def split_text(text: str, page: int, section: Optional[str]) -> list[ParsedChunk]:
    chunks: list[ParsedChunk] = []
    start = 0
    while start < len(text):
        piece = text[start:start + CHUNK_SIZE].strip()
        if piece:
            chunks.append(ParsedChunk(page=page, content=piece, section=section))
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def parse_pdf(path: str) -> list[ParsedChunk]:
    doc = pymupdf.open(path)
    all_chunks: list[ParsedChunk] = []
    current_section: Optional[str] = None

    for i, page in enumerate(doc):
        page_no = i + 1
        text = _clean(page.get_text())
        found = _detect_section(text)
        if found:
            current_section = found
        all_chunks.extend(split_text(text, page=page_no, section=current_section))

        for table in page.find_tables():
            md = _table_to_markdown(table)
            if md.count("|") > 6:  # skip degenerate 1-2 cell "tables"
                all_chunks.append(
                    ParsedChunk(page=page_no, content=md,
                                section=current_section, is_table=True)
                )
    doc.close()
    return all_chunks


if __name__ == "__main__":
    result = parse_pdf("data/APPLE_2022_10K.pdf")
    tables = [c for c in result if c.is_table]
    print(f"total chunks: {len(result)}  (tables: {len(tables)})")
    sections = {c.section for c in result}
    print(f"sections found: {sorted(s for s in sections if s)}")
    print("--- No.18 table sample ---")
    print(tables[18].content)
