"""Dump a PDF to text with page markers, for source harvesting."""
from __future__ import annotations

import sys
from pathlib import Path

from pypdf import PdfReader


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: pdf_text.py <file.pdf>", file=sys.stderr)
        return 2
    reader = PdfReader(sys.argv[1])
    for n, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # a broken page must not kill the dump
            text = f"<<extract error: {exc}>>"
        print(f"\f=== page {n} ===")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
