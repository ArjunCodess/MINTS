"""Compile the manuscript PDFs (extended paper, supplement, workshop paper) and, optionally, the blinded copies.

Everything is built in the ignored scratch directory ``submission/build/pdfs`` so that no auxiliary file lands in
``paper/``; the finished PDFs are copied to ``paper/main.pdf``, ``paper/supplement.pdf`` and ``paper/workshop.pdf``.
The workshop paper uses a neutral article-class layout; swap in the target workshop's style file when one is chosen.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_blind

ROOT = build_blind.ROOT
PAPER = build_blind.PAPER
SCRATCH = ROOT / "submission" / "build" / "pdfs"
TARGETS = ("main", "supplement", "workshop")


def page_count(pdf: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", choices=[*TARGETS, "blind"], help="default: all")
    args = parser.parse_args()
    wanted = args.targets or [*TARGETS, "blind"]
    for name in TARGETS:
        if name in wanted:
            pdf = build_blind.compile_pdf(PAPER / (name + ".tex"), SCRATCH / name)
            shutil.copyfile(pdf, PAPER / (name + ".pdf"))
            print(f"paper/{name}.pdf: {page_count(PAPER / (name + '.pdf'))} pages")
    if "blind" in wanted:
        written = build_blind.build()
        build_blind.compile_blind(written)
        for name in written:
            print(f"paper/blind/{name}.pdf: {page_count(build_blind.OUT / (name + '.pdf'))} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
