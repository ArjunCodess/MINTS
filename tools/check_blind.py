"""Leak check for the double-blind copies in ``paper/blind/``.

Scans the blinded LaTeX sources and, when the PDFs exist, their extracted text and metadata for strings that
identify the author, the affiliation, the repository, the project dataset DOI or the AI tools behind the work.
The forbidden strings are the owner's names (``git config user.name`` and the authors of ``CITATION.cff``),
every e-mail address, the repository path, the project's Zenodo DOI, an ORCID, the affiliation, the project name
MINTS (the blinded copies say "the audit"; the name is also the repository name) and the names of AI systems.
``GPT-2`` and the word GPT in a cited title are allowed: they name a model in the related-work text, not a tool used
for this work; versioned GPT names (GPT-3 and later) are not.

It also checks that each blinded source is exactly what ``tools/build_blind.py`` produces from the current public
source, so a stale blinded copy fails. PDF text needs ``pdftotext`` and metadata ``pdfinfo`` (Poppler); where
they are missing the PDF text check is reported as skipped, and ``--strict`` turns that into a failure.

Run: ``python tools/check_blind.py [--strict]``. Exit status 0 means no leak was found.
"""
import argparse
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_blind

ROOT = build_blind.ROOT
BLIND = build_blind.OUT
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+")
FIXED = [
    ("github.com/ArjunCodess", r"github\.com/ArjunCodess"),
    ("ArjunCodess", r"ArjunCodess"),
    ("project Zenodo DOI", r"zenodo\.23267982"),
    ("ORCID", r"orcid"),
    ("affiliation (city)", r"Lucknow"),
    ("affiliation (school)", r"Montessori"),
    ("affiliation (status)", r"Independent Researcher"),
    ("project name MINTS", r"\bMINTS\b"),
    ("repository command name", r"mints-benchmark|mints_benchmark"),
    ("AI tool name", r"Claude|Anthropic|Codex|OpenAI|ChatGPT|Gemini|Copilot|Astra|\bGPT-(?!2\b)\d"),
    ("time zone of the author", r"\+05:30"),
]


def owner_names() -> list[str]:
    """Name tokens from git and CITATION.cff, at least four letters (so initials and particles are ignored)."""
    names: set[str] = set()
    try:
        full = subprocess.run(["git", "config", "user.name"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
        if full:
            names.add(full)
    except OSError:
        pass
    cff = ROOT / "CITATION.cff"
    if cff.is_file():
        text = cff.read_text(encoding="utf-8")
        families = re.findall(r'family-names:\s*"([^"]+)"', text)
        givens = re.findall(r'given-names:\s*"([^"]+)"', text)
        names.update(families + givens)
        names.update(f"{g} {f}" for g, f in zip(givens, families))
    tokens: set[str] = set(names)
    for name in names:
        tokens.update(token for token in re.split(r"[\s,.-]+", name) if len(token) >= 4)
    return sorted(tokens)


def owner_emails() -> list[str]:
    emails: set[str] = set()
    try:
        value = subprocess.run(["git", "config", "user.email"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
        if value:
            emails.add(value)
    except OSError:
        pass
    cff = ROOT / "CITATION.cff"
    if cff.is_file():
        emails.update(EMAIL.findall(cff.read_text(encoding="utf-8")))
    return sorted(emails)


def patterns() -> list[tuple[str, re.Pattern[str]]]:
    found = [(label, re.compile(pattern, re.IGNORECASE if label in ("ORCID", "affiliation (status)") else 0)) for label, pattern in FIXED]
    found += [(f"owner name '{name}'", re.compile(re.escape(name), re.IGNORECASE)) for name in owner_names()]
    found += [(f"owner e-mail '{email}'", re.compile(re.escape(email), re.IGNORECASE)) for email in owner_emails()]
    found.append(("any e-mail address", EMAIL))
    return found


def scan(label: str, text: str, rules: list[tuple[str, re.Pattern[str]]]) -> list[str]:
    problems = []
    for rule, pattern in rules:
        for match in pattern.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            problems.append(f"{label}:{line}: {rule}: '{match.group(0)}'")
    return problems


def pdf_streams_text(data: bytes) -> str:
    """Printable text of every decodable Flate stream plus the raw bytes, to see metadata in object streams."""
    chunks = [data.decode("latin-1")]
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.DOTALL):
        try:
            chunks.append(zlib.decompress(match.group(1)).decode("latin-1"))
        except zlib.error:
            continue
    return "\n".join(chunks)


def check_pdf(pdf: Path, rules: list[tuple[str, re.Pattern[str]]], strict: bool) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    notes: list[str] = []
    problems += scan(pdf.name + " (raw and decoded streams)", pdf_streams_text(pdf.read_bytes()), [r for r in rules if r[1] is not EMAIL])
    if shutil.which("pdfinfo"):
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=False).stdout
        problems += scan(pdf.name + " (pdfinfo)", info, rules)
        for field in ("Author", "Title", "Subject", "Keywords", "Creator", "Producer"):
            found = re.search(rf"^{field}:[ \t]*(.*)$", info, re.MULTILINE)
            if field == "Author" and found and found.group(1).strip():
                problems.append(f"{pdf.name}: PDF Author field is not empty: '{found.group(1).strip()}'")
    else:
        notes.append(f"{pdf.name}: pdfinfo not found; metadata check by raw scan only")
    if shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=False, encoding="utf-8", errors="replace").stdout
        problems += scan(pdf.name + " (text)", text, rules)
    elif strict:
        problems.append(f"{pdf.name}: pdftotext not found (--strict)")
    else:
        notes.append(f"{pdf.name}: SKIPPED the extracted-text check (pdftotext not found)")
    return problems, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strict", action="store_true", help="fail if pdftotext is unavailable")
    args = parser.parse_args()
    rules = patterns()
    problems: list[str] = []
    notes: list[str] = []
    for name, source in build_blind.SOURCES.items():
        tex = BLIND / (name + ".tex")
        if not tex.is_file():
            problems.append(f"missing blinded source {tex.relative_to(ROOT).as_posix()}")
            continue
        text = tex.read_text(encoding="utf-8")
        problems += scan(tex.name, text, rules)
        expected = build_blind.blind_text((build_blind.PAPER / source).read_text(encoding="utf-8"))
        if text != expected:
            problems.append(f"{tex.name} is stale: rerun python tools/build_blind.py")
        if "% public:" in text:
            problems.append(f"{tex.name} still contains a public block marker")
        pdf = BLIND / (name + ".pdf")
        if pdf.is_file():
            pdf_problems, pdf_notes = check_pdf(pdf, rules, args.strict)
            problems += pdf_problems
            notes += pdf_notes
        else:
            problems.append(f"missing blinded PDF {pdf.relative_to(ROOT).as_posix()}")
    for note in notes:
        print("note:", note)
    if problems:
        print("BLIND CHECK FAILED")
        for problem in problems:
            print("  ", problem)
        return 1
    print(f"blind check ok: {len(build_blind.SOURCES)} sources and PDFs, {len(rules)} forbidden patterns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
