"""Build the double-blind copies of the extended paper, the workshop paper and the supplement.

The unblinded sources (paper/main.tex, paper/workshop.tex, paper/supplement.tex) mark identity-bearing text with
line markers::

    % public:begin
    ...text only the public copy has...
    % public:end
    %BLIND% ...text only the blinded copy has...

Blinding drops every public block, uncomments the ``%BLIND%`` lines and then applies the few explicit substitutions
in ``RULES`` (repository and dataset links, time-zone offsets and the AI-use declaration). The blinded sources are
written to ``paper/blind/*.tex`` and must be compiled from ``paper/`` (they use the same relative paths), for example
``latexmk -pdf blind/workshop_blind.tex``. ``--compile`` instead compiles them in a scratch mirror of ``paper/`` whose
figure PDFs have the project name scrubbed from their metadata, and copies the PDFs to ``paper/blind/``.

Decision on the project name: the blinded copies do not use the method name MINTS (title, text and metadata say
"the audit"), because the name is also the repository name and a search for it would lead to the author.
``tools/check_blind.py`` verifies the result.
"""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "blind"
BUILD = ROOT / "submission" / "build" / "blind"
SOURCES = {"extended_blind": "main.tex", "workshop_blind": "workshop.tex", "supplement_blind": "supplement.tex"}

PUBLIC_BLOCK = re.compile(r"^% public:begin\n.*?^% public:end\n", re.DOTALL | re.MULTILINE)
BLIND_LINE = re.compile(r"^%BLIND% ?", re.MULTILINE)
# (pattern, replacement, description). Each rule must match somewhere in at least one source.
RULES = [
    (r" \+05:30", "", "time-zone offset of commit times"),
    (r"\s*\(\\texttt\{mints-benchmark\}\)", "", "benchmark command name (parenthetical); the command is named after the repository"),
    (r", \\texttt\{mints-benchmark\},", "", "benchmark command name (appositive)"),
    (r"The Round 3 plan was drafted by an AI model \(GPT-6\.3 Astra\) and the design, code, runs, reviews and this integration were produced by Claude AI agents acting for the author\.",
     "AI-assisted tooling was used for the Round 3 plan, design, code, runs, reviews and this integration.", "AI-use sentence of the supplement"),
    (r"are available at \\url\{https://github\.com/ArjunCodess/MINTS\}", "are available in an anonymous repository provided to reviewers", "repository link"),
    (r"publicly archived at \\url\{https://doi\.org/10\.5281/zenodo\.23267982\}", "archived in an anonymous deposit provided to reviewers", "dataset DOI"),
    (r"Arjun Vijay Prakash is the sole author and has reviewed and approved this manuscript\. The author received no funding for this work and declares no competing interests\. (This study analyzes previously available computational and genomic resources; it reports no new participant recruitment or biological sample collection\.) AI use:[^\n]*",
     r"Author declarations are withheld for review. \1 AI-assisted tooling was used for implementation and review; the design reviews were by AI tools, not human reviewers.", "declarations of the supplement"),
]


def blind_text(text: str) -> str:
    """The blinded version of one source; unmatched rules are reported by ``build``."""
    text = PUBLIC_BLOCK.sub("", text)
    text = BLIND_LINE.sub("", text)
    for pattern, replacement, _ in RULES:
        text = re.sub(pattern, replacement, text)
    return text


def build() -> dict[str, Path]:
    OUT.mkdir(exist_ok=True)
    matched: dict[str, bool] = {description: False for _, _, description in RULES}
    written = {}
    for name, source in SOURCES.items():
        text = (PAPER / source).read_text(encoding="utf-8")
        for pattern, _, description in RULES:
            if re.search(pattern, text):
                matched[description] = True
        result = blind_text(text)
        target = OUT / (name + ".tex")
        target.write_text(result, encoding="utf-8", newline="\n")
        written[name] = target
    missing = [description for description, ok in matched.items() if not ok]
    if missing:
        raise SystemExit("blinding rules that matched nothing (sources changed?): " + "; ".join(missing))
    return written


MIRROR = ROOT / "submission" / "build" / "blind-mirror"
RESULT_FIGURE = re.compile(r"\.\./(results/[\w/.-]+\.png)")


def mirror_inputs() -> Path:
    """A scratch copy of ``paper/`` (and the result images it includes) in which the figure PDFs carry no project name.

    The figure PDFs written by the report builders have a Creator field naming the project; LaTeX copies that
    dictionary into every document that includes the figure. The scrubbed copy replaces the name with a string of
    the same length, which leaves every byte offset of the PDF valid. Compiling from a relative path in the mirror
    also keeps the local absolute path out of the PTEX file-name entries.
    """
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    shutil.copytree(PAPER, MIRROR / "paper", ignore=shutil.ignore_patterns("venues", "blind", "*.aux", "*.log", "*.bbl", "*.blg", "*.out", "*.fls", "*.fdb_latexmk"))
    for pdf in (MIRROR / "paper").rglob("*.pdf"):
        data = pdf.read_bytes()
        if b"MINTS" in data:
            pdf.write_bytes(data.replace(b"MINTS", b"audit"))
    images = set()
    for tex in PAPER.rglob("*.tex"):
        images.update(RESULT_FIGURE.findall(tex.read_text(encoding="utf-8")))
    for relative in sorted(images):
        target = MIRROR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    (MIRROR / "paper" / "blind").mkdir(exist_ok=True)
    return MIRROR / "paper"


def compile_pdf(tex: Path, outdir: Path, cwd: Path = PAPER) -> Path:
    """Compile a source in ``cwd`` (``paper/`` or its mirror) into a scratch directory and return the PDF."""
    outdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "BIBINPUTS": str(cwd)}
    relative = tex.relative_to(cwd).as_posix()
    command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=" + str(outdir), relative]
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    (outdir / (tex.stem + ".build.log")).write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise SystemExit(f"{relative} failed to compile; see {outdir / (tex.stem + '.build.log')}")
    log = (outdir / (tex.stem + ".log")).read_text(errors="replace")
    if "There were undefined" in log:
        raise SystemExit(f"{relative} has undefined references or citations")
    return outdir / (tex.stem + ".pdf")


def compile_blind(written: dict[str, Path]) -> None:
    """Compile the blinded sources from the scrubbed mirror and copy the PDFs to ``paper/blind/``."""
    root = mirror_inputs()
    for name, tex in written.items():
        mirrored = root / "blind" / tex.name
        shutil.copyfile(tex, mirrored)
        pdf = compile_pdf(mirrored, BUILD / name, cwd=root)
        shutil.copyfile(pdf, OUT / (name + ".pdf"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true", help="also compile the blinded PDFs into paper/blind/")
    args = parser.parse_args()
    written = build()
    if args.compile:
        compile_blind(written)
    for name in written:
        print("wrote", (OUT / (name + ".tex")).relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
