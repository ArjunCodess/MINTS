"""Build venue presentations from the scientific master, without submitting.

The ISCB large-language-model policy forbids LLM-drafted sections and abstracts, so the GLBIO, ISMB and ECCB materials
(proceedings candidate, extended abstract, community abstracts and the OUP class files they needed) were removed from
this build. What remains: the Computers in Biology and Medicine fallback candidate (see ``docs/submission_routes.md``
for the unresolved authorship-rule question), the abstracts used for the XAI 2027 and workshop routes, the shared
figure description and the manifest. No official style file is vendored for the XAI (Springer LNCS) or workshop
routes; the owner swaps one in when it is verified.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/venues"
TITLE = "MINTS: Nucleotide correspondence and control feasibility in DNABERT-2 interventions"
CODE = "https://github.com/ArjunCodess/MINTS"
ALT = "Scatterplot of 60 genomic cluster means for 61 mapped-query cases. Most variant-minus-sham contrasts in Jensen--Shannon divergence lie below zero. The vertical axis lists clusters in saved table order and does not encode a biological measurement. The equal-cluster mean is -0.015966 nats, with a 95 percent cluster-bootstrap interval from -0.024454 to -0.009146. In this matched sample the sham shifts exceed the variant shifts, so the sensitivity gate is not met; this is not a biological binding effect."
ROUND3_ALT = {
    "heads": "Two panels for the 144 DNABERT-2 heads. Panel A is a heat map of each head's mean motif-minus-sham effect on a trained frozen readout by layer and head, with layer 5 head 8 outlined. Panel B orders the heads by effect with unadjusted 95 percent block intervals and marks the selected head, which ranks 10 of 144. The effects concern a trained readout, not binding.",
    "native": "Two panels for the native endpoint. Panel A shows the cluster-level Jensen-Shannon divergence distributions of the archived variant, the archived sham and two context ablations on a logarithmic axis. Panel B shows paired differences with 95 percent cluster-bootstrap intervals and the numerical floor.",
    "tokenizer": "Bars of the fraction of single-nucleotide substitution pairs with strict nucleotide-interval correspondence for the DNABERT-2 and Nucleotide Transformer v2 tokenizers in three populations. The Nucleotide Transformer fraction is one by construction.",
    "auroc": "Four panels of held-out AUROC with 95 percent genomic-block intervals on the archived CTCF cohort: NT v2 and DNABERT-2 classifiers, their paired differences, archived L2 and elastic-net classifiers, and combined minus baseline for both regularizers.",
}
HIGHLIGHTS = [
    "Equal activation shapes can conceal mismatched nucleotide interventions.",
    "253 of 327 TATA pairs have equal shapes but unequal nucleotide intervals.",
    "Case-level t rejects clustered nulls in 0.2195 of runs, cluster-level in 0.0455.",
    "A severity-matched control cannot separate head 5/8 from perturbation severity.",
    "The selected CTCF head ranks 10 of 144 and is not head-unique after correction.",
]


def inline_round3(text, alt=None):
    """Expand the generated Round 3 table and figure inserts in place.

    The venue sources must find a figure at a path relative to their own folder, so the generated
    float environments are inlined here and their graphics paths are rewritten with the rest of the body.
    """
    def expand(match):
        block = (ROOT / "paper/generated" / (match.group(1) + ".tex")).read_text(encoding="utf-8").strip() + "\n"
        if alt is not None and match.group(1).startswith("round3_figure_"):
            block = block.replace(r"\end{figure}", r"\figalttext{" + alt[match.group(1).removeprefix("round3_figure_")] + "}\n" + r"\end{figure}")
        return block
    return re.sub(r"\\input\{generated/(round3_(?:table|figure)_\w+)\}", expand, text)


def plain(text):
    text = text.replace("{,}", ",")
    text = re.sub(r"\\(?:textbf|url|path|texttt)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    return text.replace(r"\%", "%").replace("--", "-")


def word_macros(master):
    """Macros defined by the generated inserts, to expand the abstract's \\name{} calls into plain text."""
    numbers = (ROOT / "paper/generated/numbers.tex").read_text(encoding="utf-8")
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", numbers))
    for name in ("round3_macros", "planted_macros", "x_macros"):
        macros.update(re.findall(r"\\providecommand\{\\(\w+)\}\{(.*)\}", (ROOT / "paper/generated" / (name + ".tex")).read_text(encoding="utf-8")))
    return macros


def expand(text, macros):
    for name, value in macros.items():
        text = text.replace("\\" + name + "{}", value)
    return text


def build(compile_pdfs=False):
    OUT.mkdir(exist_ok=True)
    master = (ROOT / "paper/main.tex").read_text(encoding="utf-8")
    source_body = master[master.index(r"\section{Introduction}"):master.index(r"\clearpage\bibliographystyle")]

    def prepare(text):
        text = text.replace(r"\input{generated/", r"\input{../generated/")
        text = text.replace("{figures/", "{../figures/")
        return text.replace("https://github.com/ArjunCodess/MINTS", CODE)

    body = prepare(inline_round3(source_body))
    abstract = master.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0].strip()
    macros = word_macros(master)
    abstract = expand(abstract, macros)
    header = master[:master.index(r"\begin{document}")].replace(r"\input{generated/", r"\input{../generated/")
    cbm = header + "\\begin{document}\\maketitle\n\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n"
    cbm += r"\noindent\textbf{Keywords:} genomic transformers; nucleotide correspondence; activation patching; control feasibility." + "\n" + body
    cbm += r"\clearpage\bibliographystyle{plainnat}\bibliography{references}\end{document}" + "\n"
    (OUT / "cbm.tex").write_text(cbm, encoding="utf-8", newline="\n")
    workshop = (ROOT / "paper/workshop.tex").read_text(encoding="utf-8")
    workshop_abstract = expand(workshop.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0].strip(), macros)
    (OUT / "cbm_abstract.txt").write_text(plain(abstract) + "\n", encoding="utf-8", newline="\n")
    (OUT / "xai2027_abstract.txt").write_text(plain(abstract) + "\n", encoding="utf-8", newline="\n")
    (OUT / "workshop_abstract.txt").write_text(plain(workshop_abstract) + "\n", encoding="utf-8", newline="\n")
    (OUT / "cbm_highlights.txt").write_text("\n".join("- " + h for h in HIGHLIGHTS) + "\n", encoding="utf-8", newline="\n")
    highlights_tex = r"\documentclass{article}\begin{document}\section*{Highlights}\begin{itemize}" + "\n"
    highlights_tex += "\n".join(r"\item " + h for h in HIGHLIGHTS)
    highlights_tex += "\n" + r"\end{itemize}\end{document}" + "\n"
    (OUT / "cbm_highlights.tex").write_text(highlights_tex, encoding="utf-8", newline="\n")
    (OUT / "figure_alt_text.txt").write_text(ALT.replace("--", "-") + "\n", encoding="utf-8", newline="\n")
    # Normalize the presentation copy, leaving the original worktree untouched.
    (OUT / "references.bib").write_text((ROOT / "paper/references.bib").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    counts = {"cbm_abstract": len(plain(abstract).split()), "xai2027_abstract": len(plain(abstract).split()), "workshop_abstract": len(plain(workshop_abstract).split())}
    assert all(count <= 250 for count in counts.values())
    assert all(len(h) <= 85 for h in HIGHLIGHTS)
    if compile_pdfs:
        for name in ("cbm",):
            build_dir = ROOT / "submission/build/venues" / name
            build_dir.mkdir(parents=True, exist_ok=True)
            # bibtex runs in the output directory, so name the folder of references.bib explicitly (a global copy may exist)
            env = {**os.environ, "BIBINPUTS": str(OUT)}
            result = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=" + str(build_dir), name + ".tex"], cwd=OUT, env=env, capture_output=True, text=True, check=False)
            (build_dir / "build.log").write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{name} compilation failed; see {build_dir}/build.log")
            log = (build_dir / (name + ".log")).read_text(errors="replace")
            overflow = [line for line in log.splitlines() if "Overfull" in line]
            if overflow or "There were undefined" in log:
                raise RuntimeError(f"{name} has unresolved layout or references")
            shutil.copyfile(build_dir / (name + ".pdf"), OUT / (name + ".pdf"))
    inputs = [ROOT / "paper/main.tex", ROOT / "paper/workshop.tex", ROOT / "paper/references.bib", Path(__file__)]
    inputs += sorted((ROOT / "paper/generated").glob("*.tex"))
    inputs += sorted((ROOT / "paper/figures").glob("*.pdf"))

    def input_bytes(path):
        if path == ROOT / "paper/references.bib":
            return path.read_text(encoding="utf-8").encode("utf-8")
        return path.read_bytes()

    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(input_bytes(p)).hexdigest() for p in inputs}
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps({"inputs": hashes, "input_hash_normalization": {"paper/references.bib": "UTF-8 with LF newlines; original worktree file is unchanged"}, "files": files, "word_counts": counts, "science": "Unchanged saved evidence and scientific outcomes; wording and presentation adaptations only", "state": "Local candidates, not submitted; route checks in docs/submission_routes.md"}, indent=2) + "\n", encoding="utf-8", newline="\n")
    # Keep the editable journal upload ZIP local. Preserve relative TeX paths,
    # include only referenced images, and exclude scientific input datasets.
    sources = {OUT / "references.bib", ROOT / "paper/references.bib"}
    papers = (OUT / "cbm.tex", OUT / "cbm_highlights.tex", ROOT / "paper/supplement.tex")
    dependency = re.compile(
        r"\\(input|include|includegraphics\*?)\s*(?:\[[^\]]*\]\s*)?\{\s*([^{}]+?)\s*\}"
    )
    for paper in papers:
        pending = [paper]
        visited = set()
        while pending:
            source = pending.pop()
            if source in visited:
                continue
            visited.add(source)
            sources.add(source)
            latex = re.sub(r"(\\.)|%[^\n]*", r"\1", source.read_text(encoding="utf-8"))
            for command, name in dependency.findall(latex):
                graphic = command.startswith("includegraphics")
                # Plain TeX inputs inherit the entry document's working directory.
                path = paper.parent / name
                extensions = (".pdf", ".png", ".jpg", ".jpeg", ".mps", ".jbig2", ".jb2") if graphic else (".tex", "")
                candidates = [path] if path.suffix else [path.with_suffix(ext) for ext in extensions]
                match = next((p for p in candidates if p.resolve().is_relative_to(ROOT) and p.is_file()), None)
                if match is None:
                    raise ValueError(f"Missing or external journal input in {source.relative_to(ROOT)}: {name}")
                match = match.resolve()
                if graphic:
                    sources.add(match)
                else:
                    pending.append(match)
    sources = sorted(sources)
    source_manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(input_bytes(p)).hexdigest() for p in sources}
    archive = ROOT / "submission/cbm-fallback/cbm-source.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for source in sources:
            entry = zipfile.ZipInfo(source.relative_to(ROOT).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            bundle.writestr(entry, input_bytes(source))
        entry = zipfile.ZipInfo("source-manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        entry.compress_type = zipfile.ZIP_DEFLATED
        bundle.writestr(entry, json.dumps(source_manifest, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true", help="Compile three PDFs with installed latexmk")
    build(parser.parse_args().compile)
