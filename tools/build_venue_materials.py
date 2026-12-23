"""Build venue presentations from the scientific master, without submitting."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/venues"
TITLE = "MINTS: Nucleotide correspondence and control feasibility in DNABERT-2 interventions"
CODE = "https://github.com/ArjunCodess/MINTS"
MIRROR = "https://anonymous.4open.science/r/MINTS/"
DATA = "https://doi.org/10.5281/zenodo.23267982"
COMMUNITY = "Genomic transformers split DNA into variable-length tokens, so equal activation shapes can conceal interventions at different nucleotide positions. This single-checkpoint case study of DNABERT-2 (CTCF and TATA) implements explicit nucleotide-span correspondence, checks controlled-edit feasibility and separates trained-readout effects from native predictions and binding evidence. In saved historical pairs, 253 of 327 TATA and 3,513 of 13,303 splice-donor pairs have equal token counts but different nucleotide intervals at some index. For one head fixed before held-out scoring, patching restores about 5% of the clean-minus-corrupted gap of a weak trained CTCF readout (AUROC 0.67): a motif-minus-sham effect of 0.0157 on 64 held-out sequences in 45 clusters, with a 95% block interval of [0.0066, 0.0251]. A protocol-frozen exploratory mapped-query study retains 61 of 12,288 screened variant scenarios in 60 genomic clusters. Variant and sham divergences average 0.013053 and 0.029018 nats; the paired contrast is -0.015966 [-0.024454, -0.009146], so the sensitivity gate was not met; token-width asymmetry and endpoint insensitivity are not excluded. Four later controls, frozen before they ran but retrospective on the same cohort, qualify these results: the selected head ranks 10 of 144 and is not head-unique after maximum-statistic correction (adjusted p 0.162); masking context moves the native endpoint, which shows sensitivity to gross disruption only; and in a second checkpoint residual features do not improve on the motif baseline, while elastic-net regularization leaves the sign unchanged. The contribution is a bounded computational validity audit; no independent replication or biological binding causality is established."
STRUCTURED = r"""\textbf{Motivation:} Variable-length tokenization can invalidate genomic component interventions even when tensors have equal shapes. We test nucleotide correspondence and control feasibility in one checkpoint, DNABERT-2.
\textbf{Results:} In saved historical pairs, 253 of 327 TATA and 3,513 of 13,303 splice-donor pairs have equal token counts but different nucleotide intervals at some index. For one head fixed before held-out scoring, repaired CTCF patching restores about 5\% of the clean-minus-corrupted gap of a weak trained readout: a 0.0157 motif-minus-sham effect on 64 sequences in 45 clusters, with a 95\% block interval [0.0066, 0.0251]. A protocol-frozen exploratory mapped-query study retains 61 natural-variant cases in 60 clusters; the variant-minus-sham contrast in Jensen--Shannon divergence is -0.015966 nats, with a 95\% cluster-bootstrap interval [-0.024454, -0.009146], so the sensitivity gate was not met and head search stopped; token-width asymmetry and endpoint insensitivity are not excluded. Cluster-influence checks keep the sign; effects beyond the 61 matched cases are not identified. Explicit query correspondence increases eligibility but leaves segmentation effects unresolved. Four Round 3 controls, frozen before they ran but retrospective on the same cohort, qualify this: the selected head ranks 10 of 144 and is not head-unique after maximum-statistic correction (adjusted $p=0.162$); context masking moves the native endpoint, showing sensitivity to gross disruption only; in a second checkpoint residual features do not improve on the motif baseline. Biological binding causality is not established.
\textbf{Availability and Implementation:} Earlier code snapshot: \url{https://anonymous.4open.science/r/MINTS/}. Current code: \url{https://github.com/ArjunCodess/MINTS}. Sequence-free reproduction data: \url{https://doi.org/10.5281/zenodo.23267982}.
\textbf{Contact:} arjunv.prakash12345@gmail.com.
\textbf{Supplementary Information:} A separate supplement supplies diagnostics and reproduction."""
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
    "Explicit query correspondence reproduces 438 saved queries in 61 cases.",
    "The selected CTCF head ranks 10 of 144 and is not head-unique after correction.",
    "Sham edits shift native predictions more than variants in one checkpoint.",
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


def omit_for_glbio(text):
    """Drop passages the author marked for the page-limited proceedings candidate.

    A block runs from a ``% venue:glbio-omit-begin <replacement>`` line to a ``% venue:glbio-omit-end`` line;
    the replacement (a pointer to the supplement) takes its place. Other venues keep the full text.
    """
    pattern = re.compile(r"^% venue:glbio-omit-begin ?([^\n]*)\n.*?^% venue:glbio-omit-end\n", re.S | re.M)
    return pattern.sub(lambda m: (m.group(1) + "\n\n") if m.group(1) else "", text)


def plain(text):
    text = text.replace("{,}", ",")
    text = re.sub(r"\\(?:textbf|url|path|texttt)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    return text.replace(r"\%", "%").replace("--", "-")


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
    numbers = (ROOT / "paper/generated/numbers.tex").read_text()
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", numbers))
    macros.update(re.findall(r"\\providecommand\{\\(\w+)\}\{(.*)\}", (ROOT / "paper/generated/round3_macros.tex").read_text()))
    for name, value in macros.items():
        abstract = abstract.replace("\\" + name + "{}", value)
    header = master[:master.index(r"\begin{document}")].replace(r"\input{generated/", r"\input{../generated/")
    cbm = header + "\\begin{document}\\maketitle\n\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n"
    cbm += r"\noindent\textbf{Keywords:} genomic transformers; nucleotide correspondence; activation patching; control feasibility." + "\n" + body
    cbm += r"\clearpage\bibliographystyle{plainnat}\bibliography{references}\end{document}" + "\n"
    (OUT / "cbm.tex").write_text(cbm, encoding="utf-8", newline="\n")
    oup_body = omit_for_glbio(prepare(inline_round3(source_body, ROUND3_ALT))).replace(r"\FloatBarrier", "")
    oup_body = oup_body.replace(r"\begin{table}", r"\begin{table*}").replace(r"\end{table}", r"\end{table*}")
    oup_body = oup_body.replace("GM12878 DNase ENCSR000EMT", r"GM12878 DNase \path{ENCSR000EMT}")
    oup_body = oup_body.replace(r"Q=\{(a,b,v):\ \forall r\in\{0,1,2\},\ \exists i_r\text{ with }" + "\n" + r"s_{i_r}(x^{(r)})=[a,b),\ v_{i_r}(x^{(r)})=v\}.", r"\begin{aligned}Q=\{(a,b,v):\ &\forall r\in\{0,1,2\},\ \exists i_r\text{ with }\\" + "\n" + r"&s_{i_r}(x^{(r)})=[a,b),\ v_{i_r}(x^{(r)})=v\}.\end{aligned}")
    # Use the supplied code mirror without removing the accessible canonical code.
    oup_body = oup_body.replace("Public code, the main paper, supplement and build inputs are at", "Earlier code snapshot mirror: \\url{" + MIRROR + "}. Public code, the main paper, supplement and build inputs are at")
    oup_body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", lambda m: m.group(0) if r"\figalttext" in m.group(0) else m.group(0).replace(r"\end{figure}", r"\figalttext{" + ALT + "}" + "\n" + r"\end{figure}"), oup_body, flags=re.S)
    oup_header = r"""\documentclass[unnumsec,webpdf,modern,large,namedate]{oup-authoring-template}
\usepackage{amsmath,amssymb,booktabs,graphicx,xurl}
\input{../generated/numbers}
\input{../generated/round3_macros}
\newcommand{\societylogo}{}
\begin{document}
\journaltitle{Bioinformatics Advances}\DOI{}\copyrightyear{}\pubyear{}\vol{}\issue{}\access{}\appnotes{}
"""
    oup_header += r"\title[MINTS]{" + TITLE + "}\n"
    oup_header += r"""\author[1,$\ast$]{Arjun Vijay Prakash}
\address[1]{\orgname{Independent Researcher, City Montessori School, Lucknow, India}}
\address[$\ast$]{Corresponding author. \texttt{arjunv.prakash12345@gmail.com}}
"""
    glbio = oup_header + r"\abstract{" + STRUCTURED + "}\n" + r"\keywords{genomic transformers, nucleotide correspondence, activation patching}" + "\n\\maketitle\n" + oup_body
    glbio += r"\bibliographystyle{oup-abbrvnat}\bibliography{references}\end{document}" + "\n"
    (OUT / "glbio.tex").write_text(glbio, encoding="utf-8", newline="\n")
    extended = r"""\documentclass[10pt,letterpaper]{article}
\usepackage[margin=1in]{geometry}\usepackage[T1]{fontenc}\usepackage{lmodern,url,xurl}
"""
    extended += r"\title{" + TITLE + "}\n"
    extended += r"""\author{Arjun Vijay Prakash\\Independent Researcher, City Montessori School, Lucknow, India\\\texttt{arjunv.prakash12345@gmail.com}}\date{}
\begin{document}\maketitle
""" + COMMUNITY.replace("%", r"\%") + "\n\n"
    extended += r"The correspondence certificate checks declared span maps and constraints, allowing shifted indices and unequal token counts. It does not establish tokenizer provenance or isolate segmentation elsewhere. The support audit and synthetic benchmark are retrospective and descriptive: they add no data, reopen no stopped gate, and support no inference about unmatched scenarios or the real study's power. Original memberships, endpoints, timestamps and stopped studies remain intact. Numerical reproduction uses saved clusters; fresh inference requires upstream resources under their own terms." + "\n\n"
    extended += r"Code: \url{" + CODE + "}. Reproduction data: \\url{" + DATA + "}.\n\\end{document}\n"
    (OUT / "glbio_abstract.tex").write_text(extended, encoding="utf-8", newline="\n")
    (OUT / "glbio_abstract.txt").write_text(COMMUNITY + "\n", encoding="utf-8", newline="\n")
    (OUT / "ismb_abstract.txt").write_text(COMMUNITY + "\n", encoding="utf-8", newline="\n")
    (OUT / "glbio_full_abstract.txt").write_text(plain(STRUCTURED) + "\n", encoding="utf-8", newline="\n")
    (OUT / "cbm_abstract.txt").write_text(plain(abstract) + "\n", encoding="utf-8", newline="\n")
    (OUT / "cbm_highlights.txt").write_text("\n".join("- " + h for h in HIGHLIGHTS) + "\n", encoding="utf-8", newline="\n")
    highlights_tex = r"\documentclass{article}\begin{document}\section*{Highlights}\begin{itemize}" + "\n"
    highlights_tex += "\n".join(r"\item " + h for h in HIGHLIGHTS)
    highlights_tex += "\n" + r"\end{itemize}\end{document}" + "\n"
    (OUT / "cbm_highlights.tex").write_text(highlights_tex, encoding="utf-8", newline="\n")
    (OUT / "figure_alt_text.txt").write_text(ALT.replace("--", "-") + "\n", encoding="utf-8", newline="\n")
    # Normalize the presentation copy, leaving the original worktree untouched.
    (OUT / "references.bib").write_text((ROOT / "paper/references.bib").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    counts = {"glbio_full_abstract": len(plain(STRUCTURED).split()), "glbio_community_abstract": len(COMMUNITY.split()), "cbm_abstract": len(plain(abstract).split()), "ismb_portable_abstract": len(COMMUNITY.split())}
    assert all(count <= 250 for count in counts.values())
    assert all(len(h) <= 85 for h in HIGHLIGHTS)
    if compile_pdfs:
        for name in ("glbio", "glbio_abstract", "cbm"):
            build_dir = ROOT / "submission/build/venues" / name
            build_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=" + str(build_dir), name + ".tex"], cwd=OUT, capture_output=True, text=True, check=False)
            (build_dir / "build.log").write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"{name} compilation failed; see {build_dir}/build.log")
            log = (build_dir / (name + ".log")).read_text(errors="replace")
            overflow = [line for line in log.splitlines() if "Overfull" in line]
            # The unmodified OUP Modern Large running head emits these two
            # diagnostics even in a three-page control containing only
            # "Control.". Preserve the class and record them, rather than
            # changing journal fonts or spacing. Check rendered pages too.
            vendor_head_warnings = {
                r"Overfull \hbox (261.76535pt too wide) has occurred while \output is active",
                r"Overfull \vbox (3.0pt too high) has occurred while \output is active []",
            }
            unexpected = [line for line in overflow if name != "glbio" or line not in vendor_head_warnings]
            if unexpected or "There were undefined" in log:
                raise RuntimeError(f"{name} has unresolved layout or references")
            shutil.copyfile(build_dir / (name + ".pdf"), OUT / (name + ".pdf"))
    inputs = [ROOT / "paper/main.tex", ROOT / "paper/references.bib", Path(__file__)]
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
    archive = ROOT / "submission/glbio-selected/cbm-source.zip"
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
