"""Count equal-index correspondence violations over every saved historical clean/corrupted pair.

Tokenizer only: the pinned DNABERT-2 tokenizer is loaded from the local cache (no network, no model weights, no
GPU, no random numbers). For each pair the exact nucleotide intervals of the clean and corrupted sequences are
compared index by index, the rule that equal-shape activation patching implicitly assumes.

    python tools/count_historical_correspondence.py            # write paper/figures/historical_correspondence.json
    python tools/count_historical_correspondence.py --check    # recompute and compare with the saved file

The saved JSON is read, not recomputed, by tools/build_paper_artifacts.py, so the CPU route needs no tokenizer.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import sha256_file

HASH_NORMALIZATION = (
    "SHA-256 of the file bytes with CRLF read as LF, so the digest does not depend on how a checkout converts line endings "
    "(a Windows checkout of the LF-indexed pair files is CRLF, a Linux checkout is LF)."
)
OUTPUT = ROOT / "paper/figures/historical_correspondence.json"
SOURCES = {
    "promoter_tata_all_pairs": "results/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv",
    "splice_donor_all_pairs": "results/counterfactuals/splice_sites_donors_batch_activation_patching_pairs.tsv",
    "promoter_tata_heldout_pairs": "results/cross_model/review_tata_heldout/counterfactuals/promoter_tata_batch_activation_patching_pairs.tsv",
}
RULE = (
    "A pair is shape-compatible when the clean and corrupted sequences have equal token counts. It violates equal-index "
    "correspondence when, at some token index, the half-open nucleotide interval differs; it violates it at the edit when "
    "that holds for a clean token that overlaps the edit span. Special tokens have zero-width intervals and are compared too."
)


def sha256_text_lf(path: Path) -> str:
    """SHA-256 of a text file read with CRLF as LF; identical for the LF and the CRLF checkout of the same file."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def count(rows, tokenizer, exact_offsets):
    out = {"pairs": len(rows), "unequal_token_count": 0, "shape_compatible": 0, "interval_mismatch_any_index": 0,
               "interval_mismatch_at_edit_tokens": 0, "strict_equal_intervals": 0}
    for row in rows:
        clean, corrupted = row["clean_sequence"], row["corrupted_sequence"]
        if len(clean) != len(corrupted):
            raise ValueError("Pairs must have equal nucleotide length: " + row["sequence_id"])
        a, b = int(row["start"]), int(row["end"])
        clean_offsets, corrupted_offsets = exact_offsets(tokenizer, clean), exact_offsets(tokenizer, corrupted)
        if len(clean_offsets) != len(corrupted_offsets):
            out["unequal_token_count"] += 1
            continue
        out["shape_compatible"] += 1
        edit = [i for i, (s, e) in enumerate(clean_offsets) if e > s and s < b and e > a]
        if not edit:
            raise ValueError("Edit span lacks token support: " + row["sequence_id"])
        differs = [i for i, (x, y) in enumerate(zip(clean_offsets, corrupted_offsets, strict=True)) if x != y]
        out["interval_mismatch_any_index"] += bool(differs)
        out["interval_mismatch_at_edit_tokens"] += any(i in set(edit) for i in differs)
        out["strict_equal_intervals"] += not differs
    return out


def compute():
    from transformers import AutoTokenizer

    from src.assay_alignment import exact_offsets
    from src.config import DEFAULT_CONFIG

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_CONFIG.model.model_name, revision=DEFAULT_CONFIG.model.revision,
                                              trust_remote_code=True, local_files_only=True)
    report = {
        "scope": "Tokenizer-only equal-index correspondence count over saved historical pairs; no model inference, no random numbers",
        "rule": RULE, "tokenizer_model": DEFAULT_CONFIG.model.model_name, "tokenizer_revision": DEFAULT_CONFIG.model.revision,
        "generator": "tools/count_historical_correspondence.py", "generator_sha256": sha256_file(Path(__file__)),
        "command": "python tools/count_historical_correspondence.py", "input_hash_normalization": HASH_NORMALIZATION,
        "inputs": {}, "results": {}}
    for name, relative in SOURCES.items():
        path = ROOT / relative
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        report["inputs"][relative] = sha256_text_lf(path)
        report["results"][name] = dict(source=relative, **count(rows, tokenizer, exact_offsets))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="recompute and require equality with the saved file")
    args = parser.parse_args()
    report = compute()
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != text:
            raise SystemExit("Saved historical correspondence counts differ from the recomputation")
        print("historical correspondence counts verified")
        return
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
