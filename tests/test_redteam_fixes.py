"""Fix-pass checks: typed values equal the saved diagnostics and overclaims stay out."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def load(name: str):
    return json.loads(text(name))


HIST = load("paper/figures/historical_correspondence.json")
DIAG = load("paper/figures/reviewer_diagnostics.json")


def find(obj, key):
    """Return every value stored under `key` anywhere in a nested JSON object."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                found.append(v)
            found.extend(find(v, key))
    elif isinstance(obj, list):
        for v in obj:
            found.extend(find(v, key))
    return found


def test_historical_prevalence_counts_in_prose_match_the_saved_count():
    flat = json.dumps(HIST)
    for number in ("253", "327", "3513", "13303"):
        assert number in flat, number
    main = text("paper/main.tex")
    for phrase in ("253 of 327", "3,513 of 13,303"):
        assert phrase in main, phrase
        assert phrase in text("README.md") or phrase.replace(",", "") in text("README.md")
    assert "about 5\\%" in main or "about 5%" in main


def test_historical_count_records_input_hashes():
    assert find(HIST, "sha256") or "sha256" in json.dumps(HIST).lower()


def test_diagnostics_seed_and_draws_are_recorded():
    flat = json.dumps(DIAG)
    assert "20261222" in flat and "10000" in flat
    assert "20261222" in text("paper/supplement.tex") or "20261222" in text("paper/generated/supp_reviewer.tex")


def test_leave_one_cluster_wording_is_a_range_around_the_pilot_mean():
    generated = text("paper/generated/supp_native_followup.tex")
    assert "moves the original mean contrast" not in generated
    assert "range from $-0.0922$ to $+0.0163$" in generated and "$-0.0568$" in generated


def test_native_followup_source_is_untouched_because_its_hash_is_frozen():
    import hashlib

    manifest = load("results/native_followup/report_manifest.json")
    assert hashlib.sha256((ROOT / "paper/native_followup.tex").read_bytes()).hexdigest() == manifest["paper_tex_sha256"]


@pytest.mark.parametrize("name", ["paper/main.tex", "paper/supplement.tex", "README.md", "tools/build_venue_materials.py"])
def test_review_overclaims_stay_out(name):
    content = text(name)
    for pattern in (r"pre-?specified", r"pre-frozen", r"\bcontradict", r"\bproves? contract", r"every method fails", r"independent checker"):
        assert not re.search(pattern, content, re.IGNORECASE), (name, pattern)


def test_title_and_scope_are_limited_to_one_checkpoint():
    main = text("paper/main.tex")
    assert "in DNABERT-2 interventions" in main
    assert "single-checkpoint" in main
    assert "14\\%" in main


def test_readme_has_quickstart_citation_and_status_links():
    readme = text("README.md")
    for phrase in ("## Quickstart", "## How to cite", "pip install -e .", "mints-benchmark", "CITATION.cff",
                   "10.5281/zenodo.23267982", "docs/model_data_card.md", "docs/linux_reproduction.md",
                   "docs/citation_audit.md", "docs/redteam_review.md",
                   "linux strict regeneration", "observed green on hosted Ubuntu 24.04", "not by bytes",
                   "Still not tested"):
        assert phrase in readme, phrase
    assert "must be rebuilt" not in readme
    assert "Linux CPU CI verify" not in readme


def test_redteam_review_has_a_resolution_table_with_open_items():
    review = text("docs/redteam_review.md")
    assert "## Resolution status" in review and "**Open" in review and "UNVERIFIED" in review


HOSTED_CPU_RUN = "51150084577"  # `cpu checks` at a18b9b9, Ubuntu and Windows
HOSTED_STRICT_RUN = "51150084365"  # `linux strict regeneration` at a18b9b9, both zlib variants, three attempts
HOSTED_DOCS = ("README.md", "docs/round2_evidence.md", "docs/offline_cpu.md", "docs/linux_reproduction.md",
               "docs/model_data_card.md", "docs/sensitivity_evidence.md", "docs/redteam_review.md")


def test_hosted_run_claim_is_the_recorded_one():
    for name in ("README.md", "docs/round2_evidence.md", "docs/offline_cpu.md"):
        body = text(name)
        assert HOSTED_CPU_RUN in body and HOSTED_STRICT_RUN in body, name
        assert "a18b9b9" in body, name
    for name in ("paper/main.tex", "paper/supplement.tex"):
        body = text(name)
        assert HOSTED_CPU_RUN in body and HOSTED_STRICT_RUN in body and "a18b9b9" in body, name


def test_no_stale_not_yet_observed_hosted_claim_remains():
    """The strict Linux job has been observed green on hosted Ubuntu 24.04 (a18b9b9, both zlib variants, three runs)."""
    stale = ("not yet been observed", "not yet observed", "has not been observed to run", "new, non-blocking",
             "Not yet observed", "no hosted run exercised")
    for name in HOSTED_DOCS + ("paper/main.tex", "paper/supplement.tex", "paper/venues/cbm.tex", "paper/venues/glbio.tex"):
        body = text(name)
        for phrase in stale:
            assert phrase not in body, (name, phrase)
    linux = text("docs/linux_reproduction.md")
    assert "observed green in 3 runs" in linux
    for limit in ("other Linux distributions", "other CPU architectures", "3.14.0", "3.14.11"):
        assert limit in linux, limit
    assert "decoded content, not by bytes" in linux


LINUX_LOG = "docs/linux_container_run_2026-12-22.log"
LINUX_LOG_COMMITTED_DOCKERFILE = "docs/linux_container_run_2026-12-22_committed_dockerfile.log"
LINUX_LOG_CPU_ROUTE = "docs/linux_container_run_2026-12-22_cpu_route.log"


@pytest.mark.parametrize("log_name", [LINUX_LOG, LINUX_LOG_COMMITTED_DOCKERFILE])
def test_recorded_linux_container_run_is_a_pass_and_is_cited(log_name):
    """The prose claims real local Linux runs; each saved log must show one and the docs must cite it by hash."""
    import hashlib

    log = (ROOT / log_name).read_bytes()
    body = log.decode("utf-8")
    assert "Strict regeneration verification: PASS on Linux-" in body
    assert "FAIL" not in body.replace("FAILED (exit", "")  # no failing step or comparison in the kept log
    assert "CPython 3.14.0" in body
    assert "cloned ef8e3d13a0fa0c656bb7a97e0bd40a188ad2da9b" in body
    digest = hashlib.sha256(log).hexdigest()
    assert digest in text("docs/linux_reproduction.md")
    for name in ("paper/main.tex", "paper/supplement.tex", "README.md"):
        assert "linux_container_run_2026-12-22.log" in text(name), name
    # the hosted job is a separate claim, recorded by run id and limited to what the hosted logs show
    assert HOSTED_STRICT_RUN in text("README.md")
    assert "has not yet been observed" not in text("README.md")


def test_recorded_linux_cpu_route_run_is_a_pass_and_is_cited():
    """The CPU route (ruff, mypy, audits, both pytest phases) passed on Linux; the log is hashed and its counts are quoted."""
    import hashlib

    log = (ROOT / LINUX_LOG_CPU_ROUTE).read_bytes()
    body = log.decode("utf-8")
    assert body.rstrip().endswith("EXIT 0")
    assert "FAILED" not in body
    unit = re.search(r"(\d+) passed, (\d+) deselected in [\d.]+s\n== query correspondence", body)
    artifact = re.search(r"(\d+) passed, (\d+) deselected in [\d.]+s\nEXIT 0", body)
    assert unit and artifact, "both pytest phases must report a pass in the log"
    doc = text("docs/linux_reproduction.md")
    assert hashlib.sha256(log).hexdigest() in doc
    assert f"**{unit.group(1)} passed**" in doc and f"**{artifact.group(1)} passed**" in doc
    assert "linux_container_run_2026-12-22_cpu_route.log" in text("README.md") + text("docs/round2_evidence.md")


def test_recorded_linux_logs_are_not_swallowed_by_the_log_ignore_rule():
    """`*.log` is ignored repository-wide; the cited Linux logs must be re-included or a clean clone lacks them."""
    ignore = text(".gitignore").splitlines()
    assert "*.log" in ignore and "!docs/linux_container_run_*.log" in ignore
    assert ignore.index("!docs/linux_container_run_*.log") > ignore.index("*.log")


def test_historical_input_hashes_do_not_depend_on_checkout_line_endings(tmp_path):
    """A Linux checkout (LF) and a Windows checkout (CRLF) of the pair files must give the recorded digests."""
    from tools.count_historical_correspondence import sha256_text_lf

    lf, crlf = tmp_path / "lf.tsv", tmp_path / "crlf.tsv"
    lf.write_bytes(b"a\tb\n1\t2\n")
    crlf.write_bytes(b"a\tb\r\n1\t2\r\n")
    assert sha256_text_lf(lf) == sha256_text_lf(crlf)
    assert HIST["inputs"], "the saved count records no input hashes"
    for name, digest in HIST["inputs"].items():
        assert sha256_text_lf(ROOT / name) == digest, name
