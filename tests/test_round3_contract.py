import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src import round3_contract as contract
from tools import freeze_round3 as freeze

ROOT = Path(__file__).resolve().parents[1]
FROZEN_DESIGN_SHA256 = "5b0c0cc568a754ed0ae3dda409609328769fc3e24f731585f9530fb14027545f"
GIT_ENV = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]


@pytest.fixture(scope="module")
def real_design() -> contract.Design:
    return contract.load_design_path(ROOT / contract.DESIGN_RELPATH)


def _mutated(design: contract.Design, edit: Any) -> bytes:
    data = copy.deepcopy(design.data)
    edit(data)
    return contract.encode_design(data)


# --------------------------------------------------------------------------- design


def test_real_design_structure_and_frozen_numbers(real_design: contract.Design) -> None:
    data = real_design.data
    assert data["base_sha"] == contract.BASE_SHA == "f81cb89e1f5df5ff4ace48af309c5c78ffbc990f"
    assert data["protocol"]["seed"] == 20261223
    assert data["protocol"]["bootstrap_draws"] == 10000
    assert data["protocol"]["randomization_draws"] == 9999
    assert data["protocol"]["label_permutations"] == 999
    memberships = data["memberships"]
    assert memberships["ctcf_cohort"]["partition_sizes"] == {"test": 256, "train": 1024, "validation": 256}
    assert memberships["confirmation"]["edits"] == 135
    assert memberships["confirmation"]["sequences"] == 64
    assert memberships["confirmation"]["blocks"]["blocks"] == 45
    assert memberships["native"]["cases"] == 61
    assert memberships["native"]["queries"] == 438
    assert memberships["native"]["clusters"] == 60
    assert {k: v["pairs_in_file"] for k, v in memberships["correspondence"].items()} == {
        "promoter_tata_all_pairs": 327,
        "promoter_tata_heldout_pairs": 10,
        "splice_donor_all_pairs": 13303,
    }
    scorer = data["scorer_reconstruction"]
    assert scorer["classifier_sha256"] == "65ee2282f8de69b19dc56b75dacf6c2d94465f3eaaba3a131e9e4d229c939098"
    assert scorer["selected_c"] == 0.01
    heads = data["packages"]["heads"]
    assert heads["estimands"]["head_effect"]["patched_examples"]["value"] == 144 * 135 * 2 == 38880
    assert data["inputs"]["models"]["dnabert2"]["revision"] == "7bce263b15377fc15361f52cfab88f8b586abda0"
    assert data["inputs"]["models"]["nt_v2_100m"]["revision"] == "f34324c6fde36a4f635f0f1f06cac5d25acd6798"


def test_real_design_carries_the_one_heads_replay_amendment(real_design: contract.Design) -> None:
    entries = real_design.data["amendments"]
    assert [(e["package"], e["date"]) for e in entries] == [("heads", "2026-12-23")]
    assert entries[0]["parent_design_sha256"] == FROZEN_DESIGN_SHA256
    text = entries[0]["text"]
    for phrase in ("failure_0000.json", "e54ae86", "198cd4e4d822a76add39ea075fb69339518d34c52311882470ebe453dfc33309"):
        assert phrase in text
    replay = real_design.package("heads")["tolerances"]["archived_replay"]
    assert replay["hard_ceiling_abs"] == 2e-4  # the numeric ceiling is unchanged by the amendment
    assert set(replay["checked_quantities"]) == {"edit_contrast", "raw_scores", "row_endpoint"}


def test_real_amendment_changes_only_the_heads_package_and_chains_to_the_frozen_design(
    real_design: contract.Design,
) -> None:
    try:
        freeze_commit = contract.find_freeze_commit(ROOT, contract.BASE_SHA, "HEAD")
        frozen = contract.load_design(contract.git_show(ROOT, freeze_commit, contract.DESIGN_RELPATH))
    except contract.Round3Error:
        pytest.skip("the freeze commit is not in this checkout's history")
    assert frozen.sha256 == FROZEN_DESIGN_SHA256 and frozen.data["amendments"] == []
    for key in frozen.data:
        if key not in {"amendments", "packages"}:
            assert real_design.data[key] == frozen.data[key], key
    for name in contract.PACKAGES:
        if name != "heads":
            assert real_design.data["packages"][name] == frozen.data["packages"][name], name
    assert real_design.data["packages"]["heads"] != frozen.data["packages"]["heads"]
    # The failure receipt of the first run is part of the record the amendment cites.
    receipt = ROOT / "paper/round3/heads/receipts/failed/failure_0000.json"
    assert contract.sha256_file(receipt) in real_design.data["amendments"][0]["text"]


def test_design_bytes_are_canonical_lf(real_design: contract.Design) -> None:
    assert b"\r" not in real_design.raw
    assert real_design.raw.endswith(b"}\n")
    assert contract.encode_design(real_design.data) == real_design.raw


def test_hash_is_crlf_invariant_and_pins_bytes(real_design: contract.Design) -> None:
    crlf = real_design.raw.replace(b"\n", b"\r\n")
    assert contract.design_sha256(crlf) == real_design.sha256
    assert contract.load_design(crlf, expected_sha256=real_design.sha256).data == real_design.data
    with pytest.raises(contract.Round3Error, match="differs from the pinned"):
        contract.load_design(real_design.raw + b"\n", expected_sha256=real_design.sha256)
    altered = _mutated(real_design, lambda d: d["protocol"].update(bootstrap_draws=9999))
    with pytest.raises(contract.Round3Error, match="differs from the pinned"):
        contract.load_design(altered, expected_sha256=real_design.sha256)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.update(extra=1), "top-level keys differ"),
        (lambda d: d.update(schema_version=2), "unsupported schema_version"),
        (lambda d: d["protocol"].update(seed=1729), "protocol.seed"),
        (lambda d: d.update(base_sha="abc"), "base_sha"),
        (lambda d: d["packages"].pop("native"), "packages must be exactly"),
        (lambda d: d["packages"]["heads"].pop("fallback"), "package heads keys differ"),
        (lambda d: d["packages"]["heads"]["outputs"].update(retained_dir="paper/round3/native"), "retained_dir"),
        (lambda d: d["inputs"]["files"].update({"../escape.txt": {"sha256": "0" * 64}}), "safe relative"),
        (lambda d: d["inputs"]["package_inputs"]["heads"]["files"].append("results/nope.csv"), "absent from the inventory"),
        (lambda d: d["inputs"]["package_inputs"]["heads"]["models"].update(ghost="all"), "unknown models"),
    ],
)
def test_structure_validation_rejects(real_design: contract.Design, edit: Any, message: str) -> None:
    with pytest.raises(contract.Round3Error, match=message):
        contract.load_design(_mutated(real_design, edit))


def test_non_finite_constants_are_rejected(real_design: contract.Design) -> None:
    text = real_design.raw.decode().replace('"retained_max_mb": 100', '"retained_max_mb": NaN', 1)
    with pytest.raises(contract.Round3Error, match="non-finite"):
        contract.load_design(text.encode())
    with pytest.raises(ValueError, match="not JSON compliant"):
        contract.encode_design({"x": float("nan")})


# --------------------------------------------------------------------------- streams


def test_streams_are_deterministic_and_independent(real_design: contract.Design) -> None:
    first = contract.stream(real_design, "heads", "sign_flip").integers(0, 2, size=64)
    again = contract.stream(real_design, "heads", "sign_flip").integers(0, 2, size=64)
    assert np.array_equal(first, again)
    others = [
        contract.stream(real_design, "heads", "block_bootstrap").integers(0, 2**31, size=8),
        contract.stream(real_design, "heads", "label_permutation").integers(0, 2**31, size=8),
        contract.stream(real_design, "native", "block_bootstrap").integers(0, 2**31, size=8),
        contract.stream(real_design, "transfer", "block_bootstrap").integers(0, 2**31, size=8),
        contract.stream(real_design, "prediction", "block_bootstrap").integers(0, 2**31, size=8),
    ]
    assert len({tuple(int(v) for v in o) for o in others}) == len(others)
    expected = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(entropy=20261223, spawn_key=(0, 1)))
    ).integers(0, 2, size=64)
    assert np.array_equal(first, expected)
    with pytest.raises(contract.Round3Error, match="no stream"):
        contract.stream(real_design, "native", "sign_flip")


def test_frozen_fallback_sample_is_reproducible(real_design: contract.Design) -> None:
    frozen = real_design.data["packages"]["heads"]["fallback"]["reduced_grid"]["frozen_sample_excluding_layer_5"]
    stream_id = real_design.data["protocol"]["streams"]["heads"]["fallback_head_sampling"]
    again = contract.fallback_head_sample(20261223, stream_id, layers=12, heads=12, selected_layer=5, per_layer=3)
    assert frozen == again
    assert len(frozen) == 33
    assert {layer for layer, _ in frozen} == set(range(12)) - {5}
    assert all(len({h for layer, h in frozen if layer == lay}) == 3 for lay in {layer for layer, _ in frozen})
    assert 12 + len(frozen) == real_design.data["packages"]["heads"]["fallback"]["reduced_grid"]["heads"] == 45


# --------------------------------------------------------------------------- hashing and inputs


def test_file_digests_lf_normalization_across_chunk_boundary(tmp_path: Path) -> None:
    chunk = 1 << 22
    body = b"a" * (chunk - 1) + b"\r\n" + b"tail\r\nmore\rlone"
    path = tmp_path / "boundary.csv"
    path.write_bytes(body)
    digests = contract.file_digests(path)
    assert digests["sha256"] == contract.sha256_bytes(body)
    assert digests["sha256_lf"] == contract.sha256_bytes(body.replace(b"\r\n", b"\n"))
    assert "sha256_lf" not in contract.file_digests(tmp_path / "boundary.csv", text=False)


def _synthetic(tmp_path: Path, real: contract.Design, files: dict[str, bytes]) -> tuple[contract.Design, Path]:
    root = tmp_path / "repo"
    for relpath, body in files.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_bytes(body)
    data = copy.deepcopy(real.data)
    inventory = {relpath: contract.file_digests(root / relpath) for relpath in files}
    data["inputs"]["files"] = inventory
    data["inputs"]["models"] = {}
    data["inputs"]["legacy_source"] = {}
    data["inputs"]["package_inputs"] = {
        name: {"files": sorted(files), "models": {}} for name in contract.PACKAGES
    }
    raw = contract.encode_design(data)
    return contract.load_design(raw), root


def test_input_verification_detects_changes(tmp_path: Path, real_design: contract.Design) -> None:
    design, root = _synthetic(tmp_path, real_design, {"data/a.csv": b"x,y\n1,2\n", "data/b.json": b'{"k": 1}\n'})
    assert contract.verify_inputs(design, root, contract.PACKAGES) == []
    (root / "data/b.json").write_bytes(b'{"k": 2}\n')
    problems = contract.verify_inputs(design, root, ["heads"])
    assert len(problems) == 1 and "data/b.json" in problems[0]
    (root / "data/a.csv").unlink()
    assert any("missing" in p for p in contract.verify_inputs(design, root, ["native"]))


def test_input_verification_line_ending_policy(tmp_path: Path, real_design: contract.Design) -> None:
    design, root = _synthetic(tmp_path, real_design, {"data/a.csv": b"x,y\n1,2\n"})
    (root / "data/a.csv").write_bytes(b"x,y\r\n1,2\r\n")
    assert contract.verify_inputs(design, root, ["heads"]) == []
    assert contract.verify_inputs(design, root, ["heads"], allow_lf_normalized=False)


def test_model_inventory_detects_missing_snapshot_and_changed_file(tmp_path: Path, real_design: contract.Design) -> None:
    design, root = _synthetic(tmp_path, real_design, {"data/a.csv": b"x\n1\n"})
    cache = tmp_path / "hf"
    spec = {"repo": "r/m", "cache_dir": "models--r--m", "revision": "r" * 40}
    snapshot = contract.model_snapshot(cache, spec)
    snapshot.mkdir(parents=True)
    (snapshot / "model.bin").write_bytes(b"weights")
    spec_full = {**spec, "files": {"model.bin": contract.file_digests(snapshot / "model.bin", text=False)}}
    data = copy.deepcopy(design.data)
    data["inputs"]["models"] = {"m": spec_full}
    data["inputs"]["package_inputs"]["heads"]["models"] = {"m": "all"}
    pinned = contract.load_design(contract.encode_design(data))
    assert contract.verify_inputs(pinned, root, ["heads"], hf_cache=cache) == []
    (snapshot / "model.bin").write_bytes(b"other!!")
    assert any("model.bin" in p for p in contract.verify_inputs(pinned, root, ["heads"], hf_cache=cache))
    assert any("absent" in p for p in contract.verify_inputs(pinned, root, ["heads"], hf_cache=tmp_path / "none"))


# The design pins ``tools/reproduce_cpu.py`` and ``tools/verify_linux_reports.py`` by hash. The pin is a run-time
# guarantee: it proves that the code that ran Packages A-D was the frozen source. Package E (the evidence builder)
# wired the Round 3 bundle check into CI by editing exactly these two tools after all four runs had finished, so the
# live tree can no longer equal the pin for them. They are verified at the freeze commit and at every run commit
# instead; every other pinned file must still match the pin in the live tree.
POST_RUN_EDITABLE = frozenset({
    "tools/build_paper_artifacts.py",
    "tools/build_venue_materials.py",
    "tools/reproduce_cpu.py",
    "tools/verify_linux_reports.py",
})


def _lf_hash(data: bytes) -> str:
    return contract.sha256_bytes(contract.lf_normalize(data))


def _entry_accepts(entry: dict[str, Any], data: bytes) -> bool:
    """The pin accepts the bytes exactly or, when it records an LF hash, after LF normalization."""
    if len(data) == entry["bytes"] and contract.sha256_bytes(data) == entry["sha256"]:
        return True
    return "sha256_lf" in entry and _lf_hash(data) == entry["sha256_lf"]


def _live_design_for_post_run_check(design: contract.Design) -> contract.Design:
    """The design with the post-run-editable pins replaced by the live files' own digests.

    Only used for the live-tree comparison; those two files are checked against the real pins in git history by
    ``test_post_run_editable_tools_match_the_pins_in_history``. Every other pin is untouched.
    """
    data = copy.deepcopy(design.data)
    for relpath in sorted(POST_RUN_EDITABLE):
        live = contract.file_digests(ROOT / relpath, text="sha256_lf" in data["inputs"]["legacy_source"][relpath])
        data["inputs"]["legacy_source"][relpath] = live
    return contract.Design(raw=design.raw, sha256=design.sha256, data=data)


def test_post_run_editable_is_exactly_four_pinned_tools(real_design: contract.Design) -> None:
    pinned = set(real_design.data["inputs"]["legacy_source"])
    assert POST_RUN_EDITABLE == {
        "tools/build_paper_artifacts.py",
        "tools/build_venue_materials.py",
        "tools/reproduce_cpu.py",
        "tools/verify_linux_reports.py",
    }
    assert POST_RUN_EDITABLE <= pinned
    # No other pinned file (nor any pinned input file) may be exempt from the live-tree comparison.
    exempt = _live_design_for_post_run_check(real_design).data["inputs"]["legacy_source"]
    changed = {p for p, entry in exempt.items() if entry != real_design.data["inputs"]["legacy_source"][p]}
    assert changed <= POST_RUN_EDITABLE
    assert not (POST_RUN_EDITABLE & set(real_design.data["inputs"]["files"]))


# Pinned inputs that are deliberately not in git: the reference genome is large licensed local data under the
# gitignored data/genomes/ directory, and the model snapshots live in the Hugging Face cache. A clean checkout
# (hosted CI) cannot contain them, so their *absence* is tolerated; a present file must still match its pin, and every
# other pinned input must be present and match on every machine.
LOCAL_ONLY_INPUTS = frozenset({"data/genomes/hg38.fa", "data/genomes/hg38.fa.fai"})


def _tolerated_absence(problem: str) -> bool:
    """An absent local-only file or an absent model snapshot. A hash mismatch is never tolerated."""
    if problem.startswith("model ") and problem.endswith(" is absent"):
        return True
    return any(problem == f"{path}: missing" for path in LOCAL_ONLY_INPUTS)


def _git_lines(*args: str) -> set[str]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {line for line in out.splitlines() if line}


def test_local_only_inputs_are_exactly_the_untracked_pinned_files(real_design: contract.Design) -> None:
    pinned = set(real_design.data["inputs"]["files"])
    assert LOCAL_ONLY_INPUTS <= pinned
    try:
        tracked = _git_lines("ls-files")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available in this checkout")
    # The tolerated set is exactly the pinned files that git does not track, and each of them is gitignored data.
    assert pinned - tracked == LOCAL_ONLY_INPUTS
    ignored = _git_lines("check-ignore", *sorted(LOCAL_ONLY_INPUTS))
    assert ignored == LOCAL_ONLY_INPUTS
    # Every pinned legacy-source file is tracked and therefore never exempt.
    assert set(real_design.data["inputs"]["legacy_source"]) <= tracked
    # Nothing but absence is tolerated: a wrong hash for a local-only file or snapshot file is a real problem.
    assert not _tolerated_absence("data/genomes/hg38.fa.fai: SHA-256 00 differs from the frozen 11")
    assert not _tolerated_absence("tools/run_round3_native.py: missing")
    assert _tolerated_absence("data/genomes/hg38.fa.fai: missing")
    assert _tolerated_absence("model dnabert2: snapshot directory x is absent")


def test_local_only_input_present_with_wrong_content_is_caught(real_design: contract.Design, tmp_path: Path) -> None:
    for relpath in LOCAL_ONLY_INPUTS:
        (tmp_path / relpath).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relpath).write_bytes(b"not the genome")
    problems = contract.verify_inputs(real_design, tmp_path, ["native"], hf_cache=tmp_path / "none", include_legacy=False)
    wrong = {p.split(":")[0] for p in problems if "differs" in p}
    assert LOCAL_ONLY_INPUTS <= wrong
    assert not any(_tolerated_absence(p) for p in problems if "differs" in p)


def test_real_inputs_match_frozen_hashes(real_design: contract.Design) -> None:
    # Everything except the two post-run-editable tools is compared with the pin in the live tree.
    problems = contract.verify_inputs(
        _live_design_for_post_run_check(real_design),
        ROOT,
        contract.PACKAGES,
        hf_cache=tmp_cache_absent(),
        max_bytes=64 * 1024 * 1024,
    )
    # Only the local-only data and the model snapshots may be absent on a clean checkout; every input that is present
    # (on a machine with the genome and the cache, all of them) must match its pin, and everything tracked must be there.
    assert [p for p in problems if not _tolerated_absence(p)] == []
    absent_local = [p for p in problems if _tolerated_absence(p)]
    if not (ROOT / "data/genomes/hg38.fa.fai").is_file():
        assert absent_local, "the local-only file is absent, so its absence must have been reported"
    # The live-tree comparison must still catch a changed pinned file that is not allowlisted.
    legacy = real_design.data["inputs"]["legacy_source"]
    victim = min(set(legacy) - POST_RUN_EDITABLE)
    data = copy.deepcopy(real_design.data)
    data["inputs"]["legacy_source"][victim] = {**legacy[victim], "sha256": "0" * 64, "sha256_lf": "0" * 64}
    tampered = contract.Design(raw=real_design.raw, sha256=real_design.sha256, data=data)
    caught = contract.verify_inputs(
        _live_design_for_post_run_check(tampered), ROOT, [], hf_cache=tmp_cache_absent(), max_bytes=64 * 1024 * 1024
    )
    assert any(victim in p for p in caught)


def test_post_run_editable_tools_match_the_pins_in_history(real_design: contract.Design) -> None:
    """The post-run-editable tools equal the frozen pin at the freeze commit and at every Package A-D run commit."""
    try:
        freeze_commit = contract.find_freeze_commit(ROOT, contract.BASE_SHA, "HEAD")
    except contract.Round3Error:
        pytest.skip("the freeze commit is not in this checkout's history")
    legacy = real_design.data["inputs"]["legacy_source"]
    for relpath in sorted(POST_RUN_EDITABLE):
        assert _entry_accepts(legacy[relpath], contract.git_show(ROOT, freeze_commit, relpath)), f"{relpath} at the freeze commit"
    receipts = sorted((ROOT / "paper/round3").glob("*/receipts/started_*.json"))
    if not receipts:
        pytest.skip("no run receipts in this checkout")
    commits: set[str] = set()
    for receipt in receipts:
        gate = json.loads(receipt.read_text(encoding="utf-8")).get("gate", {})
        head = str(gate.get("head_commit", ""))
        assert head, f"{receipt.name} records no run commit"
        commits.add(contract.resolve_commit(ROOT, head))
    assert len(commits) >= 1
    for commit in sorted(commits):
        for relpath in sorted(POST_RUN_EDITABLE):
            assert _entry_accepts(legacy[relpath], contract.git_show(ROOT, commit, relpath)), f"{relpath} at run commit {commit}"


def tmp_cache_absent() -> Path:
    return contract.hf_cache_dir()


# --------------------------------------------------------------------------- memberships and scorer


@pytest.fixture(scope="module")
def membership_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("members")
    names = [
        "results/hardened/ctcf/ctcf_case_control.tsv",
        "results/hardened/ctcf/interventions/confirmation_pair_effects.csv",
        "results/hardened/ctcf/interventions/controlled_pairs.jsonl",
        "results/mapped_variant/cases.json",
        "results/mapped_variant/scores.json",
        "paper/figures/historical_correspondence.json",
        *[v["source"] for v in json.loads((ROOT / contract.DESIGN_RELPATH).read_text())["memberships"]["correspondence"].values()],
    ]
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, root / name)
    return root


@pytest.mark.artifact
def test_memberships_recompute_to_frozen_values(real_design: contract.Design) -> None:
    assert contract.verify_memberships(real_design, ROOT) == []


@pytest.mark.artifact
def test_inconsistent_memberships_are_rejected(
    tmp_path: Path, membership_root: Path, real_design: contract.Design
) -> None:
    root = tmp_path / "copy"
    shutil.copytree(membership_root, root)
    assert contract.verify_memberships(real_design, root) == []
    cohort = root / "results/hardened/ctcf/ctcf_case_control.tsv"
    lines = cohort.read_text(encoding="utf-8").splitlines(keepends=True)
    cohort.write_text("".join(lines[:-1]), encoding="utf-8")
    problems = contract.verify_memberships(real_design, root)
    assert any("ctcf_cohort.rows" in p for p in problems)
    shutil.copyfile(membership_root / "results/hardened/ctcf/ctcf_case_control.tsv", cohort)
    cases = root / "results/mapped_variant/cases.json"
    data = json.loads(cases.read_text(encoding="utf-8"))
    data[3]["cluster"] += 100
    cases.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(contract.Round3Error, match="cluster mismatch"):
        contract.compute_memberships(root)


@pytest.mark.artifact
def test_duplicated_confirmation_edit_changes_membership(
    tmp_path: Path, membership_root: Path, real_design: contract.Design
) -> None:
    root = tmp_path / "dup"
    shutil.copytree(membership_root, root)
    effects = root / "results/hardened/ctcf/interventions/confirmation_pair_effects.csv"
    lines = effects.read_text(encoding="utf-8").splitlines(keepends=True)
    effects.write_text("".join(lines + [lines[1]]), encoding="utf-8")
    # A duplicated row leaves the edit set unchanged but is caught by the role-pairing identity of the counts.
    members = contract.compute_memberships(root)["confirmation"]
    assert members["edits"] == 135
    effects.write_text("".join(lines[:1] + lines[2:]), encoding="utf-8")
    problems = contract.verify_memberships(real_design, root)
    assert any("confirmation" in p for p in problems)


@pytest.mark.artifact
def test_scorer_reconstruction_reproduces_frozen_digest(real_design: contract.Design) -> None:
    from test_round3_prediction import L2_REFERENCE, _digest_of_reference, reference_blas_environment

    problems = contract.verify_scorer(real_design, ROOT)
    if not reference_blas_environment():
        # Bitwise digests of L2 fits are not portable across BLAS kernels (docs/round3_evidence.md, finding 2): off the
        # reference BLAS only the digest comparison is relaxed. The selected C and every validation AUROC are still
        # compared, and the stored reference coefficients are required to hash to this very frozen digest.
        frozen_digest = real_design.data["scorer_reconstruction"]["classifier_sha256"]
        reference = json.loads(L2_REFERENCE.read_text(encoding="utf-8"))["sets"]["residual"]
        assert _digest_of_reference(reference) == frozen_digest
        problems = [p for p in problems if not p.startswith("scorer digest ")]
    assert problems == []
    frozen = copy.deepcopy(real_design.data)
    frozen["scorer_reconstruction"]["classifier_sha256"] = "0" * 64
    changed = contract.load_design(contract.encode_design(frozen))
    assert any("scorer digest" in p for p in contract.verify_scorer(changed, ROOT))


# --------------------------------------------------------------------------- git


class Repo:
    def __init__(self, path: Path, real: contract.Design) -> None:
        self.path = path
        path.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        self.write(".gitignore", "src/ignored_*.py\n__pycache__/\n")
        self.write("src/__init__.py", "")
        self.write("src/mod.py", "X = 1\n")
        self.write("tools/tool.py", "Y = 1\n")
        self.write("results/archive.csv", "a,b\n1,2\n")
        self.write("docs/IMPROVEMENT_PLAN_R3.md", "plan\n")
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD")
        data = copy.deepcopy(real.data)
        data["base_sha"] = self.base
        data["inputs"]["legacy_source"] = {
            relpath: contract.file_digests(path / relpath) for relpath in ("src/__init__.py", "src/mod.py", "tools/tool.py")
        }
        data["inputs"]["ignored_local_tools"] = []
        data["amendments"] = []  # the synthetic repository freezes the design before any amendment
        self.design = contract.load_design(contract.encode_design(data))

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", *GIT_ENV, *args], cwd=self.path, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def write(self, relpath: str, text: str | bytes) -> None:
        target = self.path / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text if isinstance(text, bytes) else text.encode())

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

    def reviews_text(
        self, design: contract.Design | None = None, *, status: str = "FROZEN", verdict: str = "approved"
    ) -> str:
        digest = (design or self.design).sha256
        return (
            f"# R\n\nStatus: {status}\n\nFrozen design SHA-256 (CRLF read as LF): `{digest}`\n\n"
            "## Reviewers\n\n| Reviewer | Package | Scope | Status |\n| --- | --- | --- | --- |\n"
            f"| A | A | scope | {verdict} |\n| B | B | scope | approved |\n\n"
            "## Checklist\n\n- [ ] flipped to `Status: FROZEN` and not `Status: DRAFT`\n"
        )

    def freeze(self, reviews: str | None = None, design: bytes | None = None) -> str:
        self.write(contract.DESIGN_RELPATH, self.design.raw if design is None else design)
        self.write(contract.REVIEWS_RELPATH, self.reviews_text() if reviews is None else reviews)
        return self.commit("freeze")

    def amend(
        self,
        package: str,
        edit: Any,
        *,
        status: str = "FROZEN",
        parent: str | None = None,
        entries: int = 1,
    ) -> tuple[contract.Design, str]:
        current = contract.load_design_path(self.path / contract.DESIGN_RELPATH)
        data = copy.deepcopy(current.data)
        edit(data)
        for _ in range(entries):
            data["amendments"].append(
                {
                    "date": "2026-12-24",
                    "package": package,
                    "parent_design_sha256": parent or current.sha256,
                    "text": "dated resource amendment",
                }
            )
        new = contract.load_design(contract.encode_design(data))
        self.write(contract.DESIGN_RELPATH, new.raw)
        self.write(contract.REVIEWS_RELPATH, self.reviews_text(new, status=status))
        return new, self.commit(f"amend {package}")


@pytest.fixture
def repo(tmp_path: Path, real_design: contract.Design) -> Repo:
    return Repo(tmp_path / "git", real_design)


def test_git_gate_accepts_a_proper_freeze(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/heads/later.json", "{}")
    repo.commit("outcome after freeze")
    receipt = contract.verify_git(repo.path, repo.design, freeze_commit)
    assert receipt["freeze_commit"] == freeze_commit
    assert receipt["base_commit"] == repo.base
    assert receipt["source_clean"] is True


def test_git_gate_derives_the_freeze_commit(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    assert contract.verify_git(repo.path, repo.design)["freeze_commit"] == freeze_commit
    repo.write(contract.REVIEWS_RELPATH, repo.reviews_text() + "\nAn added sentence.\n")
    later = repo.commit("reviews edited later")
    with pytest.raises(contract.Round3Error, match="first qualifying commit"):
        contract.verify_git(repo.path, repo.design, later)
    assert contract.verify_git(repo.path, repo.design, freeze_commit)["freeze_commit"] == freeze_commit


def test_git_gate_rejects_draft_reviews_and_unstructured_markers(repo: Repo) -> None:
    draft = repo.freeze(reviews=repo.reviews_text(status="DRAFT"))
    with pytest.raises(contract.Round3Error, match="still marked DRAFT"):
        contract.verify_git(repo.path, repo.design, draft)
    with pytest.raises(contract.Round3Error, match="no commit after the base"):
        contract.verify_git(repo.path, repo.design)
    # The words in prose or in a checklist item never count as a status.
    prose = "# R\n\n- [ ] flipped to `Status: FROZEN`\nSee Status: FROZEN in prose.\n"
    nothing = repo.freeze(reviews=prose)
    with pytest.raises(contract.Round3Error, match="lack the FROZEN marker"):
        contract.verify_git(repo.path, repo.design, nothing)
    twice = repo.freeze(reviews=repo.reviews_text() + "\nStatus: DRAFT\n")
    with pytest.raises(contract.Round3Error, match="more than one 'Status:' line"):
        contract.verify_git(repo.path, repo.design, twice)


def test_git_gate_rejects_unrecorded_design_hash_and_unapproved_reviewers(repo: Repo) -> None:
    wrong = repo.reviews_text().replace(repo.design.sha256, "0" * 64)
    freeze_commit = repo.freeze(reviews=wrong)
    with pytest.raises(contract.Round3Error, match="record design SHA-256"):
        contract.verify_git(repo.path, repo.design, freeze_commit)
    pending = repo.freeze(reviews=repo.reviews_text(verdict="pending"))
    with pytest.raises(contract.Round3Error, match="without an approved verdict"):
        contract.verify_git(repo.path, repo.design, pending)
    empty = repo.reviews_text().split("## Reviewers")[0] + "## Reviewers\n\n| Reviewer | Status |\n| --- | --- |\n"
    none_listed = repo.freeze(reviews=empty)
    with pytest.raises(contract.Round3Error, match="list no reviewer"):
        contract.verify_git(repo.path, repo.design, none_listed)


def test_git_gate_rejects_design_changed_after_freeze_without_amendment(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    data = copy.deepcopy(repo.design.data)
    data["protocol"]["bootstrap_draws"] = 5000
    edited = contract.load_design(contract.encode_design(data))
    repo.write(contract.DESIGN_RELPATH, edited.raw)
    repo.commit("edit design after freeze")
    with pytest.raises(contract.Round3Error, match="without appending exactly one amendment"):
        contract.verify_git(repo.path, edited, freeze_commit)


def test_git_gate_rejects_freeze_that_is_not_a_descendant_of_base(repo: Repo) -> None:
    repo.git("checkout", "-q", "-b", "side", repo.base)
    repo.git("commit", "-q", "--allow-empty", "-m", "unrelated base")
    repo.git("checkout", "-q", "main")
    freeze_commit = repo.freeze()
    repo.git("checkout", "-q", "side")
    with pytest.raises(contract.Round3Error, match="not an ancestor of HEAD"):
        contract.verify_git(repo.path, repo.design, freeze_commit)
    with pytest.raises(contract.Round3Error, match="new commit after the base"):
        contract.verify_git(repo.path, repo.design, repo.base)


def test_git_gate_rejects_unfrozen_or_future_commit(repo: Repo) -> None:
    head = repo.git("rev-parse", "HEAD")
    with pytest.raises(contract.Round3Error, match="new commit after the base"):
        contract.verify_git(repo.path, repo.design, head)
    freeze_commit = repo.freeze()
    repo.git("reset", "-q", "--hard", repo.base)
    with pytest.raises(contract.Round3Error, match="not an ancestor of HEAD"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_git_gate_rejects_outputs_inside_the_freeze_commit(repo: Repo) -> None:
    repo.write("paper/round3/native/summary.json", "{}")
    freeze_commit = repo.freeze()
    with pytest.raises(contract.Round3Error, match="already contains Round 3 outputs"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


@pytest.mark.parametrize("relpath", ["src/mod.py", "tools/tool.py", "docs/IMPROVEMENT_PLAN_R3.md"])
def test_git_gate_rejects_dirty_or_untracked_source(repo: Repo, relpath: str) -> None:
    freeze_commit = repo.freeze()
    repo.write(relpath, "changed\n")
    with pytest.raises(contract.Round3Error, match="not clean"):
        contract.verify_git(repo.path, repo.design, freeze_commit)
    repo.git("checkout", "--", relpath)
    repo.write("src/new_module.py", "Z = 1\n")
    with pytest.raises(contract.Round3Error, match="not clean"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_git_gate_rejects_changed_archive(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("results/archive.csv", "a,b\n1,3\n")
    repo.commit("tamper")
    with pytest.raises(contract.Round3Error, match="archived evidence differs"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_git_gate_rejects_uncommitted_archive_change(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("results/new.csv", "a\n")
    with pytest.raises(contract.Round3Error, match="uncommitted changes"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_real_repository_gate_refuses_wrong_pins_and_non_freeze_commits(real_design: contract.Design) -> None:
    with pytest.raises(contract.Round3Error, match="new commit after the base"):
        contract.verify_git(ROOT, real_design, contract.BASE_SHA)
    with pytest.raises(contract.Round3Error, match="expected_design_sha256 is required"):
        contract.verify_run("heads")
    with pytest.raises(contract.Round3Error, match="differs from the pinned"):
        contract.verify_run("heads", expected_design_sha256="0" * 64)


# --------------------------------------------------------------------------- outputs


def test_output_allowlist_and_overwrite_protection(tmp_path: Path, real_design: contract.Design) -> None:
    ok = ["paper/round3/heads/effects.csv", "paper/round3/heads/receipts/run.json", ".round3-tmp/heads/cache.npz"]
    assert contract.check_outputs_allowed(real_design, "heads", ok) == []
    bad = [
        "paper/round3/native/effects.csv",
        "results/new.csv",
        "paper/round3/heads/figure.pdf",
        "paper/round3/heads/../native/x.csv",
        "/abs/path.csv",
        "paper/round3/heads",
    ]
    problems = contract.check_outputs_allowed(real_design, "heads", bad)
    assert len(problems) == len(bad)
    existing = tmp_path / "paper/round3/heads/effects.csv"
    existing.parent.mkdir(parents=True)
    existing.write_text("keep")
    with pytest.raises(contract.Round3Error, match="refusing to overwrite"):
        contract.assert_no_overwrite(tmp_path, ["paper/round3/heads/effects.csv"])
    contract.assert_no_overwrite(tmp_path, ["paper/round3/heads/other.csv"])


def test_failure_receipts_are_never_overwritten(tmp_path: Path, real_design: contract.Design) -> None:
    first = contract.write_failure_receipt(tmp_path, real_design, "native", {"error": "one"})
    second = contract.write_failure_receipt(tmp_path, real_design, "native", {"error": "two"})
    assert first != second
    assert json.loads(first.read_text())["error"] == "one"
    assert json.loads(second.read_text())["error"] == "two"
    assert first.parent == tmp_path / "paper/round3/native/receipts/failed"


# --------------------------------------------------------------------------- tool


def test_build_refuses_to_overwrite(tmp_path: Path) -> None:
    existing = tmp_path / "design.json"
    existing.write_text("keep")
    with pytest.raises(contract.Round3Error, match="refusing to overwrite"):
        freeze.build(existing)
    assert existing.read_text() == "keep"


@pytest.mark.artifact
def test_quick_check_and_cli(
    real_design: contract.Design, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``check --quick`` compares the live tree with every pin; the two post-run-editable tools are verified against
    # their real pins in git history instead (test_post_run_editable_tools_match_the_pins_in_history).
    original = contract.verify_inputs

    def verify_inputs(design: contract.Design, *args: Any, **kwargs: Any) -> list[str]:
        # The local-only genome files and model snapshots are absent on a clean checkout; see LOCAL_ONLY_INPUTS.
        return [p for p in original(_live_design_for_post_run_check(design), *args, **kwargs) if not _tolerated_absence(p)]

    monkeypatch.setattr(contract, "verify_inputs", verify_inputs)
    freeze.check(ROOT / contract.DESIGN_RELPATH, quick=True)
    monkeypatch.undo()
    assert freeze.main(["hash"]) == 0
    assert capsys.readouterr().out.strip() == real_design.sha256
    assert freeze.main(["verify", "--package", "native", "--design-sha256", "0" * 64, "--entry-point", "src/round3_contract.py"]) == 1
    assert "error:" in capsys.readouterr().err


def test_plan_hash_matches_committed_plan(real_design: contract.Design) -> None:
    plan = (ROOT / contract.PLAN_RELPATH).read_bytes()
    assert contract.sha256_lf_bytes(plan) == real_design.data["plan_sha256_lf"]
    text = plan.decode("utf-8")
    assert "UNVERIFIED for the owner" in text
    assert "f81cb89e1f5df5ff4ace48af309c5c78ffbc990f" in text.splitlines()[0]


# --------------------------------------------------------------------------- pinned source and gate (R1)


def test_git_gate_pins_every_base_source_file(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("src/round3_new.py", "Z = 1\n")  # an addition is allowed
    repo.write("tools/run_round3_new.py", "W = 1\n")
    repo.commit("additions")
    assert contract.verify_git(repo.path, repo.design, freeze_commit)["source_clean"] is True


@pytest.mark.parametrize("relpath", ["src/mod.py", "tools/tool.py", "src/__init__.py"])
def test_git_gate_rejects_modified_pinned_source(repo: Repo, relpath: str) -> None:
    freeze_commit = repo.freeze()
    repo.write(relpath, "changed = 1\n")
    repo.commit("modify pinned source")
    with pytest.raises(contract.Round3Error, match="pinned source changed since the base"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_git_gate_rejects_deleted_pinned_source(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    (repo.path / "src/mod.py").unlink()
    repo.commit("delete pinned source")
    with pytest.raises(contract.Round3Error, match="pinned source changed since the base"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_git_gate_rejects_incomplete_source_pin(repo: Repo) -> None:
    data = copy.deepcopy(repo.design.data)
    data["inputs"]["legacy_source"].pop("src/__init__.py")
    short = contract.load_design(contract.encode_design(data))
    freeze_commit = repo.freeze(design=short.raw, reviews=repo.reviews_text(short))
    with pytest.raises(contract.Round3Error, match="pinned source differs from the files tracked at the base"):
        contract.verify_git(repo.path, short, freeze_commit)


def test_git_gate_rejects_ignored_source_files(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("src/ignored_helper.py", "H = 1\n")
    repo.write("src/__pycache__/mod.cpython-314.pyc", b"x")
    with pytest.raises(contract.Round3Error, match="ignored files in src or tools"):
        contract.verify_git(repo.path, repo.design, freeze_commit)
    data = copy.deepcopy(repo.design.data)
    data["inputs"]["ignored_local_tools"] = ["src/ignored_helper.py"]
    tolerant = contract.load_design(contract.encode_design(data))
    repo.write(contract.DESIGN_RELPATH, tolerant.raw)
    # A different design hash than the freeze commit's is not an amendment, so the freeze check itself must fail first.
    with pytest.raises(contract.Round3Error):
        contract.verify_git(repo.path, tolerant, freeze_commit)


def test_git_gate_rejects_gate_change_after_freeze(repo: Repo) -> None:
    repo.write("src/round3_contract.py", "GATE = 1\n")
    repo.write("tools/freeze_round3.py", "TOOL = 1\n")
    repo.commit("add gate")
    freeze_commit = repo.freeze()
    assert contract.verify_git(repo.path, repo.design, freeze_commit)["freeze_commit"] == freeze_commit
    repo.write("src/round3_contract.py", "GATE = 2\n")
    repo.commit("edit gate")
    with pytest.raises(contract.Round3Error, match="the gate changed since the freeze commit"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


def test_real_design_pins_every_base_source_file(real_design: contract.Design) -> None:
    listing = contract.git(ROOT, "ls-tree", "-r", "--name-only", contract.BASE_SHA, "--", "src", "tools").stdout.split()
    assert set(real_design.data["inputs"]["legacy_source"]) == set(listing)
    assert "src/__init__.py" in listing and "src/assay_alignment.py" in listing and "src/native_assay.py" in listing
    assert len(listing) == 96
    # The git-ignored local helpers exist on the planning machine only and are declared, not hashed.
    assert set(real_design.data["inputs"]["ignored_local_tools"]).isdisjoint(listing)


def test_import_closure_of_round3_code_stays_inside_the_pinned_set(real_design: contract.Design) -> None:
    entries = [
        "src/round3_contract.py",
        "tools/freeze_round3.py",
        *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "src").glob("round3_*.py")),
        *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "tools").glob("*round3*.py")),
    ]
    assert contract.verify_import_closure(real_design, ROOT, sorted(set(entries))) == []
    closure = contract.import_closure(ROOT, ["src/round3_contract.py"])
    assert {"src/__init__.py", "src/intervention_study.py", "src/incremental_prediction.py"} <= closure
    # The native runner's alignment helpers are reached through the pinned modules and are therefore pinned.
    assert "src/assay_alignment.py" in contract.import_closure(ROOT, ["src/mapped_variant.py"]) | set(
        real_design.data["inputs"]["legacy_source"]
    )


def test_import_closure_flags_unpinned_and_non_round3_entries(tmp_path: Path, real_design: contract.Design) -> None:
    root = tmp_path / "closure"
    for relpath, body in {
        "src/__init__.py": "",
        "src/pinned.py": "import json\n",
        "src/late.py": "Q = 1\n",
        "src/round3_run.py": "from .pinned import json\nfrom . import late\n",
        "tools/run_round3_x.py": "def go():\n    from src.round3_run import json\n",
        "tools/helper.py": "H = 1\n",
    }.items():
        (root / relpath).parent.mkdir(parents=True, exist_ok=True)
        (root / relpath).write_text(body, encoding="utf-8")
    data = copy.deepcopy(real_design.data)
    data["inputs"]["legacy_source"] = {p: {"bytes": 0, "sha256": "0" * 64} for p in ("src/__init__.py", "src/pinned.py")}
    design = contract.load_design(contract.encode_design(data))
    problems = contract.verify_import_closure(design, root, ["tools/run_round3_x.py"])
    assert problems == ["src/late.py: imported by the runner but neither pinned nor a Round 3 module"]
    assert any("not a Round 3 module name" in p for p in contract.verify_import_closure(design, root, ["tools/helper.py"]))
    assert contract.import_closure(root, ["tools/run_round3_x.py"]) >= {"src/round3_run.py", "src/__init__.py", "src/pinned.py"}


# --------------------------------------------------------------------------- amendments (R5)


def _touch_native(data: dict[str, Any]) -> None:
    data["packages"]["native"]["fallback"]["action"] = "amended action"


def test_amendment_after_other_package_outputs_is_accepted(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/heads/effects.csv", "a\n1\n")
    repo.write("paper/round3/heads/receipts/started_0000.json", "{}")
    repo.commit("package A outputs")
    amended, _ = repo.amend("native", _touch_native)
    receipt = contract.verify_git(repo.path, amended, freeze_commit)
    assert receipt["amendments_applied"] == 1
    assert receipt["freeze_commit"] == freeze_commit
    assert amended.sha256 != repo.design.sha256


def test_amendment_commit_adding_its_own_package_outputs_is_rejected(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/native/summary.json", "{}")
    amended, _ = repo.amend("native", _touch_native)
    with pytest.raises(contract.Round3Error, match="comes after retained outputs of that package"):
        contract.verify_git(repo.path, amended, freeze_commit)


def test_uncommitted_deletion_does_not_reopen_a_package(repo: Repo) -> None:
    repo.freeze()
    repo.write("paper/round3/heads/effects.csv", "a\n1\n")
    repo.commit("outputs")
    assert contract._outputs_other_than_receipts(repo.path, "HEAD", "heads") == ["paper/round3/heads/effects.csv"]
    (repo.path / "paper/round3/heads/effects.csv").unlink()
    assert contract._outputs_other_than_receipts(repo.path, "HEAD", "heads") == ["paper/round3/heads/effects.csv"]
    with pytest.raises(contract.Round3Error, match="entry_points is required"):
        contract.verify_run("heads", expected_design_sha256=contract.load_design_path().sha256)


def test_amendment_after_the_same_package_outputs_is_rejected(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/native/summary.json", "{}")
    repo.commit("package B outputs")
    amended, _ = repo.amend("native", _touch_native)
    with pytest.raises(contract.Round3Error, match="comes after retained outputs of that package"):
        contract.verify_git(repo.path, amended, freeze_commit)


def test_amendment_may_follow_failure_receipts_only(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/native/receipts/failed/failure_0000.json", "{}")
    repo.commit("a failed run")
    amended, _ = repo.amend("native", _touch_native)
    assert contract.verify_git(repo.path, amended, freeze_commit)["amendments_applied"] == 1


@pytest.mark.parametrize(
    ("kwargs", "edit", "message"),
    [
        ({"parent": "1" * 64}, _touch_native, "names parent"),
        ({"status": "DRAFT"}, _touch_native, "still marked DRAFT"),
        ({"entries": 2}, _touch_native, "without appending exactly one amendment"),
        ({}, lambda d: d["protocol"].update(bootstrap_draws=5000), "changes the protocol section"),
        ({}, lambda d: d["packages"]["heads"]["fallback"].update(action="x"), "changes package heads"),
        ({}, lambda d: d["inputs"].update(hash_policy="changed"), "changes the inputs section"),
    ],
)
def test_invalid_amendments_are_rejected(repo: Repo, kwargs: dict[str, Any], edit: Any, message: str) -> None:
    freeze_commit = repo.freeze()
    amended, _ = repo.amend("native", edit, **kwargs)
    with pytest.raises(contract.Round3Error, match=message):
        contract.verify_git(repo.path, amended, freeze_commit)


def test_amendment_entry_structure_is_validated(real_design: contract.Design) -> None:
    for bad in (
        {"date": "24 Dec", "package": "native", "parent_design_sha256": "a" * 64, "text": "t"},
        {"date": "2026-12-24", "package": "zzz", "parent_design_sha256": "a" * 64, "text": "t"},
        {"date": "2026-12-24", "package": "native", "parent_design_sha256": "bad", "text": "t"},
        {"date": "2026-12-24", "package": "native", "parent_design_sha256": "a" * 64, "text": " "},
        {"date": "2026-12-24", "package": "native"},
    ):
        with pytest.raises(contract.Round3Error, match="amendment 1"):  # entry 0 is the committed heads amendment
            contract.load_design(_mutated(real_design, lambda d, bad=bad: d["amendments"].append(bad)))
    good = {"date": "2026-12-24", "package": "native", "parent_design_sha256": "a" * 64, "text": "t"}
    appended = contract.load_design(_mutated(real_design, lambda d: d["amendments"].append(good)))
    assert appended.data["amendments"] == [*real_design.data["amendments"], good]


def test_design_on_disk_must_be_the_last_amendment(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.amend("native", _touch_native)
    with pytest.raises(contract.Round3Error, match="not the design of the last committed amendment"):
        contract.verify_git(repo.path, repo.design, freeze_commit)


# --------------------------------------------------------------------------- run receipts and deleted outputs (N10)


def test_run_once_receipts(tmp_path: Path, real_design: contract.Design) -> None:
    assert contract.pending_runs(tmp_path, real_design, "heads") == []
    first = contract.begin_run(tmp_path, real_design, "heads", {"note": "start"})
    assert first == 0
    assert contract.pending_runs(tmp_path, real_design, "heads") == [0]
    with pytest.raises(contract.Round3Error, match="unfinished runs"):
        contract.begin_run(tmp_path, real_design, "heads", {})
    with pytest.raises(contract.Round3Error, match="never started"):
        contract.finish_run(tmp_path, real_design, "heads", 5, "success", {})
    with pytest.raises(contract.Round3Error, match="unknown run status"):
        contract.finish_run(tmp_path, real_design, "heads", 0, "maybe", {})
    path = contract.finish_run(tmp_path, real_design, "heads", 0, "crashed", {"why": "oom"})
    assert json.loads(path.read_text())["status"] == "crashed"
    with pytest.raises(FileExistsError):
        contract.finish_run(tmp_path, real_design, "heads", 0, "success", {})
    assert contract.pending_runs(tmp_path, real_design, "heads") == []
    assert contract.begin_run(tmp_path, real_design, "heads", {}) == 1
    assert contract.pending_runs(tmp_path, real_design, "native") == []


def test_only_exact_receipt_names_are_exempt_from_the_output_rule(repo: Repo) -> None:
    repo.freeze()
    for path in ("started_0000.json", "finished_0000.json", "failed/failure_0003.json"):
        repo.write(f"paper/round3/heads/receipts/{path}", "{}")
    repo.commit("receipts")
    assert contract._outputs_other_than_receipts(repo.path, "HEAD", "heads") == []
    repo.write("paper/round3/heads/receipts/effects.csv", "a\n")
    repo.write("paper/round3/heads/x/receipts/started_0000.json", "{}")
    repo.commit("disguised outputs")
    assert contract._outputs_other_than_receipts(repo.path, "HEAD", "heads") == [
        "paper/round3/heads/receipts/effects.csv",
        "paper/round3/heads/x/receipts/started_0000.json",
    ]


def test_deleted_committed_outputs_are_detected(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    repo.write("paper/round3/heads/effects.csv", "a\n1\n")
    repo.commit("outputs")
    contract.verify_no_deleted_outputs(repo.path, repo.design, "heads", freeze_commit)
    (repo.path / "paper/round3/heads/effects.csv").unlink()
    repo.commit("delete outputs")
    with pytest.raises(contract.Round3Error, match="were deleted since the freeze"):
        contract.verify_no_deleted_outputs(repo.path, repo.design, "heads", freeze_commit)
    contract.verify_no_deleted_outputs(repo.path, repo.design, "native", freeze_commit)


# --------------------------------------------------------------------------- frozen recipes (R2 to R4 and non-blocking items)


def test_package_a_recipes_are_fully_specified(real_design: contract.Design) -> None:
    heads = real_design.data["packages"]["heads"]
    null = heads["estimands"]["multiplicity_null"]
    assert "rng.integers(0, 2, size=(9999, 45)) * 2 - 1" in null["procedure"]
    assert "raw sequence values" in null["procedure"] and "no centering" in null["procedure"]
    assert "CR0 taken around the flipped mean" in null["procedure"]
    assert "(1 + #{k : M*_k >= |t_h|}) / 10000" in null["adjusted_p"]
    assert "CR0_h < 1e-12" in null["statistic"] and "t_h = 0" in null["statistic"]
    assert "CR1 is not used" in null["statistic"]
    assert "conditional on the assumption" in null["assumptions"] and "not design-based" in null["assumptions"]
    boot = heads["estimands"]["bootstrap_recipe"]
    assert "rng.integers(0, 45, size=(10000, 45))" in boot["resample_array"]
    assert "method='linear'" in boot["interval"]
    p_value = heads["estimands"]["specificity"]["contrasts"]["p_value"]
    assert "min(1, 2 * min((1 + #{theta*_k <= 0}) / (B + 1), (1 + #{theta*_k >= 0}) / (B + 1)))" in p_value
    dependence = heads["estimands"]["readout_dependence"]
    assert dependence["primary_null"]["stream"] == "readout_swap" and "size=512" in dependence["primary_null"]["procedure"]
    assert dependence["sensitivity_null"]["stream"] == "label_permutation"
    assert "studentized_maximum" in dependence["statistics"]
    assert "optimized_vs_single_example" in heads["tolerances"]
    assert heads["tolerances"]["optimized_vs_single_example"]["heads"] == [[5, 8], [0, 0], [11, 0]]
    assert "not comparable to the full-grid contrast" in heads["fallback"]["claims"]
    assert "0.6 to 1.5 hours" in heads["fallback"]["expectation"]
    streams = real_design.data["protocol"]["streams"]["heads"]
    assert len(set(streams.values())) == len(streams)


def test_package_b_recipes_are_fully_specified(real_design: contract.Design) -> None:
    native = real_design.data["packages"]["native"]
    assert "tokenizer.mask_token_id" in native["estimands"]["context_ablation"]["rule"]
    detectable = native["estimands"]["detectable"]["definition"]
    assert "lower bound above 0" in detectable and "strong-minus-weak" in detectable
    assert "detectable" in native["claim_boundary"]
    tolerances = native["tolerances"]
    assert tolerances["maximum_logit_implementation_check_abs"] == 2e-4
    assert "1e-6 + 1e-3 * JS_archived" in tolerances["archived_js_replay"]["rule"]
    assert "archived_divergence_replay_abs" not in tolerances
    assert "weakly checked" in tolerances["archived_js_replay"]["weak_check"]
    assert "diagnostic" in native["estimands"]["floor_exceedance"]["role"]
    assert "sham scale" in native["claim_boundary"] or "archived sham scale" in native["claim_boundary"]
    assert "head 0/0" in native["estimands"]["numerical_floors"]["identity_hook"]
    assert "5/8" in native["estimands"]["numerical_floors"]["identity_hook"]


def test_package_c_and_d_recipes_are_fully_specified(real_design: contract.Design) -> None:
    transfer = real_design.data["packages"]["transfer"]
    representation = transfer["estimands"]["prediction_transfer"]["representation"]
    assert "outputs.hidden_states[-1]" in representation and "emb_layer_norm_after" in representation
    assert "probe_layer=11 of 12 layer outputs is already the last layer" in representation
    assert transfer["grids"]["layer"] == "hidden_states[-1]"
    expectation = transfer["estimands"]["tokenizer_correspondence"]["expectation"]
    assert "about 100% by construction" in expectation
    assert "edit-local token width" in transfer["estimands"]["tokenizer_correspondence"]["edit_local"]
    elastic = real_design.data["packages"]["prediction"]["estimands"]["elastic_net"]
    assert "penalty" in elastic["model"] and "penalty='elasticnet'" in elastic["model"]
    assert "no penalty argument" in elastic["model"]
    assert "never tuned" in elastic["solver_policy"] and "provisional" in elastic["solver_policy"]
    assert "exact float equality" in elastic["ties"]


def test_timing_protocol_is_frozen(real_design: contract.Design) -> None:
    timing = real_design.data["protocol"]["timing_protocol"]
    assert timing["heads"]["trigger_hours"] == 12 and timing["native"]["trigger_hours"] == 3
    assert "144 * 135" in timing["heads"]["projection"] and "438 * 7" in timing["native"]["projection"]
    streams = real_design.data["protocol"]["streams"]
    assert "timing_sequences" in streams["heads"] and "timing_sequences" in streams["native"]
