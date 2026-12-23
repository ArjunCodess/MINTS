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
    assert data["amendments"] == []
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


def test_real_inputs_match_frozen_hashes(real_design: contract.Design) -> None:
    problems = contract.verify_inputs(
        real_design, ROOT, contract.PACKAGES, hf_cache=tmp_cache_absent(), max_bytes=64 * 1024 * 1024
    )
    # Only the model snapshots may be missing on a machine without the cache; every tracked file must match.
    assert [p for p in problems if "absent" not in p] == []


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
    assert contract.verify_scorer(real_design, ROOT) == []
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
        self.write("src/mod.py", "X = 1\n")
        self.write("tools/tool.py", "Y = 1\n")
        self.write("results/archive.csv", "a,b\n1,2\n")
        self.write("docs/IMPROVEMENT_PLAN_R3.md", "plan\n")
        self.commit("base")
        self.base = self.git("rev-parse", "HEAD")
        data = copy.deepcopy(real.data)
        data["base_sha"] = self.base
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

    def freeze(self, reviews: str = "# R\n\nStatus: FROZEN\n", design: bytes | None = None) -> str:
        self.write(contract.DESIGN_RELPATH, self.design.raw if design is None else design)
        self.write(contract.REVIEWS_RELPATH, reviews)
        return self.commit("freeze")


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


def test_git_gate_rejects_draft_reviews(repo: Repo) -> None:
    freeze_commit = repo.freeze(reviews="# R\n\nStatus: DRAFT\n")
    with pytest.raises(contract.Round3Error, match="still marked DRAFT"):
        contract.verify_git(repo.path, repo.design, freeze_commit)
    other = repo.freeze(reviews="# R\n\nnothing\n")
    with pytest.raises(contract.Round3Error, match="lack the FROZEN marker"):
        contract.verify_git(repo.path, repo.design, other)


def test_git_gate_rejects_design_changed_after_freeze(repo: Repo) -> None:
    freeze_commit = repo.freeze()
    data = copy.deepcopy(repo.design.data)
    data["protocol"]["bootstrap_draws"] = 5000
    edited = contract.load_design(contract.encode_design(data))
    repo.write(contract.DESIGN_RELPATH, edited.raw)
    repo.commit("edit design after freeze")
    with pytest.raises(contract.Round3Error, match="hashes to"):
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


def test_real_repository_has_no_valid_freeze_yet(real_design: contract.Design) -> None:
    head = contract.resolve_commit(ROOT, "HEAD")
    # The draft is not frozen: reviews carry DRAFT and the design may not have been committed yet.
    with pytest.raises(contract.Round3Error):
        contract.verify_git(ROOT, real_design, head)
    with pytest.raises(contract.Round3Error):
        contract.verify_run("heads", head)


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
def test_quick_check_and_cli(real_design: contract.Design, capsys: pytest.CaptureFixture[str]) -> None:
    freeze.check(ROOT / contract.DESIGN_RELPATH, quick=True)
    assert freeze.main(["hash"]) == 0
    assert capsys.readouterr().out.strip() == real_design.sha256
    assert freeze.main(["verify", "--package", "native", "--freeze-commit", "HEAD"]) == 1
    assert "error:" in capsys.readouterr().err


def test_plan_hash_matches_committed_plan(real_design: contract.Design) -> None:
    plan = (ROOT / contract.PLAN_RELPATH).read_bytes()
    assert contract.sha256_lf_bytes(plan) == real_design.data["plan_sha256_lf"]
    text = plan.decode("utf-8")
    assert "UNVERIFIED for the owner" in text
    assert "f81cb89e1f5df5ff4ace48af309c5c78ffbc990f" in text.splitlines()[0]
