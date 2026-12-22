"""Command line for the reusable clustered paired-difference calibration benchmark.

This is a thin wrapper around :func:`src.round2_benchmark.run_benchmark`. It
reads the frozen design (``paper/round2/design.json`` by default), runs the
``smoke`` or ``full`` profile and prints a compact summary of the null cells.
It never touches the saved archive tables: every value is simulated in
standardized units and the only archive-derived input is the cluster-size
multiset declared in the design's ``archive`` layout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
import typing
from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

from . import round2_benchmark as benchmark

DEFAULT_DESIGN = Path(__file__).resolve().parents[1] / "paper" / "round2" / "design.json"
PROFILES = ("smoke", "full")


class BenchmarkCliError(Exception):
    """A problem with the design file or its contents, reported without a traceback."""


def _convert(annotation: Any, value: Any, where: str) -> Any:
    """Convert a JSON value to the annotated type used by the benchmark dataclasses."""
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union or origin is types.UnionType:
        if value is None and type(None) in args:
            return None
        member = [arg for arg in args if arg is not type(None)]
        return _convert(member[0], value, where)
    if origin is typing.Literal:
        if value not in args:
            raise BenchmarkCliError(f"{where}: {value!r} is not one of {list(args)}")
        return value
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _construct(annotation, value, where)
    if origin is tuple:
        if not isinstance(value, list):
            raise BenchmarkCliError(f"{where}: expected an array")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], item, f"{where}[{i}]") for i, item in enumerate(value))
        if len(args) != len(value):
            raise BenchmarkCliError(f"{where}: expected {len(args)} items")
        return tuple(_convert(a, item, f"{where}[{i}]") for i, (a, item) in enumerate(zip(args, value)))
    if annotation is bool:
        if type(value) is not bool:
            raise BenchmarkCliError(f"{where}: expected a boolean")
        return value
    if annotation is int:
        if type(value) is not int:
            raise BenchmarkCliError(f"{where}: expected an integer")
        return value
    if annotation is float:
        if type(value) not in (int, float):
            raise BenchmarkCliError(f"{where}: expected a number")
        return float(value)
    if annotation is str:
        if type(value) is not str:
            raise BenchmarkCliError(f"{where}: expected a string")
        return value
    raise BenchmarkCliError(f"{where}: unsupported annotation {annotation!r}")


def _construct(cls: Any, data: Any, where: str, extra: dict[str, Any] | None = None) -> Any:
    """Build a keyword-only dataclass, rejecting unknown and missing keys."""
    if not isinstance(data, dict):
        raise BenchmarkCliError(f"{where}: expected an object")
    supplied = dict(extra or {})
    names = [field.name for field in fields(cls) if field.init]
    unknown = sorted(set(data) - set(names))
    missing = sorted(set(names) - set(data) - set(supplied))
    if unknown or missing:
        raise BenchmarkCliError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    hints = typing.get_type_hints(cls)
    kwargs = {name: _convert(hints[name], data[name], f"{where}.{name}") for name in data}
    kwargs.update(supplied)
    return cls(**kwargs)


def load_design(path: Path, profile: str) -> tuple[benchmark.BenchmarkDesign, str]:
    """Return the benchmark design for ``profile`` and the SHA-256 of the design bytes."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise BenchmarkCliError(
            f"cannot read the design file {path} ({error.strerror or error}); "
            "pass --design PATH, for example paper/round2/design.json from a repository checkout"
        ) from error
    try:
        data = json.loads(raw)
    except ValueError as error:
        raise BenchmarkCliError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("benchmark"), dict):
        raise BenchmarkCliError(f"{path} has no 'benchmark' object")
    design = _construct(
        benchmark.BenchmarkDesign, data["benchmark"], "benchmark", extra={"profile": profile}
    )
    return design, hashlib.sha256(raw).hexdigest()


def archive_cluster_sizes(design: benchmark.BenchmarkDesign) -> list[int]:
    """Expand the design's archive layout into the cluster-size multiset."""
    layouts = [layout for layout in design.layouts if layout.name == benchmark.ARCHIVE_LAYOUT]
    if len(layouts) != 1:
        raise BenchmarkCliError("the design must declare exactly one 'archive' layout")
    return [item.size for item in layouts[0].size_counts for _ in range(item.count)]


def summary_lines(result: benchmark.BenchmarkResult, design: benchmark.BenchmarkDesign) -> list[str]:
    """Format the null-effect cells (type I error and coverage) as a text table."""
    layout_names = {layout.id: layout.name for layout in design.layouts}
    header = f"{'layout':<30} {'regime':<32} {'method':<29} {'type I':>7} {'MC 95% interval':>17} {'coverage':>9}"
    lines = [header, "-" * len(header)]
    for row in result["rows"]:
        if row["rejection_kind"] != "type_i_error":
            continue
        low, high = row["rejection"]["mc_interval"]
        coverage = row["coverage"]
        cover = f"{coverage['rate']:.3f}" if coverage is not None else "n/a"
        lines.append(
            f"{layout_names[row['layout_id']]:<30} {row['regime']['name']:<32} {row['method']:<29} "
            f"{row['rejection']['rate']:>7.3f} {f'[{low:.3f}, {high:.3f}]':>17} {cover:>9}"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mints-benchmark",
        description=(
            "Run the MINTS clustered paired-difference calibration benchmark: simulated "
            "paired differences, four interval/test procedures, 40 settings (2 cluster "
            "layouts x 4 regimes x 5 effect sizes). The 'smoke' profile finishes in seconds "
            "and supports no scientific statement; 'full' is the frozen protocol (about a "
            "minute on a laptop CPU)."
        ),
    )
    parser.add_argument(
        "--profile", choices=PROFILES, default="smoke", help="replicate and draw counts to use (default: smoke)"
    )
    parser.add_argument(
        "--design",
        type=Path,
        default=DEFAULT_DESIGN,
        metavar="PATH",
        help="design JSON containing a 'benchmark' object (default: paper/round2/design.json of this checkout)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="FILE",
        help="write the full result (one row per setting and method) as JSON; refuses to overwrite unless --force",
    )
    parser.add_argument("--force", action="store_true", help="allow --out to replace an existing file")
    parser.add_argument("--quiet", action="store_true", help="skip the summary table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.out is not None and args.out.exists() and not args.force:
            raise BenchmarkCliError(f"{args.out} exists; pass --force to replace it")
        design, digest = load_design(args.design, args.profile)
        sizes = archive_cluster_sizes(design)
        result = benchmark.run_benchmark(sizes, design)
        payload = json.dumps({"design_sha256": digest, **result}, indent=2, allow_nan=False)
    except (BenchmarkCliError, ValueError) as error:
        print(f"mints-benchmark: error: {error}", file=sys.stderr)
        return 2

    counts = design.profiles.full if args.profile == "full" else design.profiles.smoke
    cells = len(design.layouts) * len(design.regimes) * len(design.effects)
    print(
        f"profile={args.profile} cells={cells} methods={len(design.methods)} rows={len(result['rows'])} "
        f"replicates_per_cell={counts.replicates_per_cell} bootstrap_draws={counts.bootstrap_draws} "
        f"sign_flip_draws={counts.sign_flip_draws} base_seed={design.rng.base_seed}"
    )
    print(f"design_sha256={digest}")
    if not args.quiet:
        print("\n".join(summary_lines(result, design)))
    print(f"normal_t_calibration={result['diagnostics']['normal_t_calibration']['status']}")
    if args.out is not None:
        args.out.write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
