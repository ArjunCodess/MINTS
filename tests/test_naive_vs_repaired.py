import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_1samp

from src import naive_vs_repaired as x1


def test_weighted_units_and_paired_t():
    y = np.array([0.0, 2.0, 4.0, 8.0, 10.0])
    codes = np.array([1, 2, 1, 3, 2])
    equal = x1.Layout.from_codes(codes, False)
    weighted = x1.Layout.from_codes(codes, True)
    sums, sizes = weighted.units(y)
    means, ones = equal.units(y)
    np.testing.assert_array_equal(sums, [4, 12, 8])
    np.testing.assert_array_equal(sizes, [2, 2, 1])
    np.testing.assert_array_equal(means, [2, 6, 8])
    mean, _, _, p = x1.t_statistics(means, ones, .05)
    assert mean == pytest.approx(np.mean(means))
    assert p == pytest.approx(ttest_1samp(means, 0).pvalue)
    assert x1.t_statistics(sums, sizes, .05)[0] == pytest.approx(y.mean())
    details = x1.describe_layout(y, weighted)
    assert details["row_weighted_kish_clusters"] == pytest.approx(25 / 9)


def test_discordance_bounds_include_every_possible_pairing():
    naive = [1, 1, 0, 0, 0]
    for repaired_hits in range(6):
        discordances = [sum(a != b for a, b in zip(naive, repaired, strict=True))
                        for repaired in itertools.product([0, 1], repeat=5)
                        if sum(repaired) == repaired_hits]
        assert x1.discordance_bounds(2, repaired_hits, 5) == (min(discordances), max(discordances))


def test_bounded_extension_and_paired_difference():
    assert x1.mapped_bounds(-.2, 2, 2) == pytest.approx([-.1, -.1])
    assert x1.mapped_bounds(-.2, 2, 4) == pytest.approx(
        [(-.2 - 2 * np.log(2)) / 4, (-.2 + 2 * np.log(2)) / 4])
    rates = x1.paired_rates(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]))
    assert rates["difference"] == .25
    assert rates["naive_only"] == 1
    assert rates["repaired_only"] == 0


@pytest.mark.parametrize("weighted", [False, True])
def test_simulation_is_reproducible_and_null_coverage_complements_rejection(weighted):
    design = json.loads((Path(__file__).resolve().parents[1] / "paper/naive_vs_repaired/design.json").read_text())
    profile = {**design, **design["smoke"], "simulation_batch_size": 7}
    layout = x1.Layout.from_codes(np.array([0, 1, 0, 2, 3, 2, 4]), weighted)
    key = "heads_layout" if weighted else "mapped_layout"
    actual = list(x1.simulate(layout, .25, profile, key))
    assert actual == list(x1.simulate(layout, .25, profile, key))
    assert [row["replicate"] for row in actual] == list(range(profile["simulation_replicates"]))
    for row in actual:
        for arm in ("naive", "repaired"):
            assert row[f"null_{arm}_boot_cover"] + row[f"null_{arm}_boot_reject"] == 1
            assert row[f"null_{arm}_boot_cover"] == row[f"planted_{arm}_boot_cover"]
            assert row[f"null_{arm}_t_cover"] == row[f"planted_{arm}_t_cover"]
