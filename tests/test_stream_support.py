"""Graph-only checks, independent of order stacks, BP and DFAs."""

from itertools import product

import pytest

from vo_regular_bp.stream_support import analyze_stream_support


def oracle(rows):
    # Positive-length transitive closure. The empty walk is allowed when
    # looking for a witness but cannot by itself establish a cycle.
    paths = {v: set(row.values()) for v, row in rows.items()}
    for via in rows:
        for v in rows:
            if via in paths[v]:
                paths[v].update(paths[via])
    cycles = {v for v in rows if v in paths[v]}
    branches = {
        v for v, row in rows.items()
        if sum(v in paths[w] for w in row.values()) >= 2
    }
    live = {v for v in rows if (paths[v] | {v}) & cycles}
    keep = {v for v in rows if (paths[v] | {v}) & branches}
    forced = live - keep
    entrances = {(v, label, w) for v in keep for label, w in rows[v].items() if w in forced}
    bottoms = {
        frozenset(paths[v] & live) for v in cycles & forced
        if all(v in paths[w] for w in paths[v] & live)
    }
    return live, keep, forced, entrances, bottoms


def test_all_4096_partial_two_label_graphs():
    for destinations in product((None, 0, 1, 2), repeat=6):
        rows = {
            v: {k: w for k, w in enumerate(destinations[2*v:2*v+2]) if w is not None}
            for v in range(3)
        }
        live, keep, forced, entrances, bottoms = oracle(rows)
        report = analyze_stream_support(rows)
        assert report.live == live
        assert report.keep == keep
        assert report.forced == forced
        assert report.entrances == entrances
        assert set(report.forced_cycles) == bottoms
        assert report.feeders == forced.difference(*bottoms)
        assert report.finite_only == rows.keys() - live
        protected = report.without_forced()
        assert protected.keys() == rows.keys() - forced
        again = analyze_stream_support(protected)
        assert again.keep == keep
        assert not again.forced
        assert again.without_forced() == protected


def test_fork_and_loop_with_exit_to_another_trap_are_feeders():
    rows = {
        "fork": {0: "left", 1: "right"},
        "left": {0: "left", 1: "x"},
        "x": {0: "y"}, "y": {0: "x"},
        "right": {0: "right", 1: "tail"},
        "tail": {0: "end"}, "end": {},
    }
    report = analyze_stream_support(rows)
    assert report.feeders == {"fork", "left"}
    assert report.finite_only == {"tail", "end"}
    assert set(report.forced_cycles) == {frozenset({"x", "y"}), frozenset({"right"})}
    assert not report.keep


def test_two_labels_same_destination_and_escape_to_sustained_choice():
    token = object()
    rows = {
        0: {"stay": 0, (0, "go"): 1, token: 2},
        1: {token: 1, ("also",): 1},
        2: {token: 2},
    }
    report = analyze_stream_support(rows)
    assert report.keep == {0, 1}
    assert report.branching_components == (frozenset({1}),)
    assert report.entrances == {(0, token, 2)}
    assert report.forced_cycles == (frozenset({2}),)
    assert report.classification(2) == "forced"
    rows[1].clear()
    assert len(report.edges[1]) == 2  # independent snapshot
    with pytest.raises(KeyError):
        report.classification(3)


def test_empty_finite_and_deep_graphs():
    assert not analyze_stream_support({}).components
    chain = {0: {0: 1}, 1: {1: 2}, 2: {}}
    assert analyze_stream_support(chain).finite_only == chain.keys()
    rows = {i: {"next": i + 1} for i in range(12_000)}
    rows[12_000] = {0: 12_000, 1: 12_000}
    report = analyze_stream_support(rows)
    assert len(report.components) == 12_001
    assert report.keep == report.live == rows.keys()


@pytest.mark.parametrize("bad", [[], {0: []}, {0: {0: []}}, {0: None}])
def test_malformed_graph(bad):
    with pytest.raises(TypeError):
        analyze_stream_support(bad)


def test_missing_destination_requires_an_explicit_row():
    with pytest.raises(ValueError, match="destination"):
        analyze_stream_support({0: {"a": 1}})
