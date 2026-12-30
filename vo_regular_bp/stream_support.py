"""Eventual periodicity in finite deterministic labelled support graphs."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

State = Hashable
Label = Hashable
Edges = Mapping[State, Mapping[Label, State]]
Component = frozenset[State]


@dataclass(frozen=True)
class StreamSupport:
    """Classification of all vertices in a snapshot of a support graph.

    Each entrance is (source, label, destination). Only bottom components of
    the live subgraph can be forced_cycles. Other forced vertices are feeders,
    even if they can loop before moving on.
    """

    edges: Edges
    components: tuple[Component, ...]
    branching_components: tuple[Component, ...]
    live: frozenset[State]
    keep: frozenset[State]
    forced: frozenset[State]
    finite_only: frozenset[State]
    forced_cycles: tuple[Component, ...]
    feeders: frozenset[State]
    entrances: frozenset[tuple[State, Label, State]]

    def classification(self, state: State) -> str:
        """Return 'keep', 'forced' or 'finite_only' for a known state."""
        if state in self.keep:
            return "keep"
        if state in self.forced:
            return "forced"
        if state in self.finite_only:
            return "finite_only"
        raise KeyError(state)

    def without_forced(self) -> dict[State, dict[Label, State]]:
        """Induce on Keep plus finite-only vertices, retaining finite tails."""
        return {
            src: {label: dst for label, dst in row.items() if dst not in self.forced}
            for src, row in self.edges.items() if src not in self.forced
        }


def _components(edges: Edges, reverse: dict[State, list[State]]) -> Iterable[Component]:
    """Iterative Kosaraju traversal, with one suspended iterator per DFS frame."""
    seen = set()
    finished = []
    for root in edges:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(edges[root].values()))]
        while stack:
            vertex, children = stack[-1]
            for child in children:
                if child not in seen:
                    seen.add(child)
                    stack.append((child, iter(edges[child].values())))
                    break
            else:
                finished.append(vertex)
                stack.pop()

    seen.clear()
    for root in reversed(finished):
        if root in seen:
            continue
        component = {root}
        pending = [root]
        seen.add(root)
        while pending:
            for parent in reverse[pending.pop()]:
                if parent not in seen:
                    seen.add(parent)
                    component.add(parent)
                    pending.append(parent)
        yield frozenset(component)


def _ancestors(reverse: dict[State, list[State]], seeds: Iterable[Component]) -> frozenset[State]:
    reached = {vertex for component in seeds for vertex in component}
    pending = list(reached)
    while pending:
        for parent in reverse[pending.pop()]:
            if parent not in reached:
                reached.add(parent)
                pending.append(parent)
    return frozenset(reached)


def analyze_stream_support(edges: Edges) -> StreamSupport:
    """Analyze {state: {label: destination}} in linear time and space.

    Include an explicit empty row for each sink. Supply only positive-support
    edges. Distinct labels count separately even if their destinations agree.
    All states and labels must be hashable. No initial vertex is assumed.
    """
    if not isinstance(edges, Mapping):
        raise TypeError("edges must be a mapping of states to labelled rows")
    reverse = {state: [] for state in edges}
    rows = {}
    for src, row in edges.items():
        if not isinstance(row, Mapping):
            raise TypeError("each row must map labels to destinations")
        rows[src] = MappingProxyType(dict(row))
        for dst in rows[src].values():
            if dst not in reverse:
                raise ValueError(f"missing destination row for {dst!r}")
            reverse[dst].append(src)

    components = tuple(_components(rows, reverse))
    cyclic = []
    branching = []
    for component in components:
        if len(component) == 1:
            vertex = next(iter(component))
            if vertex not in rows[vertex].values():
                continue
        cyclic.append(component)
        if any(sum(dst in component for dst in rows[src].values()) >= 2 for src in component):
            branching.append(component)

    live = _ancestors(reverse, cyclic)
    keep = _ancestors(reverse, branching)
    forced = live - keep
    cycles = tuple(
        component for component in cyclic
        if next(iter(component)) in forced
        and all(dst not in live or dst in component
                for src in component for dst in rows[src].values())
    )
    cycle_states = {vertex for component in cycles for vertex in component}
    return StreamSupport(
        edges=MappingProxyType(rows),
        components=components,
        branching_components=tuple(branching),
        live=live,
        keep=keep,
        forced=forced,
        finite_only=frozenset(rows) - live,
        forced_cycles=cycles,
        feeders=forced - cycle_states,
        entrances=frozenset(
            (src, label, dst)
            for src in keep for label, dst in rows[src].items() if dst in forced
        ),
    )
