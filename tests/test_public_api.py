from dataclasses import dataclass

import vo_regular_bp as vbp


def test_public_exports_resolve():
    assert isinstance(vbp.__version__, str)
    assert vbp.__version__
    missing = [name for name in vbp.__all__ if not hasattr(vbp, name)]
    assert not missing
    private = [
        name
        for name in vbp.__all__
        if name.startswith("_") and name != "__version__"
    ]
    assert not private


def test_stream_api_preserves_primer_state_when_no_cut_is_needed():
    assert {
        "StreamConstraints", "StreamInfeasibleError", "StreamState", "StreamSupport",
        "PolicyCycleReport", "prepare_stream_constraints", "analyze_stream_support",
        "analyze_policy_cycles",
    } <= set(vbp.__all__)
    model = vbp.OrderStackModel.from_sequences(["sa", "aa", "sb", "bb", "bc", "cb"], max_order=1)
    dfa = vbp.forbidden_substring_acceptor(["sa"])
    q = dfa.next_state(dfa.start_state, "s")
    assert q is not None and q != dfa.start_state
    prepared = vbp.prepare_stream_constraints(
        model, dfa, prefix="s", start_acceptor_state=q, prevent_forced_cycles=True,
    )
    assert isinstance(prepared, vbp.StreamConstraints)
    assert isinstance(prepared.analysis, vbp.StreamSupport)
    assert prepared.acceptor is dfa
    policy = vbp.SingletonAvoidingBackoffPolicy()
    plan = prepared.prepare_plan(length=3, policy=policy, minimize_source_graphs=True)
    assert plan.model is model and plan.policy is policy
    assert plan.start_acceptor_state == q
    report = vbp.analyze_policy_cycles(plan, prefix="s")
    assert isinstance(report, vbp.PolicyCycleReport)
    assert report.first_probabilities == {"b": 1.0}
    assert plan.for_prefix("s").sample_next(rng=7) == "b"
    assert prepared.prepare_plan(length=3).backwards[1] is not plan.backwards[1]


def test_stream_plan_preserves_protected_binding_across_rolling_decisions():
    model = vbp.OrderStackModel.from_sequences(["sa", "aa", "sb", "bb", "bc", "cb"], max_order=1)
    prepared = vbp.prepare_stream_constraints(
        model, vbp.true_acceptor(), prefix="s", prevent_forced_cycles=True,
    )
    plan = prepared.prepare_plan(length=3)
    assert plan.acceptor is prepared.acceptor
    assert plan.start_acceptor_state is prepared.start_acceptor_state
    assert prepared.analysis.forced
    assert not vbp.analyze_policy_cycles(plan, prefix="s").analysis.forced
    symbol = plan.for_prefix("s").sample_next(rng=7)
    assert symbol == "b"
    q = plan.acceptor.next_state(plan.start_acceptor_state, symbol)
    assert q is not None
    assert plan.for_prefix((symbol,), start_acceptor_state=q).sample_next(rng=7) in {"b", "c"}


def test_public_symbolic_order_stack_backend_smoke():
    training = (60, 62, 64, 60, 65, 67, 60, 69, 72, 60, 62, 67, 72, 60)
    horizon = 4
    forbidden_length = 4
    model = vbp.OrderStackModel.from_sequences([training], max_order=3)
    constraints = vbp.combine_constraints(
        vbp.final_pitch_class(0, length=horizon),
        vbp.avoid_copied_ngrams(training, forbidden_length),
    )

    backend = vbp.prepare_constrained_order_stack(
        model,
        constraints,
        length=horizon,
        prefix=training[:3],
        policy=vbp.LongestFeasiblePolicy(),
    )
    generated = backend.sample_with_orders(rng=7)
    forbidden = {
        tuple(training[index : index + forbidden_length])
        for index in range(len(training) - forbidden_length + 1)
    }

    assert generated.sequence[-1] % 12 == 0
    assert all(
        tuple(generated.sequence[index : index + forbidden_length]) not in forbidden
        for index in range(len(generated.sequence) - forbidden_length + 1)
    )
    assert backend.diagnostics.backend == "order_stack_regular"
    assert len(generated.orders) == horizon


def test_public_event_and_meter_backend_smoke():
    @dataclass(frozen=True)
    class Note:
        pitch: int
        duration: int

    training = (
        Note(60, 1),
        Note(62, 1),
        Note(64, 2),
        Note(60, 1),
        Note(65, 1),
        Note(72, 2),
        Note(60, 1),
    )
    codec = vbp.EventCodec(
        event_to_symbol=lambda note: (note.pitch, note.duration),
        symbol_to_event=lambda symbol: Note(symbol[0], symbol[1]),
    )
    constraints = vbp.combine_constraints(
        vbp.final_pitch_class(0, length=2, symbol_to_pitch=lambda symbol: symbol[0]),
        vbp.meter_pattern(
            ("short", "long"),
            lambda symbol: "long" if symbol[1] == 2 else "short",
        ),
    )

    backend = vbp.prepare_constrained_order_stack_from_events(
        [training],
        constraints,
        codec=codec,
        max_order=1,
        length=2,
        prefix=(Note(60, 1),),
        policy=vbp.LongestFeasiblePolicy(),
    )
    generated = backend.sample_events_with_orders(rng=0)

    assert generated.events[-1].pitch % 12 == 0
    assert tuple("long" if note.duration == 2 else "short" for note in generated.events) == (
        "short",
        "long",
    )
    assert generated.symbols == tuple(codec.encode_event(note) for note in generated.events)


def test_public_continuation_plan_binds_later_prefixes():
    @dataclass(frozen=True)
    class Note:
        pitch: int
        duration: int

    training = (
        Note(60, 1),
        Note(62, 1),
        Note(64, 2),
        Note(60, 1),
        Note(65, 1),
        Note(72, 2),
        Note(60, 1),
    )
    plan = vbp.prepare_continuation_plan(
        [training],
        horizon=2,
        max_order=1,
        constraints=vbp.final_pitch_class(
            0,
            length=2,
            symbol_to_pitch=lambda symbol: symbol[0],
        ),
        event_to_symbol=lambda note: (note.pitch, note.duration),
        symbol_to_event=lambda symbol: Note(symbol[0], symbol[1]),
        policy=vbp.LongestFeasiblePolicy(),
    )

    backend = plan.for_prefix((Note(60, 1),))
    generated = backend.sample_events_with_orders(rng=0)

    assert generated.events[-1].pitch % 12 == 0
    assert generated.symbols == tuple((note.pitch, note.duration) for note in generated.events)
    assert len(generated.orders) == 2
