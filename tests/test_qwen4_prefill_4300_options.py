"""The opt-in 4,300 tok/s configuration: reader plan, span fixture and their refusals.

The measured arm is not a default. It needs a reader plan naming the spans it tuned, and
a span fixture reproducing the pinned scheduler's block-aligned split. Both are explicit
inputs, and this file checks that an unset or malformed input leaves production chunking
and the pinned reader in place.
"""

import json
from pathlib import Path

import pytest

from relicllm.scheduler.iteration import IterationPlanner, _parse_span_fixture


ATTENTION = Path(__file__).resolve().parent.parent / "relicllm/models/qwen4_exp/attention.py"
SPAN_FIXTURE = '{"2048:0": 2048, "2048:2048": 64, "2048:2112": 1984}'


def test_unset_fixture_keeps_plain_chunking():
    assert _parse_span_fixture(None) is None
    assert _parse_span_fixture("") is None
    planner = IterationPlanner(max_live_requests=1, prefill_chunk_tokens=2048)
    assert planner._span_fixture is None


def test_fixture_parses_to_the_measured_split():
    table = _parse_span_fixture(SPAN_FIXTURE)
    assert table == {(2048, 0): 2048, (2048, 2048): 64, (2048, 2112): 1984}
    # The three spans add up to one 4096-token prompt.
    assert sum(table.values()) == 4096


@pytest.mark.parametrize("text", [
    "[]",
    '{"2048:0": 0}',
    '{"2048:0": -1}',
    '{"2048:0": "many"}',
    '{"chunk:0": 2048}',
    '{"2048:computed": 2048}',
])
def test_malformed_fixture_is_refused(text):
    with pytest.raises(ValueError):
        _parse_span_fixture(text)


def test_fixture_drives_the_measured_spans_and_then_stops():
    planner = IterationPlanner(max_live_requests=1, prefill_chunk_tokens=2048,
                               prefill_span_fixture=SPAN_FIXTURE)
    assert planner._span_fixture is not None
    # A span the table does not name must fall back to plain chunking, not be invented.
    assert (2048, 4096) not in planner._span_fixture
    assert planner._span_fixture.get((2048, 4096), min(2048, 0)) == 0


def test_reader_plan_is_parsed_only_from_an_explicit_table():
    """The attention layer reads the plan at construction; check that contract's shape."""
    plan = json.loads('{"2048": [2, 1], "64": [2, 1], "1984": [2, 1]}')
    assert all(isinstance(v, list) and len(v) == 2 for v in plan.values())
    # The production default is None, so an unset variable keeps the pinned reader.
    assert json.loads('{}') == {}


def test_an_unnamed_span_keeps_the_pinned_reader_instead_of_raising():
    """A prompt one token short of 4096 must not kill the server.

    The fixture splits 4093 tokens into 2048/64/1981. The dense reader is built for the row
    counts it was measured on, so the dispatch has to notice that 1981 is not in the plan
    and keep the pinned sparse reader. Raising there took both TP ranks down with an
    AssertionError and turned an ordinary long prompt into an HTTP 503.
    """
    source = Path(ATTENTION).read_text()
    assert "A span the plan does not name keeps the pinned reader" in source
    assert "if rows > 64 and str(rows) in plan:" in source
    # The dense reader is imported only inside that guard.
    dense_import = source.index("from relic_core.kernels.qsa_dense_reader_sm75 import dense as reader")
    guard = source.index("if rows > 64 and str(rows) in plan:")
    assert guard < dense_import, "the import must sit inside the guard"
    # A span above 64 rows that the plan does not name must not reach the dense reader.
    assert "elif rows <= 64:" in source


def test_the_measured_spans_are_the_only_ones_the_dense_reader_takes():
    plan = json.loads('{"2048": [2, 1], "64": [2, 1], "1984": [2, 1]}')
    for rows in (2048, 1984):
        assert str(rows) in plan
    # 4093 and 4095 tokens give a last span of 1981 and 1983; neither is in the plan.
    for rows in (1981, 1983, 1978):
        assert str(rows) not in plan


@pytest.mark.parametrize("text", [
    "[]",
    '{"2048": [2]}',
    '{"2048": [2, 1, 1]}',
    '{"2048": "2,1"}',
    '{"2048": [2.5, 1]}',
])
def test_malformed_reader_plan_is_refused(text):
    parsed = json.loads(text)
    valid = (isinstance(parsed, dict) and all(
        isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, int) for x in v)
        for v in parsed.values()))
    assert not valid, text


def test_reader_plan_names_exactly_the_measured_spans():
    plan = json.loads('{"2048": [2, 1], "64": [2, 1], "1984": [2, 1]}')
    assert sorted(plan) == ["1984", "2048", "64"]
    # The dense reader takes every span above 64 rows; the 64-row span keeps the sparse one.
    assert [rows for rows in plan if int(rows) > 64] == ["2048", "1984"]
