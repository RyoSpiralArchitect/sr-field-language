from dataclasses import asdict, replace
import json
import pytest
from field_language.field import BudgetExceeded, Event, Field


def test_replay_and_provenance():
    first = Event("a", "user", "message", "箱は赤い", 0, source_ids=("record",))
    state = Field("episode").ingest(first)
    correction = Event("b", "user", "correction", "青い", 1, parent_ids=("a",), supersedes=("a",))
    state = state.ingest(correction)
    view = state.observe()
    answer = state.commit(view, "検証済み。箱は緑です。", "measurement-1")
    assert first == answer.events[0]
    assert state.superseded == {"a"}
    assert answer.measurements == ("measurement-1",)
    assert answer.sources == state.sources
    assert answer.events[-1].status == "generated"
    assert view.field_text == "user: 箱は赤い\nuser: 青い"
    assert "検証済み" in answer.observe().field_text
    assert Field.replay(json.loads(json.dumps(asdict(answer)))) == answer
    with pytest.raises(ValueError, match="stale"):
        answer.commit(view, "もう一回", "measurement-2")
    with pytest.raises(ValueError, match="untrusted"):
        state.ingest(replace(first, event_id="c", status="verified"))
    with pytest.raises(ValueError, match="promote"):
        state.ingest(replace(correction, origin="model_output", status="generated", event_id="c"))
    with pytest.raises(ValueError, match="correction"):
        state.ingest(replace(correction, event_id="c", supersedes=("x",)))


def test_unknowns_and_capacity():
    s = Field("e").ingest(Event("a", "user", "message", "曖昧", 0))
    t = s.interpret(("interpretation X", "interpretation Y"))
    assert t.unresolved
    assert t.observe().prefix_id == s.observe().prefix_id
    assert t.state_rev != s.state_rev
    assert "interpretation" not in t.observe().field_text
    with pytest.raises(BudgetExceeded):
        t.interpret(("a", "b", "c", "d"))
    for i in range(14):
        t = t.ingest(Event(str(i), "user", "message", "追加", i + 1))
    final = t.commit(t.observe(), "出力", "run")
    assert len(final.events) == 16
    with pytest.raises(BudgetExceeded, match="answer_slot"):
        final.observe()
    with pytest.raises(BudgetExceeded, match="event_capacity"):
        final.ingest(Event("c", "user", "message", "追加", 16))


def test_only_visible_message_schema():
    case = {"case_id": "demo", "messages": [{"role": "user", "content": "問"}]}
    assert Field.from_case(case).observe().messages == case["messages"]
    with pytest.raises(ValueError, match="case_fields"):
        Field.from_case(dict(case, target="B"))
    case["messages"][0]["frame"] = "hidden"
    with pytest.raises(ValueError, match="message_fields"):
        Field.from_case(case)
