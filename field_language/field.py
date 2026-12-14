"""Immutable episode ledger. No task keys, numerical scores or predictions in a prefix."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json


def digest(value) -> str:
    data = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(data.encode()).hexdigest()


class BudgetExceeded(ValueError):
    """A named exclusion, never a request to truncate."""


@dataclass(frozen=True)
class Event:
    event_id: str
    origin: str
    event_kind: str
    raw_text: str
    turn_id: int
    source_ids: tuple[str, ...] = ()
    parent_ids: tuple[str, ...] = ()
    scope: str = "utterance"
    status: str = "reported"
    supersedes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Observation:
    prefix_id: str
    state_rev: str
    visible_event_ids: tuple[str, ...]
    turns: tuple[tuple[str, str], ...]

    @property
    def messages(self):
        return [{"role": role, "content": text} for role, text in self.turns]

    @property
    def field_text(self):
        return "\n".join(f"{role}: {text}" for role, text in self.turns)


@dataclass(frozen=True)
class Field:
    episode_id: str
    events: tuple[Event, ...] = ()
    hypotheses: tuple[str, ...] = ()
    unresolved: bool = False
    measurements: tuple[str, ...] = ()

    @property
    def state_rev(self):
        return digest(asdict(self))

    @property
    def sources(self):
        # An external origin only says who supplied the text.
        return tuple(e for e in self.events if e.origin != "model_output")

    @property
    def superseded(self):
        return frozenset(target for e in self.sources for target in e.supersedes)

    def ingest(self, event: Event):
        if len(self.events) >= 16:
            raise BudgetExceeded("event_capacity_exceeded")
        ids = {e.event_id for e in self.events}
        if not event.event_id or event.event_id in ids or not set(event.parent_ids) <= ids:
            raise ValueError("invalid_event_link")
        if event.origin not in {
            "user",
            "document",
            "environment",
            "verifier",
            "model_output",
            "system",
        }:
            raise ValueError("unknown_origin")
        if event.status not in {"reported", "generated", "verified", "hypothesis"}:
            raise ValueError("unknown_status")
        if event.status == "verified" and event.origin != "verifier":
            raise ValueError("untrusted_verification")
        if event.origin == "model_output" and (event.status != "generated" or event.supersedes):
            raise ValueError("model_output_cannot_promote_or_supersede")
        if event.supersedes and (
            event.event_kind != "correction"
            or event.status == "hypothesis"
            or not set(event.supersedes) <= {e.event_id for e in self.sources}
        ):
            raise ValueError("invalid_correction")
        return replace(self, events=(*self.events, event))

    def interpret(self, candidates: tuple[str, ...], unresolved=True):
        if len(candidates) > 3:
            raise BudgetExceeded("hypothesis_capacity_exceeded")
        return replace(self, hypotheses=tuple(candidates), unresolved=unresolved)

    def observe(self):
        if not self.events:
            raise ValueError("empty_prefix")
        if len(self.events) >= 16:
            raise BudgetExceeded("no_answer_slot")
        turns = []
        ids = []
        for event in self.events:
            if event.status == "hypothesis":
                continue
            role = {"model_output": "assistant", "system": "system"}.get(event.origin, "user")
            text = event.raw_text
            if event.origin in {"document", "environment", "verifier"}:
                text = f"[{event.origin}] {text}"
            ids.append(event.event_id)
            turns.append((role, text))
        if not turns:
            raise ValueError("empty_prefix")
        prefix = digest(["role-lines/v1", ids, turns])
        return Observation(prefix, self.state_rev, tuple(ids), tuple(turns))

    def commit(self, view: Observation, text: str, measurement_id: str):
        if self.observe() != view:
            raise ValueError("stale_observation")
        answer = Event(
            f"answer-{len(self.events)}",
            "model_output",
            "answer",
            text,
            self.events[-1].turn_id + 1,
            parent_ids=(view.visible_event_ids[-1],),
            status="generated",
        )
        return replace(self.ingest(answer), measurements=(*self.measurements, measurement_id))

    @classmethod
    def from_case(cls, case):
        if set(case) != {"case_id", "messages"}:
            raise ValueError("unexpected_case_fields")
        state = cls(case["case_id"])
        for i, message in enumerate(case["messages"]):
            if set(message) != {"role", "content"}:
                raise ValueError("unexpected_message_fields")
            role = message["role"]
            if role not in ("system", "user", "assistant") or not isinstance(
                message["content"], str
            ):
                raise ValueError("invalid_message")
            state = state.ingest(
                Event(
                    str(i),
                    "model_output" if role == "assistant" else role,
                    "message",
                    message["content"],
                    i,
                    source_ids=(case["case_id"],),
                    status="generated" if role == "assistant" else "reported",
                )
            )
        return state

    @classmethod
    def replay(cls, record):
        state = cls(record["episode_id"])
        for raw in record["events"]:
            data = dict(raw)
            for key in ("source_ids", "parent_ids", "supersedes"):
                data[key] = tuple(data[key])
            state = state.ingest(Event(**data))
        state = state.interpret(tuple(record["hypotheses"]), record["unresolved"])
        return replace(state, measurements=tuple(record["measurements"]))
