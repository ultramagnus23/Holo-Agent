"""Logged agent sessions become fine-tuning examples; only validator-passed answers are kept."""

import json

import holoagent.tools  # noqa: F401  (registers the tools)
from holoagent.lm.__main__ import main
from holoagent.lm.finetune_data import drop_reason, export_sessions, iter_sessions, to_chat, to_text
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore


def _session(store, log, query, final, call=True):
    steps = []
    if call:
        steps.append(
            ModelStep(
                tool_calls=[ToolCall(id="c1", name="check_validity_region", arguments={"medium_params": {"sigma": 0.08}})],
                final_text=None,
            )
        )
    steps.append(ModelStep(tool_calls=[], final_text=final))
    return Orchestrator(store, ScriptedBackend(steps), session_log=log).answer(query)


def test_orchestrator_logs_sessions_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.delenv("HOLOAGENT_SESSION_LOG", raising=False)
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    Orchestrator(store, ScriptedBackend([ModelStep(tool_calls=[], final_text="Hello.")])).answer("hi")
    assert not list(tmp_path.glob("*.jsonl"))

    log = tmp_path / "sessions.jsonl"
    _session(store, log, "Is sigma=0.08 inside the validated region?", "Yes, it is inside the validated region.")
    (rec,) = list(iter_sessions([log]))
    assert rec["outcome"] == "answered"
    assert [t["role"] for t in rec["turns"]] == ["user", "assistant", "tool", "assistant"]
    assert rec["turns"][1]["tool_calls"][0]["name"] == "check_validity_region"
    assert rec["turns"][2]["results"][0]["text"].startswith("run_id=")
    assert len(rec["system_prompt_sha256"]) == 64
    store.close()


def test_blocked_answer_is_logged_and_dropped(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    log = tmp_path / "s.jsonl"
    ans = _session(store, log, "What efficiency?", "The efficiency is 87.3 percent.")
    assert ans.validator_blocked
    (rec,) = list(iter_sessions([log]))
    assert rec["outcome"] == "blocked"
    assert rec["draft"] == "The efficiency is 87.3 percent."
    assert drop_reason(rec) == "outcome_blocked"
    store.close()


def test_export_keeps_good_sessions_dedupes_and_splits(tmp_path):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    log = tmp_path / "logs" / "s.jsonl"
    for i in range(12):
        _session(store, log, f"Question {i}: is sigma=0.08 valid?", "Yes, it is inside the validated region.")
    _session(store, log, "Question 0: is sigma=0.08 valid?", "Yes, it is inside the validated region.")  # duplicate
    _session(store, log, "What efficiency?", "The efficiency is 87.3 percent.")  # blocked
    _session(store, log, "Say hello", "Hello.", call=False)  # no tool used
    with open(log, "a") as f:
        f.write("not json\n")

    rep = export_sessions([tmp_path / "logs"], tmp_path / "out", val_fraction=0.3)
    assert rep.read == 15
    assert rep.train + rep.val == 12
    assert rep.duplicates == 1
    assert rep.dropped == {"outcome_blocked": 1, "no_tool_call": 1}
    rows = [json.loads(x) for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    rows += [json.loads(x) for x in (tmp_path / "out" / "val.jsonl").read_text().splitlines()]
    msgs = rows[0]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert msgs[1]["tool_calls"][0]["type"] == "function"
    assert json.loads(msgs[1]["tool_calls"][0]["function"]["arguments"]) == {"medium_params": {"sigma": 0.08}}
    assert "<|call|>check_validity_region" in rows[0]["text"]
    assert rows[0]["text"].endswith("<|end|>")
    train_q = {json.loads(x)["messages"][0]["content"] for x in (tmp_path / "out" / "train.jsonl").read_text().splitlines()}
    val_q = {json.loads(x)["messages"][0]["content"] for x in (tmp_path / "out" / "val.jsonl").read_text().splitlines()}
    assert not train_q & val_q
    store.close()


def test_to_text_and_cli(tmp_path, capsys):
    store = ProvenanceStore(tmp_path / "runs.sqlite3")
    log = tmp_path / "s.jsonl"
    _session(store, log, "Is sigma=0.08 valid?", "Yes.")
    rec = next(iter_sessions([log]))
    text = to_text(to_chat(rec))
    assert text.splitlines()[0] == "<|user|>Is sigma=0.08 valid?"
    assert main(["export-sessions", "--log", str(log), "--out", str(tmp_path / "o"), "--only-clean"]) == 0
    assert json.loads(capsys.readouterr().out)["read"] == 1
    store.close()
