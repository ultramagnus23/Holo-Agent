"""training/prepare_sft.py: chat-template rendering and loss-masking against
the REAL base-model tokenizer. Needs `pip install -e ".[train]"` and a network
download of the (small) tokenizer on first run; marked slow, like every other
test here that depends on something outside this repo.

The core claim under test, found NOT to hold for the naive approach (see the
module docstring): splitting the fully-rendered conversation on its literal
<|im_start|>..<|im_end|> markers and tokenizing each block separately must
reproduce, token-for-token, tokenizing the whole rendered text at once. That
is what makes per-block labels trustworthy at all.
"""

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import holoagent.tools  # noqa: F401
from training.prepare_sft import prepare_example, production_system_prompt, to_hf_messages, tool_specs

pytestmark = pytest.mark.slow

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(BASE_MODEL)


@pytest.fixture(scope="module")
def tools_and_prompt():
    return tool_specs(), production_system_prompt()


def _example(family: str):
    import json
    from pathlib import Path

    for line in (Path("training/data/train.jsonl")).read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        if ex["family"] == family:
            return ex
    raise LookupError(family)


def _trainable_text(row, tokenizer) -> str:
    ids = [t for t, l in zip(row["input_ids"], row["labels"]) if l != -100]
    return tokenizer.decode(ids)


def test_concatenated_block_tokenization_matches_whole_text_tokenization(tokenizer, tools_and_prompt):
    """The empirical claim this whole file depends on."""
    import re

    tools, prompt = tools_and_prompt
    ex = _example("recover_ungrounded")
    hf = [{"role": "system", "content": prompt}, *to_hf_messages(ex["messages"])]
    full_text = tokenizer.apply_chat_template(hf, tools=tools, tokenize=False, add_generation_prompt=False)
    blocks = re.findall(r"<\|im_start\|>.*?<\|im_end\|>\n", full_text, re.S)

    direct = tokenizer.apply_chat_template(hf, tools=tools, tokenize=True, add_generation_prompt=False)
    direct = direct["input_ids"] if hasattr(direct, "keys") else direct
    concatenated = [t for b in blocks for t in tokenizer(b, add_special_tokens=False)["input_ids"]]
    assert concatenated == direct


def test_a_deliberately_wrong_call_and_its_refusal_are_masked_not_trained(tokenizer, tools_and_prompt):
    ex = _example("recover_ungrounded")
    row = prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)
    text = _trainable_text(row, tokenizer)

    assert "get_literature_curve" in text and text.count("get_fit_quality") == 1  # the real retry only
    # The fabricated placeholder array from the bad first attempt must never appear in what is trained on.
    assert "0.1, 0.2, 0.3, 0.4, 0.5" not in text and "[0.5, 1.0, 1.5, 2.0]" not in text


def test_the_system_prompt_and_tool_list_are_masked(tokenizer, tools_and_prompt):
    ex = _example("validity")
    row = prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)
    masked_ids = [t for t, l in zip(row["input_ids"], row["labels"]) if l == -100]
    masked_text = tokenizer.decode(masked_ids)
    assert "Orchestrator System Prompt" in masked_text and "check_validity_region" in masked_text
    assert _trainable_text(row, tokenizer).startswith("<tool_call>") or "EXTRAPOLATION" in _trainable_text(row, tokenizer)


def test_labels_are_input_ids_where_trainable_and_input_ids_and_labels_are_the_same_length(tokenizer, tools_and_prompt):
    ex = _example("literature_fit")
    row = prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)
    assert len(row["input_ids"]) == len(row["labels"])
    for t, l in zip(row["input_ids"], row["labels"]):
        assert l in (-100, t)


def test_an_example_over_max_len_is_dropped_not_silently_truncated(tokenizer, tools_and_prompt):
    ex = _example("validity")
    assert prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192) is not None
    assert prepare_example(ex, tokenizer, *tools_and_prompt, max_len=64) is None  # the system block alone is ~4.8k tokens


def test_every_example_has_at_least_one_trainable_token(tokenizer, tools_and_prompt):
    """prepare_example raises rather than silently keeping a no-op example."""
    ex = _example("validity")
    ex = {**ex, "messages": [{**m, "train": False} if m.get("train") else m for m in ex["messages"]]}
    with pytest.raises(ValueError, match="no trainable tokens"):
        prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)


def test_preparation_is_reproducible(tokenizer, tools_and_prompt):
    ex = _example("recover_convergence_rename")
    a = prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)
    b = prepare_example(ex, tokenizer, *tools_and_prompt, max_len=8192)
    assert a["input_ids"] == b["input_ids"] and a["labels"] == b["labels"]
