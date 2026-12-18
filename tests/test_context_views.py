"""One request-view regression suite: history, tool references, budget and resume."""

import pytest

from miniagent import session as session_module
from miniagent.agent import Agent
from miniagent.context import ContextManager, estimate_tokens
from miniagent.demo import ScriptedLLM
from miniagent.llm import LLMResponse
from miniagent.session import load_session, save_session
from miniagent.tools.read import ReadFileTool


class SummaryLLM:
    def chat(self, messages, **kwargs):
        return LLMResponse(content="Keep the user's plan and file names")


def test_bounded_single_line_output_is_recoverable(tmp_path):
    agent = Agent(ScriptedLLM([]), tools=[])
    agent._tool_outputs = tmp_path / "results"
    raw = "你好" * 10000
    bounded = agent._bounded_result(raw)
    assert len(bounded) < 6000
    assert agent._tool_outputs.is_dir()
    path = next(agent._tool_outputs.iterdir())
    assert path.read_text(encoding="utf-8") == raw
    assert str(path) in bounded
    assert "Bytes 0-4000" in ReadFileTool().execute(str(path), byte_offset=0)
    assert len(ReadFileTool().execute(str(path), byte_offset=4000)) < 4100


def test_saved_summary_and_history_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    messages = []
    for i in range(15):
        messages += [{"role": "user", "content": f"plan-{i} " + "a" * 150},
                     {"role": "assistant", "content": "b" * 150}]
    context = ContextManager(max_tokens=4000)
    view = context.prepare(messages, SummaryLLM(), force=True)
    assert context.covered > 0 and len(view) < len(messages)
    session_id = save_session(messages, "test", context=context.state())
    restored, model, state = load_session(session_id, with_context=True)
    new_context = ContextManager(max_tokens=4000)
    new_context.restore(state, len(restored))
    assert model == "test" and restored == messages
    assert new_context.prepare(restored) == view


def test_failed_summary_never_commits_and_oversize_is_reported():
    class BrokenLLM:
        def chat(self, **kwargs):
            raise RuntimeError("unavailable")

    context = ContextManager(max_tokens=2000)
    messages = [{"role": "user", "content": "x" * 10000}]
    with pytest.raises(ValueError, match="exceeds context budget"):
        context.prepare(messages, BrokenLLM())
    assert context.state() == {"summary": "", "covered": 0}
    assert messages[0]["content"] == "x" * 10000


def test_full_request_budget_includes_system_tools_and_output():
    context = ContextManager(max_tokens=3000)
    messages = [{"role": "user", "content": "x" * 1000}]
    system = "system instruction" * 20
    tools = [{"description": "tool schema" * 20}]
    view = context.prepare(messages, system=system, tools=tools, output_tokens=512)
    assert estimate_tokens(view) + estimate_tokens([{"role": "system", "content": system}]) < 3000 - 512
    with pytest.raises(ValueError, match="System prompt"):
        context.prepare(messages, system="巨大" * 10000, tools=tools)


def test_reset_drops_old_summary():
    agent = Agent(ScriptedLLM([]), tools=[])
    agent.messages = [{"role": "user", "content": "old"}]
    agent.context.restore({"summary": "old plan", "covered": 1}, 1)
    agent.reset()
    assert agent.context.state() == {"summary": "", "covered": 0}
    assert agent.messages == []
