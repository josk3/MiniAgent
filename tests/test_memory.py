import json
import os
from unittest.mock import Mock, call

from miniagent import Agent, memory
from miniagent.demo import ScriptedLLM
from miniagent.llm import LLMResponse, ToolCall
from miniagent.tools.grep import GrepTool


def test_three_layers_load_index_matching_topic_and_old_session(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path / "memory")
    monkeypatch.setattr(memory, "INDEX", tmp_path / "memory" / "MEMORY.md")
    monkeypatch.setattr(memory, "SESSIONS_DIR", tmp_path / "sessions")
    memory.MEMORY_DIR.mkdir()
    memory.INDEX.write_text("- retry experience", encoding="utf-8")
    (memory.MEMORY_DIR / "project_notes.md").write_text("login timeout retry", encoding="utf-8")
    (memory.MEMORY_DIR / "unrelated.md").write_text("gardening notes", encoding="utf-8")
    memory.SESSIONS_DIR.mkdir()
    (memory.SESSIONS_DIR / "old.json").write_text('{"messages":[{"role":"user","content":"hello"},{"role":"assistant","content":"login retry timeout"}],"context":{}}', encoding="utf-8")

    result = memory.prompt_context("login timeout")
    assert "retry experience" in result
    assert "project_notes.md" in result
    assert "unrelated.md" not in result
    assert "Past session old" in result


def test_history_search_works_without_memory_index(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path / "memory")
    monkeypatch.setattr(memory, "INDEX", tmp_path / "memory" / "MEMORY.md")
    monkeypatch.setattr(memory, "SESSIONS_DIR", tmp_path / "sessions")
    memory.SESSIONS_DIR.mkdir()
    (memory.SESSIONS_DIR / "old.json").write_text('{"messages":[{"role":"user","content":"登录请求超时"}]}', encoding="utf-8")
    assert "Past session old" in memory.prompt_context("登录超时")


def test_topic_rank_and_excerpt_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    monkeypatch.setattr(memory, "INDEX", tmp_path / "MEMORY.md")
    monkeypatch.setattr(memory, "SESSIONS_DIR", tmp_path / "sessions")
    for name in "abcde":
        (tmp_path / f"{name}.md").write_text("retry " * 10)
    long_note = tmp_path / "timeout.md"
    long_note.write_text("x" * 3000 + "retry" + "y" * 3000)
    (tmp_path / "retry.md").write_text("z" * 2500)
    (tmp_path / "short.md").write_text("start" + "s" * 900 + "retry timeout")

    topics = memory.prompt_context("retry TIMEOUT").split("\n\n")
    assert [t.split()[1] for t in topics] == ["timeout.md", "retry.md", "short.md", "a.md", "b.md"]
    assert str(long_note) in topics[0] and topics[0].endswith("x" * 500 + "retry" + "y" * 1495)
    assert topics[1].endswith("\n" + "z" * 2000)
    assert topics[2].startswith("## short.md\nstart")


def test_history_keeps_three_newest_matching_excerpts(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    monkeypatch.setattr(memory, "INDEX", tmp_path / "MEMORY.md")
    monkeypatch.setattr(memory, "SESSIONS_DIR", tmp_path)
    for i in range(4):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps({"messages": [{"content": "login" + "x" * 3000}]}))
        os.utime(path, (1000 + i, 1000 + i))
    excerpts = memory.prompt_context("login").split("\n\n")
    assert excerpts == [f"## Past session {i}\nlogin" + "x" * 1995 for i in (3, 2, 1)]


def test_recall_once_per_chat_even_when_empty(monkeypatch):
    recall = Mock(side_effect=["", "fresh memory"])
    monkeypatch.setattr("miniagent.agent.prompt_context", recall)
    search = ToolCall(id="c1", name="grep", arguments={"pattern": "recall", "path": __file__, "mode": "files"})
    llm = ScriptedLLM([LLMResponse(tool_calls=[search]), LLMResponse(content="done"), LLMResponse(content="again")])
    llm.chat = Mock(wraps=llm.chat)
    agent = Agent(llm=llm, tools=[GrepTool()])
    agent.chat("first")
    agent.chat("second")
    assert recall.call_args_list == [call("first"), call("second")]
    prompts = [c.kwargs["messages"][0]["content"] for c in llm.chat.call_args_list]
    assert prompts[0] == prompts[1] and "# Long-term memory" not in prompts[0]
    assert "fresh memory" in prompts[2]


def test_remember_creates_topic_and_index(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    monkeypatch.setattr(memory, "INDEX", tmp_path / "MEMORY.md")
    path = memory.remember("Project notes", "Remember the timeout boundary")
    assert path.read_text(encoding="utf-8") == "Remember the timeout boundary\n"
    assert "[project_notes](project_notes.md)" in memory.INDEX.read_text(encoding="utf-8")
