from miniagent import memory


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


def test_remember_creates_topic_and_index(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)
    monkeypatch.setattr(memory, "INDEX", tmp_path / "MEMORY.md")
    path = memory.remember("Project notes", "Remember the timeout boundary")
    assert path.read_text(encoding="utf-8") == "Remember the timeout boundary\n"
    assert "[project_notes](project_notes.md)" in memory.INDEX.read_text(encoding="utf-8")
