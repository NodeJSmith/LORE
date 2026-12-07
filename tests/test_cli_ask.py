"""`lore ask`: the gate, the output, the opt-in Gemini path and its key.

Every test isolates HOME so the real ~/.config/lore/gemini.env is never read.
"""
import functools
import os
import sqlite3
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from lore.cli import app
from lore.db.kuzu_store import KuzuStore
from lore.db.lance_store import LanceStore
from lore.db.sqlite import MIGRATIONS, open_db
from lore.inference.gemini import GeminiClient
from lore.orchestrator.gemini_budget import calls_today, today
from lore.query.models import Answer, Passage
from lore.query.synthesize import Synthesis

runner = CliRunner()
SECRET = "AIza-not-a-real-key-0000"


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LORE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _library(root: Path, *, graphed: bool, status: str = "chunked") -> None:
    data = root / "data"
    conn = open_db(data / "lore.db")
    conn.execute("INSERT INTO books (id, title, author, source, file_path, status)"
                 " VALUES ('b1', 'A Study in Scarlet', NULL, 'upload', '/x', ?)", (status,))
    conn.commit()
    conn.close()
    LanceStore(data / "lancedb")  # a load always leaves both vector tables
    kuzu = KuzuStore(data / "kuzu" / "graph")
    if graphed:
        kuzu.execute("CREATE (:Book {id: 'b1', title: 'A Study in Scarlet', author: ''})")
    kuzu.close()


def _gemini_toml(root: Path) -> None:
    (root / "lore.toml").write_text('[lore.synthesis]\nprovider = "gemini"\n')


def _stamp_migrations_through(sqlite_path: Path, version: int) -> None:
    """A lore.db genuinely migrated only through `version`: applies
    MIGRATIONS up to it directly and stamps schema_migrations itself,
    rather than calling `open_db` and then dropping a table. That matters —
    a fixture built by deleting `gemini_ledger` from a fully-migrated
    database is not the bug: the real failure mode is a library that was
    never migrated past version 3 at all, exactly like the checked-in
    repo's own data/lore.db before this task.
    """
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(sqlite_path)
    try:
        conn.execute(
            "CREATE TABLE schema_migrations ("
            " version INTEGER PRIMARY KEY,"
            " applied_at TEXT NOT NULL DEFAULT (datetime('now')))"
        )
        for applied_version, statements in MIGRATIONS:
            if applied_version > version:
                continue
            for statement in statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_migrations (version) VALUES (?)", (applied_version,)
            )
        conn.commit()
    finally:
        conn.close()


ANSWER = Answer(
    text="Holmes opposes Moriarty [1].",
    passages=(Passage(n=1, chunk_id="b1:1:0", book_id="b1", chapter_seq=7, text="x"),
              Passage(n=2, chunk_id="zz:2:0", book_id="zz", chapter_seq=2, text="y")),
    mode="graph", template="by_predicate", note=None,
    model="qwen2.5:3b-instruct-q4_K_M",
)


def _returning(answer):
    calls = []

    async def fake_answer(*args, **kwargs):
        calls.append((args, kwargs))
        return answer

    return fake_answer, calls


# --- the queryable-book gate ------------------------------------------------

def test_ask_refuses_when_no_book_is_in_the_graph(env: Path) -> None:
    # status says 'graphed' but the graph holds no Book: ground truth wins.
    _library(env, graphed=False, status="graphed")
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "who is holmes?"])
    assert result.exit_code == 1
    assert "lore process" in result.output
    assert calls == []


def test_ask_refuses_an_empty_data_dir_without_creating_it(env: Path) -> None:
    result = runner.invoke(app, ["ask", "who is holmes?"])
    assert result.exit_code == 1
    assert "lore process" in result.output
    assert not (env / "data").exists()


def test_a_book_in_the_graph_is_queryable_whatever_its_status(env: Path) -> None:
    # The real corpus: both graphed novels still read 'chunked', loaded
    # before `process` set 'graphed'. The gate must not depend on a backfill.
    _library(env, graphed=True, status="chunked")
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1


# --- output -----------------------------------------------------------------

def test_ask_prints_the_answer_titled_sources_mode_and_model(env: Path) -> None:
    _library(env, graphed=True)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert "Holmes opposes Moriarty [1]." in result.output
    assert "[1] A Study in Scarlet, chapter 7" in result.output
    assert "[2] zz, chapter 2" in result.output  # unknown book: its id
    assert "b1:1:0" not in result.output
    lines = result.output.strip().splitlines()
    assert lines[-1] == ("mode: graph via by_predicate"
                         " · answered by qwen2.5:3b-instruct-q4_K_M")


def test_ask_surfaces_the_fallback_note(env: Path) -> None:
    _library(env, graphed=True)
    answer = Answer(text="a", passages=(), mode="vector-fallback", template=None,
                    note="the graph contributed nothing", model="m")
    fake, _ = _returning(answer)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0
    assert "note: the graph contributed nothing" in result.output
    assert result.output.strip().splitlines()[-1] == "mode: vector-fallback · answered by m"


def test_ask_with_no_model_asked_says_only_the_mode(env: Path) -> None:
    _library(env, graphed=True)
    answer = Answer(text="nothing", passages=(), mode="empty", template=None, note=None)
    fake, _ = _returning(answer)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.output.strip().splitlines()[-1] == "mode: empty"


def test_baseline_is_passed_through(env: Path) -> None:
    _library(env, graphed=True)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        runner.invoke(app, ["ask", "q", "--baseline"])
    assert calls[0][1]["baseline"] is True


def test_a_model_that_is_down_is_one_clear_line_not_a_traceback(env: Path) -> None:
    _library(env, graphed=True)

    async def down(*args, **kwargs):
        raise httpx.ConnectError("All connection attempts failed")

    with patch("lore.cli.answer_question", down):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 1
    assert "ask failed" in result.output
    assert "Traceback" not in result.output


def test_ask_writes_nothing_to_the_library(env: Path) -> None:
    _library(env, graphed=True)
    data = env / "data"
    for path in data.rglob("*"):
        os.utime(path, (1_000_000, 1_000_000))
    before = {p: p.stat().st_mtime for p in data.rglob("*")}
    fake, _ = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    after = {p: p.stat().st_mtime for p in data.rglob("*")}
    # A read-only SQLite open may create its -wal/-shm side files; the
    # database, the graph and everything else must be untouched.
    side = {p for p in after if p.name.endswith(("-wal", "-shm"))}
    assert {p: m for p, m in after.items() if p not in side} == \
        {p: m for p, m in before.items() if p not in side}


# --- opt-in Gemini ------------------------------------------------------------

def test_gemini_without_a_key_exits_and_does_not_fall_back(env: Path) -> None:
    _library(env, graphed=True)
    _gemini_toml(env)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 2
    assert calls == [], "never silently answered by the local model"
    assert "GEMINI_API_KEY" in result.output
    assert "gemini.env" in result.output


def test_gemini_refuses_a_key_file_others_can_read(env: Path) -> None:
    _library(env, graphed=True)
    _gemini_toml(env)
    key_file = env / "home" / ".config" / "lore" / "gemini.env"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(f"GEMINI_API_KEY={SECRET}\n")
    key_file.chmod(0o644)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 2
    assert calls == []
    assert "chmod 600" in result.output
    assert SECRET not in result.output


def test_gemini_uses_the_key_file_and_never_prints_the_key(env: Path) -> None:
    _library(env, graphed=True)
    _gemini_toml(env)
    key_file = env / "home" / ".config" / "lore" / "gemini.env"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(f"GEMINI_API_KEY={SECRET}\n")
    key_file.chmod(0o600)
    seen = {}
    real = __import__("lore.cli", fromlist=["make_query_models"]).make_query_models

    def spy(config, api_key=None, **kwargs):
        seen["provider"], seen["key"] = config.synthesis.provider, api_key
        return real(config, api_key, **kwargs)

    answer = Answer(text="Mordecai Smith [1].", passages=(), mode="graph",
                    template="by_predicate", note=None, model="gemini-3.1-flash-lite")
    fake, _ = _returning(answer)
    with patch("lore.cli.answer_question", fake), patch("lore.cli.make_query_models", spy):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert seen == {"provider": "remote", "key": SECRET}
    assert SECRET not in result.output
    assert result.output.strip().splitlines()[-1] == \
        "mode: graph via by_predicate · answered by gemini-3.1-flash-lite"


def test_the_default_config_never_resolves_a_key(env: Path) -> None:
    _library(env, graphed=True)
    with patch("lore.cli.resolve_api_key") as resolve, \
            patch("lore.cli.answer_question", _returning(ANSWER)[0]):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert not resolve.called


def test_ask_records_to_a_ledger_the_library_predates(env: Path) -> None:
    """Reproduces the checked-in repo's real failure mode (found in review):
    a lore.db genuinely migrated only to version 3 -- no gemini_ledger table,
    which migration 4 adds -- with [lore.synthesis] on Gemini. `ask` never
    calls open_db on its own read-only path, so before recorder_for opened
    through open_db (Ruling A), the very first Gemini attempt raised
    `sqlite3.OperationalError: no such table: gemini_ledger` from inside
    `_generate_one` and lost the answer. This asserts both halves of the
    fix: the answer still comes back, and the pending migration was applied
    far enough to record the attempt.
    """
    data = env / "data"
    _stamp_migrations_through(data / "lore.db", 3)
    conn = sqlite3.connect(data / "lore.db")
    conn.execute("INSERT INTO books (id, title, author, source, file_path, status)"
                 " VALUES ('b1', 'A Study in Scarlet', NULL, 'upload', '/x', 'chunked')")
    conn.commit()
    conn.close()
    LanceStore(data / "lancedb")  # a load always leaves both vector tables
    kuzu = KuzuStore(data / "kuzu" / "graph")
    kuzu.execute("CREATE (:Book {id: 'b1', title: 'A Study in Scarlet', author: ''})")
    kuzu.close()
    _gemini_toml(env)
    key_file = env / "home" / ".config" / "lore" / "gemini.env"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(f"GEMINI_API_KEY={SECRET}\n")
    key_file.chmod(0o600)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"text": '{"claims": [], "can_answer": false}'}
        ]}}]})

    async def fake_answer_question(conn, kuzu, lance, question, models, *, baseline=False):
        # A real call through the client Task 2 wired -- not a bypass of it —
        # is what makes this test able to catch the bug the existing
        # answer_question fakes could not.
        await models.synthesize("prompt", Synthesis)
        return ANSWER

    factory = functools.partial(GeminiClient, transport=httpx.MockTransport(handler))
    with patch("lore.cli.answer_question", fake_answer_question), \
            patch("lore.query.agent.GeminiClient", factory):
        result = runner.invoke(app, ["ask", "q"])

    assert result.exit_code == 0, result.output
    assert "Holmes opposes Moriarty" in result.output
    check = sqlite3.connect(data / "lore.db")
    try:
        assert calls_today(check, "gemini-3.1-flash-lite", today()) == 1
    finally:
        check.close()


# --- Task 8b: selection on Gemini, and naming both models -------------------

def _answer(**changes):
    from dataclasses import replace
    return replace(ANSWER, **changes)


@pytest.mark.parametrize("selected,answered,tail", [
    ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
     " · selected by gemini-3.1-flash-lite · answered by gemini-3.5-flash-lite"),
    ("gemini-3.1-flash-lite", "gemini-3.1-flash-lite",
     " · selected and answered by gemini-3.1-flash-lite"),
    ("gemini-3.1-flash-lite", None, " · selected by gemini-3.1-flash-lite"),
    (None, "gemini-3.1-flash-lite", " · answered by gemini-3.1-flash-lite"),
], ids=["different", "same", "selection-only", "answer-only"])
def test_ask_names_the_selection_model_and_the_answering_model(
        env: Path, selected, answered, tail) -> None:
    _library(env, graphed=True)
    fake, _ = _returning(_answer(selection_model=selected, model=answered))
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert result.output.strip().splitlines()[-1] == "mode: graph via by_predicate" + tail


def test_selection_on_gemini_without_a_key_exits_and_does_not_fall_back(env: Path) -> None:
    _library(env, graphed=True)
    (env / "lore.toml").write_text('[lore.selection]\nprovider = "gemini"\n')
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 2
    assert calls == [], "never silently selected by the local model"
    assert "[lore.selection]" in result.output
    assert "GEMINI_API_KEY" in result.output


def test_selection_on_gemini_alone_still_resolves_the_key(env: Path) -> None:
    _library(env, graphed=True)
    (env / "lore.toml").write_text('[lore.selection]\nprovider = "gemini"\n')
    key_file = env / "home" / ".config" / "lore" / "gemini.env"
    key_file.parent.mkdir(parents=True)
    key_file.write_text(f"GEMINI_API_KEY={SECRET}\n")
    key_file.chmod(0o600)
    seen = {}

    def spy(config, api_key=None, **kwargs):
        seen["key"] = api_key
        return object()

    with patch("lore.cli.answer_question", _returning(ANSWER)[0]), \
            patch("lore.cli.make_query_models", spy):
        result = runner.invoke(app, ["ask", "q"])
    assert seen == {"key": SECRET}
    assert SECRET not in result.output


# --- the CLI as a whole --------------------------------------------------------

def test_every_existing_subcommand_still_resolves() -> None:
    # A single @app.command() would collapse Typer into single-command
    # mode and silently break the whole CLI.
    import re

    source = (Path(__file__).parent.parent / "lore" / "cli.py").read_text()
    commands = re.findall(r"@app\.command\(\)\ndef (\w+)\(", source)
    assert set(commands) >= {"doctor", "ingest", "books", "extract", "quota",
                             "process", "disambiguate", "graph", "ask"}
    for name in commands:
        result = runner.invoke(app, [name, "--help"])
        assert result.exit_code == 0, (name, result.output)


# --- Task 9b: a blank question is not a question -------------------------------

@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
def test_a_blank_question_is_rejected_before_anything_opens(env: Path, question) -> None:
    # Task 9: `lore ask ""` answered about Jonathan Small with exit 0.
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake), \
            patch("lore.cli.make_query_models") as models, \
            patch("lore.cli.KuzuStore") as kuzu:
        result = runner.invoke(app, ["ask", question])
    assert result.exit_code != 0
    assert "question" in result.output.lower()
    assert "lore process" not in result.output   # not the no-library message
    assert calls == [] and not models.called and not kuzu.called
    assert not (env / "data").exists()


# --- Task 10d: the sub-questions, when there is more than one ------------------

def test_ask_prints_sub_questions_under_the_mode_line_when_there_are_several(
        env: Path) -> None:
    _library(env, graphed=True)
    fake, _ = _returning(_answer(sub_questions=("Who is A?", "Why did B go?")))
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    last_two = result.output.strip().splitlines()[-2:]
    assert last_two[0].startswith("mode: graph via by_predicate")
    assert last_two[1] == "sub-questions: Who is A? | Why did B go?"


@pytest.mark.parametrize("subs", [(), ("q",)], ids=["none", "one"])
def test_ask_prints_no_sub_question_line_for_one_part(env: Path, subs) -> None:
    _library(env, graphed=True)
    fake, _ = _returning(_answer(sub_questions=subs))
    with patch("lore.cli.answer_question", fake):
        result = runner.invoke(app, ["ask", "q"])
    assert result.exit_code == 0, result.output
    assert "sub-questions" not in result.output
    assert result.output.strip().splitlines()[-1].startswith("mode: graph")


# --- depth, world and the answer reserve ------------------------------------

def test_ask_passes_depth_and_world_only_when_given(env: Path) -> None:
    _library(env, graphed=True)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        assert runner.invoke(app, ["ask", "q"]).exit_code == 0
        result = runner.invoke(app, ["ask", "q", "--depth", "deep", "--world", "Alpha Saga"])
    assert result.exit_code == 0, result.output
    assert "depth" not in calls[0][1] and "world" not in calls[0][1]
    assert calls[1][1]["depth"] == "deep" and calls[1][1]["world"] == "Alpha Saga"


def test_ask_depth_auto_is_the_default_and_a_bad_depth_is_refused(env: Path) -> None:
    _library(env, graphed=True)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        assert runner.invoke(app, ["ask", "q", "--depth", "auto"]).exit_code == 0
        assert runner.invoke(app, ["ask", "q", "--depth", "focused"]).exit_code == 0
        bad = runner.invoke(app, ["ask", "q", "--depth", "deeper"])
    assert "depth" not in calls[0][1] and calls[1][1]["depth"] == "focused"
    assert bad.exit_code == 2 and "auto, deep or focused" in bad.output and len(calls) == 2


def test_ask_gives_the_models_the_answer_reserve_check(env: Path) -> None:
    from lore.mcp import tools
    _library(env, graphed=True)
    fake, calls = _returning(ANSWER)
    with patch("lore.cli.answer_question", fake):
        assert runner.invoke(app, ["ask", "q"]).exit_code == 0
    models = calls[0][0][4]
    verdicts = iter([None, "every model is at its cap"])
    with patch.object(tools, "_check_synthesis_budget", lambda cfg: next(verdicts)):
        assert models.spend_ok() is True
        assert models.spend_ok() is False


def test_ask_names_an_unknown_world_without_a_traceback(env: Path) -> None:
    _library(env, graphed=True)

    async def refuse(*args, **kwargs):
        from lore.query.scope import UnknownWorld
        raise UnknownWorld("no world called 'Nowhere'")
    with patch("lore.cli.answer_question", refuse):
        result = runner.invoke(app, ["ask", "q", "--world", "Nowhere"])
    assert result.exit_code == 1 and "Nowhere" in result.output
