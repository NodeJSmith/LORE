"""LORE CLI."""
from __future__ import annotations

import asyncio
import dataclasses
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
import typer

from lore.config import LoreConfig
from lore.db.kuzu_store import KuzuStore
from lore.db.lance_store import LanceStore
from lore.db.sqlite import open_db, schema_version
from lore.graph.adjudicate import (
    make_gemini_first_person,
    make_gemini_pair,
    make_ollama_pair,
)
from lore.graph.loader import PartialLoadError, load_book
from lore.ingest.chunker import chunk_book
from lore.ingest.epub import parse_epub
from lore.ingest.matter import STORY, classify_book
from lore.ingest.models import IngestError, book_id_for_file
from lore.ingest.pdf import parse_pdf
from lore.worlds import (
    WorldError, create_world, delete_world, get_world, list_worlds, rename_world,
    books_in, ensure_reconciled, reconcile_worlds_from_graph, suggest_world,
    world_of,
)
from lore.ingest.registry import (
    chapter_anchors_of, find_books, forget_book, ingest_book, list_books, set_series,
)
from lore.inference.base import ProviderOutputError
from lore.inference.gemini import (
    GeminiClient,
    GeminiError,
    GeminiKeyFileError,
    default_key_file,
    limits_for,
    resolve_api_key,
)
from lore.inference.ollama import OllamaProvider
from lore.orchestrator.gemini_budget import day_report, recorder_for, today
from lore.graph.remove import remove_book_from_graph
from lore.orchestrator.jobs import (
    DONE,
    FAILED,
    WAITING_QUOTA,
    fail as fail_job,
    finish_stage,
    get_job,
    is_fresh,
    list_jobs,
)
from lore.orchestrator.move import prepare_move
from lore.orchestrator.extract_stage import ExtractStage
from lore.orchestrator.local import missing_gemini_key_message
from lore.orchestrator.pipeline import JobRefused, QuotaStop, run_book
from lore.orchestrator.run import run_extraction
from lore.orchestrator.stages import (
    BeatsStage,
    ChunkStage,
    CodexStage,
    DisambiguateStage,
    LoadStage,
    ReassignStage,
    RemoveStage,
)
from lore.query.agent import answer_question, make_query_models
from lore.resolve.disambiguation import (
    MAX_BATCH,
    AnswerMismatchError,
    DisambiguationStore,
)
# Aliased: `ask` is also this CLI's query command below, and the later def
# would silently shadow the import and break `lore disambiguate`.
from lore.resolve.disambiguation import ask as ask_disambiguation
from lore.resolve.synonyms import SYNONYM_BATCH, ask_synonyms

app = typer.Typer(no_args_is_help=True)


def _report(name: str, ok: bool, detail: str = "") -> bool:
    tag = "[ ok ]" if ok else "[fail]"
    typer.echo(f"{tag} {name}" + (f" — {detail}" if detail else ""))
    return ok


@app.callback()
def main() -> None:
    """LORE - Local Orchestration & Relational Extraction."""


@app.command()
def doctor() -> None:
    """Verify every subsystem is alive."""
    ok = True

    try:
        config = LoreConfig.load()
        config.ensure_dirs()
        ok &= _report("config", True, f"data_dir={config.data_dir}")
    except Exception as exc:
        _report("config", False, str(exc))
        raise typer.Exit(1)

    try:
        conn = open_db(config.sqlite_path)
        ok &= _report("sqlite", True, f"schema v{schema_version(conn)}")
        conn.close()
    except Exception as exc:
        ok &= _report("sqlite", False, str(exc))

    try:
        store = KuzuStore(config.kuzu_dir / "graph")
        ok &= _report("kuzu", True, f"{len(store.table_names())} tables")
        store.close()
    except Exception as exc:
        ok &= _report("kuzu", False, str(exc))

    try:
        lance = LanceStore(config.lancedb_dir)
        ok &= _report("lancedb", True, f"tables={sorted(lance.table_names())}")
    except Exception as exc:
        ok &= _report("lancedb", False, str(exc))

    async def _check_ollama() -> bool:
        # healthy() and aclose() must share one event loop: the client's
        # connections belong to the loop that opened them.
        provider = OllamaProvider(config.ollama)
        try:
            return await provider.healthy()
        finally:
            await provider.aclose()

    try:
        healthy = asyncio.run(_check_ollama())
        host = config.ollama.embed_base_url or config.ollama.host
        ok &= _report("ollama", healthy,
                      config.ollama.model if healthy else f"no server at {host}")
    except Exception as exc:
        healthy = False
        ok &= _report("ollama", False, str(exc))

    if healthy:
        ok &= _report(*_embedding_check(config))
    ok &= _report(*_model_check(config))

    raise typer.Exit(0 if ok else 1)


def _embedding_check(config) -> tuple[str, bool, str]:
    """Whether Ollama has the embedding model every book and question needs."""
    import httpx
    name = config.extraction.embed_model_ollama
    if base := config.ollama.embed_base_url:
        key = os.environ.get("LORE_EMBED_API_KEY")
        try:
            listed = httpx.get(f"{base.rstrip('/')}/models", timeout=10,
                               headers={"Authorization": f"Bearer {key}"} if key else None)
            listed.raise_for_status()
            served = {m.get("id", "") for m in listed.json().get("data", [])}
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            return "embeddings", False, f"could not list {base}'s models: {exc}"
        if name in served:
            return "embeddings", True, f"{name} on {base}"
        return "embeddings", False, f"{base} does not serve {name}"
    try:
        tags = httpx.get(f"{config.ollama.host.rstrip('/')}/api/tags", timeout=10).json()
        pulled = {m.get("name", "") for m in tags.get("models", [])}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return "embeddings", False, f"could not list Ollama's models: {exc}"
    if name in pulled or f"{name}:latest" in pulled:
        return "embeddings", True, name
    return "embeddings", False, f"{name} is not pulled: run `ollama pull {name}`"


def _model_check(config) -> tuple[str, bool, str]:
    """Which AI model processing and answers run on, or what to set up."""
    from lore.inference.providers import factory as providers
    from lore.orchestrator.stages import no_model_note
    if config.llm.provider == providers.OPENAI_COMPATIBLE:
        return "model", True, f"local model {config.llm.model or '?'} at {config.llm.base_url}"
    if no_model_note(config, "doctor") is None:
        return "model", True, config.llm.provider
    if config.extraction_provider == "ollama":
        return ("model", True, f"Ollama only ({config.ollama.model}); character profiles,"
                " timelines and name merging are skipped without a remote or local model")
    return ("model", False, "no AI model configured: set GEMINI_API_KEY (a free key:"
            " https://aistudio.google.com/apikey), or connect a local model in"
            " `lore ui` (Settings, AI providers) or under [lore.llm] in lore.toml")


@app.command()
def ingest(
    path: Path,
    force: bool = typer.Option(
        False,
        "--force",
        help="drop the book's existing rows first and re-ingest it",
    ),
    world: str | None = typer.Option(
        None, "--world", help="the world to put the book in (created if missing)"),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="accept the world prompt without asking"),
) -> None:
    """Parse, chunk, and register an EPUB or PDF."""
    config = LoreConfig.load()
    config.ensure_dirs()
    parsers = {".epub": parse_epub, ".pdf": parse_pdf}
    parser = parsers.get(path.suffix.lower())
    if parser is None:
        typer.echo(f"unsupported file type: {path.suffix} (need .epub or .pdf)")
        raise typer.Exit(2)
    try:
        book_id = book_id_for_file(path)
        parsed = parser(path)
        chunks = chunk_book(parsed, book_id)
        sections = classify_book(parsed)
    except IngestError as exc:
        typer.echo(f"ingest failed: {exc}")
        raise typer.Exit(1)
    conn = open_db(config.sqlite_path)
    try:
        # Drop first, then re-insert, so a re-chunk lands cleanly instead
        # of colliding with the old content-addressed chunk IDs.
        forgotten = forget_book(conn, book_id) if force else False
        world_id = None
        if not conn.execute("SELECT 1 FROM books WHERE id = ?", (book_id,)).fetchone():
            world_id = _choose_world(conn, world, parsed.series, parsed.title, yes)
        created = ingest_book(
            conn, book_id=book_id, title=parsed.title, author=parsed.author,
            source="upload", file_path=str(path), chunks=chunks,
            series=parsed.series, series_index=parsed.series_index,
            world_id=world_id, sections=sections,
            anchors=chapter_anchors_of(parsed.chapters),
        )
        if created:  # KOReader progress sync: the file's document ids
            from lore.kosync.links import hash_new_upload
            hash_new_upload(conn, book_id, path, path.name)
    finally:
        conn.close()
    if forgotten:
        typer.echo(f"cleared previous ingest of {book_id}")
    if not created:
        typer.echo(f"{parsed.title} ({book_id}) already ingested — no-op")
        return
    skipped = [s for s in sections if s.matter != STORY]
    typer.echo(
        f"{parsed.title} ({book_id}): "
        f"{len(parsed.chapters)} chapters, {len(chunks)} chunks"
        + (f"; {len(skipped)} of the sections are front or back matter and are"
           " not read as story" if skipped else "")
    )


def _choose_world(conn, world: str | None, series: str | None, title: str,
                  yes: bool) -> int | None:
    """The world id a new book goes in, asking before creating one (unless
    --yes). None means ingest_book makes the suggested new world itself."""
    if world is not None:
        try:
            found = get_world(conn, world)
            if found is not None:
                return found.id
            if not yes and not typer.confirm(f"create world {world.strip()!r}?"):
                raise typer.Exit(1)
            return create_world(conn, world)
        except WorldError as exc:
            typer.echo(f"ingest failed: {exc}")
            raise typer.Exit(2)
    world_id, name = suggest_world(conn, series, title)
    if world_id is not None:
        typer.echo(f"world: {name!r} (existing world, same series)")
        if not yes and not typer.confirm("put the book there?", default=True):
            raise typer.Exit(1)
        return world_id
    typer.echo(f"world: {name!r} (new world)")
    if not yes and not typer.confirm("create it?", default=True):
        typer.echo("nothing ingested; pass --world NAME to choose")
        raise typer.Exit(1)
    return None


@app.command()
def books() -> None:
    """List the ingested library."""
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        rows = list_books(conn)
        job_by_book = {job.book_id: job for job in list_jobs(conn)}
    finally:
        conn.close()
    if not rows:
        typer.echo("library is empty")
        return
    for row in rows:
        where = (f"  ({row['series']} #{row['series_index']:g})"
                 if row["series"] and row["series_index"] is not None else
                 f"  ({row['series']})" if row["series"] else "")
        typer.echo(
            f"{row['id']}  {row['title']}  [{row['status']}]  "
            f"{row['chunk_count']} chunks{where}  world: {row['world'] or '-'}{_job_note(job_by_book.get(row['id']))}"
        )


def _job_note(job) -> str:
    """` — job: state at stage (done/total)` for `lore books`, or nothing."""
    if job is None:
        return ""
    note = f"  job: {job.state}, stage {job.stage}"
    if job.total_items:
        note += f" ({job.done_items}/{job.total_items})"
    if job.state == WAITING_QUOTA and job.resumable_at is not None:
        note += f", resumes after {job.resumable_at.astimezone():%H:%M} local"
    return note


world_app = typer.Typer(help="Worlds: groups of books that share characters.",
                        no_args_is_help=True)
app.add_typer(world_app, name="world")


def _world_or_exit(conn, ref: str):
    found = get_world(conn, ref)
    if found is None:
        typer.echo(f"no world named {ref!r}")
        raise typer.Exit(1)
    return found


@world_app.command("list")
def world_list() -> None:
    """List worlds and the books in each."""
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        worlds = list_worlds(conn)
        if not worlds:
            typer.echo("no worlds")
            return
        titles = {b["id"]: b["title"] for b in list_books(conn)}
        for w in worlds:
            members = [titles.get(b, b) for b in books_in(conn, w.id)]
            typer.echo(f"{w.id}  {w.name}  ({len(members)} books)"
                       + (f": {'; '.join(members)}" if members else ""))
    finally:
        conn.close()


@world_app.command("rename")
def world_rename(world: str, new_name: str) -> None:
    """Rename a world."""
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        found = _world_or_exit(conn, world)
        try:
            rename_world(conn, found.id, new_name)
        except WorldError as exc:
            typer.echo(str(exc))
            raise typer.Exit(1)
    finally:
        conn.close()
    typer.echo(f"{found.name} -> {new_name.strip()}")


@world_app.command("reconcile")
def world_reconcile() -> None:
    """Merge the worlds of books that share an entity in the graph.

    For a library graphed before worlds existed: books joined by a shared
    character must live in one world. The world holding the most books is
    kept (a tie goes to a series world, then the oldest). It runs by itself
    once, at the first load after upgrading; this reruns it by hand.
    """
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        kuzu = KuzuStore(config.kuzu_dir / "graph")
        try:
            report = reconcile_worlds_from_graph(conn, kuzu)
            ensure_reconciled(conn, kuzu)  # a manual run also settles the marker
        finally:
            kuzu.close()
    finally:
        conn.close()
    if not report.merges:
        typer.echo("no world spans a shared entity - nothing to merge")
        return
    for m in report.merges:
        typer.echo(f"merged {', '.join(repr(n) for n in m.absorbed)} into"
                   f" {m.kept!r} ({len(m.books)} book(s) moved)")
    typer.echo(f"{report.merged} world(s) merged")


@world_app.command("delete")
def world_delete(world: str) -> None:
    """Delete an empty world."""
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        found = _world_or_exit(conn, world)
        try:
            delete_world(conn, found.id)
        except WorldError as exc:
            typer.echo(str(exc))
            raise typer.Exit(1)
    finally:
        conn.close()
    typer.echo(f"deleted world {found.name}")


book_app = typer.Typer(help="Per-book settings.", no_args_is_help=True)
app.add_typer(book_app, name="book")


@book_app.command("series")
def book_series(
    book: str = typer.Argument(..., help="book id, or its title (or part of it)"),
    series: str | None = typer.Option(None, "--series", help="the series' name"),
    index: float | None = typer.Option(
        None, "--index", help="the book's place in the series: 1, 2, 2.5 ..."),
    clear: bool = typer.Option(False, "--clear", help="forget the book's series"),
) -> None:
    """Set or clear a book's place in a series.

    Answers put facts from books of one series in story order. Books are
    ordered against each other only when both have the same series and an
    index; otherwise their order is treated as unknown.
    """
    if clear == bool(series or index is not None):
        typer.echo("give --series NAME with --index N, or --clear")
        raise typer.Exit(2)
    if not clear and (not (series or "").strip() or index is None):
        typer.echo("--series and --index go together")
        raise typer.Exit(2)
    if index is not None and not math.isfinite(index):
        typer.echo("--index must be a finite number")
        raise typer.Exit(2)
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        matches = find_books(conn, book)
        if not matches:
            typer.echo(f"no book matches {book!r} (see: lore books)")
            raise typer.Exit(1)
        if len(matches) > 1:
            typer.echo(f"more than one book matches {book!r}; use its id:")
            for m in matches:
                typer.echo(f"  {m['id']}  {m['title']}")
            raise typer.Exit(1)
        target = matches[0]
        set_series(conn, target["id"], None if clear else series.strip(),
                   None if clear else index)
    finally:
        conn.close()
    typer.echo(f"{target['title']}: series cleared" if clear
               else f"{target['title']}: {series.strip()} #{index:g}")


def _one_book(conn, ref: str) -> dict:
    """The one book `ref` names (id, or part of its title), or exit."""
    matches = find_books(conn, ref)
    if not matches:
        typer.echo(f"no book matches {ref!r} (see: lore books)")
        raise typer.Exit(1)
    if len(matches) > 1:
        typer.echo(f"more than one book matches {ref!r}; use its id:")
        for m in matches:
            typer.echo(f"  {m['id']}  {m['title']}")
        raise typer.Exit(1)
    return matches[0]


@book_app.command("move")
def book_move(
    book: str = typer.Argument(..., help="book id, or its title (or part of it)"),
    world: str = typer.Option(
        ..., "--world", help="the world to move the book to (created if missing)"),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="create a missing world without asking"),
) -> None:
    """Move a book to another world.

    The book leaves the graph, changes world and is loaded into the new one,
    from the saved extraction and answers. Interrupted? Run the same command
    again and it continues. To undo a move, move the book back.
    """
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        target = _one_book(conn, book)
        book_id = target["id"]
        found = get_world(conn, world)
        current = world_of(conn, book_id)
        if (found is not None and current is not None and current.id == found.id
                and not _unfinished(conn, book_id)):
            typer.echo(f"{target['title']} is already in world {found.name!r}"
                       " - nothing to do")
            return
        api_key = _graph_build_key(config, "move", extracting=False, loading=True)
        created = False
        if found is None:
            if not yes and not typer.confirm(f"create world {world.strip()!r}?"):
                raise typer.Exit(1)
            try:
                found = get_world(conn, world) or get_world(
                    conn, create_world(conn, world))
            except WorldError as exc:
                typer.echo(f"move failed: {exc}")
                raise typer.Exit(2)
            created = True
        stages = [_Recording(s) for s in move_stages(config, found.id,
                                                     api_key=api_key)]
        try:
            run = prepare_move(conn, book_id, found.id)  # claims the row too
        except JobRefused as exc:
            if created:
                delete_world(conn, found.id)
            typer.echo(f"move refused: {exc}")
            raise typer.Exit(1)
        if not run:
            if _unfinished(conn, book_id):
                typer.echo(f"{target['title']} is already in world {found.name!r}"
                           " with unfinished processing, which is not a move -"
                           " continue it instead")
            else:
                typer.echo(f"{target['title']} is already in world {found.name!r}"
                           " - nothing to do")
            return
        try:
            job = run_book(conn, config, book_id, stages, claimed=True)
        except BaseException as exc:  # the claimed row must not look running
            fail_job(conn, book_id, f"{type(exc).__name__}: {exc}"[:4000])
            raise
        failure = next((s.error for s in stages if s.error is not None), None)
        if job.state == FAILED:
            typer.echo(f"move failed: {failure or job.stopped_reason}")
            typer.echo(f"run `lore book move {book_id} --world {found.name!r}`"
                       " again to continue")
            raise typer.Exit(1)
        if job.state == WAITING_QUOTA:
            typer.echo(f"move paused - {job.stopped_reason}")
            if job.resumable_at is not None:
                typer.echo(f"allowance resets at"
                           f" {job.resumable_at.astimezone():%H:%M} (your local"
                           " time); then run the same command again")
            raise typer.Exit(1)
    finally:
        conn.close()
    typer.echo(f"{target['title']}: moved to world {found.name!r}")


def _unfinished(conn, book_id: str) -> bool:
    saved = get_job(conn, book_id)
    return saved is not None and saved.state != DONE


@book_app.command("remove-from-graph")
def book_remove_from_graph(
    book: str = typer.Argument(..., help="book id, or its title (or part of it)"),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="do not ask for confirmation"),
) -> None:
    """Take a book out of the graph and the vector indexes.

    Its chunks, extraction and every cache stay, so `lore process BOOK
    --skip-extract` (or Continue in the library) puts it back.
    """
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        target = _one_book(conn, book)
        book_id = target["id"]
        saved = get_job(conn, book_id)
        if saved is not None and is_fresh(saved, datetime.now(timezone.utc)):
            typer.echo("remove refused: a job is running for this book")
            raise typer.Exit(1)
        if not yes and not typer.confirm(
                f"remove {target['title']!r} from the graph? Its chunks and"
                " caches stay."):
            raise typer.Exit(1)
        kuzu = KuzuStore(config.kuzu_dir / "graph")
        try:
            report = remove_book_from_graph(
                conn, kuzu, LanceStore(config.lancedb_dir), book_id)
        finally:
            kuzu.close()
        if saved is not None:
            # A finished job would read "ready" for a book that is no longer
            # in the graph: leave it ready to load again.
            finish_stage(conn, book_id, "load")
    finally:
        conn.close()
    typer.echo(
        f"{target['title']}: removed {report.chunks} chunks,"
        f" {report.rel_edges} relationships, {report.entities_deleted} entities"
        f" ({report.entities_released} shared entities kept), {report.beats} beats")


sample_app = typer.Typer(help="The sample library new accounts start with.",
                         no_args_is_help=True)
app.add_typer(sample_app, name="sample")


@sample_app.command("make")
def sample_make(
    source: Path = typer.Option(..., "--from", help="the library to copy (only read)"),
    keep: str = typer.Option(..., "--keep", help="the id of the one book to keep"),
    out: Path = typer.Option(..., "--out", help="where the template goes; must not exist"
                             " (the server's is <data root>/sample)"),
    world: str = typer.Option("Sherlock Holmes", "--world",
                              help="the name of the kept book's world in the template"),
) -> None:
    """Make the sample library: a copy of a library holding one book.

    Every other book is removed from the copy (graph, vectors, rows and
    files), the reader's own state is cleared, the codex entries the removal
    dropped are rebuilt from saved answers, and the stores are rewritten so
    nothing of the removed books stays in their files. The source is never
    changed. Asks no model; the codex rebuild embeds locally (Ollama).
    """
    from lore import sample

    try:
        summary = sample.make_template(source, out, keep, world_name=world)
    except sample.SampleError as exc:
        typer.echo(f"sample not made: {exc}")
        raise typer.Exit(1)
    typer.echo(f"sample library made at {out}")
    for line in summary.lines():
        typer.echo(f"  {line}")


classics_app = typer.Typer(help="Free classics: Project Gutenberg's catalogue.",
                           no_args_is_help=True)
app.add_typer(classics_app, name="classics")


@classics_app.command("export")
def classics_export(
    csv_path: Path = typer.Option(..., "--csv", help="Gutenberg's pg_catalog.csv"),
    out: Path = typer.Option(..., "--out", help="the prebuilt catalogue to write (.jsonl.gz)"),
    min_rows: int = typer.Option(40_000, "--min-rows", help="refuse a shorter catalogue"),
) -> None:
    """Make the prebuilt catalogue LORE downloads first (catalog.jsonl.gz)
    from pg_catalog.csv: what the gutenberg-catalog GitHub workflow runs."""
    from lore.gutenberg import catalog

    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = catalog.export_jsonl_gz(catalog.parse_csv(handle), out, min_rows=min_rows)
        catalog.read_jsonl_gz(out, min_rows=min_rows)  # reads back as LORE will
    except catalog.CatalogError as exc:
        typer.echo(f"not exported: {exc}")
        raise typer.Exit(1)
    typer.echo(f"{out}: {rows} books, {out.stat().st_size} bytes")


@classics_app.command("refresh")
def classics_refresh(
    force: bool = typer.Option(False, "--force", help="refresh even if this week's is in"),
) -> None:
    """Fetch Gutenberg's catalogue (pg_catalog.csv) from the configured
    address and rebuild the search index under the data root. The web app
    does this on its own at most weekly; a failure keeps the current index."""
    from datetime import datetime, timezone

    from lore.gutenberg import catalog
    from lore.gutenberg.net import ClassicsSettings, Fetcher

    config = LoreConfig.load()
    settings = ClassicsSettings.from_config(config)
    fetcher = Fetcher(settings)
    try:
        outcome = catalog.refresh(config.data_dir, fetcher,
                                  now=datetime.now(timezone.utc), force=force)
    finally:
        fetcher.close()
    state = catalog.read_state(config.data_dir)
    typer.echo({
        "fresh": "the catalogue is up to date (checked this week; --force to fetch anyway)",
        "busy": "another refresh is running",
        "unchanged": "the catalogue has not changed since the last fetch",
        "updated": f"the catalogue now lists {state.get('rows', 0)} books",
        "failed": f"the refresh failed, the current index is kept: {state.get('error')}",
    }[outcome])
    if outcome == "failed":
        raise typer.Exit(1)


repair_app = typer.Typer(help="Repairs to an existing library that ask no model.",
                         no_args_is_help=True)
app.add_typer(repair_app, name="repair")


@repair_app.command("matter")
def repair_matter(
    book: str | None = typer.Option(
        None, "--book", help="one book (id, or its title or part of it); default every book"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="show what would change and change nothing"),
) -> None:
    """Classify books' sections as front matter, story or back matter, and
    delete what front and back matter produced (beats, codex statements,
    graph evidence, vectors). Asks no model; safe to run again.
    """
    from lore.graph.repair_matter import apply_repair, plan_repair

    config = LoreConfig.load()
    if not config.sqlite_path.exists():
        typer.echo("no library yet")
        raise typer.Exit(1)
    conn = open_db(config.sqlite_path)
    kuzu = lance = None
    try:
        targets = [_one_book(conn, book)] if book else list_books(conn)
        if not dry_run:
            for target in targets:
                saved = get_job(conn, target["id"])
                if saved is not None and is_fresh(saved, datetime.now(timezone.utc)):
                    typer.echo(f"repair refused: a job is running for {target['title']}")
                    raise typer.Exit(1)
        graph = config.kuzu_dir / "graph"
        if graph.exists():
            kuzu = KuzuStore(graph, read_only=dry_run)
        if config.lancedb_dir.exists():
            lance = LanceStore(config.lancedb_dir)
        roots = [Path.cwd(), config.data_dir.resolve().parent]
        for target in targets:
            plan = plan_repair(conn, kuzu, lance, target["id"], roots)
            _print_matter_plan(plan, dry_run)
            if not dry_run and (plan.changed or plan.deletes_anything):
                apply_repair(conn, kuzu, lance, plan)
    finally:
        if kuzu is not None:
            kuzu.close()
        conn.close()


def _print_matter_plan(plan, dry_run: bool) -> None:
    from lore.ingest.matter import STORY, story_numbers

    numbers = story_numbers(plan.sections)
    verb = "would delete" if dry_run else "deleted"
    typer.echo(f"{plan.title} ({plan.book_id}): sections read from the {plan.source};"
               f" {len(numbers)} story chapters of {len(plan.sections)} sections"
               + ("" if plan.changed else " (classification unchanged)"))
    for c in plan.sections:
        label = (f"story ch. {numbers[c.seq]}" if c.matter == STORY
                 else f"{c.matter} matter ({c.reason})")
        typer.echo(f"  section {c.seq}: {label}" + (f" - {c.heading}" if c.heading else ""))
    if not plan.deletes_anything:
        typer.echo("  nothing to delete")
        return
    typer.echo(f"  {verb}: {len(plan.beats)} beats, {len(plan.codex)} codex statements,"
               f" {len(plan.rel_edges)} relationships, {plan.chunk_nodes} chunk nodes,"
               f" {plan.chapter_nodes} chapter nodes, {len(plan.vector_chunks)} chunk vectors,"
               f" {len(plan.entities_deleted)} entities; {len(plan.books_released)} entities"
               " lose this book")
    for beat_id, chapter, text in plan.beats:
        typer.echo(f"    beat (section {chapter}): {text}")
    for _sid, entity, statement in plan.codex:
        typer.echo(f"    codex ({entity}): {statement}")
    for subject, predicate, obj, chunk in plan.rel_edges:
        typer.echo(f"    relationship: {subject} -[{predicate}]-> {obj}  ({chunk})")
    for entity_id, name in plan.entities_deleted:
        typer.echo(f"    entity: {name} ({entity_id})")
    for entity_id in sorted(plan.books_released):
        typer.echo(f"    entity {entity_id} loses this book")


def _llm_credentials(config: LoreConfig, command: str):
    """[lore.llm]'s Claude or OpenAI credentials, or a clear exit."""
    from lore.inference.providers import factory as providers
    try:
        return providers.credentials(config)
    except (ValueError, GeminiKeyFileError) as exc:
        typer.echo(f"{command} failed: {exc}")
        raise typer.Exit(2)


def _graph_build_key(
    config: LoreConfig, command: str, *, extracting: bool, loading: bool
) -> str | None:
    """The Gemini key the graph build needs, or None if no step is on Gemini.

    Checked before any unit is dispatched or any store is opened. Never
    falls back to a local model: the user chose Gemini, and a silent
    downgrade would hide the quality drop.
    """
    settings: list[str] = []
    alternatives: list[str] = []
    if extracting and config.extraction_provider == "remote":
        settings.append('extraction_provider = "remote"')
        alternatives.append('extraction_provider = "ollama"')
    if loading and config.adjudication.provider == "remote":
        settings.append('[lore.adjudication] provider = "remote"')
        alternatives.append('[lore.adjudication] provider = "ollama"')
    if not settings:
        return None
    if config.llm.provider != "gemini":
        # [lore.llm] picks Claude or OpenAI: check its key now, before any
        # unit is dispatched; each step then builds its model from it.
        _llm_credentials(config, command)
        return None
    try:
        api_key = resolve_api_key(key_file=default_key_file())
    except GeminiKeyFileError as exc:
        typer.echo(f"{command} failed: {exc}")
        raise typer.Exit(2)
    if api_key is None:
        typer.echo(missing_gemini_key_message(
            settings, "set " + ", or ".join(alternatives) + " to run without Gemini"
        ))
        raise typer.Exit(2)
    return api_key


@app.command()
def extract(
    book_id: str,
    resume: bool = typer.Option(False, "--resume", help="skip completed work units"),
) -> None:
    """Extract entities and relationships for an ingested book."""
    config = LoreConfig.load()
    api_key = _graph_build_key(config, "extract", extracting=True, loading=False)
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        report = run_extraction(
            config, conn, book_id, resume=resume,
            on_event=lambda message: typer.echo(f"       {message}"),
            api_key=api_key,
        )
    except ValueError as exc:
        typer.echo(f"extract failed: {exc}")
        raise typer.Exit(1)
    finally:
        conn.close()
    summary = (
        f"{report.book_id}: {report.units_completed}/{report.units_total} units, "
        f"{report.chunks_ok} chunks extracted, {report.chunks_dead} dead-lettered"
    )
    typer.echo(summary)
    if report.stopped_reason:
        typer.echo(f"stopped early — {report.stopped_reason}")
        if report.units_completed < report.units_total:
            raise typer.Exit(1)
    if report.units_failed:
        typer.echo(f"{report.units_failed} unit(s) failed — rerun with --resume")
        raise typer.Exit(1)


@app.command()
def quota() -> None:
    """Show today's Gemini requests against each model's daily budget."""
    config = LoreConfig.load()
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        day = today()
        gemini = day_report(conn, day)
    finally:
        conn.close()
    if not gemini:
        typer.echo(f"{day}: no Gemini requests recorded")
        return
    typer.echo(f"{day}: Gemini requests")
    for row in gemini:
        typer.echo(
            f"  {row['model']}: {row['count']} of {row['limit']} used,"
            f" {row['remaining']} remaining"
        )


def _load_book_sync(config: LoreConfig, conn, book_id: str, api_key: str | None = None):
    """Own the event loop and the store handles for one load."""
    # The pair is built first: a missing key refuses before a store opens.
    # Gemini answers are cached in data/adjudication/, so a reload asks only
    # questions it has never had answered.
    # Task 10c: first-person speaker resolution follows the same provider.
    # On Ollama it is skipped (and `process` says so): a wrong speaker is a
    # false fact in the graph, and the local 3B's record on judgement
    # questions here is the reason adjudication moved to Gemini.
    first_person = None
    close_first_person = None
    if config.adjudication.provider == "remote":
        embed, adjudicate, aclose = make_gemini_pair(config, api_key)
        try:
            first_person, close_first_person = make_gemini_first_person(config, api_key)
        except BaseException:
            asyncio.run(aclose())
            raise
    else:
        embed, adjudicate, aclose = make_ollama_pair(config)
    kuzu = KuzuStore(config.kuzu_dir / "graph")
    lance = LanceStore(config.lancedb_dir)
    # Opt-in, default-off, and offline either way: the store only records
    # the merges the resolver refused and reads answers a previous `lore
    # disambiguate` already paid for. No API call happens in a load.
    disambiguation = (
        DisambiguationStore(config.disambiguation_dir)
        if config.disambiguation.enabled else None
    )

    async def _run():
        # The close MUST share the loop the requests ran on: httpx binds its
        # sockets to the running loop, and closing them from a second
        # asyncio.run() raises "Event loop is closed" *after* a successful
        # load — turning a loaded graph into a spurious `process failed`.
        try:
            return await load_book(
                config, conn, kuzu, lance, book_id, embed, adjudicate,
                disambiguation=disambiguation, first_person=first_person,
            )
        finally:
            try:
                if close_first_person is not None:
                    await close_first_person()
            finally:
                await aclose()

    try:
        return asyncio.run(_run())
    finally:
        kuzu.close()


class _RunExtractionStage:
    """Today's extraction, wrapped as a pipeline stage (the ExtractStage seam).

    Used by `default_stages` until a purpose-built ExtractStage is passed in
    its place. A Gemini run that stopped early (quota, key, network) becomes
    a QuotaStop so the job parks; any other stop only records the report, and `process` prints it as incomplete after the
    load, as before.
    """

    name = "extract"

    def __init__(self, config: LoreConfig, *, resume: bool,
                 api_key: str | None) -> None:
        self._config = config
        self._resume = resume
        self._api_key = api_key
        self.report = None

    def total(self, ctx) -> int:
        return 0

    def run(self, ctx, job_ctl) -> None:
        job_ctl.advance(0)
        # Looked up at call time, so tests may patch `lore.cli.run_extraction`.
        self.report = run_extraction(
            self._config, ctx.conn, ctx.book_id, resume=self._resume,
            on_event=lambda message: typer.echo(f"       {message}"),
            api_key=self._api_key,
        )
        if self._config.extraction_provider == "remote" and self.report.stopped_reason:
            # Loading a half-extracted book would spend adjudication requests
            # on questions the finished book asks differently.
            raise QuotaStop(self.report.stopped_reason)


def _load_and_relink(config: LoreConfig, conn, book_id: str,
                     api_key: str | None):
    """A graph load, then the beats' entity names (and the codex's entity
    ids) re-pointed at the new ids.

    Beats store names, so a load that merges or splits entities moves them
    without any request. Both lookups are at call time (tests patch them).
    """
    report = _load_book_sync(config, conn, book_id, api_key=api_key)
    _relink_beats(config, conn)
    _relink_codex(config, conn)
    return report


def _relink_beats(config: LoreConfig, conn) -> None:
    from lore.beats.store import relink

    path = config.kuzu_dir / "graph"
    if not path.exists() or conn.execute(
            "SELECT 1 FROM beats LIMIT 1").fetchone() is None:
        return
    graph = KuzuStore(path, read_only=True)
    try:
        relink(conn, graph)
    finally:
        graph.close()


def _relink_codex(config: LoreConfig, conn) -> None:
    from lore.codex.store import relink

    path = config.kuzu_dir / "graph"
    if not path.exists() or conn.execute(
            "SELECT 1 FROM codex_summaries LIMIT 1").fetchone() is None:
        return
    graph = KuzuStore(path, read_only=True)
    try:
        relink(conn, graph)
    finally:
        graph.close()


def default_stages(config: LoreConfig, *, skip_extract: bool = False,
                   resume: bool = False, api_key: str | None = None,
                   extract_stage=None) -> list:
    """The stages `lore process` runs, in order.

    `extract_stage` is the seam for extraction: pass a pipeline Stage named
    "extract" to use it; None wraps today's `run_extraction`. With
    `skip_extract` there is no extract stage at all.
    """
    stages: list = [ChunkStage()]
    if not skip_extract:
        if extract_stage is None:
            extract_stage = (
                ExtractStage(api_key=api_key,
                             on_event=lambda m: typer.echo(f"       {m}"))
                if config.extraction_provider == "remote" else
                _RunExtractionStage(config, resume=resume, api_key=api_key))
        stages.append(extract_stage)
    load_stage = LoadStage(
        # Looked up at call time, so tests may patch `lore.cli._load_book_sync`.
        lambda cfg, conn, book_id: _load_and_relink(cfg, conn, book_id, api_key))
    stages.append(load_stage)
    # New answers apply on one more (free) load, right after the request.
    stages.append(DisambiguateStage(reload=load_stage.reload))
    stages.append(BeatsStage())
    stages.append(CodexStage())
    return stages


def move_stages(config: LoreConfig, world_id: int, *,
                api_key: str | None = None) -> list:
    """The stages of a move to `world_id`: out of the graph, new world, load
    into it, beats rebuilt from their cache, the codex of both worlds rebuilt
    (see orchestrator/move.py)."""

    def load(cfg, conn, book_id):
        report = _load_and_relink(cfg, conn, book_id, api_key)
        _set_status(conn, book_id, "graphed")
        return report

    return [RemoveStage(), ReassignStage(world_id), LoadStage(load), BeatsStage(),
            CodexStage(all_worlds=True)]


def _set_status(conn, book_id: str, status: str) -> None:
    with conn:
        conn.execute("UPDATE books SET status = ? WHERE id = ?", (status, book_id))


class _Recording:
    """Wraps a stage to keep the exception that failed it.

    run_book stores a failure as text on the job row; `process` needs the
    exception itself to tell a half-loaded graph from an ordinary failure.
    """

    def __init__(self, stage) -> None:
        self._stage = stage
        self.name = stage.name
        self.error: Exception | None = None

    def total(self, ctx) -> int:
        return self._stage.total(ctx)

    def run(self, ctx, job_ctl) -> None:
        try:
            self._stage.run(ctx, job_ctl)
        except Exception as exc:  # noqa: BLE001 - re-raised for the runner
            if not isinstance(exc, QuotaStop):
                self.error = exc
            raise


@app.command()
def process(
    book_id: str,
    resume: bool = typer.Option(
        False, "--resume",
        help="continue the saved job (skips completed work units and stages)"),
    skip_extract: bool = typer.Option(
        False, "--skip-extract", help="reload the graph from existing artifacts"
    ),
    force: bool = typer.Option(
        False, "--force",
        help="start even though the Gemini allowance has not reset yet"),
) -> None:
    """Extract, resolve entities, and load the graph for a book.

    Progress is saved per book (see `lore books`): a run stopped by the
    daily Gemini allowance resumes from where it stopped.

    Note: even with --skip-extract, loading re-runs the resolver's
    adjudication against whatever the graph already holds, so a reload
    still does real work — it is not instantaneous. On the local model that
    is real LLM work; on Gemini ([lore.adjudication] provider = "remote")
    answered questions come from data/adjudication/answers.json and only
    new ones spend requests.
    """
    config = LoreConfig.load()
    api_key = _graph_build_key(
        config, "process", extracting=not skip_extract, loading=True
    )
    config.ensure_dirs()
    conn = open_db(config.sqlite_path)
    try:
        # The job row references the book, so an unregistered id is refused
        # here with a message rather than as a foreign-key error.
        if conn.execute("SELECT 1 FROM books WHERE id = ?", (book_id,)).fetchone() is None:
            typer.echo(f"process failed: unknown book {book_id} (see `lore books`)")
            raise typer.Exit(1)
        saved = get_job(conn, book_id)
        # A saved, unfinished job means finished extraction units are skipped.
        resume_units = resume or (saved is not None and saved.state != DONE)
        stages = [_Recording(stage) for stage in default_stages(
            config, skip_extract=skip_extract, resume=resume_units, api_key=api_key)]
        try:
            job = run_book(conn, config, book_id, stages, force=force)
        except JobRefused as exc:
            typer.echo(f"process refused: {exc}")
            if "resets at" in str(exc):
                typer.echo("pass --force to try anyway")
            raise typer.Exit(1)
        by_name = {s.name: s._stage for s in stages}
        failure = next((s.error for s in stages if s.error is not None), None)
        if job.state == FAILED:
            if isinstance(failure, PartialLoadError):
                # The graph committed but the vector write did not: the book is
                # genuinely half-loaded. Never report success or mark it ready —
                # a plain re-run repairs it because the load is idempotent.
                typer.echo(f"process failed: {failure}")
                typer.echo(
                    f"book {book_id} is NOT fully processed — re-run "
                    f"`lore process {book_id} --skip-extract` to repair it"
                )
            else:
                typer.echo(f"process failed: {failure or job.stopped_reason}")
            raise typer.Exit(1)
    finally:
        conn.close()
    extraction = getattr(by_name.get("extract"), "report", None)
    load_stage = by_name["load"]
    if job.state == WAITING_QUOTA:
        if job.stage == "extract" and extraction is not None:
            typer.echo(f"extraction stopped early — {extraction.stopped_reason}")
            typer.echo(
                f"extraction: {extraction.units_completed}/{extraction.units_total}"
                f" units run; the graph was NOT loaded. Rerun `lore process"
                f" {book_id} --resume` to finish it."
            )
        else:
            typer.echo(f"process paused — {job.stopped_reason}")
        if job.resumable_at is not None:
            typer.echo(
                f"allowance resets at {job.resumable_at.astimezone():%H:%M}"
                f" (your local time); then run `lore process {book_id} --resume`")
        raise typer.Exit(1)
    report = load_stage.report
    if report is None:
        # Nothing ran: the job was already past load. Say where it stands.
        typer.echo(f"{book_id}: nothing left to do")
        _mark_graphed(config, book_id)
        return
    typer.echo(
        # "canonical" because each merged alias is ALSO persisted as its own
        # node, linked by ALIAS_OF: `lore graph` counts those too, so the
        # two commands legitimately report different Entity totals.
        f"{report.book_id}: {report.entities} canonical entities "
        f"({report.alias_links} aliases merged), "
        f"{report.rel_edges} relationships, {report.chunks} chunks indexed"
    )
    for name in ("disambiguate", "beats", "codex"):
        note = getattr(by_name.get(name), "note", None)
        if note:  # no model configured for it: the book is processed without it
            typer.echo(f"{name}: {note}")
    if report.dropped_edges:
        typer.echo(
            f"{report.dropped_edges} edge(s) dropped — an endpoint was named"
            " nowhere in the book"
        )
    if report.self_loop_edges:
        typer.echo(
            f"{report.self_loop_edges} self-loop edge(s) dropped — subject and"
            " object are the same entity"
        )
    if report.kind_mismatch_edges:
        typer.echo(
            f"{report.kind_mismatch_edges} edge(s) dropped — the predicate does not"
            " fit the kinds it joins (e.g. an object BECOMES an event)"
        )
    if report.first_person_checked:
        typer.echo(
            f"{report.first_person_rewrites} first-person endpoint(s) rewritten to"
            f" their speaker, {report.first_person_unresolved} left unresolved and"
            f" dropped ({report.speaker_requests} speaker request(s);"
            f" narrator hint: {report.narrator or 'none'})"
        )
        if report.speaker_mismatches:
            typer.echo(
                f"{report.speaker_mismatches} passage(s) got a misaligned speaker"
                " answer; left unresolved and not cached"
            )
    elif config.adjudication.provider == "ollama":
        typer.echo(
            "first-person speaker resolution skipped — it runs only with"
            ' [lore.adjudication] provider = "remote"'
        )
    if report.dropped_mentions:
        typer.echo(
            f"{report.dropped_mentions} mention(s) dropped — not a probable"
            " entity (a definite description or unnamed fragment)"
        )
    if report.boilerplate_chunks:
        typer.echo(
            f"{report.boilerplate_chunks} chunk(s) skipped — Gutenberg"
            " header or licence boilerplate, not story text"
        )
    if extraction is not None:
        # Always, the way `extract` does. "N chunks indexed" above is the
        # book's full chunk count (every chunk is embedded regardless of
        # extraction outcome), so it is no signal at all about how much of
        # the book actually made it into the graph. These two are.
        typer.echo(
            f"extraction: {extraction.units_completed}/{extraction.units_total}"
            f" units run, {extraction.chunks_ok} chunks extracted,"
            f" {extraction.chunks_dead} dead-lettered"
        )
    if extraction is not None and (extraction.units_failed or extraction.stopped_reason
                                   or extraction.chunks_dead):
        # The load above only ever reads completed units, so it is correct
        # and worth keeping — but the graph it produced is partial, and a
        # bare success line here would tell the user their book is in the
        # graph when it is not. Say so, and never exit 0 for this.
        #
        # `chunks_dead` is the third signal and the easiest to miss: a unit
        # whose every chunk dead-lettered still COMPLETES, so it shows up
        # in neither `units_failed` nor `stopped_reason`. Note the residual
        # — `chunks_dead` only counts units run by THIS invocation, so a
        # `--resume` that re-runs nothing reports clean even if a previous
        # run dead-lettered chunks. `units_completed < units_total` is not
        # the fix for that: it false-fires on exactly that legitimate
        # resume, where 0/3 units pending is a complete success.
        reason = (
            extraction.stopped_reason
            or (f"{extraction.units_failed} unit(s) failed"
                if extraction.units_failed else "")
            or f"{extraction.chunks_dead} chunk(s) dead-lettered"
        )
        typer.echo(
            f"extraction incomplete ({reason}): the graph above reflects"
            f" only what was successfully extracted. Rerun `lore process"
            f" {book_id} --resume` to finish it."
        )
        raise typer.Exit(1)

    # Success path only: every failure above has already exited non-zero.
    # Spec 5. `ask` does not gate on this (it asks the graph itself), so a
    # book loaded before this line existed stays queryable without a backfill.
    _mark_graphed(config, book_id)


def _mark_graphed(config: LoreConfig, book_id: str) -> None:
    conn = open_db(config.sqlite_path)
    try:
        conn.execute("UPDATE books SET status = 'graphed' WHERE id = ?", (book_id,))
        conn.commit()
    finally:
        conn.close()


@app.command()
def disambiguate(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="show the pending questions and spend nothing"
    ),
) -> None:
    """Answer the ambiguous merges a load refused — one batched API call.

    This is the ONLY command that spends the Gemini free tier, and that
    tier is counted per DAY: 500 requests on the Lite models, 20 on
    Flash. Every pending question goes in one request and every answer is
    cached, so a whole corpus costs ONE request on first use and ZERO on
    every reload. Deliberately separate from `lore process`, which only
    records these questions.
    """
    config = LoreConfig.load()
    config.ensure_dirs()
    store = DisambiguationStore(config.disambiguation_dir)

    if not config.disambiguation.enabled:
        typer.echo(
            "note: disambiguation is off — set `enabled = true` under"
            " [lore.disambiguation] in lore.toml so `lore process` records"
            " questions and applies these answers"
        )

    pending = store.pending()
    todo = store.unanswered(pending)
    # Synonym questions (lore/resolve/synonyms.py): their own prompt and cache.
    pending_synonyms = store.pending_synonyms()
    synonyms_todo = store.unanswered_synonyms(pending_synonyms)
    if not todo and not synonyms_todo:
        total = len(pending) + len(pending_synonyms)
        typer.echo(
            f"nothing to ask — {total} pending question(s),"
            f" {total} already answered (0 requests spent)"
        )
        return
    batches = -(-len(todo) // MAX_BATCH) + -(-len(synonyms_todo) // SYNONYM_BATCH)

    if dry_run:
        typer.echo(
            f"would ask {len(todo) + len(synonyms_todo)} question(s) in {batches}"
            " request(s) (0 requests spent):"
        )
        for index, question in enumerate(todo, start=1):
            options = " | ".join(c.name for c in question.candidates)
            typer.echo(f"  {index}. {question.mention} ({question.kind})"
                       f" -> {options} | none")
            typer.echo(f"     {question.evidence}")
        for index, question in enumerate(synonyms_todo, start=len(todo) + 1):
            typer.echo(f"  {index}. {question.a.name} ({question.a.kind}) /"
                       f" {question.b.name} ({question.b.kind}) ->"
                       " same | claimed | different")
            if question.together:
                typer.echo(f"     {question.together}")
        return
    todo_count = len(todo) + len(synonyms_todo)

    try:
        api_key = (_llm_credentials(config, "disambiguate").key
                   if config.llm.provider != "gemini"
                   else resolve_api_key(key_file=default_key_file()))
    except GeminiKeyFileError as exc:
        typer.echo(f"disambiguate failed: {exc}")
        typer.echo(f"{todo_count} question(s) still pending; 0 requests spent.")
        raise typer.Exit(2)
    if api_key is None:
        typer.echo(
            "no API key: set GEMINI_API_KEY (or GOOGLE_API_KEY) in your"
            " environment, or put one line `GEMINI_API_KEY=...` in"
            " ~/.config/lore/gemini.env with mode 600. A free key comes from"
            " https://aistudio.google.com/apikey — it is never read from"
            " lore.toml, so it cannot end up in git."
        )
        typer.echo(
            f"{todo_count} question(s) still pending; 0 requests spent."
        )
        raise typer.Exit(2)

    # A cascade, not one model: a 429/503/404 moves to the next entry
    # instead of sleeping, which is what turns five per-model daily quotas
    # into aggregate capacity.
    if config.llm.provider != "gemini":
        from lore.inference.providers import factory as providers
        client = providers.build(_llm_credentials(config, "disambiguate"), config,
                                 "disambiguate", gemini_models=config.disambiguation.models)
    else:
        client = GeminiClient(api_key, models=config.disambiguation.models,
                              recorder=recorder_for(config.sqlite_path))

    async def _run():
        # Same loop for the request and the close: httpx binds its sockets
        # to the loop that opened them.
        try:
            names = await ask_disambiguation(client, todo) if todo else {}
            same = await ask_synonyms(client, synonyms_todo) if synonyms_todo else {}
            return names, same
        finally:
            await client.aclose()

    try:
        answers, synonym_answers = asyncio.run(_run())
    except (GeminiError, AnswerMismatchError) as exc:
        typer.echo(f"disambiguate failed: {exc}")
        # Nothing is written until a complete, verified answer set is in
        # hand, so a failure here can never leave a half-answered cache
        # that quietly mis-merges entities on the next load.
        typer.echo(
            "the answer cache was not modified — re-run `lore disambiguate`"
            " to try again"
        )
        raise typer.Exit(1)

    if answers:
        store.save_answers(answers)
    if synonym_answers:
        store.save_synonym_answers(synonym_answers)
    merges = sum(1 for value in answers.values() if value)
    typer.echo(
        f"asked {todo_count} question(s) in {batches} request(s);"
        f" answered by {client.last_model}"
        f" ({client.requests_made} HTTP call(s) across the cascade)"
    )
    typer.echo(
        f"recorded {len(answers)} answer(s): {merges} merge(s),"
        f" {len(answers) - merges} refusal(s)"
    )
    if synonym_answers:
        verdicts = list(synonym_answers.values())
        same = verdicts.count("same")
        merges += same
        typer.echo(
            f"recorded {len(verdicts)} synonym verdict(s): {same} same,"
            f" {verdicts.count('claimed')} claimed (linked, not merged),"
            f" {verdicts.count('different')} different"
        )
    typer.echo(f"cached in {store.answers_path} — a reload spends 0 requests")
    # Per model, because a cascade that fell through a 429 spent one
    # request against THAT model's budget, not against the one that
    # answered. Reporting the total against the winner would be a lie.
    spent = ", ".join(
        f"{model} {count}/{limits_for(model).rpd}"
        for model, count in getattr(client, "attempts", {}).items()
    )
    typer.echo(f"free-tier requests/day used by this run: {spent}")
    typer.echo(
        f"re-run `lore process <book> --skip-extract` to apply {merges} merge(s)"
    )


@app.command()
def graph() -> None:
    """Show what is in the knowledge graph."""
    config = LoreConfig.load()
    config.ensure_dirs()
    store = KuzuStore(config.kuzu_dir / "graph")
    try:
        for label in ("Book", "Chapter", "Chunk", "Entity"):
            rows = list(store.execute(f"MATCH (n:{label}) RETURN COUNT(n)"))
            typer.echo(f"{label:>8}: {rows[0][0] if rows else 0}")
        for rel in ("REL", "MENTIONS", "ALIAS_OF"):
            rows = list(store.execute(f"MATCH ()-[r:{rel}]->() RETURN COUNT(r)"))
            typer.echo(f"{rel:>8}: {rows[0][0] if rows else 0}")
        typer.echo("busiest entities:")
        busiest = list(store.execute(
            "MATCH (e:Entity)-[r:REL]-() RETURN e.name, COUNT(r) AS c"
            " ORDER BY c DESC LIMIT 5"
        ))
        for row in busiest:
            typer.echo(f"  {row[0]}  ({row[1]})")
        if not busiest:
            typer.echo("  (none — 0 relationships loaded)")
    finally:
        store.close()


_NO_GRAPH = "no books are loaded into the graph — run `lore process <book_id>`"


@app.command()
def ask(
    question: str,
    baseline: bool = typer.Option(
        False, "--baseline", help="answer from vector search alone, no graph"
    ),
    depth: str = typer.Option(
        "auto", "--depth",
        help="auto (the question decides), deep (a sectioned chapter: many"
             " requests) or focused (one short answer)"),
    world: str | None = typer.Option(
        None, "--world", help="answer from this world only (a name or an id)"),
) -> None:
    """Answer a question from the knowledge graph, with citations.

    Note: every question makes at least two LLM calls (choosing how to
    search, then writing the answer), so this is not instantaneous. Each
    runs on the local model unless lore.toml sets [lore.selection] or
    [lore.synthesis] provider = "remote" (this project's lore.toml sets
    both), which sends the question, its seed entity names and its evidence
    passages to Google.

    Your books, graph and vectors are not modified. When a step runs on
    Gemini, each request is recorded in the gemini_ledger table of lore.db,
    and that write may first apply a pending schema migration (v3 to v4).
    """
    if not question.strip():
        # Checked before anything opens or any model is asked: a blank
        # question still embeds to a vector, and Task 9's `lore ask ""`
        # came back with a confident answer about Jonathan Small.
        typer.echo("ask failed: the question is blank; ask a question in words.")
        raise typer.Exit(2)
    if depth not in ("auto", "deep", "focused"):
        typer.echo("ask failed: --depth is one of auto, deep or focused.")
        raise typer.Exit(2)
    config = LoreConfig.load()

    api_key = None
    creds = None
    remote = [f"[lore.{name}]" for name, section in (
        ("selection", config.selection), ("synthesis", config.synthesis))
        if section.provider == "remote"]
    if remote and config.llm.provider != "gemini":
        creds = _llm_credentials(config, "ask")
        api_key = creds.key
    elif remote:
        try:
            api_key = resolve_api_key(key_file=default_key_file())
        except GeminiKeyFileError as exc:
            typer.echo(f"ask failed: {exc}")
            raise typer.Exit(2)
        if api_key is None:
            # Never fall back to the local model: the user chose Gemini, and
            # a silent downgrade would hide the quality drop.
            typer.echo(
                f'{" and ".join(remote)} provider = "remote" but no API key:'
                " set GEMINI_API_KEY (or GOOGLE_API_KEY), or put one line"
                " `GEMINI_API_KEY=...` in ~/.config/lore/gemini.env with mode"
                ' 600. Or set provider = "ollama" to run that step locally.'
            )
            raise typer.Exit(2)

    # The library itself is opened read-only below, never via open_db, so a
    # question can never create one or touch its content. The recorder is
    # the one narrow exception: `recorder_for` (gemini_budget.py) writes
    # through `open_db`, so when [lore.selection]/[lore.synthesis] send this
    # question to Gemini, that one bookkeeping write may apply a pending
    # schema migration to lore.db and add a row to gemini_ledger — it is the
    # same shared daily ledger `lore_search` over MCP spends. That is only
    # possible at all because the guard just below already requires
    # `config.sqlite_path.is_file()`: `open_db` here migrates a library that
    # already exists, it can never bring one into being. The shared-ledger
    # design (one budget for the CLI and MCP) makes this concession
    # necessary; nothing else about `ask` writes anything.
    graph_path = config.kuzu_dir / "graph"
    if not (graph_path.exists() and config.sqlite_path.is_file()
            and config.lancedb_dir.is_dir()):
        typer.echo(_NO_GRAPH)
        raise typer.Exit(1)
    try:
        kuzu = KuzuStore(graph_path, read_only=True)
    except RuntimeError as exc:
        typer.echo(f"ask failed: could not open the graph: {exc}")
        raise typer.Exit(1)
    conn = None
    try:
        # Queryable means "has a Book node in the graph": ground truth, not
        # books.status, which predates the graph for some loaded books.
        graphed = {
            row[0]: row[1]
            for row in kuzu.execute("MATCH (b:Book) RETURN b.id, b.title")
        }
        if not graphed:
            typer.echo(_NO_GRAPH)
            raise typer.Exit(1)
        conn = sqlite3.connect(f"file:{config.sqlite_path}?mode=ro", uri=True)
        titles = {**graphed, **{b["id"]: b["title"] for b in list_books(conn)}}
        lance = LanceStore(config.lancedb_dir)
        if creds is not None:  # Claude or OpenAI: billed tokens, no Gemini ledger
            models = make_query_models(config, api_key, credentials=creds)
        else:
            models = make_query_models(config, api_key,
                                       recorder=recorder_for(config.sqlite_path))
        # A deep answer starts no further section once the ledger says every
        # synthesis model is spent: the same check lore_search gives it.
        from lore.mcp import tools as mcp_tools
        models = dataclasses.replace(
            models, spend_ok=lambda: mcp_tools._check_synthesis_budget(config) is None)
        # Only what was asked for, so a plain `lore ask` is what it was.
        scope = {} if world is None else {"world": world}
        if depth != "auto":
            scope["depth"] = depth

        async def _run():
            # The close MUST share the loop the requests ran on (see
            # _load_book_sync): a second asyncio.run() around aclose()
            # raises "Event loop is closed" after a successful answer.
            try:
                return await answer_question(conn, kuzu, lance, question, models,
                                             baseline=baseline, **scope)
            finally:
                await models.aclose()

        answer = asyncio.run(_run())
    except httpx.ConnectError as exc:
        typer.echo(f"ask failed: could not reach a model server"
                   f" ({config.ollama.host} for Ollama): {exc}")
        raise typer.Exit(1)
    except (ValueError, RuntimeError, sqlite3.Error, httpx.HTTPError,
            ProviderOutputError) as exc:
        # GeminiError is a RuntimeError; its messages never carry the key.
        typer.echo(f"ask failed: {exc}")
        raise typer.Exit(1)
    finally:
        kuzu.close()
        if conn is not None:
            conn.close()

    typer.echo(answer.text)
    if answer.note:
        typer.echo(f"\nnote: {answer.note}")
    if answer.passages:
        typer.echo("\nsources:")
        for passage in answer.passages:
            title = titles.get(passage.book_id) or passage.book_id
            typer.echo(f"  [{passage.n}] {title}, chapter {passage.chapter_seq}")
    line = f"mode: {answer.mode}"
    if answer.template:
        line += f" via {answer.template}"
    # One name when one model did both jobs, both when they differ.
    selected, answered = answer.selection_model, answer.model
    if selected and selected == answered:
        line += f" · selected and answered by {answered}"
    else:
        if selected:
            line += f" · selected by {selected}"
        if answered:
            line += f" · answered by {answered}"
    typer.echo(f"\n{line}")
    if len(answer.sub_questions) > 1:
        # One line, so a multi-part answer shows which parts it searched for.
        typer.echo("sub-questions: " + " | ".join(answer.sub_questions))


@app.command(name="mcp")
def mcp_command(
    http: bool = typer.Option(False, "--http",
                              help="serve Streamable HTTP instead of stdio"),
    host: str = typer.Option(
        "127.0.0.1",
        help="HTTP bind address; loopback only (127.0.0.0/8, localhost, ::1)"),
    port: int = typer.Option(8765, help="HTTP port"),
) -> None:
    """Serve LORE's seven query tools over MCP.

    No tool modifies your books, graph or vectors. lore_search records its
    Gemini requests in the gemini_ledger table of lore.db, and that write
    may first apply a pending schema migration (v3 to v4). Store handles
    open and close per request, so `lore graph load` keeps working while
    this is running. --http binds loopback only: there is no authentication.
    """
    from lore.mcp.server import (
        MultiUserRefused, NonLoopbackHost, _check_loopback, refuse_multi_user, run_http,
        run_stdio,
    )

    try:  # local-only: build_server refuses too, this is the clean message
        refuse_multi_user()
    except MultiUserRefused as exc:
        typer.echo(f"lore mcp: {exc}", err=True)
        raise typer.Exit(2)
    config = LoreConfig.load()
    if http:
        # run_http checks this too (so nothing can bypass it); checking here
        # first turns the refusal into a clean message instead of a traceback.
        try:
            _check_loopback(host)
        except NonLoopbackHost as exc:
            typer.echo(f"lore mcp: {exc}", err=True)
            raise typer.Exit(2)
        # stderr: in stdio mode stdout is the protocol channel, and the habit
        # is worth keeping in both.
        typer.echo(f"lore mcp: streamable-http on http://{host}:{port}", err=True)
        run_http(config, host, port)
    else:
        run_stdio(config)


@app.command(name="ui")
def ui_command(
    host: str = typer.Option(
        "127.0.0.1",
        help="bind address; loopback only (127.0.0.0/8, localhost, ::1),"
             " except in multi mode (LORE_MULTI_USER=1)"),
    port: int | None = typer.Option(None, help="port (default: [lore.web] port, 8766)"),
    dev: bool = typer.Option(False, "--dev",
                             help="also accept the Vite dev server's origin (port 5173)"),
) -> None:
    """Serve LORE's web app: ask questions, read cited answers, explore the graph.

    Read-only on your books, graph and vectors; asking a question spends
    Gemini requests like `lore ask`. Local mode is loopback only: there is no
    authentication. Multi mode (LORE_MULTI_USER=1) signs every user in, so it
    may bind any address, as its container does (deploy/compose.yaml).
    """
    import uvicorn

    from lore.tenancy import multi_user_enabled
    from lore.web.app import create_app
    from lore.web.security import NonLoopbackHost, check_loopback

    config = LoreConfig.load()
    port = port or config.web.port
    if not multi_user_enabled():
        try:
            check_loopback(host)
        except NonLoopbackHost as exc:
            typer.echo(f"lore ui: {exc}", err=True)
            raise typer.Exit(2)
    typer.echo(f"lore ui: http://{host}:{port}", err=True)
    from lore.auth.settings import AuthConfigError
    try:
        web = create_app(config, host=host, port=port, dev=dev,
                         auto_resume=True)  # paused books resume when due
    except AuthConfigError as exc:  # LORE_MULTI_USER=1 without its secrets
        typer.echo(f"lore ui: {exc}", err=True)
        raise typer.Exit(2)
    except ValueError as exc:  # openai_compatible in multi mode (MultiUserRefused)
        typer.echo(f"lore ui: {exc}", err=True)
        raise typer.Exit(2)
    uvicorn.run(web, host=host, port=port, log_level="warning")


@app.command(name="migrate")
def migrate_command() -> None:
    """Apply the central database's migrations (LORE_DATABASE_URL; by default a
    SQLite file beside the data root). Run it before `lore ui` or `lore worker`
    in a multi-user deployment; safe to run again."""
    from lore.central.db import database_url, upgrade

    url = database_url(LoreConfig.load())
    upgrade(url)
    typer.echo("central database is up to date")


@app.command(name="pull-models")
def pull_models_command(
    wait: int = typer.Option(300, "--wait", help="seconds to wait for Ollama to answer"),
) -> None:
    """Make sure the Ollama LORE uses (LORE_OLLAMA_HOST, or [lore.ollama] host)
    has the embedding model, pulling it through Ollama's API if it is missing.
    The self-hosted compose file runs it once on start; with your own Ollama
    nothing else needs to be installed for embeddings."""
    from lore.inference import ollama as ollama_module

    config = LoreConfig.load()
    host, model = config.ollama.host, config.extraction.embed_model_ollama
    if config.ollama.embed_base_url:
        # Embeddings come from an OpenAI-compatible server (LORE_EMBED_BASE_URL):
        # nothing to pull, and no Ollama may be running at all.
        typer.echo(f"embeddings from {config.ollama.embed_base_url}: nothing to pull")
        return
    try:
        pulled = ollama_module.ensure_model(host, model, wait_s=wait)
    except ollama_module.ModelPullError as exc:
        typer.echo(f"lore pull-models: {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{model} {'pulled' if pulled else 'already present'} on {host}")


@app.command(name="trace")
def trace_command(
    request_id: str = typer.Argument(help="the request id (X-Request-Id, or the report's)"),
    as_json: bool = typer.Option(False, "--json", help="print the stored record as JSON"),
) -> None:
    """Print one question's trace: the question, its decomposition, every model
    call (prompt, reply, attempts) and the answer. Traces are kept 30 days in
    the central database (LORE_DATABASE_URL; by default beside the data root)."""
    import json as _json

    import sqlalchemy as sa

    from lore.central import traces
    from lore.central.db import database_url, make_engine, make_session_factory

    engine = make_engine(database_url(LoreConfig.load()))
    if "traces" not in sa.inspect(engine).get_table_names():
        typer.echo("lore trace: no traces yet (the central database has no traces table;"
                   " ask a question in lore ui, or run lore migrate)", err=True)
        raise typer.Exit(1)
    with make_session_factory(engine)() as session:
        row = traces.get(session, request_id.strip())
        if row is None:
            typer.echo(f"lore trace: no trace {request_id!r} (traces are kept 30 days)",
                       err=True)
            raise typer.Exit(1)
        typer.echo(_json.dumps(traces.trace_out(row), indent=2, ensure_ascii=False)
                   if as_json else traces.render_text(row))


admin_app = typer.Typer(help="Administer a multi-user deployment.", no_args_is_help=True)
app.add_typer(admin_app, name="admin")


@admin_app.command(name="grant")
def admin_grant(email: str = typer.Argument(help="the person's email address")) -> None:
    """Make the person with this email an admin (the admin page, /admin).

    The only way to become one: nothing in the web app grants it. If they have
    not signed in yet, their account is created now, so the first sign-in with
    this verified email is the admin's. Run `lore migrate` first."""
    from lore.auth.accounts import grant_admin, normalize_email
    from lore.central.db import database_url, make_engine, make_session_factory

    address = normalize_email(email)
    if address is None:
        typer.echo(f"lore admin: {email!r} is not an email address", err=True)
        raise typer.Exit(2)
    sessions = make_session_factory(make_engine(database_url(LoreConfig.load())))
    with sessions() as db:
        user, created = grant_admin(db, address)
        db.commit()
    typer.echo(f"{user.email} is now an admin" + (" (account created)" if created else ""))


@admin_app.command(name="set-password")
def admin_set_password(
    email: str = typer.Argument(help="the person's email address"),
) -> None:
    """Set someone's password from the server's shell (self-host mode), for
    example an admin locked out of their own account. Asks for it twice;
    signs them out everywhere."""
    import sqlalchemy as sa

    from lore.auth.accounts import normalize_email, user_by_email
    from lore.auth.passwords import PasswordPolicyError, hash_password
    from lore.central.db import database_url, make_engine, make_session_factory
    from lore.central.models import AuthSession

    address = normalize_email(email)
    if address is None:
        typer.echo(f"lore admin: {email!r} is not an email address", err=True)
        raise typer.Exit(2)
    password = typer.prompt("New password", hide_input=True, confirmation_prompt=True)
    try:
        hashed = hash_password(password)
    except PasswordPolicyError as exc:
        typer.echo(f"lore admin: {exc}", err=True)
        raise typer.Exit(2)
    sessions = make_session_factory(make_engine(database_url(LoreConfig.load())))
    with sessions() as db:
        user = user_by_email(db, address)
        if user is None:
            typer.echo(f"lore admin: no account for {address}", err=True)
            raise typer.Exit(1)
        user.password_hash = hashed
        db.execute(sa.delete(AuthSession).where(AuthSession.user_id == user.id))
        db.commit()
    typer.echo(f"the password for {address} was set; they were signed out everywhere")


@admin_app.command(name="rotate-keys")
def admin_rotate_keys() -> None:
    """Re-encrypt every stored Gemini key under the current master key.

    Set the new master key as LORE_KEY_ENCRYPTION_KEY and the previous one as
    LORE_KEY_ENCRYPTION_KEY_OLD, run this, then remove the OLD variable."""
    from lore.central.db import database_url, make_engine, make_session_factory
    from lore.central.keys import KeyConfigError, KeyDecryptError, MasterKeys, rotate_all

    try:
        master = MasterKeys.from_env()
    except KeyConfigError as exc:
        typer.echo(f"lore admin: {exc}", err=True)
        raise typer.Exit(2)
    sessions = make_session_factory(make_engine(database_url(LoreConfig.load())))
    try:
        count = rotate_all(sessions, master)
    except KeyDecryptError as exc:
        typer.echo(f"lore admin: {exc}; nothing was changed", err=True)
        raise typer.Exit(1)
    from lore.mcp.oauth import rotate_client_secrets
    clients = rotate_client_secrets(sessions, master)  # MCP clients' OAuth secrets
    typer.echo(f"re-encrypted {count} key(s) and {clients} MCP client secret(s)"
               " under the current master key")


@admin_app.command(name="generate-master-key")
def admin_generate_master_key() -> None:
    """Print a new random master key for LORE_KEY_ENCRYPTION_KEY (keep it secret)."""
    from lore.central.keys import generate_master_key

    typer.echo(generate_master_key())


@app.command(name="worker")
def worker_command(
    poll: float = typer.Option(2.0, help="seconds between looks at an empty queue"),
    once: bool = typer.Option(False, "--once",
                              help="run at most one job, then exit"),
) -> None:
    """Run book-processing jobs from the central queue, one at a time.

    The multi-user web app (LORE_MULTI_USER=1) queues a job for each Continue
    or Move; this claims them, runs each against its owner's own library, and
    reports progress on that library's job row. Any number of workers can run;
    a user's jobs never run at the same time, and a worker that dies has its
    job requeued once its heartbeat goes stale. Needs `lore migrate` first.
    """
    from lore.central.db import database_url, make_engine, make_session_factory
    from lore.central.keys import KeyConfigError, KeyService, MasterKeys
    from lore.worker import Worker

    config = LoreConfig.load()
    if config.llm.provider == "openai_compatible":
        from lore.inference.providers.openai_compatible import MULTI_USER_MESSAGE
        typer.echo(f"lore worker: {MULTI_USER_MESSAGE}", err=True)
        raise typer.Exit(2)
    from lore.selfhost import apply_secrets, selfhost_enabled
    apply_secrets(config.data_dir)  # self-host: the secrets the web app made too
    try:  # each job runs with its user's own Gemini key, decrypted with this
        master = MasterKeys.from_env()
    except KeyConfigError as exc:
        typer.echo(f"lore worker: {exc}", err=True)
        raise typer.Exit(2)
    from lore.auth.redact import install_key_redaction
    install_key_redaction()  # no API key in any log line, as in the web app
    sessions = make_session_factory(make_engine(database_url(config)))
    # Self-host: a user with no key of their own runs on the admin's provider.
    worker = Worker(config, sessions, keys=KeyService(sessions, master,
                                                      server_default=selfhost_enabled()))
    typer.echo(f"lore worker {worker.worker_id}: waiting for jobs", err=True)
    if once:
        worker.run_once()
        return
    import signal

    def _graceful(signum, frame):  # SIGTERM stops like Ctrl-C: the job is handed back
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _graceful)
    try:
        worker.run_forever(poll_every=poll)
    except KeyboardInterrupt:
        typer.echo("lore worker: stopped", err=True)
