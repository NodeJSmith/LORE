"""The book-processing stages that are not extraction (see run.py / pipeline.py).

Each stage reports where it is through `job_ctl.advance(<already done>)` at
its start (the runner resets the count to 0 on every stage start), checks the
Gemini budget before spending where it can, and turns "no model could serve"
into `pipeline.QuotaStop`, so the runner parks the job until the allowance
resets instead of marking it failed. Re-running a stage is cheap: load is
idempotent and disambiguation answers are cached per question.

Disambiguation, beats and codex keep up to `llm_concurrency(config)` model
requests in flight (1 on free-tier Gemini; lore/orchestrator/concurrency.py).
Each answer is cached the moment it arrives, as before; everything that
writes the graph, LanceDB or SQLite still happens one item at a time in plan
order, so the output does not depend on which answer came back first. A stop
(the spend check, a spent allowance) lets no further request start, and the
requests in flight finish and are cached. Beats and codex hold a request's
slot until its item is stored (`hold`), so at 1 they run exactly as the
sequential loop did.

The stages take their heavy dependencies (the load function, the Gemini
client factory) as arguments so the CLI can wire the real ones and tests can
wire fakes.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from lore import progress
from lore.beats import build as beats_build
from lore.beats.store import relink as relink_beats, save_beats
from lore.codex import build as codex_build
from lore.codex import store as codex_store
from lore.inference.gemini import (
    GeminiClient,
    GeminiOutputError,
    GeminiQuotaError,
    default_key_file,
    resolve_api_key,
)
from lore.inference import key_scope
from lore.inference.key_scope import gemini_api_key
from lore.inference.providers import factory as providers
from lore.orchestrator import jobs
from lore.orchestrator.concurrency import bounded_fetch, llm_concurrency
from lore.orchestrator.gemini_budget import counter_for, recorder_for
from lore.orchestrator.pipeline import JobCtl, QuotaStop, StageContext
from lore.resolve.disambiguation import (
    MAX_BATCH,
    DisambiguationStore,
    ask as ask_disambiguation,
)
from lore.resolve.synonyms import SYNONYM_BATCH, ask_synonyms

log = logging.getLogger(__name__)


def quota_stop_from(exc: GeminiQuotaError) -> QuotaStop:
    """The runner's quota signal for a cascade that ran out of models."""
    return QuotaStop(f"Gemini has no model left to serve this: {exc}")


class ChunkStage:
    """No work: the book was chunked when it was ingested. Checks it was.

    An unknown book id or a book with no chunks fails here, with a message,
    before any Gemini request or job row is spent on it.
    """

    name = "chunk"

    @staticmethod
    def shown(config) -> bool:
        return False  # done at upload: no step to wait for (lore.orchestrator.plan)

    def total(self, ctx: StageContext) -> int:
        return 0

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        job_ctl.advance(0)
        row = ctx.conn.execute(
            "SELECT (SELECT COUNT(*) FROM chunks WHERE book_id = b.id)"
            " FROM books b WHERE b.id = ?", (ctx.book_id,)).fetchone()
        if row is None:
            raise RuntimeError(f"unknown book {ctx.book_id}")
        if row[0] == 0:
            raise RuntimeError(f"book {ctx.book_id} has no chunks; re-ingest it")


class RemoveStage:
    """Take the book out of the graph and indexes, keeping chunks and caches.

    `remove_fn(config, conn, book_id)` does it and returns its report, kept
    as `self.report`. The default opens the stores and calls
    `remove_book_from_graph`; both stores are closed before the stage ends,
    so the load that follows can open its own. Idempotent, so a stop in
    this stage simply runs it again.
    """

    name = "remove"

    def __init__(self, remove_fn: Callable | None = None) -> None:
        self._remove_fn = remove_fn or _remove_from_stores
        self.report = None

    def total(self, ctx: StageContext) -> int:
        return 1

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        job_ctl.advance(0)
        self.report = self._remove_fn(ctx.config, ctx.conn, ctx.book_id)
        job_ctl.advance(1)


def _remove_from_stores(config, conn, book_id: str):
    from lore.db.kuzu_store import KuzuStore
    from lore.graph.remove import remove_book_from_graph

    kuzu = KuzuStore(config.kuzu_dir / "graph")
    try:
        return remove_book_from_graph(conn, kuzu, _open_vectors(config), book_id)
    finally:
        kuzu.close()


class ReassignStage:
    """Put the book in another world (the registry row; nothing else).

    Runs after `remove`: an entity must never list books of two worlds, and
    the load that follows writes the book into the new world's graph.
    """

    name = "reassign"

    def __init__(self, world_id: int) -> None:
        self._world_id = world_id

    def total(self, ctx: StageContext) -> int:
        return 1

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        from lore import worlds

        job_ctl.advance(0)
        if not worlds.assign(ctx.conn, ctx.book_id, self._world_id):
            raise RuntimeError(f"unknown book {ctx.book_id}")
        job_ctl.advance(1)


PROGRESS_EVERY = 1.0  # seconds between progress writes from inside a load


class LoadStage:
    """Resolve entities and write the graph and vector index.

    `load_fn(config, conn, book_id)` does the load and returns its report,
    kept as `self.report`. The load is idempotent and its adjudication
    answers are cached, so a re-run asks only questions never answered.
    """

    name = "load"

    def __init__(self, load_fn: Callable) -> None:
        self._load_fn = load_fn
        self.report = None

    def total(self, ctx: StageContext) -> int:
        return 1

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        job_ctl.advance(0)
        if ctx.config.adjudication.provider == "remote":
            job_ctl.spend_check()
        # Real progress: the resolver reports one step per mention (each may
        # embed on a CPU), so the row reads e.g. 340 / 2,900, not 0 / 1 for
        # tens of minutes. Written at most once a second, and the last one.
        last = [float("-inf")]

        def report(done: int, total: int) -> None:
            moment = time.monotonic()
            if done < total and moment - last[0] < PROGRESS_EVERY:
                return
            last[0] = moment
            job_ctl.progress(done, max(total, 1))

        with progress.bound(report):
            self.reload(ctx)
        row = jobs.get_job(ctx.conn, ctx.book_id)
        job_ctl.advance(max(1, row.total_items if row is not None else 1))

    def reload(self, ctx: StageContext) -> None:
        """Load again, keeping the fresh report (also used to apply answers)."""
        try:
            self.report = self._load_fn(ctx.config, ctx.conn, ctx.book_id)
        except GeminiQuotaError as exc:
            raise quota_stop_from(exc) from exc


class DisambiguateStage:
    """Answer the ambiguous merges the load refused, one batch per request.

    A no-op unless `[lore.disambiguation] enabled`. Each batch's answers are
    cached as soon as they are verified, so a stop after batch 2 of 4 keeps
    batches 1-2 and a resume asks only the rest. `client_factory(config)`
    returns a GeminiClient-like object (generate, aclose). When this run
    obtained any new answers, `reload(ctx)` runs once at the end to apply
    them (the load is free: its adjudication answers are cached).
    """

    name = "disambiguate"

    topic = "name disambiguation"

    def __init__(self, client_factory: Callable | None = None,
                 reload: Callable[[StageContext], None] | None = None,
                 synonym_client_factory: Callable | None = None,
                 model_note: Callable | None = None) -> None:
        self._model_note = _note_for(self.topic, client_factory, model_note)
        self.note: str | None = None
        self._client_factory = client_factory or _gemini_client
        # Synonym questions go to the "synonyms" site (the writer model); a
        # test that passes one client_factory gets it for both kinds.
        self._synonym_client_factory = (synonym_client_factory or client_factory
                                        or _synonym_client)
        self._reload = reload

    @staticmethod
    def _store(ctx: StageContext) -> DisambiguationStore:
        return DisambiguationStore(ctx.config.disambiguation_dir)

    @staticmethod
    def shown(config) -> bool:
        return bool(config.disambiguation.enabled)

    def skip_note(self, config) -> str | None:
        """Why the step will ask nothing (no model), for the step list."""
        return self._model_note(config) if config.disambiguation.enabled else None

    def _counts(self, ctx: StageContext):
        """(unanswered batches, total batches, batches already answered).

        A batch is ("names", bare-name questions) or ("synonyms", synonym
        questions, lore/resolve/synonyms.py): the two kinds have their own
        prompt and cache, so they never share a request."""
        if not ctx.config.disambiguation.enabled:
            return [], 0, 0
        store = self._store(ctx)
        pending = store.pending()
        todo = store.unanswered(pending)
        synonyms = store.pending_synonyms()
        synonyms_todo = store.unanswered_synonyms(synonyms)
        batches = ([("names", todo[i:i + MAX_BATCH]) for i in range(0, len(todo), MAX_BATCH)]
                   + [("synonyms", synonyms_todo[i:i + SYNONYM_BATCH])
                      for i in range(0, len(synonyms_todo), SYNONYM_BATCH)])
        total = -(-len(pending) // MAX_BATCH) + -(-len(synonyms) // SYNONYM_BATCH)
        return batches, total, total - len(batches)

    def total(self, ctx: StageContext) -> int:
        return self._counts(ctx)[1]

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        self.note = None
        todo, _total, already = self._counts(ctx)
        job_ctl.advance(already)
        if todo and (note := self._model_note(ctx.config)):
            # No model to ask: the questions stay pending for a later run.
            self.note = note
            log.info("disambiguate: %s", note)
            todo = []
        if not todo:
            # Answers saved by an earlier run may never have been applied.
            self._apply(ctx)
            return
        store = self._store(ctx)
        client = self._client_factory(ctx.config)
        synonym_client = None
        got_new = False

        answered = already

        async def ask(index: int) -> None:
            # The batches are independent: each one's answers are saved the
            # moment they are verified (the stores re-read and merge, and
            # write sorted), so the order they come back in changes nothing.
            nonlocal got_new, synonym_client, answered
            kind, batch = todo[index]
            job_ctl.spend_check()
            if kind == "names":
                answers = await _ask_names_softly(client, batch)
                store.save_answers(answers)
            else:
                if synonym_client is None:
                    synonym_client = (client if self._synonym_client_factory
                                      is self._client_factory
                                      else self._synonym_client_factory(ctx.config))
                answers = await _ask_synonyms_softly(synonym_client, batch)
                store.save_synonym_answers(answers)
            if answers and self._reload is not None:
                # Durable before anything else can stop the run.
                jobs.set_needs_reload(ctx.conn, ctx.book_id)
            got_new = got_new or bool(answers)
            answered += 1
            job_ctl.advance(answered)

        async def _run() -> None:
            # One loop for the requests and the close: httpx binds its
            # sockets to the loop that opened them.
            try:
                async with bounded_fetch(range(len(todo)), ask,
                                         llm_concurrency(ctx.config)) as asked:
                    for index in range(len(todo)):
                        await asked[index]
            finally:
                await client.aclose()
                if synonym_client is not None and synonym_client is not client:
                    await synonym_client.aclose()

        try:
            asyncio.run(_run())
        except GeminiQuotaError as exc:
            raise quota_stop_from(exc) from exc
        if got_new:
            self._apply(ctx)

    def _apply(self, ctx: StageContext) -> None:
        """Reload if answers await it; clear the marker only after success."""
        if self._reload is None or not jobs.needs_reload(ctx.conn, ctx.book_id):
            return
        self._reload(ctx)
        jobs.set_needs_reload(ctx.conn, ctx.book_id, False)


async def _ask_synonyms_softly(client, batch) -> dict[str, str]:
    """Synonym answers for one batch, asked twice at most. Answers that still
    cannot be read merge nothing (the questions stay unanswered for a later
    run): a bad reply here must never stop a book."""
    from lore.resolve.disambiguation import AnswerMismatchError
    for attempt in (1, 2):
        try:
            return await ask_synonyms(client, batch)
        except AnswerMismatchError as exc:
            log.warning("synonym answers unreadable (attempt %d of 2): %s", attempt, exc)
    return {}


async def _ask_names_softly(client, batch) -> dict[str, str]:
    """Bare-name answers for one batch, asked twice at most, like synonyms
    above: a reply in the wrong form (a model writing "1. none") leaves the
    questions unanswered for a later run instead of failing the book."""
    from lore.resolve.disambiguation import AnswerMismatchError
    for attempt in (1, 2):
        try:
            return await ask_disambiguation(client, batch)
        except AnswerMismatchError as exc:
            log.warning("name answers unreadable (attempt %d of 2): %s", attempt, exc)
    return {}


def _user_or_local_key() -> str | None:
    """A bound user's key in multi mode (never the server's file); the
    environment or the key file in local mode (see key_scope)."""
    return gemini_api_key(local=lambda: resolve_api_key(key_file=default_key_file()))


def _site_client(config, site: str, models, missing: str):
    """The user's provider for `site` (providers.factory); on Gemini the same
    cascade client as ever, counted in the ledger."""
    creds = providers.credentials(
        config, local=lambda: resolve_api_key(key_file=default_key_file()))
    if creds.key is None:
        raise RuntimeError(missing)
    gemini = creds.provider == providers.GEMINI
    # Processing's client: patient with per-minute limits and transport
    # failures (lore.inference.gemini, PATIENCE).
    return providers.build(creds, config, site, gemini_models=models,
                           recorder=recorder_for(config.sqlite_path) if gemini else None,
                           patient=True,
                           daily_count=counter_for(config.sqlite_path) if gemini else None)


def _synonym_client(config):
    return _site_client(config, "synonyms", config.disambiguation.models,
                        "disambiguation needs a Gemini API key (GEMINI_API_KEY or"
                        " ~/.config/lore/gemini.env)")


def _gemini_client(config) -> GeminiClient:
    return _site_client(config, "disambiguate", config.disambiguation.models,
                        "disambiguation needs a Gemini API key (GEMINI_API_KEY or"
                        " ~/.config/lore/gemini.env)")


def no_model_note(config, topic: str) -> str | None:
    """The step's note when no model is configured to answer `topic`'s
    requests (local mode: no Gemini key, no Claude or OpenAI key, and no
    self-hosted server), else None. The stage then skips those requests and
    the book still finishes. Multi mode never skips: a user without a key
    waits for one (KeyStop), as ever. A key file LORE refuses to read (its
    mode) is not "no model": the stage runs and reports that error."""
    if key_scope.current() is not None or key_scope.multi_user_enabled():
        return None
    if config.llm.provider == providers.OPENAI_COMPATIBLE:
        return None
    note = f"skipped: no model configured for {topic}"
    try:
        creds = providers.credentials(
            config, local=lambda: resolve_api_key(key_file=default_key_file()))
    except ValueError:  # Claude or OpenAI chosen, with no key
        return note
    except Exception:  # noqa: BLE001 - the stage itself reports it
        return None
    return None if creds.key else note


def _note_for(topic: str, client_factory, model_note):
    """The stage's no-model check: the real one with the real client, none
    when a test hands in its own client factory (unless it passes one)."""
    if model_note is not None:
        return model_note
    if client_factory is not None:
        return lambda config: None
    return lambda config: no_model_note(config, topic)


@dataclass(frozen=True)
class _BeatPart:
    chapter: int
    index: int
    count: int
    chunks: tuple
    entities: tuple

    @property
    def label(self) -> str:
        return f"{self.chapter}-{self.index}"


def _beats_client(config) -> GeminiClient:
    return _site_client(config, "beats", config.extraction.gemini_models,
                        "story beats need a Gemini API key (GEMINI_API_KEY or"
                        " ~/.config/lore/gemini.env)")


def _codex_client(config) -> GeminiClient:
    return _site_client(config, "codex", config.extraction.gemini_models,
                        "the codex needs a Gemini API key (GEMINI_API_KEY or"
                        " ~/.config/lore/gemini.env)")


def _local_embedder(config):
    """(embed, aclose) on the local Ollama embedder, as the loader uses."""
    from lore.graph.adjudicate import _embedder
    from lore.inference.ollama import OllamaProvider

    provider = OllamaProvider(config.ollama)
    return _embedder(config, provider), provider.aclose


def _open_graph(config):
    """The graph read-only, or None when the book has not been graphed."""
    from lore.db.kuzu_store import KuzuStore

    path = config.kuzu_dir / "graph"
    return KuzuStore(path, read_only=True) if path.exists() else None


def _open_vectors(config):
    from lore.db.lance_store import LanceStore

    return LanceStore(config.lancedb_dir)


class BeatsStage:
    """Build the book's story beats, one request per chapter part.

    A no-op unless `[lore.beats] enabled`. Items are chapter parts that have
    at least one listed entity. Each part's raw answer is cached on disk
    (`data/beats/<book>/<chapter>-<part>.json`, keyed by prompt and text
    hashes) the moment it arrives, so a stop keeps every answer already
    paid for and a resume requests only the rest. A part is stored (embedded,
    written to LanceDB, then saved to SQLite, which marks it done) from its
    verified beats, and the entity names are relinked to the current ids
    when the run ends, however it ends.

    The factories are the seams for tests: `client_factory(config)` returns a
    GeminiClient-like object (generate_json, aclose); `embed_factory(config)`
    returns (embed, aclose); `kuzu_factory(config)` returns a graph (or None
    for "no graph") with execute and close; `lance_factory(config)` returns
    a store with upsert_beats and delete_beats.
    """

    name = "beats"
    topic = "story beats"

    def __init__(self, client_factory: Callable | None = None,
                 embed_factory: Callable | None = None,
                 kuzu_factory: Callable | None = None,
                 lance_factory: Callable | None = None,
                 model_note: Callable | None = None) -> None:
        self._model_note = _note_for(self.topic, client_factory, model_note)
        self.note: str | None = None
        self._client_factory = client_factory or _beats_client
        self._embed_factory = embed_factory or _local_embedder
        self._kuzu_factory = kuzu_factory or _open_graph
        self._lance_factory = lance_factory or _open_vectors
        self.skipped: list[str] = []

    def _plan(self, ctx: StageContext, kuzu) -> list[_BeatPart]:
        from lore.ingest.registry import chunks_for_book

        if kuzu is None:
            return []
        plan: list[_BeatPart] = []
        chapters = beats_build.part_chapters(chunks_for_book(ctx.conn, ctx.book_id))
        for chapter, chunks in chapters.items():
            entities = beats_build.chapter_entities(kuzu, ctx.book_id, chapter)
            if not entities:
                continue
            parts = beats_build.chapter_parts(chunks, beats_build.MAX_PART_CHARS)
            for index, part in enumerate(parts):
                plan.append(_BeatPart(chapter, index, len(parts), tuple(part),
                                      tuple(entities)))
        return plan

    def _cache(self, ctx: StageContext, part: _BeatPart):
        return beats_build.cache_path(ctx.config.beats_dir, ctx.book_id,
                                      part.chapter, part.index)

    def _plan_for(self, ctx: StageContext) -> list[_BeatPart]:
        if not ctx.config.beats.enabled:
            return []
        kuzu = self._kuzu_factory(ctx.config)
        try:
            return self._plan(ctx, kuzu)
        finally:
            if kuzu is not None:
                kuzu.close()

    def total(self, ctx: StageContext) -> int:
        return len(self._plan_for(ctx))

    @staticmethod
    def shown(config) -> bool:
        return bool(config.beats.enabled)

    def skip_note(self, config) -> str | None:
        """Why the step will ask nothing (no model), for the step list."""
        return self._model_note(config) if config.beats.enabled else None

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        self.skipped = []
        self.note = None
        if not ctx.config.beats.enabled:
            job_ctl.advance(0)
            return
        kuzu = self._kuzu_factory(ctx.config)
        try:
            plan = self._plan(ctx, kuzu)
            cached = {p.label: beats_build.read_cached(self._cache(ctx, p), p.chunks)
                      for p in plan}
            done = sum(a is not None for a in cached.values())
            job_ctl.advance(done)
            if not plan:
                return
            if done < len(plan):
                # No model: the parts already answered are still stored.
                self.note = self._model_note(ctx.config)
            try:
                asyncio.run(self._run(ctx, job_ctl, plan, cached, done))
            except GeminiQuotaError as exc:
                raise quota_stop_from(exc) from exc
        finally:
            try:
                if kuzu is not None:
                    relink_beats(ctx.conn, kuzu)
            finally:
                if kuzu is not None:
                    kuzu.close()

    async def _run(self, ctx, job_ctl, plan, cached, done: int) -> None:
        title = ctx.conn.execute("SELECT title FROM books WHERE id = ?",
                                 (ctx.book_id,)).fetchone()[0]
        client = embed = embed_close = lance = None

        async def ask(index: int):
            """One part's answer, cached as it arrives. An unusable answer is
            returned, not raised: it skips that part and stops nothing."""
            nonlocal client
            part = plan[index]
            job_ctl.spend_check()
            if client is None:
                client = self._client_factory(ctx.config)
            prompt = beats_build.render_prompt(
                title, part.chapter, part.index, part.count,
                part.entities, part.chunks)
            try:
                answer = await client.generate_json(
                    prompt, beats_build.BeatsAnswer,
                    exhausted_hint="Continue the job when a daily"
                                   " budget resets.")
            except GeminiOutputError as exc:
                return exc
            beats_build.write_cached(self._cache(ctx, part), part.chunks, answer)
            return answer

        to_ask = [] if self.note else [
            i for i, part in enumerate(plan) if cached[part.label] is None]
        try:
            # One loop for the requests, the embeds and the closes: httpx
            # binds its sockets to the loop that opened them.
            async with bounded_fetch(to_ask, ask, llm_concurrency(ctx.config),
                                     hold=True) as asked:
                for index, part in enumerate(plan):
                    answer = cached[part.label]
                    fresh = answer is None
                    if fresh and self.note:
                        done += 1  # no model to ask: a later run asks it
                        job_ctl.advance(done)
                        continue
                    if fresh:
                        answer = await asked.take(index)
                        if isinstance(answer, GeminiOutputError):
                            # Not cached: the next run asks this part again.
                            self.skipped.append(f"{part.label}: unusable answer")
                            done += 1
                            job_ctl.advance(done)
                            continue
                    beats = beats_build.verify_beats(
                        answer, ctx.book_id, part.chapter, part.chunks, part.entities)
                    existing = {r[0] for r in ctx.conn.execute(
                        "SELECT id FROM beats WHERE book_id = ? AND chapter_seq = ?"
                        " AND part = ?", (ctx.book_id, part.chapter, part.index))}
                    ids = {b.id for b in beats}
                    if beats and (fresh or ids != existing):
                        if embed is None:
                            embed, embed_close = self._embed_factory(ctx.config)
                            lance = self._lance_factory(ctx.config)
                        vectors = await embed([b.text for b in beats])
                        lance.upsert_beats([
                            {"id": b.id, "book_id": ctx.book_id, "vector": v}
                            for b, v in zip(beats, vectors)])
                    if existing - ids:
                        if lance is None:
                            lance = self._lance_factory(ctx.config)
                        lance.delete_beats(sorted(existing - ids))
                    # SQLite last: a part is done once its rows are saved.
                    save_beats(ctx.conn, ctx.book_id, part.chapter, part.index, beats)
                    if fresh:
                        done += 1
                        job_ctl.advance(done)
        finally:
            try:
                if client is not None:
                    await client.aclose()
            finally:
                if embed_close is not None:
                    await embed_close()


@dataclass(frozen=True)
class _CodexItem:
    world_id: int
    entity: codex_build.CodexEntity
    evidence: codex_build.Evidence
    evidence_hash: str


class _DeferredLance:
    """A Lance store opened only if something is deleted from it."""

    def __init__(self, factory: Callable) -> None:
        self._factory = factory

    def delete_codex(self, ids: list[str]) -> None:
        self._factory().delete_codex(ids)


class CodexStage:
    """Build the codex of the book's world: one profile per significant
    entity, one request each.

    A no-op unless `[lore.codex] enabled`. Items are the world's significant
    entities (kinds Concept, Faction, Place, Object, Character, mentioned by
    enough chunks, at most CODEX_MAX_PER_BOOK per book of the world). Each
    entity's raw answer is cached on disk (`data/codex/<entity>-<evidence
    hash>.json`, also keyed by the prompt hash) the moment it arrives, so a
    stop keeps every answer already paid for and a resume requests only the
    rest; an entity whose evidence is unchanged since its entry was saved
    costs nothing. An entry is stored (embedded, written to LanceDB, then
    saved to SQLite, which marks it done) from its verified statements, and
    entity links are relinked to the current ids when the run ends, however it
    ends.

    `all_worlds` also visits every other world that already has a codex, so a
    move, which changes the evidence of the world the book left, rebuilds
    that world's dropped entries too (from the cache when their evidence is
    back to what it was).

    The factories are the seams for tests, as for BeatsStage: `client_factory`
    (generate_json, aclose), `embed_factory` (embed, aclose), `kuzu_factory`
    (execute, close; None for "no graph") and `lance_factory` (upsert_codex,
    delete_codex).
    """

    name = "codex"
    topic = "entity profiles"

    def __init__(self, client_factory: Callable | None = None,
                 embed_factory: Callable | None = None,
                 kuzu_factory: Callable | None = None,
                 lance_factory: Callable | None = None,
                 all_worlds: bool = False,
                 model_note: Callable | None = None) -> None:
        self._model_note = _note_for(self.topic, client_factory, model_note)
        self.note: str | None = None
        self._client_factory = client_factory or _codex_client
        self._embed_factory = embed_factory or _local_embedder
        self._kuzu_factory = kuzu_factory or _open_graph
        self._lance_factory = lance_factory or _open_vectors
        self._all_worlds = all_worlds
        self.skipped: list[str] = []

    def _worlds(self, ctx: StageContext) -> list[int]:
        from lore import worlds

        own = worlds.world_of(ctx.conn, ctx.book_id)
        ids = [own.id] if own is not None else []
        if self._all_worlds:
            ids += [w for w in codex_store.world_ids_with_codex(ctx.conn)
                    if w not in ids]
        return ids

    def _plan(self, ctx: StageContext, kuzu) -> list[_CodexItem]:
        from lore import worlds
        from lore.ingest.registry import book_rows

        if kuzu is None:
            return []
        books = book_rows(ctx.conn)
        plan: list[_CodexItem] = []
        for world_id in self._worlds(ctx):
            book_ids = worlds.books_in(ctx.conn, world_id)
            entities = codex_build.significant_entities(
                kuzu, book_ids, codex_build.CODEX_MAX_PER_BOOK * len(book_ids))
            for entity in entities:
                evidence = codex_build.evidence_pack(
                    ctx.conn, kuzu, entity, book_ids, books)
                if not evidence.passages:
                    continue
                plan.append(_CodexItem(
                    world_id, entity, evidence,
                    codex_build.evidence_hash(entity, evidence)))
        return plan

    def _plan_for(self, ctx: StageContext) -> list[_CodexItem]:
        if not ctx.config.codex.enabled:
            return []
        kuzu = self._kuzu_factory(ctx.config)
        try:
            return self._plan(ctx, kuzu)
        finally:
            if kuzu is not None:
                kuzu.close()

    def total(self, ctx: StageContext) -> int:
        return len(self._plan_for(ctx))

    @staticmethod
    def _saved_current(ctx: StageContext, item: _CodexItem) -> bool:
        saved = codex_store.summary_for(ctx.conn, item.entity.id)
        return (saved is not None
                and saved.prompt_hash == codex_build.prompt_hash()
                and saved.evidence_hash == item.evidence_hash
                and saved.world_id == item.world_id)

    @staticmethod
    def _cache(ctx: StageContext, item: _CodexItem):
        return codex_build.cache_path(ctx.config.codex_dir, item.entity.id,
                                      item.evidence_hash)

    @staticmethod
    def shown(config) -> bool:
        return bool(config.codex.enabled)

    def skip_note(self, config) -> str | None:
        """Why the step will ask nothing (no model), for the step list."""
        return self._model_note(config) if config.codex.enabled else None

    def run(self, ctx: StageContext, job_ctl: JobCtl) -> None:
        self.skipped = []
        self.note = None
        if not ctx.config.codex.enabled:
            job_ctl.advance(0)
            return
        kuzu = self._kuzu_factory(ctx.config)
        try:
            plan = self._plan(ctx, kuzu)
            cached = {i.entity.id: codex_build.read_cached(
                self._cache(ctx, i), i.evidence_hash) for i in plan}
            current = {i.entity.id for i in plan if self._saved_current(ctx, i)}
            done = sum(cached[i.entity.id] is not None or i.entity.id in current
                       for i in plan)
            job_ctl.advance(done)
            if not plan:
                return
            if done < len(plan):
                # No model: the entries already answered are still stored.
                self.note = self._model_note(ctx.config)
            try:
                asyncio.run(self._run(ctx, job_ctl, plan, cached, current, done))
            except GeminiQuotaError as exc:
                raise quota_stop_from(exc) from exc
        finally:
            try:
                if kuzu is not None:
                    codex_store.relink(ctx.conn, kuzu, _DeferredLance(
                        lambda: self._lance_factory(ctx.config)))
            finally:
                if kuzu is not None:
                    kuzu.close()

    async def _run(self, ctx, job_ctl, plan, cached, current, done: int) -> None:
        client = embed = embed_close = lance = None

        async def ask(index: int):
            """One entity's answer, cached as it arrives. An unusable answer
            is returned, not raised: it skips that entity and stops nothing."""
            nonlocal client
            item = plan[index]
            job_ctl.spend_check()
            if client is None:
                client = self._client_factory(ctx.config)
            try:
                answer = await client.generate_json(
                    codex_build.render_prompt(item.entity, item.evidence),
                    codex_build.CodexAnswer,
                    exhausted_hint="Continue the job when a daily"
                                   " budget resets.")
            except GeminiOutputError as exc:
                return exc
            codex_build.write_cached(self._cache(ctx, item), item.evidence_hash, answer)
            return answer

        to_ask = [] if self.note else [
            i for i, item in enumerate(plan)
            if item.entity.id not in current and cached[item.entity.id] is None]
        try:
            # One loop for the requests, the embeds and the closes: httpx
            # binds its sockets to the loop that opened them.
            async with bounded_fetch(to_ask, ask, llm_concurrency(ctx.config),
                                     hold=True) as asked:
                for index, item in enumerate(plan):
                    entity = item.entity
                    if entity.id in current:
                        continue
                    answer = cached[entity.id]
                    fresh = answer is None
                    if fresh and self.note:
                        done += 1  # no model to ask: a later run asks it
                        job_ctl.advance(done)
                        continue
                    if fresh:
                        answer = await asked.take(index)
                        if isinstance(answer, GeminiOutputError):
                            # Not cached: the next run asks this entity again, until
                            # it has failed MAX_ATTEMPTS times; then an empty answer
                            # marked failed is cached (a new prompt or new evidence
                            # still invalidates it).
                            path = self._cache(ctx, item)
                            tries = codex_build.read_attempts(path, item.evidence_hash) + 1
                            if tries >= codex_build.MAX_ATTEMPTS:
                                codex_build.write_cached(
                                    path, item.evidence_hash,
                                    codex_build.CodexAnswer(summary="", statements=[]),
                                    failed=True)
                                self.skipped.append(
                                    f"{entity.name}: unusable answer, given up after"
                                    f" {tries} attempts")
                            else:
                                codex_build.write_attempts(path, item.evidence_hash, tries)
                                self.skipped.append(f"{entity.name}: unusable answer")
                            done += 1
                            job_ctl.advance(done)
                            continue
                    entry = codex_build.verify_entry(
                        answer, entity, item.world_id, item.evidence, item.evidence_hash)
                    old = codex_store.statement_ids(ctx.conn, [entity.id])
                    if lance is None and (entry is not None or old):
                        lance = self._lance_factory(ctx.config)
                    new: list[str] = []
                    if entry is not None:
                        if embed is None:
                            embed, embed_close = self._embed_factory(ctx.config)
                        new = [codex_store.statement_id(entity.id, i, s.text)
                               for i, s in enumerate(entry.statements)]
                        vectors = await embed(
                            [f"{entity.name} ({s.aspect}): {s.text}"
                             for s in entry.statements])
                        lance.upsert_codex([{"id": i, "vector": v}
                                            for i, v in zip(new, vectors)])
                    if set(old) - set(new):
                        lance.delete_codex(sorted(set(old) - set(new)))
                    # SQLite last: an entity is done once its rows are saved.
                    if entry is not None:
                        codex_store.save_entry(ctx.conn, entry)
                    elif old:
                        codex_store.delete_entities(ctx.conn, [entity.id])
                    if fresh:
                        done += 1
                        job_ctl.advance(done)
        finally:
            try:
                if client is not None:
                    await client.aclose()
            finally:
                if embed_close is not None:
                    await embed_close()
