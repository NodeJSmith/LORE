"""Run the dev (or held-out) questions through lore_search and record every answer.

    .venv/bin/python evals/answer_quality/run_eval.py --label baseline
    .venv/bin/python evals/answer_quality/run_eval.py --set heldout --label heldout-baseline

Writes one JSON line per question to evals/answer_quality/runs/<label>.jsonl
(gitignored). Resumable: a re-run with the same label skips questions
already recorded, because long runs here get interrupted by session breaks.

Each question spends roughly six Gemini requests (decompose, select,
synthesise per part, check), all recorded in the shared daily ledger, and
embeds through Ollama -- which must be running, CPU-only on this machine:

    CUDA_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0 ~/.local/ollama/bin/ollama serve

Answers are graded separately, blind, against the verified answers in
questions.json (copied from the Phase 3 specs). This script only collects.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lore.config import LoreConfig  # noqa: E402
from lore.mcp import tools  # noqa: E402

HERE = Path(__file__).resolve().parent
SETS = {"dev": HERE / "questions.json", "heldout": HERE / "heldout.json",
        # Hidden identities, secrets and reveals, each at a reading position
        # (Monte Cristo and the two Holmes books); graded on key facts and the
        # narrative rubric (GRADING.md).
        "reveals": HERE / "reveals.json",
        # Every kind of question (pinpoint, relationship, motive, event,
        # everything-so-far, who-really, timeline, comparison, interpretive)
        # over Monte Cristo, the Holmes books and The Eye of the World, each at
        # a reading position; same format and grading as reveals (GRADING.md).
        "mixed": HERE / "mixed.json",
        "arc": HERE / "arc.json",
        "interpretive": HERE / "interpretive.json",
        "deep": HERE / "deep.json",
        "recap": HERE / "recap.json",
        # 24 fresh factual questions over both books, for the writer-fidelity
        # eval (prose_factual on vs off; bar in GRADING.md, 2026-11-04).
        "factual2": HERE / "factual2.json"}
RUNS = HERE / "runs"


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text().splitlines()
            if line.strip()}


def _real_models(config):
    from lore.inference.gemini import default_key_file, resolve_api_key
    from lore.orchestrator.gemini_budget import recorder_for
    from lore.query.agent import make_query_models

    return make_query_models(
        config, api_key=resolve_api_key(key_file=default_key_file()),
        recorder=recorder_for(config.sqlite_path))


def _traced(models, sink: list):
    """The same models, with every generate call's prompt and reply kept.

    For diagnosis: an answer records only the claims that survived, so
    whether the model proposed few claims or code dropped them (quote not
    found, near-duplicate, faithfulness check) is otherwise invisible.
    Captured by lore.tracing, the helper the web app's trace store uses; the
    eval keeps the raw values (`kind`, `prompt`, `reply`) as before.
    """
    from lore import tracing

    def keep(stage, prompt, reply):
        sink.append({"kind": stage, "prompt": prompt,
                     "reply": reply.model_dump(mode="json")})

    return tracing.traced_models(models, tracing.Trace(on_call=keep))


def _evidence_only_models(config):
    """The real query models with synthesis and the faithfulness check stubbed.

    Decomposition and template selection still run (they decide the
    evidence), but no answer is written: about half the Gemini requests,
    and a deterministic target -- whether the gold chunks reached the
    evidence (retrieval/recall.py) -- instead of a noisy graded answer.
    """
    import dataclasses

    from lore.query.synthesize import Synthesis

    models = _real_models(config)

    async def no_answer(prompt, schema):
        return Synthesis(claims=[], can_answer=False)

    return dataclasses.replace(models, synthesize=no_answer, check=None)


_ON, _OFF = ("on", "true", "1", "yes"), ("off", "false", "0", "no")


def _query_modules() -> dict:
    """Every module of the lore.query package, imported, by short name."""
    import importlib
    import pkgutil

    import lore.query as package
    return {info.name: importlib.import_module(f"lore.query.{info.name}")
            for info in pkgutil.iter_modules(package.__path__)}


def set_switches(specs: list[str] | None) -> dict[str, bool]:
    """Set lore.query module switches for this run: each spec is NAME=on|off
    (or module.NAME=on|off when two modules have the name). A switch is a
    module-level bool in upper case. Returns {"module.NAME": value} of what was
    set; an unknown name or value stops the run."""
    if not specs:
        return {}
    modules = _query_modules()
    out: dict[str, bool] = {}
    for spec in specs:
        name, _, value = spec.partition("=")
        name, value = name.strip(), value.strip().lower()
        if value not in _ON + _OFF:
            raise SystemExit(f"--switch {spec!r}: give NAME=on or NAME=off")
        module_name, _, attr = name.rpartition(".")
        owners = [m for m in ([module_name] if module_name else sorted(modules))
                  if m in modules and attr.isupper()
                  and isinstance(getattr(modules[m], attr, None), bool)]
        if len(owners) != 1:
            found = "no" if not owners else f"several ({', '.join(owners)}): name one,"
            raise SystemExit(f"--switch {spec!r}: {found} lore.query switch {attr!r}")
        setattr(modules[owners[0]], attr, value in _ON)
        out[f"{owners[0]}.{attr}"] = value in _ON
    return out


def _retrieval(candidate_k: int | None, keyword_k: int | None) -> dict:
    """Override the agent's retrieval settings for this run, and return the
    settings in force, so a comparison runs every arm from the same code."""
    from lore.query import agent
    if candidate_k is not None:
        agent.CANDIDATE_K = candidate_k
    if keyword_k is not None:
        agent.KEYWORD_K = keyword_k
    return {"candidate_k": agent.CANDIDATE_K, "keyword_k": agent.KEYWORD_K}


async def run(label: str, only: list[str] | None, qset: str,
              evidence_only: bool = False, candidate_k: int | None = None,
              keyword_k: int | None = None,
              gemini_model: str | None = None, trace: bool = False,
              data_dir: Path | None = None, provider: str | None = None,
              model: str | None = None, depth: str | None = None,
              switches: list[str] | None = None) -> None:
    if data_dir is not None:
        work = _working_copy(data_dir, label)
        os.environ["LORE_DATA_DIR"] = str(work)
        print(f"library: a working copy of {data_dir} at {work}", flush=True)
    config = LoreConfig.load(ROOT / "lore.toml")
    if provider:
        # Every model step on this provider ("remote" in lore.toml's step
        # settings means "the [lore.llm] remote", which this picks).
        config = config.model_copy(update={"llm": config.llm.model_copy(
            update={"provider": provider, **({"model": model} if model else {})})})
    if gemini_model:
        # One model for selection and synthesis, no cascade: arms compared
        # on different models differ by the model, not the change.
        config = config.model_copy(update={
            step: getattr(config, step).model_copy(update={"models": [gemini_model]})
            for step in ("selection", "synthesis")})
    retrieval = _retrieval(candidate_k, keyword_k)
    print(f"retrieval: {retrieval}", flush=True)
    switched = set_switches(switches)
    if switched:
        print(f"switches: {switched}", flush=True)
    questions = json.loads(SETS[qset].read_text())
    if only:
        questions = [q for q in questions if q["id"] in only]
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"{label}.jsonl"
    done = _done(out)
    for q in questions:
        if q["id"] in done:
            print(f"{q['id']}: already recorded, skipped", flush=True)
            continue
        started = time.monotonic()
        world = _place(config, q)

        calls: list[dict] = []

        async def ask():
            calls.clear()
            if evidence_only:
                models = _evidence_only_models(config)
            elif trace:
                models = _real_models(config)
            else:
                return await tools.lore_search(config, q["question"], world=world,
                                               depth=q.get("depth", depth))
            if trace:
                models = _traced(models, calls)
            return await tools.lore_search(config, q["question"], models=models,
                                           world=world, depth=q.get("depth", depth))

        result = await ask()
        # A transient Gemini refusal (overload 503, a cooling model) is not a
        # quality signal: in the noise-floor run one cost a whole question's
        # facts. Retry it, after a pause, before recording.
        for attempt in range(2):
            err = result.get("error")
            if not err or err["code"] != "upstream_unavailable":
                break
            print(f"{q['id']}: upstream_unavailable, retrying in 60s", flush=True)
            await asyncio.sleep(60)
            result = await ask()
        record = {"id": q["id"], "question": q["question"],
                  "seconds": round(time.monotonic() - started, 1),
                  "retrieval": retrieval, **({"switches": switched} if switched else {}),
                  **result}
        with out.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if trace:
            with (RUNS / f"{label}.trace.jsonl").open("a") as f:
                f.write(json.dumps({"id": q["id"], "calls": calls},
                                   ensure_ascii=False) + "\n")
        err = result.get("error")
        print(f"{q['id']}: {err['code'] if err else result.get('mode')}"
              f" | {len(result.get('claims', []))} claims"
              f" | {record['seconds']}s", flush=True)
        if err and err["code"] == "budget_exhausted":
            print("Gemini daily budget spent; stopping. Re-run tomorrow to resume.")
            return


def _working_copy(source: Path, label: str) -> Path:
    """A fresh copy of the library at `source` for this run: reading positions
    are set in it per question, so the original is never written."""
    work = RUNS / f"{label}.lib"
    if work.exists():
        shutil.rmtree(work)
    RUNS.mkdir(exist_ok=True)
    shutil.copytree(source, work)
    return work


def _place(config, q: dict) -> str | None:
    """Scope a question to its book's world and set the reading position it
    asks from. A question with `book` and `position` (a chapter_seq) reads
    that book up to there, every other book of its world finished; with a
    `book` and no position, the whole world is visible. Returns the world's
    name for lore_search, or None for a question with no book."""
    book = q.get("book")
    if not book:
        return None
    from lore import worlds
    from lore.db.sqlite import open_db
    from lore.reading_position import (Progress, delete_position,
                                       progress_position, set_position)
    conn = open_db(config.sqlite_path)
    try:
        row = conn.execute("SELECT id FROM books WHERE id = ? OR title = ?",
                           (book, book)).fetchone()
        if row is None:
            raise SystemExit(f"{q['id']}: no book {book!r} in {config.data_dir}")
        world = worlds.world_of(conn, row[0])
        if world is None:
            return None
        stored = q.get("progress")
        if stored:
            # The question's whole reading state: the book being read and any
            # book of the world not started yet (a later book of a series).
            set_position(conn, progress_position(world.id, Progress.of(
                stored.get("reading") or {}, stored.get("unread") or ())))
        elif q.get("position") is None:
            delete_position(conn, world.id)
        else:
            set_position(conn, progress_position(
                world.id, Progress.of({row[0]: int(q["position"])})))
        return world.name
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", required=True,
                        help="run name, e.g. baseline or round-1")
    parser.add_argument("--set", dest="qset", choices=sorted(SETS),
                        default="dev",
                        help="dev (56, used to decide changes), heldout (16,"
                             " milestones only) or arc (16, timeline/arc"
                             " questions, never tuned on -- see GRADING.md),"
                             " interpretive (16) or deep (10), both blind"
                             " sets graded per GRADING.md, recap (8) or"
                             " factual2 (24, the writer-fidelity set)")
    parser.add_argument("--evidence-only", action="store_true",
                        help="stop before writing answers; record only the"
                             " evidence (for retrieval/recall.py --run)")
    parser.add_argument("--candidate-k", type=int,
                        help="vector candidates per sub-question (default:"
                             " the agent's CANDIDATE_K)")
    parser.add_argument("--keyword-k", type=int,
                        help="keyword candidates per sub-question, 0 = off"
                             " (default: the agent's KEYWORD_K)")
    parser.add_argument("--gemini-model",
                        help="pin selection and synthesis to this one model"
                             " (default: the configured cascade)")
    parser.add_argument("--trace", action="store_true",
                        help="also keep every Gemini prompt and reply, in"
                             " runs/<label>.trace.jsonl")
    parser.add_argument("--only", nargs="*",
                        help="question ids to run (default: the whole set)")
    parser.add_argument("--data-dir", type=Path,
                        help="a library to ask (each run works on a fresh copy"
                             " of it, runs/<label>.lib; default: lore.toml's)")
    parser.add_argument("--provider", choices=("gemini", "anthropic", "openai"),
                        help="the remote model provider for every step"
                             " (default: lore.toml's [lore.llm])")
    parser.add_argument("--model", help="that provider's model id")
    parser.add_argument("--depth", choices=("auto", "focused", "deep"),
                        help="answer depth for questions that set none")
    parser.add_argument("--switch", action="append", metavar="NAME=on|off",
                        help="set a lore.query module switch for this run, e.g."
                             " STORY_MAP=on (module.NAME when the name is not"
                             " unique); repeatable")
    args = parser.parse_args()
    asyncio.run(run(args.label, args.only, args.qset, args.evidence_only,
                    args.candidate_k, args.keyword_k, args.gemini_model,
                    args.trace, args.data_dir, args.provider, args.model,
                    args.depth, args.switch))


if __name__ == "__main__":
    main()
