"""Configuration: lore.toml + LORE_* env overrides, defaults from SPEC.md."""
from __future__ import annotations

import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    model_validator,
)

from lore.inference.gemini import DEFAULT_MODELS, LITE_MODELS


def read_legacy_remote(value: object) -> object:
    """A step's provider was once spelled "gemini" whatever [lore.llm] picked;
    read that spelling as "remote" so older and upstream lore.toml files load."""
    return "remote" if value == "gemini" else value


# A model step's provider: "ollama" (local) or "remote" (the [lore.llm] model).
StepProvider = Annotated[Literal["ollama", "remote"], BeforeValidator(read_legacy_remote)]


class OllamaConfig(BaseModel):
    host: str = "http://localhost:11434"
    model: str = "qwen2.5:3b-instruct-q4_K_M"
    # An OpenAI-compatible server (its /v1 address) to embed with instead of
    # Ollama. Its key comes from LORE_EMBED_API_KEY, never lore.toml.
    embed_base_url: str = ""


# The extraction tier that ran on Kaggle's free GPUs was removed. An old
# lore.toml still loads (its `[lore.kaggle]` section and the kernel's
# `[lore.extraction]` keys are ignored, as any unknown key is); a run with
# `extraction_provider = "kaggle"` is refused with this message instead.
KAGGLE_REMOVED = (
    'extraction_provider = "kaggle" is no longer supported (the Kaggle tier was'
    ' removed). Set extraction_provider = "remote" in lore.toml (the remote model'
    ' [lore.llm] picks: Gemini, Claude or OpenAI) or "ollama" (fully local).'
)


class ExtractionConfig(BaseModel):
    embed_model_ollama: str = "nomic-embed-text"
    # 10: a unit stopped mid-way re-embeds whole on resume, and each chunk's
    # extraction is saved as it returns (lore/orchestrator/local.py).
    work_unit_size: int = 10
    # The cascade for `extraction_provider = "remote"` on Gemini. Lite only:
    # 500 requests/day each, and one chunk is one request. Measured on 22
    # chunks (extraction-eval-report.md), 3.1-flash-lite beat a local 7B on
    # relationship precision (81% vs 61%) and entity kinds (1 wrong vs 56).
    gemini_models: list[str] = Field(default_factory=lambda: list(LITE_MODELS))


class DisambiguationConfig(BaseModel):
    """The optional Gemini disambiguator (Task 1j). Off by default.

    `extra="forbid"` is load-bearing, not tidiness: the API key must come
    from the environment (`GEMINI_API_KEY`, then `GOOGLE_API_KEY`) and
    nowhere else. Pydantic ignores unknown keys by default, so an
    `api_key = "..."` line in lore.toml would be silently accepted, do
    nothing, and end up committed to git. Forbidding extras turns that
    into a loud config error instead.
    """

    model_config = ConfigDict(extra="forbid")

    # Opt-in. With this False, `lore process` records no questions,
    # consults no cache, and behaves exactly as it did before Task 1j.
    enabled: bool = False
    # The whole cascade is configurable, and its ORDER IS MEASURED, not
    # chronological — see `lore.inference.gemini`. A 429/503/404 moves to
    # the next entry, which is what turns five per-model daily quotas into
    # aggregate capacity.
    models: list[str] = Field(default_factory=lambda: list(DEFAULT_MODELS))


class ResolverConfig(BaseModel):
    """Ingest-time entity resolution switches (an eval compares a book loaded
    with and without them; they change a graph only when a book is loaded).

    `synonyms`: names for one thing that share no word ("Myrddraal", "Fade",
    "Halfman") become candidate pairs, asked with the disambiguation questions
    and merged only on a "same" answer; "claimed" becomes an IDENTIFIED_AS
    edge (lore/resolve/synonyms.py). Needs `[lore.disambiguation] enabled`
    to ask anything. Off: names are resolved as before it existed."""

    model_config = ConfigDict(extra="forbid")

    synonyms: bool = True


class SynthesisConfig(BaseModel):
    """Who writes `lore ask`'s answers. Local by default; Gemini is opt-in.

    Template selection switches separately, in SelectionConfig. The quote
    check applies whichever model answers.

    Measured on identical evidence (Phase 3 Task 7c): Gemini Flash Lite
    scored 2 correct / 5 partial / 0 wrong with 0 of 11 claims misread;
    the local 3B scored 0 / 3 / 1 with 8 of 11 misread. Choosing Gemini
    sends the question and its evidence passages to Google.

    `extra="forbid"` for the same reason as DisambiguationConfig: an
    `api_key = "..."` line here must be a loud error, never a silently
    ignored secret on its way into git. The key comes from the environment
    or `~/.config/lore/gemini.env`, nowhere else.
    """

    model_config = ConfigDict(extra="forbid")

    provider: StepProvider = "ollama"
    # Lite only by default: 500 requests/day each, where the Flash tier's
    # 20/day is shared with `lore disambiguate`. Used only for "remote".
    models: list[str] = Field(default_factory=lambda: list(LITE_MODELS))


class SelectionConfig(BaseModel):
    """Who picks `lore ask`'s search template. Local by default; Gemini is opt-in.

    The mirror of SynthesisConfig, switched independently of it. Measured on
    the frozen questions (Phase 3, before Task 8b): Gemini Flash Lite
    honoured 24 of 24 choices, identical across three runs; the local 3B
    honoured 21 of 24 and flipped choices between runs at temperature 0 and
    seed 0 with nothing changed. Choosing Gemini sends the question and the
    names of its seed entities to Google.

    `extra="forbid"` for the same reason as DisambiguationConfig: no
    `api_key` line may be silently accepted here.
    """

    model_config = ConfigDict(extra="forbid")

    provider: StepProvider = "ollama"
    models: list[str] = Field(default_factory=lambda: list(LITE_MODELS))


class AdjudicationConfig(BaseModel):
    """Who answers the resolver's borderline same-name merges during a load.

    Local by default. The 3B's record on this graph (see
    `lore.graph.loader._reconcile_ids`) is answers anti-correlated with the
    truth, which is why the project's lore.toml moves it to Gemini. The
    prompt is identical either way (`lore.graph.adjudicate._TEMPLATE`), and
    Gemini answers are cached on disk so a reload spends no requests.
    Choosing Gemini sends two entity names, their kinds, aliases and one
    evidence sentence per question to Google.

    `extra="forbid"` for the same reason as DisambiguationConfig: no
    `api_key` line may be silently accepted here.
    """

    model_config = ConfigDict(extra="forbid")

    provider: StepProvider = "ollama"
    models: list[str] = Field(default_factory=lambda: list(LITE_MODELS))


class LlmConfig(BaseModel):
    """Which remote model provider the steps set to "remote" run on (local mode).

    `provider` is "gemini" (the default), "anthropic" (Claude), "openai",
    "openai_compatible" or "claude_code". `[lore.<step>] provider = "remote"`
    means "this step runs on the remote model"; this section picks which one.
    Claude and OpenAI keys come from ANTHROPIC_API_KEY / OPENAI_API_KEY or
    ~/.config/lore/anthropic.env / openai.env, never from lore.toml.

    `model`: Claude's model (default claude-sonnet-5-5; claude-opus-5-5 or
    claude-haiku-5-5 also work), or the OpenAI model id (required: LORE never
    assumes one). `fast_model`: an optional cheaper model for the short
    structured steps (lore.inference.providers.roles). `effort`: per call
    site, Claude's effort ("low" ... "max"), e.g. {write = "high"}.

    `gemini_paid`: true when the Gemini key is on a paid plan: LORE's
    free-tier daily request cap and the answer reserve then do not apply
    (Google bills the usage). Off by default.

    "openai_compatible" (local mode only, for self-hosting): any server that
    speaks OpenAI's chat completions at `base_url` (llama.cpp's llama-server,
    vLLM, LM Studio, Ollama's /v1). `model` is required and runs every step
    unless `fast_model` is set. Its key is optional: LORE_LLM_API_KEY or
    ~/.config/lore/llm.env, never lore.toml. `concurrency` is how many
    requests go to it at once (default 1: one local GPU). Refused in multi
    mode: a server-side URL chosen by users would reach the server's network.
    `max_output_tokens` (default 8192, 0 for none) caps each reply.

    "claude_code" (local mode only): Claude through this machine's Claude
    Code login, so a Claude subscription pays instead of an API key. Needs
    the `claude` CLI logged in and the `claude-code` extra
    (claude-agent-sdk). `model` and `fast_model` take the Claude ids above.

    In multi mode each user's own choice (Account settings) applies instead.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Literal["gemini", "anthropic", "openai", "openai_compatible",
                      "claude_code"] = "gemini"
    model: str = ""
    fast_model: str = ""
    gemini_paid: bool = False
    effort: dict[str, Literal["low", "medium", "high", "xhigh", "max"]] = Field(
        default_factory=dict)
    base_url: str = ""
    concurrency: int = Field(default=1, ge=1)
    # openai_compatible: the reply cap sent as max_tokens (0: none sent, the
    # server decides). A cap matters: a small model can repeat itself until
    # its context is full. vLLM refuses a cap that overflows the context.
    max_output_tokens: int = Field(default=8192, ge=0)

    @model_validator(mode="after")
    def _openai_compatible_needs_a_server(self) -> "LlmConfig":
        if self.provider != "openai_compatible":
            return self
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError('[lore.llm] provider = "openai_compatible" needs base_url,'
                             ' e.g. "http://localhost:8080/v1"')
        if not self.model:
            raise ValueError('[lore.llm] provider = "openai_compatible" needs model'
                             " (the name the server knows it by)")
        return self


class WebConfig(BaseModel):
    """`lore ui` (Phase 5a). show_internals gates provider details (model
    names, the Gemini quota, Ollama commands, the MCP panel): on for a
    local install, off for a future deployed build."""

    show_internals: bool = True
    port: int = 8766


class ProcessingConfig(BaseModel):
    """Book processing (resumable jobs). `answer_reserve` is the number of
    Gemini requests per day that processing leaves untouched, so questions
    in the UI keep working while a book is being processed.

    `llm_concurrency`: how many of processing's model requests (extraction
    chunks, codex profiles, beat parts, disambiguation batches) may be in
    flight at once on Claude, OpenAI or a paid Gemini plan.
    `gemini_free_concurrency`: the same on free-tier Gemini, 1 by default:
    its per-minute throttle and the reserve check above count one request at
    a time, so a higher value can overshoot the reserve by that many minus
    one. See lore/orchestrator/concurrency.py."""

    answer_reserve: int = Field(default=60, ge=0)
    llm_concurrency: int = Field(default=4, ge=1)
    gemini_free_concurrency: int = Field(default=1, ge=1)


class BeatsConfig(BaseModel):
    """Story beats (the `beats` pipeline stage). On by default; when False the
    stage does nothing and the book simply has no beats."""

    enabled: bool = True


class CodexConfig(BaseModel):
    """The codex (the `codex` pipeline stage): quote-verified entity profiles.
    On by default; when False the stage does nothing and no entry is built."""

    enabled: bool = True


class AnswersConfig(BaseModel):
    """How answers are written. `viewpoint` is the path of an editorial policy
    that replaces the packaged `lore/query/viewpoint.md`; empty uses it."""

    viewpoint: Path | None = None


class ClassicsConfig(BaseModel):
    """Free classics (lore.gutenberg): public-domain books from Project
    Gutenberg. `mirror`: the Gutenberg mirror books are fetched from (one
    EPUB per reader's click); `catalog`: the directory holding Gutenberg's
    pg_catalog.csv, empty for the mirror's cache/epub/feeds/; `index_url`:
    LORE's own prebuilt catalogue, tried first. The environment overrides
    them (LORE_GUTENBERG_MIRROR, LORE_GUTENBERG_CATALOG,
    LORE_GUTENBERG_INDEX_URL; LORE_FREE_CLASSICS=0 turns it off). Never
    www.gutenberg.org itself: its site is for people, not programs."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    mirror: str = "https://gutenberg.pglaf.org/"
    # The prebuilt search catalogue (lore.gutenberg.net); "" builds it from
    # the mirror's pg_catalog.csv instead.
    index_url: str = ("https://raw.githubusercontent.com/Jatin-Roopchandani/LORE/"
                      "gutenberg-catalog/catalog.jsonl.gz")
    catalog: str = ""


class LoreConfig(BaseModel):
    data_dir: Path = Path("data")
    # "ollama" (the default, like every other step's): fully local, zero
    # egress, so a checkout with no key still works.
    # "remote": each chunk's text goes to the [lore.llm] model, one request
    # per chunk;
    # embeddings stay local on Ollama.
    # "kaggle" is the removed tier: accepted only so an old lore.toml still
    # loads; extraction refuses it with KAGGLE_REMOVED.
    extraction_provider: Annotated[Literal["ollama", "remote", "kaggle"],
                                   BeforeValidator(read_legacy_remote)] = "ollama"
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    disambiguation: DisambiguationConfig = Field(
        default_factory=DisambiguationConfig
    )
    resolver: ResolverConfig = Field(default_factory=ResolverConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    synthesis: SynthesisConfig = Field(default_factory=SynthesisConfig)
    adjudication: AdjudicationConfig = Field(default_factory=AdjudicationConfig)
    web: WebConfig = Field(default_factory=WebConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    beats: BeatsConfig = Field(default_factory=BeatsConfig)
    answers: AnswersConfig = Field(default_factory=AnswersConfig)
    codex: CodexConfig = Field(default_factory=CodexConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    classics: ClassicsConfig = Field(default_factory=ClassicsConfig)
    # The configuration as lore.toml gave it, when a local model saved in the
    # web app overrides it (see `with_saved_llm`); None otherwise.
    _unsaved: "LoreConfig | None" = PrivateAttr(default=None)

    @property
    def file_config(self) -> "LoreConfig":
        """This configuration without the web app's saved local model."""
        return self._unsaved or self

    @classmethod
    def load(cls, path: Path | None = None) -> "LoreConfig":
        # LORE_CONFIG names the file when the working directory is not the
        # project's (an MCP client starts `lore mcp` wherever it likes).
        candidate = (path if path is not None
                     else Path(os.environ.get("LORE_CONFIG") or "lore.toml"))
        raw: dict = {}
        if candidate.is_file():
            with candidate.open("rb") as f:
                raw = tomllib.load(f).get("lore", {})
        cfg = cls.model_validate(raw)
        if env_dir := os.environ.get("LORE_DATA_DIR"):
            cfg = cfg.model_copy(update={"data_dir": Path(env_dir)})
        # In a container Ollama is another service (deploy/compose.yaml).
        if ollama_host := os.environ.get("LORE_OLLAMA_HOST"):
            cfg = cfg.model_copy(update={
                "ollama": cfg.ollama.model_copy(update={"host": ollama_host})})
        if embed_base_url := os.environ.get("LORE_EMBED_BASE_URL"):
            cfg = cfg.model_copy(update={
                "ollama": cfg.ollama.model_copy(update={"embed_base_url": embed_base_url})})
        if embed_model := os.environ.get("LORE_EMBED_MODEL"):
            cfg = cfg.model_copy(update={
                "extraction": cfg.extraction.model_copy(
                    update={"embed_model_ollama": embed_model})})
        return with_saved_llm(cfg)

    @property
    def kuzu_dir(self) -> Path:
        return self.data_dir / "kuzu"

    @property
    def lancedb_dir(self) -> Path:
        return self.data_dir / "lancedb"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "lore.db"

    @property
    def inbox_dir(self) -> Path:
        return self.data_dir / "inbox"

    @property
    def extractions_dir(self) -> Path:
        return self.data_dir / "extractions"

    @property
    def disambiguation_dir(self) -> Path:
        """Pending questions and the answer cache. Never created eagerly.

        Deliberately absent from `ensure_dirs`: a run with the feature off
        must leave no trace of it at all, which is also what makes "a load
        with no key and no config is byte-identical to today" testable.
        """
        return self.data_dir / "disambiguation"

    @property
    def beats_dir(self) -> Path:
        """Cached beat answers, per book. Never created eagerly."""
        return self.data_dir / "beats"

    @property
    def codex_dir(self) -> Path:
        """Cached codex answers, per entity. Never created eagerly."""
        return self.data_dir / "codex"

    @property
    def adjudication_dir(self) -> Path:
        """The Gemini adjudicator's answer cache. Never created eagerly."""
        return self.data_dir / "adjudication"

    @property
    def narrators_dir(self) -> Path:
        """Task 10c's per-book narrator hints. Never created eagerly."""
        return self.data_dir / "narrators"

    @property
    def speakers_dir(self) -> Path:
        """Task 10c's per-chunk first-person speakers. Never created eagerly."""
        return self.data_dir / "speakers"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.kuzu_dir,
            self.lancedb_dir,
            self.inbox_dir,
            self.extractions_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


# --- a local model saved in the web app (local mode only) -------------------------

SAVED_LLM_FILE = "llm.json"


def saved_llm_path(data_dir: Path) -> Path:
    """`<data dir>/llm.json`: the local model chosen in Settings (no key in it;
    the key goes to ~/.config/lore/llm.env, as for lore.toml)."""
    return Path(data_dir) / SAVED_LLM_FILE


def read_saved_llm(data_dir: Path) -> LlmConfig | None:
    """The saved local model, or None (none saved, or an unreadable file)."""
    path = saved_llm_path(data_dir)
    try:
        raw = json.loads(path.read_text())
        return LlmConfig.model_validate({**raw, "provider": "openai_compatible"})
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("ignoring %s: %s", path, exc)
        return None


def write_saved_llm(data_dir: Path, base_url: str, model: str,
                    fast_model: str = "") -> LlmConfig:
    """Validate and save the local model (mode 600); returns it."""
    llm = LlmConfig(provider="openai_compatible", base_url=base_url, model=model,
                    fast_model=fast_model)
    path = saved_llm_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"base_url": llm.base_url, "model": llm.model,
                       "fast_model": llm.fast_model}, indent=2) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)
    return llm


def remove_saved_llm(data_dir: Path) -> bool:
    try:
        saved_llm_path(data_dir).unlink()
        return True
    except FileNotFoundError:
        return False


def with_saved_llm(cfg: LoreConfig) -> LoreConfig:
    """`cfg` with the web app's saved local model applied (local mode only).

    THE RULE: a local model saved in Settings overrides lore.toml's
    `[lore.llm]` and puts every model step on it (extraction_provider and
    `[lore.selection|synthesis|adjudication] provider` become "remote", which
    in lore.toml means "the [lore.llm] model"), like the lore.toml example in
    docs/guide.md. Removing it in Settings returns to lore.toml as written.
    Multi mode ignores the file: the provider is refused there."""
    base = cfg.file_config
    if base.data_dir != cfg.data_dir:  # a copy for another library: start from it
        base = cfg
    if os.environ.get("LORE_MULTI_USER", "").strip().lower() in ("1", "true", "yes", "on"):
        return base
    saved = read_saved_llm(base.data_dir)
    if saved is None:
        return base
    remote = {"provider": "remote"}
    out = base.model_copy(update={
        "llm": base.llm.model_copy(update={
            "provider": "openai_compatible", "base_url": saved.base_url,
            "model": saved.model, "fast_model": saved.fast_model}),
        "extraction_provider": "remote",
        "selection": base.selection.model_copy(update=remote),
        "synthesis": base.synthesis.model_copy(update=remote),
        "adjudication": base.adjudication.model_copy(update=remote),
    })
    out._unsaved = base
    return out
