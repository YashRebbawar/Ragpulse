"""Answer generation behind a provider-agnostic interface.

* ``OpenAIGenerator`` — chat completions with citation post-validation.
* ``ExtractiveGenerator`` — deterministic, offline generator that composes the
  answer from the most query-relevant source sentences. It needs no API key and
  is used for CI and local development. It is not an LLM and its output quality
  is correspondingly limited; it is reported as model ``extractive-v1``.

Both enforce the insufficient-evidence policy and attach citations.
"""

from __future__ import annotations

import math
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.config import LLMProviderName, Settings
from app.rag.chunking import split_sentences
from app.rag.prompts import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    PromptSource,
    build_user_prompt,
    detect_injection,
    get_system_prompt,
)
from app.rag.text import content_tokens, tokenize

_CITATION = re.compile(r"\[(\d{1,2})\]")


@dataclass(slots=True)
class GenerationResult:
    answer: str
    model: str
    provider: str
    insufficient_evidence: bool
    cited_sources: list[int]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    duration_ms: float = 0.0
    details: dict[str, object] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Generator(ABC):
    provider: str
    model: str

    @abstractmethod
    def generate(self, question: str, sources: list[PromptSource]) -> GenerationResult: ...


def validate_citations(answer: str, source_count: int) -> tuple[str, list[int]]:
    """Drop citations that reference non-existent sources and return valid ones."""
    valid: list[int] = []

    def _fix(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= source_count:
            if n not in valid:
                valid.append(n)
            return match.group(0)
        return ""

    cleaned = _CITATION.sub(_fix, answer)
    return cleaned.strip(), valid


def is_refusal(answer: str) -> bool:
    normalized = answer.strip().strip('"').lower()
    return normalized.startswith(INSUFFICIENT_EVIDENCE_MESSAGE.lower()[:60])


class OpenAIGenerator(Generator):
    provider = "openai"

    def __init__(self, settings: Settings, client: object | None = None) -> None:
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.prompt_version = settings.prompt_version
        if client is not None:
            self._client = client
        else:
            from openai import OpenAI

            if not settings.openai_configured:
                raise RuntimeError("OPENAI_API_KEY is required for LLM_PROVIDER=openai")
            assert settings.openai_api_key is not None
            self._client = OpenAI(
                api_key=settings.openai_api_key.get_secret_value(),
                base_url=settings.openai_base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,  # SDK retries with exponential backoff
            )

    def generate(self, question: str, sources: list[PromptSource]) -> GenerationResult:
        start = time.perf_counter()
        response = self._client.chat.completions.create(  # type: ignore[attr-defined]
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": get_system_prompt(self.prompt_version)},
                {"role": "user", "content": build_user_prompt(question, sources)},
            ],
        )
        raw = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        answer, cited = validate_citations(raw, len(sources))
        refusal = is_refusal(answer) or not answer
        if refusal:
            answer, cited = INSUFFICIENT_EVIDENCE_MESSAGE, []
        elif not cited:
            # an unsupported, uncited answer is not acceptable: treat as insufficient evidence
            answer, refusal = INSUFFICIENT_EVIDENCE_MESSAGE, True
        return GenerationResult(
            answer=answer,
            model=getattr(response, "model", self.model) or self.model,
            provider=self.provider,
            insufficient_evidence=refusal,
            cited_sources=cited,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
        )


_ENTITY = re.compile(r"\b([A-Z][a-zA-Z0-9]+|[A-Z]{2,}[a-z]?)\b")


def named_entities(question: str) -> set[str]:
    """Stemmed tokens of capitalised words that are not sentence-initial (likely named entities)."""
    entities: set[str] = set()
    words = question.split()
    for i, word in enumerate(words):
        if i == 0:
            continue
        for match in _ENTITY.finditer(word):
            entities.update(content_tokens(match.group(1)))
    return entities


_ACRONYM = re.compile(r"\b[A-Z]{2,6}s?\b")
_CAPITALISED_RUN = re.compile(r"(?:\b[A-Z][a-z]+\b[ -]+){1,5}\b[A-Z][a-z]+\b")


def expanded_acronyms(texts: list[str]) -> set[str]:
    """Stemmed acronyms spelled out in the texts, e.g. "Service Level Agreement" -> "sla".

    Lets the evidence check accept "SLA" when the sources only use the expanded form.
    """
    found: set[str] = set()
    for text in texts:
        for match in _CAPITALISED_RUN.finditer(text):
            words = re.split(r"[ -]+", match.group(0).strip())
            # every contiguous run of >=2 words, so "Helios Service Level Agreement" also yields "SLA"
            for i in range(len(words)):
                for j in range(i + 2, len(words) + 1):
                    found.update(content_tokens("".join(w[0] for w in words[i:j])))
    return found


def question_acronyms(question: str) -> set[str]:
    return {t for m in _ACRONYM.finditer(question) for t in content_tokens(m.group(0).rstrip("s"))}


class ExtractiveGenerator(Generator):
    """Greedy, IDF-weighted extractive answering.

    Query terms are weighted by their inverse document frequency over the source
    sentences, so terms that appear nowhere in the sources (e.g. "CEO" when no
    document mentions a CEO) dominate the weight and correctly trigger the
    insufficient-evidence response. Sentences are then picked greedily by their
    marginal weighted coverage of the query.
    """

    provider = "extractive"
    model = "extractive-v1"

    def __init__(self, min_coverage: float = 0.45, min_gain: float = 0.1, max_sentences: int = 4) -> None:
        self.min_coverage = min_coverage
        self.min_gain = min_gain
        self.max_sentences = max_sentences

    def generate(self, question: str, sources: list[PromptSource]) -> GenerationResult:
        start = time.perf_counter()
        q_tokens = set(content_tokens(question))
        sentences: list[tuple[int, int, str, set[str]]] = []
        for src in sources:
            # Suspicious sources are filtered sentence by sentence: injected instructions are
            # dropped while legitimate facts in the same chunk remain usable.
            for pos, sentence in enumerate(split_sentences(src.text)):
                stripped = sentence.strip()
                n_words = len(tokenize(stripped))
                is_title = stripped.startswith("#") or (stripped[-1:] not in ".!?:;" and n_words < 7)
                if is_title or detect_injection(stripped) or n_words < 4:
                    continue
                tokens = set(content_tokens(sentence))
                if tokens:
                    sentences.append((src.number, pos, sentence.strip(), tokens))

        source_tokens = set().union(*(s[3] for s in sentences)) if sentences else set()
        missing = named_entities(question) - source_tokens
        acronyms = missing & question_acronyms(question)
        if acronyms:
            missing -= acronyms & expanded_acronyms([src.text for src in sources])
        missing_entities = sorted(missing)
        if missing_entities:
            return GenerationResult(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                model=self.model,
                provider=self.provider,
                insufficient_evidence=True,
                cited_sources=[],
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                details={"unsupported_entities": missing_entities},
            )
        n = max(1, len(sentences))
        weights = {t: math.log(1 + n / (1 + sum(1 for s in sentences if t in s[3]))) for t in q_tokens}
        total = sum(weights.values())
        chosen: list[tuple[int, int, str, set[str]]] = []
        covered: set[str] = set()
        while total > 0 and len(chosen) < self.max_sentences:
            best, best_gain = None, 0.0
            for cand in sentences:
                if cand in chosen:
                    continue
                gain = sum(weights[t] for t in (cand[3] & q_tokens) - covered) / total
                # tie-break towards higher-ranked sources
                gain -= 0.001 * (cand[0] - 1)
                if gain > best_gain:
                    best, best_gain = cand, gain
            if best is None or best_gain < self.min_gain:
                break
            chosen.append(best)
            covered |= best[3] & q_tokens
        coverage_score = sum(weights[t] for t in covered) / total if total else 0.0

        if not chosen or coverage_score < self.min_coverage:
            return GenerationResult(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                model=self.model,
                provider=self.provider,
                insufficient_evidence=True,
                cited_sources=[],
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                details={"coverage": round(coverage_score, 4)},
            )
        chosen.sort(key=lambda c: (c[0], c[1]))
        parts = []
        cited: list[int] = []
        for number, _, sentence, _ in chosen:
            sentence = sentence.rstrip()
            if sentence and sentence[-1] not in ".!?":
                sentence += "."
            parts.append(f"{sentence} [{number}]")
            if number not in cited:
                cited.append(number)
        return GenerationResult(
            answer=" ".join(parts),
            model=self.model,
            provider=self.provider,
            insufficient_evidence=False,
            cited_sources=cited,
            duration_ms=round((time.perf_counter() - start) * 1000, 3),
            details={"coverage": round(coverage_score, 4)},
        )


def create_generator(settings: Settings) -> Generator:
    if settings.llm_provider == LLMProviderName.OPENAI:
        return OpenAIGenerator(settings)
    if settings.llm_provider == LLMProviderName.EXTRACTIVE:
        return ExtractiveGenerator()
    raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")
