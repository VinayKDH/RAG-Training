"""LLM Strategy implementations: Grounded Extractive Mock, OpenAI, Anthropic, and Ollama."""

import re
from collections.abc import Iterator

import httpx

from enterprise_rag.constants import (
    DEFAULT_ANTHROPIC_CHAT_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_CHAT_MODEL,
    DEFAULT_OPENAI_CHAT_MODEL,
    INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE,
    MOCK_MODEL_IDENTIFIER,
)

_CONTEXT_BLOCK_PATTERN = re.compile(
    r"\[(?P<chunk_id>[^\]]+)\]\s*(?P<body>.*?)(?=\n\[chunk_|\n### User Question|\Z)",
    re.DOTALL,
)
_WORD_PATTERN = re.compile(r"[a-zA-Z0-9_\-\.\$%]+")


class CitationAwareMockLLM:
    """Deterministic grounded synthesizer for offline labs, testing, and benchmarks.

    Handles both RAG grounded synthesis (with verbatim fact preservation and `[chunk_id]`
    citations) and auxiliary prompts (Multi-Query, HyDE, Step-Back, CRAG Query Rewriting).
    """

    @property
    def model_name(self) -> str:
        return MOCK_MODEL_IDENTIFIER

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        lower_prompt = user_prompt.lower()

        # Auxiliary query transformation prompts
        if "generate 3 diverse search queries" in lower_prompt:
            question = user_prompt.split("Question:")[-1].strip()
            tokens = [t for t in _WORD_PATTERN.findall(question) if len(t) > 3]
            kw_line = " ".join(tokens)
            return f"{question}\n{kw_line} specification policy\n{kw_line} runbook architecture"

        if "hypothetically answer the following question" in lower_prompt:
            question = user_prompt.split("Question:")[-1].strip()
            return (
                f"Enterprise technical documentation regarding {question}. "
                "Includes service dependencies, SLA/SLO thresholds, CLI remediation flags, "
                "and security governance policies."
            )

        if "broader foundational principle" in lower_prompt:
            question = user_prompt.split("Specific Question:")[-1].strip()
            return f"What is the overall architecture, ownership, and policy governing: {question}"

        if "yielded low-confidence evidence" in lower_prompt:
            match = re.search(r'"([^"]+)"', user_prompt)
            raw_q = match.group(1) if match else user_prompt
            tokens = [t for t in _WORD_PATTERN.findall(raw_q) if len(t) > 2]
            return " ".join(tokens)

        # Grounded RAG synthesis from formatted context blocks
        if "### User Question" in user_prompt:
            context_part, question_part = user_prompt.split("### User Question", maxsplit=1)
            question_text = question_part.replace("### Grounded Answer with Inline Citations", "").strip()
        else:
            context_part = user_prompt
            question_text = user_prompt

        q_terms = {
            w.lower()
            for w in _WORD_PATTERN.findall(question_text)
            if len(w) > 2
            and w.lower()
            not in {"what", "which", "how", "when", "where", "who", "the", "and", "for", "are", "was", "does"}
        }

        blocks = list(_CONTEXT_BLOCK_PATTERN.finditer(context_part))
        if not blocks:
            return INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE

        scored_sentences: list[tuple[float, str, str]] = []
        for match in blocks:
            cid = match.group("chunk_id").strip()
            body = match.group("body").strip()
            # Exclude synthetic prompt metadata header `(Title: ... | Section: ...)`
            raw_lines = [
                ln.strip()
                for ln in body.splitlines()
                if ln.strip() and not (ln.strip().startswith("(Title:") and ln.strip().endswith(")"))
            ]
            # Merge colon-terminated lead-in lines with their immediate CLI/code continuation line
            merged_lines: list[str] = []
            idx = 0
            while idx < len(raw_lines):
                curr = raw_lines[idx]
                if curr.endswith(":") and idx + 1 < len(raw_lines):
                    merged_lines.append(f"{curr} {raw_lines[idx + 1]}")
                    idx += 2
                else:
                    merged_lines.append(curr)
                    idx += 1

            lines: list[str] = []
            for mline in merged_lines:
                if mline.startswith("|"):
                    lines.append(mline)
                else:
                    lines.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+", mline) if s.strip())

            for line in lines:
                if line.startswith("#") or set(line) <= {"|", "-", ":", " "}:
                    continue
                line_terms = {w.lower() for w in _WORD_PATTERN.findall(line)}
                overlap = len(q_terms & line_terms)
                if overlap > 0:
                    score = overlap / (len(q_terms) + 1.0)
                    scored_sentences.append((score, cid, line))

        if not scored_sentences:
            return INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        selected: list[str] = []
        seen_lines: set[str] = set()
        for _, cid, line in scored_sentences[:4]:
            normalized = line.lower()
            if normalized not in seen_lines:
                seen_lines.add(normalized)
                selected.append(f"{line} [{cid}]")

        return " ".join(selected)

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        full_answer = self.generate(system_prompt, user_prompt)
        words = full_answer.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield f"{word}{suffix}"


class OpenAILLM:
    """Production OpenAI Chat Completions adapter with token streaming."""

    def __init__(self, api_key: str, model: str = DEFAULT_OPENAI_CHAT_MODEL) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self._model,
            temperature=0.0,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta


class AnthropicLLM:
    """Production Anthropic Claude Messages adapter."""

    def __init__(self, api_key: str, model: str = DEFAULT_ANTHROPIC_CHAT_MODEL) -> None:
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(block.text for block in resp.content if hasattr(block, "text"))

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            temperature=0.0,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            yield from stream.text_stream


class OllamaLLM:
    """Local Ollama Chat adapter."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_CHAT_MODEL,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = httpx.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self._model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        text = self.generate(system_prompt, user_prompt)
        for token in text.split(" "):
            yield f"{token} "
