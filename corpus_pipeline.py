#!/usr/bin/env python3
"""Corpus pipeline for collecting, parsing, chunking, and retrieving arXiv papers.

This module supports the four requested steps:

1. Collect papers from the arXiv API and write ``corpus/metadata.jsonl``.
2. Download PDFs, extract text with PyMuPDF, and write per-paper JSON files.
3. Chunk parsed papers with a sliding token window and write ``corpus/chunks.jsonl``.
4. Build a hybrid dense + BM25 retrieval index and expose ``HybridRetriever``.

Example usage:

    python corpus_pipeline.py collect
    python corpus_pipeline.py parse
    python corpus_pipeline.py chunk
    python corpus_pipeline.py build-index
    python corpus_pipeline.py all
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import pickle
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import urllib.error
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


LOGGER = logging.getLogger("corpus_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parent

ARXIV_API_URL = "http://export.arxiv.org/api/query"
ARXIV_PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"
DEFAULT_OUTPUT_DIR = Path("corpus")
DEFAULT_METADATA_PATH = DEFAULT_OUTPUT_DIR / "metadata.jsonl"
DEFAULT_PDF_DIR = DEFAULT_OUTPUT_DIR / "pdfs"
DEFAULT_PARSED_DIR = DEFAULT_OUTPUT_DIR / "parsed"
DEFAULT_CHUNKS_PATH = DEFAULT_OUTPUT_DIR / "chunks.jsonl"
DEFAULT_FAISS_INDEX_PATH = DEFAULT_OUTPUT_DIR / "faiss.index"
DEFAULT_CHUNK_STORE_PATH = DEFAULT_OUTPUT_DIR / "chunk_store.pkl"
DEFAULT_BM25_PATH = DEFAULT_OUTPUT_DIR / "bm25.pkl"
DEFAULT_OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

COLLECTION_START = dt.date(2024, 1, 1)
COLLECTION_END = dt.date(2026, 4, 30)

KEYWORD_PATTERNS = [
    re.compile(r"\bllm[-\s]?agent\b", re.IGNORECASE),
    re.compile(r"\bagentic[-\s]?rag\b", re.IGNORECASE),
    re.compile(r"\btool[-\s]?use\b", re.IGNORECASE),
    re.compile(r"\bagent[-\s]?memory\b", re.IGNORECASE),
    re.compile(r"\bagent[-\s]?benchmark\b", re.IGNORECASE),
    re.compile(r"\bcomputer[-\s]?use[-\s]?agent\b", re.IGNORECASE),
    re.compile(r"\bmulti[-\s]?agent\b", re.IGNORECASE),
    re.compile(r"\bautonomous[-\s]?agent\b", re.IGNORECASE),
]


def object_json_schema(
    properties: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


PLANNER_JSON_SCHEMA = object_json_schema(
    {
        "sub_questions": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    required=["sub_questions"],
)

RETRIEVER_SELECTION_JSON_SCHEMA = object_json_schema(
    {
        "selected_chunks": {
            "type": "array",
            "items": {"type": "integer"},
        }
    },
    required=["selected_chunks"],
)

REFLECTOR_JSON_SCHEMA = object_json_schema(
    {
        "sufficient": {"type": "boolean"},
        "reason": {"type": "string"},
        "missing": {"type": "string"},
    },
    required=["sufficient", "reason", "missing"],
)

SYNTHESIZER_JSON_SCHEMA = object_json_schema(
    {
        "answer": {"type": "string"},
        "cited_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    required=["answer", "cited_ids"],
)


def judge_json_schema(include_reference: bool) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "accuracy": {"type": "integer"},
        "faithfulness": {"type": "integer"},
        "coherence": {"type": "integer"},
    }
    required = ["accuracy", "faithfulness", "coherence"]
    if include_reference:
        properties["answer_similarity"] = {"type": "integer"}
        required.append("answer_similarity")
    return object_json_schema(properties, required=required)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_env_file(path: Path = PROJECT_ROOT / ".ENV") -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


def safe_filename(arxiv_id: str) -> str:
    return arxiv_id.replace("/", "_")


def arxiv_base_id(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def arxiv_pdf_candidates(arxiv_id: str, preferred_url: str | None = None) -> list[str]:
    base_id = arxiv_base_id(arxiv_id)
    candidates = []
    if preferred_url:
        candidates.append(preferred_url)
    candidates.append(ARXIV_PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id))
    candidates.append(ARXIV_PDF_URL_TEMPLATE.format(arxiv_id=base_id))
    if arxiv_id != base_id:
        candidates.append(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
    return list(dict.fromkeys(candidates))


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            raw_line = raw_line.strip()
            if raw_line:
                records.append(json.loads(raw_line))
    return records


def keyword_matches(text: str) -> bool:
    return any(pattern.search(text) for pattern in KEYWORD_PATTERNS)


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [part.strip() for part in parts if part and part.strip()]


def overlap_score(query: str, text: str) -> int:
    query_terms = set(_simple_tokenize(query))
    text_terms = set(_simple_tokenize(text))
    return len(query_terms & text_terms)


def month_windows(start: dt.date, end: dt.date) -> Iterable[tuple[dt.date, dt.date]]:
    current = dt.date(start.year, start.month, 1)
    while current <= end:
        if current.month == 12:
            next_month = dt.date(current.year + 1, 1, 1)
        else:
            next_month = dt.date(current.year, current.month + 1, 1)
        window_end = min(end, next_month - dt.timedelta(days=1))
        yield current, window_end
        current = next_month


def arxiv_date_filter(start_date: dt.date, end_date: dt.date) -> str:
    start_str = f"{start_date:%Y%m%d}0000"
    end_str = f"{end_date:%Y%m%d}2359"
    return f"submittedDate:[{start_str} TO {end_str}]"


def arxiv_query(category: str, start_date: dt.date, end_date: dt.date) -> str:
    return f"cat:{category} AND {arxiv_date_filter(start_date, end_date)}"


def http_get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "dtuml-corpus-pipeline/1.0 (+https://arxiv.org)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_feed(url: str, retries: int = 6, timeout: int = 60):
    import feedparser

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            payload = http_get(url, timeout=timeout)
            return feedparser.parse(payload)
        except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
            last_error = exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            if attempt < retries and exc.code in {429, 500, 502, 503, 504}:
                if retry_after:
                    try:
                        sleep_seconds = max(1, int(retry_after))
                    except ValueError:
                        sleep_seconds = min(60, 2 ** attempt)
                else:
                    sleep_seconds = min(60, 2 ** attempt)
                LOGGER.warning(
                    "arXiv rate limited or temporarily unavailable (%s). Sleeping %ds before retry %d/%d.",
                    exc.code,
                    sleep_seconds,
                    attempt + 1,
                    retries,
                )
                time.sleep(sleep_seconds)
            else:
                break
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            if attempt < retries:
                time.sleep(min(10, attempt))
    LOGGER.error("Failed to fetch arXiv feed after %d attempts: %s", retries, url)
    return None


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def entry_to_metadata(entry: Any) -> dict[str, Any] | None:
    raw_id = getattr(entry, "id", "")
    match = re.search(r"/abs/([^?#]+)", raw_id)
    if not match:
        return None

    arxiv_id = match.group(1)
    title = normalize_whitespace(getattr(entry, "title", ""))
    abstract = normalize_whitespace(getattr(entry, "summary", ""))
    searchable_text = f"{title}\n{abstract}"
    if not keyword_matches(searchable_text):
        return None

    authors = []
    for author in getattr(entry, "authors", []) or []:
        author_name = normalize_whitespace(author.get("name", ""))
        if author_name:
            authors.append(author_name)

    published_raw = getattr(entry, "published", "") or getattr(entry, "updated", "")
    published_date = published_raw[:10] if len(published_raw) >= 10 else published_raw
    pdf_url = ARXIV_PDF_URL_TEMPLATE.format(arxiv_id=arxiv_base_id(arxiv_id))
    categories = [tag.get("term") for tag in getattr(entry, "tags", []) or [] if tag.get("term")]

    return {
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "published_date": published_date,
        "pdf_url": pdf_url,
        "categories": categories,
    }


def collect_arxiv_metadata(
    output_path: Path = DEFAULT_METADATA_PATH,
    categories: list[str] | None = None,
    start_date: dt.date = COLLECTION_START,
    end_date: dt.date = COLLECTION_END,
    min_papers: int = 400,
    max_papers: int = 700,
    batch_size: int = 200,
) -> list[dict[str, Any]]:
    ensure_dir(output_path.parent)
    categories = categories or ["cs.CL", "cs.AI", "cs.LG"]

    collected: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for record in load_jsonl(output_path):
            arxiv_id = record.get("arxiv_id")
            if arxiv_id:
                collected[str(arxiv_id)] = record
    total_api_calls = 0

    for month_start, month_end in month_windows(start_date, end_date):
        if len(collected) >= max_papers:
            break
        for category in categories:
            if len(collected) >= max_papers:
                break

            query = arxiv_query(category, month_start, month_end)
            start = 0
            stalled_attempts = 0
            while len(collected) < max_papers:
                url = (
                    f"{ARXIV_API_URL}?"
                    + urllib.parse.urlencode(
                        {
                            "search_query": query,
                            "start": start,
                            "max_results": batch_size,
                            "sortBy": "submittedDate",
                            "sortOrder": "ascending",
                        }
                    )
                )
                LOGGER.info("Fetching %s start=%d", category, start)
                feed = fetch_feed(url)
                total_api_calls += 1

                if feed is None:
                    stalled_attempts += 1
                    if stalled_attempts >= 3:
                        LOGGER.warning(
                            "Skipping %s %s-%s after repeated rate limits.",
                            category,
                            month_start,
                            month_end,
                        )
                        break
                    sleep_seconds = min(300, 60 * stalled_attempts)
                    LOGGER.info("Cooling down for %ds before retrying the same page.", sleep_seconds)
                    time.sleep(sleep_seconds)
                    continue

                stalled_attempts = 0

                entries = list(getattr(feed, "entries", []) or [])
                if not entries:
                    break

                for entry in entries:
                    metadata = entry_to_metadata(entry)
                    if not metadata:
                        continue
                    arxiv_id = metadata["arxiv_id"]
                    if arxiv_id in collected:
                        continue
                    collected[arxiv_id] = metadata
                    append_jsonl_record(output_path, metadata)
                    if len(collected) >= max_papers:
                        break

                start += batch_size
                time.sleep(1.0)

                if len(entries) < batch_size:
                    break

    records = sorted(
        collected.values(),
        key=lambda item: (item.get("published_date", ""), item.get("arxiv_id", "")),
    )
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    LOGGER.info("Collected %d papers with %d API calls", len(records), total_api_calls)
    if len(records) < min_papers:
        LOGGER.warning(
            "Collected fewer than the requested minimum (%d < %d)",
            len(records),
            min_papers,
        )
    return records


def download_pdf(pdf_urls: list[str] | str, pdf_path: Path, retries: int = 3, timeout: int = 120) -> bool:
    ensure_dir(pdf_path.parent)
    if pdf_path.exists() and pdf_path.stat().st_size > 0:
        return True

    if isinstance(pdf_urls, str):
        candidate_urls = [pdf_urls]
    else:
        candidate_urls = list(dict.fromkeys(pdf_urls))

    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        for pdf_url in candidate_urls:
            tmp_path: Path | None = None
            try:
                request = urllib.request.Request(
                    pdf_url,
                    headers={
                        "User-Agent": "dtuml-corpus-pipeline/1.0 (+https://arxiv.org)",
                        "Accept": "application/pdf,*/*",
                    },
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        delete=False,
                        dir=str(pdf_path.parent),
                        prefix=pdf_path.stem + ".",
                        suffix=".part",
                    ) as handle:
                        tmp_path = Path(handle.name)
                        shutil.copyfileobj(response, handle)
                if tmp_path is None:
                    raise RuntimeError(f"Temporary download path was not created for {pdf_url}")
                os.replace(tmp_path, pdf_path)
                return True
            except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
                last_error = exc
                LOGGER.warning(
                    "PDF download failed for %s (attempt %d/%d): %s",
                    pdf_url,
                    attempt,
                    retries,
                    exc,
                )
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                if exc.code == 404:
                    continue
            except Exception as exc:  # pragma: no cover - network dependent
                last_error = exc
                LOGGER.warning(
                    "PDF download failed for %s (attempt %d/%d): %s",
                    pdf_url,
                    attempt,
                    retries,
                    exc,
                )
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                break
        if attempt < retries:
            time.sleep(attempt)

    LOGGER.error("Giving up on %s after %d attempts: %s", candidate_urls[0] if candidate_urls else pdf_path, retries, last_error)
    return False


def extract_pdf_text(pdf_path: Path) -> tuple[str, list[dict[str, Any]]]:
    import fitz  # PyMuPDF

    if hasattr(fitz, "TOOLS"):
        try:
            fitz.TOOLS.mupdf_display_errors(False)
            fitz.TOOLS.mupdf_display_warnings(False)
        except Exception:
            pass

    document = fitz.open(pdf_path)
    pages: list[dict[str, Any]] = []
    page_texts: list[str] = []

    for page_index in range(document.page_count):
        page = document.load_page(page_index)
        text = page.get_text("text") or ""
        pages.append({"page_number": page_index + 1, "text": text})
        page_texts.append(text)

    full_text = "\n\n".join(page_texts).strip()
    return full_text, pages


def parse_metadata_and_pdfs(
    metadata_path: Path = DEFAULT_METADATA_PATH,
    pdf_dir: Path = DEFAULT_PDF_DIR,
    parsed_dir: Path = DEFAULT_PARSED_DIR,
) -> list[Path]:
    ensure_dir(pdf_dir)
    ensure_dir(parsed_dir)

    written_files: list[Path] = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            raw_line = raw_line.strip()
            if not raw_line:
                continue

            record = json.loads(raw_line)
            arxiv_id = record["arxiv_id"]
            safe_id = safe_filename(arxiv_id)
            pdf_path = pdf_dir / f"{safe_id}.pdf"
            parsed_path = parsed_dir / f"{safe_id}.json"
            pdf_urls = arxiv_pdf_candidates(arxiv_id, record.get("pdf_url"))

            if parsed_path.exists():
                written_files.append(parsed_path)
                continue

            if not download_pdf(pdf_urls, pdf_path):
                continue

            try:
                full_text, pages = extract_pdf_text(pdf_path)
            except Exception as exc:  # pragma: no cover - PDF dependent
                LOGGER.error("Failed to extract text from %s: %s", pdf_path, exc)
                continue

            parsed_payload = {
                "arxiv_id": arxiv_id,
                "title": record["title"],
                "abstract": record["abstract"],
                "text": full_text,
                "pages": pages,
                "pdf_path": str(pdf_path),
                "pdf_url": record["pdf_url"],
                "authors": record.get("authors", []),
                "published_date": record.get("published_date"),
            }

            with parsed_path.open("w", encoding="utf-8") as out:
                json.dump(parsed_payload, out, ensure_ascii=False, indent=2)
            written_files.append(parsed_path)

    LOGGER.info("Parsed %d papers", len(written_files))
    return written_files


def _load_tiktoken_encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def _page_number_for_start_char(joined_pages: list[dict[str, Any]], start_char: int) -> int | None:
    cursor = 0
    for page in joined_pages:
        page_text = page.get("text", "") or ""
        page_start = cursor
        page_end = cursor + len(page_text)
        if page_start <= start_char < page_end:
            return int(page.get("page_number", 0) or 0) or None
        cursor = page_end + 2  # account for the "\n\n" separator used to join pages
    return None


def chunk_paper(paper_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk a parsed paper into overlapping token windows.

    Each returned chunk contains:
    - chunk_id
    - arxiv_id
    - title
    - text
    - metadata
    """

    encoding = _load_tiktoken_encoding()
    arxiv_id = paper_json["arxiv_id"]
    title = normalize_whitespace(paper_json.get("title", ""))
    body_text = paper_json.get("text", "") or ""
    pages = paper_json.get("pages") or []

    tokens = encoding.encode(body_text)
    chunk_size = 400
    overlap = 80
    step = chunk_size - overlap

    chunks: list[dict[str, Any]] = []
    prefix = f"Title: {title}\nArXiv ID: {arxiv_id}\n\n"

    for index, start in enumerate(range(0, len(tokens), step)):
        end = min(len(tokens), start + chunk_size)
        window_tokens = tokens[start:end]
        if not window_tokens:
            continue
        window_text = encoding.decode(window_tokens).strip()
        if not window_text:
            continue

        chunk_text = prefix + window_text
        metadata: dict[str, Any] = {}
        if pages:
            prefix_chars = len(encoding.decode(tokens[:start]))
            page_number = _page_number_for_start_char(pages, prefix_chars)
            if page_number is not None:
                metadata["page_number"] = page_number

        chunks.append(
            {
                "chunk_id": f"{arxiv_id}-{index}",
                "arxiv_id": arxiv_id,
                "title": title,
                "text": chunk_text,
                "metadata": metadata,
            }
        )

        if end >= len(tokens):
            break

    return chunks


def write_chunks(
    parsed_dir: Path = DEFAULT_PARSED_DIR,
    output_path: Path = DEFAULT_CHUNKS_PATH,
) -> list[dict[str, Any]]:
    ensure_dir(output_path.parent)

    all_chunks: list[dict[str, Any]] = []
    for parsed_file in sorted(parsed_dir.glob("*.json")):
        with parsed_file.open("r", encoding="utf-8") as handle:
            paper_json = json.load(handle)
        all_chunks.extend(chunk_paper(paper_json))

    with output_path.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    LOGGER.info("Wrote %d chunks", len(all_chunks))
    return all_chunks


def _simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", (text or "").lower())


def build_retrieval_index(
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    faiss_index_path: Path = DEFAULT_FAISS_INDEX_PATH,
    chunk_store_path: Path = DEFAULT_CHUNK_STORE_PATH,
    bm25_path: Path = DEFAULT_BM25_PATH,
    dense_model_name: str = "BAAI/bge-small-en-v1.5",
) -> None:
    import numpy as np
    import faiss
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    ensure_dir(faiss_index_path.parent)

    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            raw_line = raw_line.strip()
            if raw_line:
                chunks.append(json.loads(raw_line))

    if not chunks:
        raise RuntimeError("No chunks were found. Run the chunk step first.")

    model = SentenceTransformer(dense_model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(faiss_index_path))

    tokenized_corpus = [_simple_tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    with chunk_store_path.open("wb") as handle:
        pickle.dump(chunks, handle)
    with bm25_path.open("wb") as handle:
        pickle.dump(bm25, handle)

    LOGGER.info("Saved FAISS index to %s", faiss_index_path)
    LOGGER.info("Saved chunk store to %s", chunk_store_path)
    LOGGER.info("Saved BM25 index to %s", bm25_path)


@dataclass
class RetrievalResult:
    chunk: dict[str, Any]
    rrf_score: float
    rerank_score: float | None = None


class HybridRetriever:
    """Hybrid dense + lexical retriever with Reciprocal Rank Fusion."""

    def __init__(
        self,
        faiss_index_path: Path = DEFAULT_FAISS_INDEX_PATH,
        chunk_store_path: Path = DEFAULT_CHUNK_STORE_PATH,
        bm25_path: Path = DEFAULT_BM25_PATH,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        reranker_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        import faiss

        self.faiss = faiss
        self.faiss_index = faiss.read_index(str(faiss_index_path))
        with chunk_store_path.open("rb") as handle:
            self.chunks: list[dict[str, Any]] = pickle.load(handle)
        with bm25_path.open("rb") as handle:
            self.bm25 = pickle.load(handle)

        self.dense_model_name = dense_model_name
        self.reranker_name = reranker_name
        self._dense_model = None
        self._reranker = None

    @property
    def dense_model(self):
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(self.dense_model_name)
        return self._dense_model

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_name)
        return self._reranker

    def _dense_search(self, query: str, candidate_count: int) -> list[int]:
        query_embedding = self.dense_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        _scores, indices = self.faiss_index.search(query_embedding, candidate_count)
        return [int(index) for index in indices[0] if index >= 0]

    def _bm25_search(self, query: str, candidate_count: int) -> list[int]:
        import numpy as np

        query_tokens = _simple_tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        if len(scores) == 0:
            return []
        top_indices = np.argsort(scores)[::-1][:candidate_count]
        return [int(index) for index in top_indices]

    def retrieve(self, query: str, top_k: int = 10, rerank: bool = True) -> list[dict[str, Any]]:
        candidate_count = max(20, top_k * 5)
        dense_ranks = self._dense_search(query, candidate_count)
        lexical_ranks = self._bm25_search(query, candidate_count)

        rrf_scores: defaultdict[int, float] = defaultdict(float)
        rrf_k = 60

        for ranks in (dense_ranks, lexical_ranks):
            for rank, chunk_index in enumerate(ranks, start=1):
                rrf_scores[chunk_index] += 1.0 / (rrf_k + rank)

        ranked_indices = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        candidate_indices = [index for index, _ in ranked_indices[: max(20, top_k)]]

        result_rows: list[RetrievalResult] = [
            RetrievalResult(chunk=self.chunks[index], rrf_score=rrf_scores[index])
            for index in candidate_indices
        ]

        if rerank and result_rows:
            rerank_pairs = [(query, item.chunk["text"]) for item in result_rows[:20]]
            rerank_scores = self.reranker.predict(rerank_pairs)
            for item, score in zip(result_rows[:20], rerank_scores):
                item.rerank_score = float(score)
            result_rows.sort(
                key=lambda item: (
                    item.rerank_score if item.rerank_score is not None else float("-inf"),
                    item.rrf_score,
                ),
                reverse=True,
            )
        else:
            result_rows.sort(key=lambda item: item.rrf_score, reverse=True)

        output: list[dict[str, Any]] = []
        for item in result_rows[:top_k]:
            chunk = dict(item.chunk)
            chunk["rrf_score"] = item.rrf_score
            if item.rerank_score is not None:
                chunk["rerank_score"] = item.rerank_score
            output.append(chunk)
        return output


class DenseOnlyRetriever:
    """Dense-only retrieval variant used for the no_hybrid ablation."""

    def __init__(
        self,
        faiss_index_path: Path = DEFAULT_FAISS_INDEX_PATH,
        chunk_store_path: Path = DEFAULT_CHUNK_STORE_PATH,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        reranker_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        import faiss

        self.faiss = faiss
        self.faiss_index = faiss.read_index(str(faiss_index_path))
        with chunk_store_path.open("rb") as handle:
            self.chunks: list[dict[str, Any]] = pickle.load(handle)
        self.dense_model_name = dense_model_name
        self.reranker_name = reranker_name
        self._dense_model = None
        self._reranker = None

    @property
    def dense_model(self):
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(self.dense_model_name)
        return self._dense_model

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_name)
        return self._reranker

    def _dense_search(self, query: str, candidate_count: int) -> list[int]:
        query_embedding = self.dense_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = self.faiss_index.search(query_embedding, candidate_count)
        return [int(index) for index in indices[0] if index >= 0]

    def retrieve(self, query: str, top_k: int = 10, rerank: bool = True) -> list[dict[str, Any]]:
        candidate_count = max(20, top_k * 5)
        dense_indices = self._dense_search(query, candidate_count)
        result_rows: list[RetrievalResult] = []
        for rank, chunk_index in enumerate(dense_indices, start=1):
            score = 1.0 / (60 + rank)
            result_rows.append(RetrievalResult(chunk=self.chunks[chunk_index], rrf_score=score))

        if rerank and result_rows:
            rerank_pairs = [(query, item.chunk["text"]) for item in result_rows[:20]]
            rerank_scores = self.reranker.predict(rerank_pairs)
            for item, score in zip(result_rows[:20], rerank_scores):
                item.rerank_score = float(score)
            result_rows.sort(
                key=lambda item: (
                    item.rerank_score if item.rerank_score is not None else float("-inf"),
                    item.rrf_score,
                ),
                reverse=True,
            )
        else:
            result_rows.sort(key=lambda item: item.rrf_score, reverse=True)

        output: list[dict[str, Any]] = []
        for item in result_rows[:top_k]:
            chunk = dict(item.chunk)
            chunk["rrf_score"] = item.rrf_score
            if item.rerank_score is not None:
                chunk["rerank_score"] = item.rerank_score
            output.append(chunk)
        return output


def _extract_text_blocks(response: Any) -> str:
    blocks = []
    for block in getattr(response, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            blocks.append(text)
    return "".join(blocks).strip()


def _extract_balanced_json_fragment(text: str, open_char: str, close_char: str) -> str | None:
    start = text.find(open_char)
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
    return None


def _safe_json_loads(text: str, expected_type: str) -> Any:
    try:
        parsed = json.loads(text)
        if expected_type == "array" and isinstance(parsed, list):
            return parsed
        if expected_type == "object" and isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    fragment = None
    if expected_type == "array":
        fragment = _extract_balanced_json_fragment(text, "[", "]")
    elif expected_type == "object":
        fragment = _extract_balanced_json_fragment(text, "{", "}")

    if fragment:
        try:
            parsed = json.loads(fragment)
            if expected_type == "array" and isinstance(parsed, list):
                return parsed
            if expected_type == "object" and isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return [] if expected_type == "array" else {}


class _OpenRouterBackedComponent:
    """Shared helper for small OpenRouter-backed components."""

    def __init__(self, model: str = DEFAULT_OPENROUTER_MODEL) -> None:
        self.model = model
        self.tool_calls = 0
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Set OPENROUTER_API_KEY before running OpenRouter-backed components."
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url=OPENROUTER_BASE_URL,
                default_headers={
                    "HTTP-Referer": "https://github.com/mikkijhuria/dtuml",
                    "X-Title": "dtuml-corpus-pipeline",
                },
            )
        return self._client

    def _is_transient_error(self, exc: Exception, message: str) -> bool:
        lowered = message.lower()
        transient_markers = [
            "429",
            "resource exhausted",
            "rate limit",
            "too many requests",
            "temporarily unavailable",
            "service unavailable",
            "deadline exceeded",
            "unavailable",
            "connection error",
            "api connection error",
            "timeout",
        ]
        if any(marker in lowered for marker in transient_markers):
            return True
        exc_name = exc.__class__.__name__.lower()
        if "connectionerror" in exc_name or "timeouterror" in exc_name:
            return True
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        return status in {429, 500, 502, 503, 504}

    def _complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 1024,
        response_schema: dict[str, Any] | None = None,
        max_retries: int = 6,
    ) -> str:
        self.tool_calls += 1
        last_error: Exception | None = None
        current_max_tokens = max_tokens
        for attempt in range(1, max_retries + 1):
            try:
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ]
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": current_max_tokens,
                }
                if response_schema is not None:
                    kwargs["response_format"] = {"type": "json_object"}
                    if "json" not in f"{system}\n{user}".lower():
                        kwargs["messages"][-1]["content"] = f"{user}\n\nReturn valid JSON only."

                response = self.client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                content = getattr(choice.message, "content", None)
                return content or ""
            except Exception as exc:  # pragma: no cover - network dependent
                last_error = exc
                message = str(exc)
                if self._is_transient_error(exc, message) and attempt < max_retries:
                    sleep_seconds = min(60.0, float(2 ** attempt))
                    LOGGER.warning(
                        "OpenRouter request failed for %s on attempt %d/%d: %s. Retrying in %.1fs.",
                        self.model,
                        attempt,
                        max_retries,
                        exc,
                        sleep_seconds,
                    )
                    time.sleep(sleep_seconds)
                    continue
                if "402" in message or "more credits" in message.lower() or "can only afford" in message.lower():
                    match = re.search(r"can only afford (\d+) tokens", message, re.IGNORECASE)
                    if match:
                        affordable = max(64, int(match.group(1)) - 32)
                        if affordable < current_max_tokens:
                            current_max_tokens = affordable
                            LOGGER.warning(
                                "OpenRouter credit limit hit for %s; reducing max_tokens to %d and retrying.",
                                self.model,
                                current_max_tokens,
                            )
                            continue
                if attempt >= max_retries:
                    break
                raise

        raise RuntimeError(f"OpenRouter request failed after {max_retries} attempts for model {self.model}") from last_error


class Planner(_OpenRouterBackedComponent):
    """Break a research question into focused retrieval sub-questions."""

    SYSTEM_PROMPT = (
        "You are a research planning assistant. Break the user's research question into 2 to 4 "
        "focused sub-questions. Each sub-question must be answerable by retrieving passages from "
        "a corpus of LLM-agent papers. Output only JSON with the shape "
        "{\"sub_questions\": [\"...\", \"...\"]}. No prose, no markdown."
    )

    def decompose(self, question: str) -> list[str]:
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user=f"Research question:\n{question}",
            max_tokens=512,
            response_schema=PLANNER_JSON_SCHEMA,
        )
        parsed = _safe_json_loads(response_text, expected_type="array")
        if isinstance(parsed, dict):
            parsed = parsed.get("sub_questions", [])
        sub_questions = [
            normalize_whitespace(item)
            for item in parsed
            if isinstance(item, str) and normalize_whitespace(item)
        ]
        if len(sub_questions) < 2:
            fallback = normalize_whitespace(question)
            return [fallback] if fallback else []
        return sub_questions[:4]


class RetrieverReader(_OpenRouterBackedComponent):
    """Retrieve chunks and extract exact supporting passages with OpenRouter."""

    SYSTEM_PROMPT = (
        "You select the most relevant chunks for answering the sub-question. "
        "Return only JSON with the shape {\"selected_chunks\": [1, 2, 3]}. "
        "Choose up to 3 chunk numbers from the provided list. Do not include any text."
    )

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
        rerank: bool = True,
    ) -> None:
        super().__init__(model=model)
        self.retriever = retriever or HybridRetriever()
        self.rerank = rerank

    def _format_chunks(self, chunks: list[dict[str, Any]]) -> str:
        lines = []
        for index, chunk in enumerate(chunks, start=1):
            preview = chunk["text"][:900].replace("\n", " ")
            lines.append(f"{index}. arxiv:{chunk['arxiv_id']}")
            lines.append(preview)
            lines.append("")
        return "\n".join(lines).strip()

    def _extract_body(self, chunk_text: str) -> str:
        parts = chunk_text.split("\n\n", 1)
        return parts[1] if len(parts) > 1 else chunk_text

    def _best_passage(self, sub_question: str, chunk_text: str) -> str:
        body = self._extract_body(chunk_text)
        sentences = sentence_split(body)
        if not sentences:
            return normalize_whitespace(body)

        scored = [(overlap_score(sub_question, sentence), idx, sentence) for idx, sentence in enumerate(sentences)]
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        best_score, best_idx, best_sentence = scored[0]
        if best_score <= 0 and sentences:
            best_sentence = sentences[0]

        if best_idx + 1 < len(sentences) and overlap_score(sub_question, sentences[best_idx + 1]) > 0:
            best_sentence = f"{best_sentence} {sentences[best_idx + 1]}".strip()

        passage = normalize_whitespace(best_sentence)
        if passage and passage in normalize_whitespace(body):
            return passage
        return normalize_whitespace(sentences[0])

    def _select_chunks(self, response_text: str, num_chunks: int) -> list[int]:
        parsed = _safe_json_loads(response_text, expected_type="object")
        raw_selected = parsed.get("selected_chunks", []) if isinstance(parsed, dict) else []
        selected: list[int] = []
        for item in raw_selected:
            try:
                index = int(item)
            except Exception:
                continue
            if 1 <= index <= num_chunks and index not in selected:
                selected.append(index)
        return selected[:3]

    def retrieve_and_read(self, sub_question: str, top_k: int = 5) -> dict[str, Any]:
        chunks = self.retriever.retrieve(sub_question, top_k=top_k, rerank=self.rerank)
        prompt = (
            f"Sub-question:\n{sub_question}\n\n"
            f"Chunks:\n{self._format_chunks(chunks)}\n\n"
            "Return only JSON with the selected chunk numbers."
        )
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user=prompt,
            max_tokens=256,
            response_schema=RETRIEVER_SELECTION_JSON_SCHEMA,
        )
        selected_indices = self._select_chunks(response_text, len(chunks))
        if not selected_indices:
            ranked = sorted(
                ((overlap_score(sub_question, chunk["text"]), idx + 1) for idx, chunk in enumerate(chunks)),
                reverse=True,
            )
            selected_indices = [index for score, index in ranked[: min(3, len(ranked))] if score > 0]
        if not selected_indices and chunks:
            selected_indices = [1]

        relevant_passages: list[dict[str, str]] = []
        for index in selected_indices:
            chunk = chunks[index - 1]
            passage = self._best_passage(sub_question, chunk["text"])
            if passage:
                relevant_passages.append({"arxiv_id": chunk["arxiv_id"], "passage": passage})

        return {"sub_question": sub_question, "relevant_passages": relevant_passages}


class Reflector(_OpenRouterBackedComponent):
    """Judge whether the current evidence is sufficient to answer the question."""

    SYSTEM_PROMPT = (
        "You are a reflection assistant for a research pipeline. Given the original question and "
        "the collected evidence, decide whether there is enough evidence to write a complete, "
        "well-cited answer. Output only JSON with this shape: "
        "{\"sufficient\": true/false, \"reason\": \"...\", \"missing\": \"...\"}. "
        "If insufficient, the missing field should be the most important remaining evidence gap as "
        "a concrete sub-question."
    )

    def __init__(self, model: str = DEFAULT_OPENROUTER_MODEL, max_rounds: int = 3) -> None:
        super().__init__(model=model)
        self.max_rounds = max_rounds
        self.rounds = 0
        self.last_reflection: dict[str, Any] = {}

    def reset(self) -> None:
        self.rounds = 0
        self.last_reflection = {}

    def is_sufficient(self, question: str, evidence: list[dict[str, Any]]) -> tuple[bool, str]:
        if self.rounds >= self.max_rounds:
            self.last_reflection = {
                "sufficient": True,
                "reason": "max rounds reached",
                "missing": "",
            }
            return True, "max rounds reached"

        evidence_text = json.dumps(evidence, ensure_ascii=False, indent=2)
        prompt = (
            f"Original question:\n{question}\n\n"
            f"Evidence so far:\n{evidence_text}\n\n"
            "Return only JSON."
        )
        self.rounds += 1
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user=prompt,
            max_tokens=512,
            response_schema=REFLECTOR_JSON_SCHEMA,
        )
        parsed = _safe_json_loads(response_text, expected_type="object")
        sufficient = bool(parsed.get("sufficient", False)) if isinstance(parsed, dict) else False
        reason = normalize_whitespace(str(parsed.get("reason", ""))) if isinstance(parsed, dict) else ""
        missing = normalize_whitespace(str(parsed.get("missing", ""))) if isinstance(parsed, dict) else ""
        self.last_reflection = {
            "sufficient": sufficient,
            "reason": reason,
            "missing": missing,
        }
        return sufficient, reason or ("sufficient" if sufficient else "insufficient evidence")


class Synthesizer(_OpenRouterBackedComponent):
    """Write the final answer from evidence only."""

    SYSTEM_PROMPT = (
        "You are a careful research synthesizer. Write a 3 to 5 paragraph answer to the user's "
        "question using ONLY the provided evidence. Cite every factual claim inline using the form "
        "[arxiv:XXXX.XXXXX]. Do not invent facts or infer beyond the passages. Output only JSON "
        "with this shape: {\"answer\": \"...\", \"cited_ids\": [\"...\"]}."
    )

    def synthesize(self, question: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        prompt = (
            f"Question:\n{question}\n\n"
            f"Evidence:\n{json.dumps(evidence, ensure_ascii=False, indent=2)}\n\n"
            "Return only JSON."
        )
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user=prompt,
            max_tokens=1200,
            response_schema=SYNTHESIZER_JSON_SCHEMA,
        )
        parsed = _safe_json_loads(response_text, expected_type="object")
        answer = normalize_whitespace(str(parsed.get("answer", ""))) if isinstance(parsed, dict) else ""
        cited_ids = []
        if isinstance(parsed, dict) and isinstance(parsed.get("cited_ids"), list):
            cited_ids = [
                normalize_whitespace(str(item))
                for item in parsed["cited_ids"]
                if normalize_whitespace(str(item))
            ]
        if not answer:
            answer = response_text.strip()
        if not cited_ids:
            cited_ids = sorted(set(re.findall(r"\[arxiv:([^\]]+)\]", answer)))
        return {"answer": answer, "cited_ids": cited_ids}


class CitationVerifier(_OpenRouterBackedComponent):
    """Verify cited claims against the retrieved passages."""

    SYSTEM_PROMPT = (
        "You are a citation verifier. Given a claim and a passage, decide whether the passage "
        "supports the claim. Answer only yes or no."
    )

    def _sentences_with_citation(self, answer: str, arxiv_id: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
        target = f"[arxiv:{arxiv_id}]"
        return [sentence for sentence in sentences if target in sentence]

    def _passages_for_id(self, evidence: list[dict[str, Any]], arxiv_id: str) -> str:
        passages = []
        for item in evidence:
            for passage in item.get("relevant_passages", []) or []:
                if passage.get("arxiv_id") == arxiv_id:
                    passages.append(passage.get("passage", ""))
        return "\n\n".join(passages).strip()

    def _yes_no(self, claim: str, passage: str) -> bool:
        prompt = f"Claim:\n{claim}\n\nPassage:\n{passage}\n\nAnswer only yes or no."
        response_text = self._complete(system=self.SYSTEM_PROMPT, user=prompt, max_tokens=16)
        return response_text.strip().lower().startswith("yes")

    def verify(self, answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
        cited_ids = sorted(set(re.findall(r"\[arxiv:([^\]]+)\]", answer)))
        verified_ids: list[str] = []
        unverified_ids: list[str] = []

        for arxiv_id in cited_ids:
            passages = self._passages_for_id(evidence, arxiv_id)
            claims = self._sentences_with_citation(answer, arxiv_id)
            if not passages or not claims:
                unverified_ids.append(arxiv_id)
                continue

            all_supported = True
            for claim in claims:
                stripped_claim = normalize_whitespace(re.sub(r"\[arxiv:[^\]]+\]", "", claim))
                if not stripped_claim or not self._yes_no(stripped_claim, passages):
                    all_supported = False
                    break

            if all_supported:
                verified_ids.append(arxiv_id)
            else:
                unverified_ids.append(arxiv_id)

        verified_answer = answer
        for arxiv_id in unverified_ids:
            verified_answer = verified_answer.replace(
                f"[arxiv:{arxiv_id}]",
                f"[UNVERIFIED: arxiv:{arxiv_id}]",
            )

        return {
            "verified_ids": verified_ids,
            "unverified_ids": unverified_ids,
            "verified_answer": verified_answer,
        }


class BaselineRAG(_OpenRouterBackedComponent):
    """Single-shot retrieval baseline for comparison."""

    SYSTEM_PROMPT = (
        "You are a research assistant. Answer the user's question using ONLY the provided "
        "retrieved chunks. Cite arXiv IDs inline using the form [arxiv:XXXX.XXXXX]. Return only "
        "JSON with this shape: {\"answer\": \"...\", \"cited_ids\": [\"...\"]}."
    )

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
    ) -> None:
        super().__init__(model=model)
        self.retriever = retriever or HybridRetriever()

    def _format_chunks(self, chunks: list[dict[str, Any]]) -> str:
        lines = []
        for index, chunk in enumerate(chunks, start=1):
            lines.append(f"{index}. arxiv:{chunk['arxiv_id']}")
            lines.append(chunk["text"])
            lines.append("")
        return "\n".join(lines).strip()

    def run(self, question: str) -> dict[str, Any]:
        start_tool_calls = self.tool_calls
        chunks = self.retriever.retrieve(question, top_k=10)
        prompt = (
            f"Question:\n{question}\n\n"
            f"Retrieved chunks:\n{self._format_chunks(chunks)}\n\n"
            "Return only JSON."
        )
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user=prompt,
            max_tokens=1200,
            response_schema=SYNTHESIZER_JSON_SCHEMA,
        )
        parsed = _safe_json_loads(response_text, expected_type="object")
        answer = normalize_whitespace(str(parsed.get("answer", ""))) if isinstance(parsed, dict) else ""
        cited_ids: list[str] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("cited_ids"), list):
            cited_ids = [
                normalize_whitespace(str(item))
                for item in parsed["cited_ids"]
                if normalize_whitespace(str(item))
            ]
        if not answer:
            answer = response_text.strip()
        if not cited_ids:
            cited_ids = sorted(set(re.findall(r"\[arxiv:([^\]]+)\]", answer)))
        return {
            "question": question,
            "answer": answer,
            "cited_ids": cited_ids,
            "unverified_ids": [],
            "rounds": 0,
            "tool_calls": self.tool_calls - start_tool_calls,
        }


class DeepResearchAgent:
    """End-to-end agent that plans, retrieves, reflects, synthesizes, and verifies."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        model: str = DEFAULT_OPENROUTER_MODEL,
        use_planner: bool = True,
        use_reflector: bool = True,
        use_hybrid: bool = True,
        use_reranker: bool = True,
        use_citation_verifier: bool = True,
    ) -> None:
        effective_retriever = retriever
        if effective_retriever is None:
            effective_retriever = HybridRetriever() if use_hybrid else DenseOnlyRetriever()

        self.use_planner = use_planner
        self.use_reflector = use_reflector
        self.use_reranker = use_reranker
        self.use_citation_verifier = use_citation_verifier

        self.planner = Planner(model=model)
        self.retriever_reader = RetrieverReader(
            retriever=effective_retriever,
            model=model,
            rerank=use_reranker,
        )
        self.reflector = Reflector(model=model)
        self.synthesizer = Synthesizer(model=model)
        self.citation_verifier = CitationVerifier(model=model)

    @property
    def tool_calls(self) -> int:
        total = self.retriever_reader.tool_calls + self.synthesizer.tool_calls
        if self.use_planner:
            total += self.planner.tool_calls
        if self.use_reflector:
            total += self.reflector.tool_calls
        if self.use_citation_verifier:
            total += self.citation_verifier.tool_calls
        return total

    def _follow_up_question(self, missing: str) -> str:
        missing = normalize_whitespace(missing)
        if not missing:
            return "What additional evidence is needed?"
        return missing if missing.endswith("?") else f"{missing}?"

    def run(self, question: str) -> dict[str, Any]:
        start_tool_calls = self.tool_calls
        self.reflector.reset()

        sub_questions = self.planner.decompose(question) if self.use_planner else [question]
        evidence: list[dict[str, Any]] = []
        for sub_question in sub_questions:
            evidence.append(self.retriever_reader.retrieve_and_read(sub_question))

        if self.use_reflector:
            sufficient, reason = self.reflector.is_sufficient(question, evidence)
            while not sufficient and self.reflector.rounds < self.reflector.max_rounds:
                missing = self.reflector.last_reflection.get("missing") or reason
                follow_up = self._follow_up_question(str(missing))
                evidence.append(self.retriever_reader.retrieve_and_read(follow_up))
                sufficient, reason = self.reflector.is_sufficient(question, evidence)
        else:
            self.reflector.rounds = 0

        synthesis = self.synthesizer.synthesize(question, evidence)
        if self.use_citation_verifier:
            verification = self.citation_verifier.verify(synthesis["answer"], evidence)
            final_answer = verification["verified_answer"]
            unverified_ids = verification["unverified_ids"]
        else:
            final_answer = synthesis["answer"]
            unverified_ids = []

        return {
            "question": question,
            "answer": final_answer,
            "cited_ids": synthesis["cited_ids"],
            "unverified_ids": unverified_ids,
            "rounds": self.reflector.rounds if self.use_reflector else 0,
            "tool_calls": self.tool_calls - start_tool_calls,
        }


AGENT_VARIANT_CONFIGS: dict[str, dict[str, Any]] = {
    "full": {
        "kind": "agent",
        "use_planner": True,
        "use_reflector": True,
        "use_hybrid": True,
        "use_reranker": True,
        "use_citation_verifier": True,
    },
    "baseline": {"kind": "baseline"},
    "no_planner": {
        "kind": "agent",
        "use_planner": False,
        "use_reflector": True,
        "use_hybrid": True,
        "use_reranker": True,
        "use_citation_verifier": True,
    },
    "no_reflector": {
        "kind": "agent",
        "use_planner": True,
        "use_reflector": False,
        "use_hybrid": True,
        "use_reranker": True,
        "use_citation_verifier": True,
    },
    "no_hybrid": {
        "kind": "agent",
        "use_planner": True,
        "use_reflector": True,
        "use_hybrid": False,
        "use_reranker": True,
        "use_citation_verifier": True,
    },
    "no_reranker": {
        "kind": "agent",
        "use_planner": True,
        "use_reflector": True,
        "use_hybrid": True,
        "use_reranker": False,
        "use_citation_verifier": True,
    },
    "no_citation_verifier": {
        "kind": "agent",
        "use_planner": True,
        "use_reflector": True,
        "use_hybrid": True,
        "use_reranker": True,
        "use_citation_verifier": False,
    },
}


def make_agent_variant(name: str, retriever: HybridRetriever | None = None, model: str = DEFAULT_OPENROUTER_MODEL):
    if name not in AGENT_VARIANT_CONFIGS:
        raise KeyError(f"Unknown agent variant: {name}")

    config = AGENT_VARIANT_CONFIGS[name]
    if config["kind"] == "baseline":
        effective_retriever = retriever or HybridRetriever()
        return BaselineRAG(retriever=effective_retriever, model=model)

    return DeepResearchAgent(
        retriever=retriever,
        model=model,
        use_planner=bool(config["use_planner"]),
        use_reflector=bool(config["use_reflector"]),
        use_hybrid=bool(config["use_hybrid"]),
        use_reranker=bool(config["use_reranker"]),
        use_citation_verifier=bool(config["use_citation_verifier"]),
    )


class LLMJudge(_OpenRouterBackedComponent):
    """Score answer quality with an OpenRouter-backed rubric."""

    SYSTEM_PROMPT = (
        "You are a strict evaluation judge for a research QA system. Score the answer on four "
        "axes from 0 to 5 inclusive: accuracy, faithfulness, coherence, and, if a reference "
        "answer is provided, answer_similarity. Output only JSON."
    )

    def score(self, question: str, answer: str, reference_answer: str | None = None) -> dict[str, Any]:
        prompt_parts = [
            f"Question:\n{question}",
            f"Answer:\n{answer}",
        ]
        if reference_answer is not None:
            prompt_parts.append(f"Reference answer:\n{reference_answer}")
        prompt_parts.append(
            "Return only JSON with integer scores 0-5. If no reference answer is provided, omit "
            "answer_similarity."
        )
        response_text = self._complete(
            system=self.SYSTEM_PROMPT,
            user="\n\n".join(prompt_parts),
            max_tokens=256,
            response_schema=judge_json_schema(reference_answer is not None),
        )
        parsed = _safe_json_loads(response_text, expected_type="object")

        def coerce_score(name: str) -> int:
            value = parsed.get(name, 0) if isinstance(parsed, dict) else 0
            try:
                return max(0, min(5, int(value)))
            except Exception:
                return 0

        scores = {
            "accuracy": coerce_score("accuracy"),
            "faithfulness": coerce_score("faithfulness"),
            "coherence": coerce_score("coherence"),
        }
        if reference_answer is not None:
            scores["answer_similarity"] = coerce_score("answer_similarity")
        return scores


class CitationMetrics:
    """Exact overlap citation metrics."""

    def score(self, predicted_ids: list[str], gold_ids: list[str]) -> dict[str, float]:
        predicted = set(predicted_ids)
        gold = set(gold_ids)
        overlap = predicted & gold

        precision = len(overlap) / len(predicted) if predicted else 0.0
        recall = len(overlap) / len(gold) if gold else 0.0
        f1 = 0.0 if precision == 0.0 and recall == 0.0 else (2 * precision * recall) / (precision + recall)

        return {
            "citation_precision": precision,
            "citation_recall": recall,
            "citation_f1": f1,
        }


def run_all() -> None:
    collect_arxiv_metadata()
    parse_metadata_and_pdfs()
    write_chunks()
    build_retrieval_index()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="arXiv corpus pipeline")
    parser.add_argument("--log-level", default="INFO", help="Python logging level")

    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser("collect", help="Collect arXiv metadata")
    collect_parser.add_argument("--output", type=Path, default=DEFAULT_METADATA_PATH)
    collect_parser.add_argument("--min-papers", type=int, default=400)
    collect_parser.add_argument("--max-papers", type=int, default=700)
    collect_parser.add_argument("--batch-size", type=int, default=200)

    parse_parser = subparsers.add_parser("parse", help="Download PDFs and extract text")
    parse_parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parse_parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parse_parser.add_argument("--parsed-dir", type=Path, default=DEFAULT_PARSED_DIR)

    chunk_parser = subparsers.add_parser("chunk", help="Chunk parsed papers")
    chunk_parser.add_argument("--parsed-dir", type=Path, default=DEFAULT_PARSED_DIR)
    chunk_parser.add_argument("--output", type=Path, default=DEFAULT_CHUNKS_PATH)

    index_parser = subparsers.add_parser("build-index", help="Build FAISS + BM25 indexes")
    index_parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    index_parser.add_argument("--faiss-index", type=Path, default=DEFAULT_FAISS_INDEX_PATH)
    index_parser.add_argument("--chunk-store", type=Path, default=DEFAULT_CHUNK_STORE_PATH)
    index_parser.add_argument("--bm25", type=Path, default=DEFAULT_BM25_PATH)
    index_parser.add_argument("--dense-model", default="BAAI/bge-small-en-v1.5")

    subparsers.add_parser("all", help="Run the full pipeline")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    if args.command == "collect":
        collect_arxiv_metadata(
            output_path=args.output,
            min_papers=args.min_papers,
            max_papers=args.max_papers,
            batch_size=args.batch_size,
        )
    elif args.command == "parse":
        parse_metadata_and_pdfs(
            metadata_path=args.metadata,
            pdf_dir=args.pdf_dir,
            parsed_dir=args.parsed_dir,
        )
    elif args.command == "chunk":
        write_chunks(parsed_dir=args.parsed_dir, output_path=args.output)
    elif args.command == "build-index":
        build_retrieval_index(
            chunks_path=args.chunks,
            faiss_index_path=args.faiss_index,
            chunk_store_path=args.chunk_store,
            bm25_path=args.bm25,
            dense_model_name=args.dense_model,
        )
    elif args.command == "all":
        run_all()
    else:  # pragma: no cover - argparse prevents this
        parser.error(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
