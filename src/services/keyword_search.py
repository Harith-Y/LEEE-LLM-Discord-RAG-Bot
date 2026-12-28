"""Read-only BM25 retrieval over the bot's existing Pinecone text chunks."""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from heapq import nlargest
import json
import logging
from math import log1p
import re
import time
from urllib.parse import quote

from llama_index.core.schema import TextNode

logger = logging.getLogger(__name__)
_STOP = set("a an the is are for of what how do i to in on can please and".split())


def _terms(text):
    return [t for t in re.findall(r"\w+", text.casefold()) if t not in _STOP]


# Pinecone fetch sends ids as GET query params; keep the URL well under server limits.
_MAX_ID_QUERY_CHARS = 4000
_FETCH_WORKERS = 8


def _id_batches(ids):
    batch, size = [], 0
    for vid in ids:
        cost = len(quote(str(vid), safe="")) + 5  # "&ids="
        if batch and size + cost > _MAX_ID_QUERY_CHARS:
            yield batch
            batch, size = [], 0
        batch.append(vid)
        size += cost
    if batch:
        yield batch


def _fetch_vectors(index, namespace):
    groups = [
        group
        for ids in index.list(namespace=namespace, limit=100) if ids
        for group in _id_batches(ids)
    ]
    requested = sum(map(len, groups))
    with ThreadPoolExecutor(max_workers=_FETCH_WORKERS) as pool:
        batches = list(pool.map(lambda g: index.fetch(ids=g, namespace=namespace), groups))
    vectors = [v for batch in batches for v in batch.vectors.values()]
    if len(vectors) < requested:
        logger.warning("Pinecone fetch returned %d of %d listed vectors", len(vectors), requested)
    return vectors


def _load(index, namespace):
    rows = []
    for vector in _fetch_vectors(index, namespace):
        meta = vector.metadata or {}
        text = meta.get("text")
        if not text and meta.get("_node_content"):
            try:
                text = json.loads(meta["_node_content"]).get("text")
            except (ValueError, TypeError, AttributeError):
                continue
        if isinstance(text, str) and text.strip():
            node = TextNode(text=text, metadata={"file_name": meta.get("file_name", "Unknown")})
            terms = _terms(text)
            if terms:
                rows.append((node, Counter(terms), len(terms)))
    if not rows:
        raise RuntimeError("No searchable Pinecone text in the bot namespace")
    logger.info("Loaded %d chunks for keyword search", len(rows))
    return rows


class KeywordSearch:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._expires = 0
        self._rows = []

    async def search(self, index, namespace, query, top_k, ttl):
        async with self._lock:
            if time.monotonic() >= self._expires:
                self._rows = await asyncio.to_thread(_load, index, namespace)
                self._expires = time.monotonic() + ttl
        return await asyncio.to_thread(self._rank, query, top_k)

    def _rank(self, query, top_k):
        rows = self._rows
        avg = sum(length for _, _, length in rows) / len(rows)
        weights = {}
        for term in set(_terms(query)):
            df = sum(term in counts for _, counts, _ in rows)
            if df:
                weights[term] = log1p((len(rows) - df + 0.5) / (df + 0.5))
        scored = []
        for node, counts, length in rows:
            # BM25 with k1=1.5 and b=0.75.
            norm = 1.5 * (0.25 + 0.75 * length / avg)
            score = sum(w * 2.5 * counts[t] / (counts[t] + norm) for t, w in weights.items())
            if score:
                scored.append((score, node))
        return [node for _, node in nlargest(top_k, scored, key=lambda pair: pair[0])]
