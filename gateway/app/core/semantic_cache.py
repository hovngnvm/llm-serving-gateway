"""
Semantic prompt cache backed by Redis Stack HNSW search and an in-memory fallback.
"""

import re
import json
import math
import zlib
import hashlib
import time
import struct
import asyncio
from typing import Any
import redis.asyncio as aioredis
from redis.commands.search.field import VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

from gateway.app.config import settings
from gateway.app.utils.logger import get_logger

logger = get_logger(__name__)

MAX_MEMORY_CACHE_ENTRIES = 1000
REDIS_CONNECT_COOLDOWN_SECONDS = 10.0
VECTOR_DIMENSION = 128
STOPWORDS = {"là", "của", "và", "các", "có", "cho", "với", "được", "trong", "để", "thì", "mà", "ở", "tại", "về", "những", "này", "bởi"}
INDEX_NAME = "idx:semcache"
PLACEHOLDER_REGEX = re.compile(r"<[A-Z0-9_]+>")
NEGATION_REGEX = re.compile(
    r"(?i)(?<!\w)(?:không|khong|chưa|chẳng|đừng|hủy|huỷ|huy|từ\s+chối|tu\s+choi|cấm|not|no|never|don't|cancel|reject|stop)(?!\w)"
)
NUMBER_REGEX = re.compile(r"\d+(?:[.,]\d+)*")


class SemanticPromptCache:
    def __init__(self) -> None:
        self.threshold = settings.semantic_cache_threshold
        self.ttl = settings.semantic_cache_ttl_seconds
        self.redis_client: Any = None
        self._last_redis_fail_time: float = -REDIS_CONNECT_COOLDOWN_SECONDS
        self._index_initialized = False
        self.hit_count = 0
        self.miss_count = 0
        self._memory_cache: dict[str, dict[str, Any]] = {}

    def _reset_redis_state(self) -> None:
        """Reset Redis client and index state after connection or command failures."""
        self.redis_client = None
        self._index_initialized = False
        self._last_redis_fail_time = time.monotonic()

    def _extract_semantic_guards(self, text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Extract negation words and literal numeric amounts so opposing or differing amounts do not collide."""
        stripped = PLACEHOLDER_REGEX.sub(" ", text)
        negations = tuple(
            sorted(re.sub(r"\s+", " ", m.group(0).lower()) for m in NEGATION_REGEX.finditer(stripped))
        )
        numbers = tuple(re.sub(r"[.,]", "", m.group(0)) for m in NUMBER_REGEX.finditer(stripped))
        return negations, numbers

    async def get_client(self) -> Any:
        now = time.monotonic()
        if self.redis_client is None:
            if now - self._last_redis_fail_time < REDIS_CONNECT_COOLDOWN_SECONDS:
                return None
            try:
                resolved_host = "127.0.0.1" if settings.redis_host == "localhost" else settings.redis_host
                client = aioredis.Redis(
                    host=resolved_host,
                    port=settings.redis_port,
                    password=settings.redis_password,
                    decode_responses=False,
                    socket_connect_timeout=0.5,
                    socket_timeout=0.5,
                )
                await asyncio.wait_for(client.ping(), timeout=0.5)
                self.redis_client = client
                await self._ensure_index(client)
            except Exception as e:
                self._last_redis_fail_time = now
                logger.debug(f"Redis cache not reachable ({e}). Using in-memory vector cache.")
                return None
        return self.redis_client

    async def _ensure_index(self, client: Any) -> None:
        """Create the RediSearch HNSW vector index if it does not exist."""
        if self._index_initialized:
            return
        try:
            await client.ft(INDEX_NAME).info()
            self._index_initialized = True
        except Exception:
            try:
                schema = (
                    VectorField(
                        "vector",
                        "HNSW",
                        {
                            "TYPE": "FLOAT32",
                            "DIM": VECTOR_DIMENSION,
                            "DISTANCE_METRIC": "COSINE",
                        },
                    ),
                )
                await client.ft(INDEX_NAME).create_index(
                    schema,
                    definition=IndexDefinition(prefix=["semcache:"], index_type=IndexType.HASH),
                )
                self._index_initialized = True
                logger.info(f"RediSearch HNSW vector index '{INDEX_NAME}' initialized successfully.")
            except Exception as create_err:
                logger.debug(f"Index creation notice: {create_err}")

    def _simple_text_vector(self, text: str, dim: int = VECTOR_DIMENSION) -> list[float]:
        """Build a normalized unigram and bigram hash vector for a prompt."""
        vec = [0.0] * dim
        clean_text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
        words = clean_text.strip().split()
        if not words:
            return vec

        for word in words:
            weight = 0.4 if word in STOPWORDS else 1.0
            idx = zlib.crc32(word.encode("utf-8")) % dim
            vec[idx] += weight

        for i in range(len(words) - 1):
            bg = f"{words[i]}_{words[i+1]}"
            weight = 0.2 if (words[i] in STOPWORDS and words[i+1] in STOPWORDS) else 0.4
            idx = zlib.crc32(bg.encode("utf-8")) % dim
            vec[idx] += weight

        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def _cosine_similarity(self, vec_a: list[float], vec_b: list[float]) -> float:
        """Return the cosine similarity between two normalized vectors."""
        if len(vec_a) != len(vec_b) or not vec_a:
            return 0.0
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        return max(0.0, min(1.0, dot_product))

    def _set_memory(
        self,
        cache_key: str,
        vector: list[float],
        payload: dict[str, Any],
        scope_key: str = "",
        negations: tuple[str, ...] = (),
        numbers: tuple[str, ...] = (),
    ) -> None:
        """Store a prompt vector and payload in the in-memory cache, evicting the oldest entry if full."""
        if len(self._memory_cache) >= MAX_MEMORY_CACHE_ENTRIES:
            oldest_key = next(iter(self._memory_cache))
            del self._memory_cache[oldest_key]
        self._memory_cache[cache_key] = {
            "vector": vector,
            "payload": payload,
            "expires_at": time.monotonic() + self.ttl,
            "scope_key": scope_key,
            "negations": negations,
            "numbers": numbers,
        }

    @staticmethod
    def _cache_key(prompt: str, scope_key: str) -> str:
        prompt_hash = hashlib.sha256(f"{scope_key}::{prompt.strip().lower()}".encode("utf-8")).hexdigest()[:16]
        return f"semcache:{prompt_hash}"

    @staticmethod
    def _decode_str(value: Any, default: str = "") -> str:
        text = value.decode("utf-8", errors="ignore") if isinstance(value, bytes) else ("" if value is None else str(value))
        return text or default

    async def get(self, prompt: str, scope_key: str = "") -> dict[str, Any] | None:
        """Look up a cached response for a prompt within the similarity threshold and matching scope/guards."""
        now = time.monotonic()
        query_vec = self._simple_text_vector(prompt)
        negations, numbers = self._extract_semantic_guards(prompt)
        cache_key = self._cache_key(prompt, scope_key)

        # 1. L1 Memory exact hit
        if cache_key in self._memory_cache:
            item = self._memory_cache[cache_key]
            if now < item.get("expires_at", 0.0):
                self.hit_count += 1
                logger.info("L1 In-Memory Semantic Cache Exact Hit! (sub-1ms)")
                return dict(item["payload"])
            del self._memory_cache[cache_key]

        # 2. Redis Stack Native HNSW Vector Search
        try:
            client = await self.get_client()
            if client:
                query_bytes = struct.pack(f"<{len(query_vec)}f", *query_vec)
                q = (
                    Query("*=>[KNN 5 @vector $vec AS score]")
                    .sort_by("score")
                    .return_fields("score", "payload", "scope_key", "guards")
                    .dialect(2)
                )
                res = await client.ft(INDEX_NAME).search(q, query_params={"vec": query_bytes})
                expected_guards = {"negations": list(negations), "numbers": list(numbers)}
                if res and res.docs:
                    for doc in res.docs:
                        sim = 1.0 - float(doc.score)
                        if sim < self.threshold:
                            break
                        doc_scope = self._decode_str(getattr(doc, "scope_key", None))
                        guards_str = self._decode_str(getattr(doc, "guards", None), "{}")
                        try:
                            doc_guards = json.loads(guards_str)
                        except Exception:
                            doc_guards = {}
                        if doc_scope == scope_key and doc_guards == expected_guards:
                            payload_data = json.loads(doc.payload)
                            self._set_memory(
                                cache_key,
                                query_vec,
                                payload_data,
                                scope_key=scope_key,
                                negations=negations,
                                numbers=numbers,
                            )
                            self.hit_count += 1
                            logger.info(f"RediSearch HNSW Vector Cache Hit! Cosine Sim: {sim:.4f}")
                            return payload_data
        except Exception as e:
            logger.debug(f"RediSearch vector query notice: {e}")
            self._reset_redis_state()

        # 3. L1 Memory Cosine Similarity Fallback
        expired_keys = [k for k, v in self._memory_cache.items() if now >= v.get("expires_at", 0.0)]
        for k in expired_keys:
            del self._memory_cache[k]

        best_sim = 0.0
        best_payload = None
        for item in self._memory_cache.values():
            if item.get("scope_key", "") != scope_key:
                continue
            if item.get("negations", ()) != negations or item.get("numbers", ()) != numbers:
                continue
            sim = self._cosine_similarity(query_vec, item.get("vector", []))
            if sim > best_sim:
                best_sim = sim
                best_payload = item.get("payload")

        if best_sim >= self.threshold and best_payload:
            self.hit_count += 1
            logger.info(f"In-Memory Semantic Cache Hit! Cosine Sim: {best_sim:.4f}")
            return dict(best_payload)

        self.miss_count += 1
        return None

    async def set(self, prompt: str, payload: dict[str, Any], scope_key: str = "") -> bool:
        """Save a scoped prompt vector, semantic guards, and response payload to memory and Redis."""
        vector = self._simple_text_vector(prompt)
        negations, numbers = self._extract_semantic_guards(prompt)
        cache_key = self._cache_key(prompt, scope_key)

        self._set_memory(
            cache_key,
            vector,
            payload,
            scope_key=scope_key,
            negations=negations,
            numbers=numbers,
        )

        try:
            client = await self.get_client()
            if client:
                vec_bytes = struct.pack(f"<{len(vector)}f", *vector)
                mapping = {
                    "vector": vec_bytes,
                    "payload": json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    "scope_key": scope_key.encode("utf-8"),
                    "guards": json.dumps(
                        {"negations": list(negations), "numbers": list(numbers)},
                        ensure_ascii=False,
                    ).encode("utf-8"),
                }
                await client.hset(cache_key, mapping=mapping)
                await client.expire(cache_key, self.ttl)
                logger.info(f"Stored response in Redis HNSW Semantic Cache: {cache_key}")
                return True
        except Exception as e:
            logger.debug(f"Redis set error: {e}")
            self._reset_redis_state()

        return True


semantic_cache = SemanticPromptCache()
