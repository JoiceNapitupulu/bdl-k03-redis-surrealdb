"""Hybrid GraphRAG engine: Redis 8 (Hot Serving Layer) + SurrealDB v4.1.0 (Persistent Graph + Vector Layer)."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import redis
import requests
from dotenv import load_dotenv

from chatbot.embedder import SemanticEmbedder
from chatbot.ingest import (
    CACHE_INDEX,
    CACHE_PREFIX,
    EMBEDDER_PATH,
    REDIS_HOST,
    REDIS_PORT,
    SURREAL_AUTH,
    SURREAL_HDR,
    SURREAL_URL,
)

load_dotenv()

RATE_LIMIT_MAX = 30          # requests per 60s window
RATE_LIMIT_WINDOW_SEC = 60
SESSION_TTL_SEC = 1800       # 30 minutes short-term memory TTL
SESSION_MAX_TURNS = 10
CACHE_TTL_SEC = 3600         # 1 hour semantic cache TTL
DEFAULT_SIM_THRESHOLD = 0.88


@dataclass
class AdvisorResponse:
    answer: str
    cache_hit: bool
    similarity: float | None
    matched_cached_query: str | None
    llm_mode: str
    total_ms: float
    redis_ms: float
    surreal_ms: float
    rate_remaining: int
    session_ttl_sec: int
    courses: list[dict[str, Any]] = field(default_factory=list)
    graph_paths: list[str] = field(default_factory=list)
    rate_limited: bool = False


class HybridGraphRAGAdvisor:
    def __init__(self):
        self.redis = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
        self.http = requests.Session()
        self.http.auth = SURREAL_AUTH
        self.http.headers.update(SURREAL_HDR)
        self._embedder: SemanticEmbedder | None = None

    @property
    def embedder(self) -> SemanticEmbedder:
        if self._embedder is None:
            if not EMBEDDER_PATH.exists():
                raise RuntimeError(
                    f"Embedder not found at {EMBEDDER_PATH}. Run `python -m chatbot.ingest` first."
                )
            self._embedder = SemanticEmbedder.load(EMBEDDER_PATH)
        return self._embedder

    def health(self) -> dict[str, Any]:
        redis_ok = False
        surreal_ok = False
        course_count = 0
        cache_count = 0
        try:
            redis_ok = bool(self.redis.ping())
            info = self.redis.execute_command("FT.INFO", CACHE_INDEX)
            if isinstance(info, dict):
                cache_count = int(info.get(b"num_docs") or info.get("num_docs") or 0)
            elif isinstance(info, list):
                for i in range(0, len(info), 2):
                    k = info[i].decode() if isinstance(info[i], bytes) else str(info[i])
                    if k == "num_docs":
                        cache_count = int(info[i + 1])
                        break
        except Exception:
            pass

        try:
            r = requests.get(f"{SURREAL_URL}/health", timeout=3)
            surreal_ok = r.status_code == 200
            if surreal_ok:
                out = self._surreal_sql("SELECT count() AS total FROM course GROUP ALL;")
                res = out[0].get("result") or []
                if res:
                    course_count = int(res[0].get("total", 0))
        except Exception:
            pass

        return {
            "redis_ok": redis_ok,
            "surreal_ok": surreal_ok,
            "courses_indexed": course_count,
            "cached_queries": cache_count,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        }

    def _surreal_sql(self, query: str) -> list[dict]:
        r = self.http.post(f"{SURREAL_URL}/sql", data=query.encode("utf-8"), timeout=30)
        r.raise_for_status()
        out = r.json()
        for stmt in out:
            if stmt.get("status") != "OK":
                raise RuntimeError(f"SurrealQL error: {stmt}")
        return out

    def check_rate_limit(self, session_id: str) -> tuple[bool, int]:
        key = f"chatrate:{session_id}"
        count = int(self.redis.incr(key))
        if count == 1:
            self.redis.expire(key, RATE_LIMIT_WINDOW_SEC)
        remaining = max(0, RATE_LIMIT_MAX - count)
        return count <= RATE_LIMIT_MAX, remaining

    def get_session_history(self, session_id: str) -> tuple[list[dict[str, str]], int]:
        key = f"chatsess:{session_id}"
        raw_items = self.redis.lrange(key, 0, SESSION_MAX_TURNS - 1)
        ttl = int(self.redis.ttl(key))
        turns = []
        for item in reversed(raw_items):
            try:
                turns.append(json.loads(item.decode("utf-8")))
            except Exception:
                pass
        return turns, max(0, ttl)

    def _append_session_memory(self, session_id: str, role: str, text: str) -> int:
        key = f"chatsess:{session_id}"
        payload = json.dumps({"role": role, "text": text}, ensure_ascii=False)
        pipe = self.redis.pipeline(transaction=False)
        pipe.lpush(key, payload)
        pipe.ltrim(key, 0, SESSION_MAX_TURNS - 1)
        pipe.expire(key, SESSION_TTL_SEC)
        pipe.execute()
        return SESSION_TTL_SEC

    def _check_semantic_cache(
        self, q_vec: np.ndarray, difficulty_filter: str, sim_threshold: float
    ) -> tuple[dict[str, Any] | None, float]:
        diff_tag = difficulty_filter if difficulty_filter != "All" else "All"
        filter_expr = f"@difficulty_filter:{{{diff_tag}}}"
        knn_query = f"({filter_expr})=>[KNN 1 @embedding $vec EF_RUNTIME 100 AS vector_score]"
        res = self.redis.execute_command(
            "FT.SEARCH", CACHE_INDEX,
            knn_query,
            "PARAMS", "2", "vec", q_vec.tobytes(),
            "RETURN", "4", "vector_score", "query_text", "answer", "courses_json",
            "SORTBY", "vector_score", "ASC",
            "DIALECT", "2",
        )
        doc_fields = self._parse_redis_top1(res)
        if not doc_fields:
            return None, 0.0

        dist = float(doc_fields.get("vector_score", 2.0))
        sim = max(0.0, min(1.0, 1.0 - dist))
        if sim >= sim_threshold:
            doc_fields["similarity"] = round(sim, 4)
            return doc_fields, round(sim, 4)
        return None, round(sim, 4)

    @staticmethod
    def _parse_redis_top1(res: Any) -> dict[str, str] | None:
        if isinstance(res, dict):
            items = res.get(b"results") or res.get("results") or []
            if not items:
                return None
            first = items[0]
            extra = first.get(b"extra_attributes") or first.get("extra_attributes") or first
            parsed: dict[str, str] = {}
            if isinstance(extra, dict):
                for k, v in extra.items():
                    ks = k.decode() if isinstance(k, bytes) else str(k)
                    if ks in ("id", "extra_attributes"):
                        continue
                    vs = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else str(v)
                    parsed[ks] = vs
                return parsed
        elif isinstance(res, (list, tuple)) and len(res) >= 3:
            fields_list = res[2]
            parsed = {}
            for i in range(0, len(fields_list), 2):
                ks = fields_list[i].decode() if isinstance(fields_list[i], bytes) else str(fields_list[i])
                vs = fields_list[i + 1].decode("utf-8", errors="ignore") if isinstance(fields_list[i + 1], bytes) else str(fields_list[i + 1])
                parsed[ks] = vs
            return parsed
        return None

    def _write_semantic_cache(
        self, query: str, q_vec: np.ndarray, difficulty_filter: str, answer: str, courses: list[dict[str, Any]]
    ) -> None:
        diff_tag = difficulty_filter if difficulty_filter != "All" else "All"
        key = f"{CACHE_PREFIX}{uuid.uuid4().hex[:12]}"
        pipe = self.redis.pipeline(transaction=False)
        pipe.hset(
            key,
            mapping={
                "difficulty_filter": diff_tag,
                "query_text": query,
                "answer": answer,
                "courses_json": json.dumps(courses, ensure_ascii=False),
                "embedding": q_vec.tobytes(),
            },
        )
        pipe.expire(key, CACHE_TTL_SEC)
        pipe.execute()

    def _surreal_graphrag(self, q_vec: np.ndarray, difficulty_filter: str) -> tuple[list[dict[str, Any]], list[str]]:
        qlit = json.dumps([round(float(x), 6) for x in q_vec])
        where_parts = []
        if difficulty_filter and difficulty_filter != "All":
            safe_diff = difficulty_filter.replace("'", "")
            where_parts.append(f"difficulty = '{safe_diff}'")
        where_parts.append(f"embedding <|5, 100|> {qlit}")
        where_clause = " AND ".join(where_parts)

        surql = (
            "SELECT "
            "  id, title, university, difficulty, rating, url, description, "
            "  vector::distance::knn() AS dist, "
            "  ->teaches->skill.name AS skills, "
            "  ->requires->course.title AS prerequisites, "
            "  <-requires<-course.title AS unlocks "
            "FROM course "
            f"WHERE {where_clause};"
        )
        rows = self._surreal_sql(surql)[0].get("result") or []

        courses: list[dict[str, Any]] = []
        graph_paths: list[str] = []
        for r in rows:
            dist = r.get("dist")
            sim = round(max(0.0, 1.0 - float(dist)), 4) if dist is not None else None
            skills = [s for s in (r.get("skills") or []) if s]
            prereqs = [p for p in (r.get("prerequisites") or []) if p]
            unlocks = [u for u in (r.get("unlocks") or []) if u]
            title = r.get("title", "")
            univ = r.get("university", "")
            courses.append({
                "id": str(r.get("id", "")),
                "title": title,
                "university": univ,
                "difficulty": r.get("difficulty", ""),
                "rating": r.get("rating", 4.5),
                "url": r.get("url", ""),
                "description": r.get("description", ""),
                "similarity": sim,
                "skills": skills,
                "prerequisites": prereqs,
                "unlocks": unlocks,
            })
            if skills:
                graph_paths.append(f"({univ})-[:offers]->({title})-[:teaches]->[{', '.join(skills[:4])}]")
            if prereqs:
                graph_paths.append(f"({title})-[:requires]->[{', '.join(prereqs)}]")
            if unlocks:
                graph_paths.append(f"({title})<-[:requires]-(Next: {', '.join(unlocks[:3])})")

        return courses, graph_paths

    def _synthesize_answer(
        self, query: str, courses: list[dict[str, Any]], session_history: list[dict[str, str]]
    ) -> tuple[str, str]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                ans = self._call_gemini(api_key, query, courses, session_history)
                return ans, "Gemini LLM (Grounded on SurrealDB GraphRAG)"
            except Exception as e:
                fallback = self._offline_synthesis(query, courses, session_history)
                return f"{fallback}\n\n*(Gemini API fallback used: {e})*", "Offline GraphRAG Synthesis"

        return self._offline_synthesis(query, courses, session_history), "Offline GraphRAG Synthesis (Zero-API Mode)"

    def _call_gemini(
        self, api_key: str, query: str, courses: list[dict[str, Any]], session_history: list[dict[str, str]]
    ) -> str:
        context_lines = []
        for idx, c in enumerate(courses, 1):
            context_lines.append(
                f"{idx}. {c['title']} ({c['university']} | {c['difficulty']} | Rating {c['rating']})\n"
                f"   Skills (Graph): {', '.join(c['skills']) or '-'}\n"
                f"   Prerequisites (Graph): {', '.join(c['prerequisites']) or 'None'}\n"
                f"   Next Courses (Graph): {', '.join(c['unlocks']) or 'None'}\n"
                f"   Summary: {c['description']}"
            )
        hist_text = "\n".join(f"{t['role']}: {t['text']}" for t in session_history[-4:])
        prompt = (
            "You are an Academic & Curriculum Advisor Chatbot powered by Redis + SurrealDB Hybrid GraphRAG.\n"
            "Answer the student's question concisely using ONLY the retrieved courses and graph relationships below. "
            "Highlight prerequisite order and next-step courses when relevant.\n\n"
            f"Recent Session Memory (Redis):\n{hist_text or '(new session)'}\n\n"
            f"Retrieved Knowledge Graph & Vector Context (SurrealDB):\n" + "\n".join(context_lines) + "\n\n"
            f"Student Question: {query}"
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        r = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=25,
        )
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    @staticmethod
    def _offline_synthesis(
        query: str, courses: list[dict[str, Any]], session_history: list[dict[str, str]]
    ) -> str:
        if not courses:
            return (
                "No matching courses were found in SurrealDB for that filter/query. "
                "Try widening the difficulty filter to **All** or phrasing the topic more broadly."
            )

        lines = [f"Based on **SurrealDB Hybrid GraphRAG** (HNSW vector retrieval + `RELATE` knowledge graph traversal) for *\"{query}\"*, here are the best-matching courses and recommended learning path:\n"]
        for i, c in enumerate(courses[:4], 1):
            skills_txt = ", ".join(c["skills"][:5]) if c["skills"] else "-"
            prereq_txt = ", ".join(c["prerequisites"]) if c["prerequisites"] else "None (entry-ready)"
            unlock_txt = ", ".join(c["unlocks"][:3]) if c["unlocks"] else "-"
            lines.append(
                f"**{i}. {c['title']}** — *{c['university']}* (`{c['difficulty']}`, ★ {c['rating']})\n"
                f"- **Skills taught:** {skills_txt}\n"
                f"- **Prerequisites:** {prereq_txt}\n"
                f"- **Unlocks next:** {unlock_txt}"
            )

        # Recommend step-by-step order (prerequisites first)
        all_prereqs = []
        for c in courses[:3]:
            for p in c["prerequisites"]:
                if p not in all_prereqs:
                    all_prereqs.append(p)
        if all_prereqs:
            lines.append(f"\n**Suggested Study Sequence:** Start with prerequisite(s) **{', '.join(all_prereqs[:3])}**, then advance to **{courses[0]['title']}**.")
        if session_history:
            lines.append(f"*(Session context active in Redis: {len(session_history)} recent message(s) loaded.)*")
        return "\n".join(lines)

    def _log_to_surreal(self, session_id: str, query: str, answer: str, cache_hit: bool, total_ms: float) -> None:
        payload = json.dumps(
            {
                "session_id": session_id,
                "query": query,
                "answer": answer[:1000],
                "cache_hit": cache_hit,
                "total_ms": round(total_ms, 2),
                "ts": int(time.time()),
            },
            ensure_ascii=False,
        )
        self._surreal_sql(f"CREATE chat_log CONTENT {payload};")

    def clear_cache(self) -> int:
        deleted = 0
        cursor = 0
        while True:
            cursor, keys = self.redis.scan(cursor=cursor, match=f"{CACHE_PREFIX}*", count=500)
            if keys:
                deleted += int(self.redis.delete(*keys))
            if cursor == 0:
                break
        return deleted

    def ask(
        self,
        query: str,
        session_id: str = "default",
        difficulty_filter: str = "All",
        sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    ) -> AdvisorResponse:
        t_start = time.perf_counter()

        # 1. Redis Rate Limiter
        t_r0 = time.perf_counter()
        allowed, remaining = self.check_rate_limit(session_id)
        if not allowed:
            return AdvisorResponse(
                answer="Rate limit exceeded (max 30 requests/minute). Protected by Redis token counter.",
                cache_hit=False,
                similarity=None,
                matched_cached_query=None,
                llm_mode="Rate Limiter",
                total_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                redis_ms=round((time.perf_counter() - t_r0) * 1000.0, 2),
                surreal_ms=0.0,
                rate_remaining=0,
                session_ttl_sec=0,
                rate_limited=True,
            )

        # 2. Redis Short-Term Session Memory + Query Vectorization + Semantic Cache Check
        session_history, _ = self.get_session_history(session_id)
        q_vec = self.embedder.encode(query)
        cached, best_sim = self._check_semantic_cache(q_vec, difficulty_filter, sim_threshold)
        redis_ms = (time.perf_counter() - t_r0) * 1000.0

        if cached is not None:
            ttl = self._append_session_memory(session_id, "user", query)
            self._append_session_memory(session_id, "assistant", cached["answer"])
            total_ms = (time.perf_counter() - t_start) * 1000.0
            try:
                cached_courses = json.loads(cached.get("courses_json", "[]"))
            except Exception:
                cached_courses = []
            self._log_to_surreal(session_id, query, cached["answer"], True, total_ms)
            return AdvisorResponse(
                answer=cached["answer"],
                cache_hit=True,
                similarity=cached["similarity"],
                matched_cached_query=cached.get("query_text"),
                llm_mode="Bypassed (Redis Semantic Cache HIT)",
                total_ms=round(total_ms, 2),
                redis_ms=round(redis_ms, 2),
                surreal_ms=0.0,
                rate_remaining=remaining,
                session_ttl_sec=ttl,
                courses=cached_courses,
                graph_paths=[],
            )

        # 3. CACHE MISS -> SurrealDB Hybrid GraphRAG (Vector + RELATE Traversal)
        t_s0 = time.perf_counter()
        courses, graph_paths = self._surreal_graphrag(q_vec, difficulty_filter)
        surreal_ms = (time.perf_counter() - t_s0) * 1000.0

        # 4. Synthesize Answer (Gemini if key set, else Offline Grounded Synthesis)
        answer, llm_mode = self._synthesize_answer(query, courses, session_history)

        # 5. Write-Back to Redis (Semantic Cache + Short-Term Session TTL) & SurrealDB (Long-Term Log)
        t_w0 = time.perf_counter()
        if courses:
            self._write_semantic_cache(query, q_vec, difficulty_filter, answer, courses)
        ttl = self._append_session_memory(session_id, "user", query)
        self._append_session_memory(session_id, "assistant", answer)
        redis_ms += (time.perf_counter() - t_w0) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        self._log_to_surreal(session_id, query, answer, False, total_ms)

        return AdvisorResponse(
            answer=answer,
            cache_hit=False,
            similarity=best_sim if best_sim > 0 else None,
            matched_cached_query=None,
            llm_mode=llm_mode,
            total_ms=round(total_ms, 2),
            redis_ms=round(redis_ms, 2),
            surreal_ms=round(surreal_ms, 2),
            rate_remaining=remaining,
            session_ttl_sec=ttl,
            courses=courses,
            graph_paths=graph_paths,
        )
