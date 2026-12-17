"""Dataset loader supporting Kaggle Coursera CSV with a 60-course realistic fallback catalog."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
import pandas as pd

CHATBOT_DIR = Path(__file__).resolve().parent
DATA_DIR = CHATBOT_DIR / "data"

DIFFICULTY_MAP = {
    "beginner": "Beginner",
    "intermediate": "Intermediate",
    "advanced": "Advanced",
    "mixed": "Mixed",
    "conversant": "Intermediate",
}


def _slug_id(prefix: str, text: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return f"{prefix}_{clean[:48]}" if clean else f"{prefix}_item"


def _parse_rating(raw: Any) -> float:
    try:
        val = float(str(raw).strip())
        if 0.0 <= val <= 5.0:
            return round(val, 2)
    except (ValueError, TypeError):
        pass
    return 4.5


def _parse_skills(raw: Any) -> list[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    text = str(raw).strip()
    if not text:
        return []
    # Kaggle Coursera CSV uses comma-separated or double-space-separated skills
    if "," in text:
        parts = [p.strip() for p in text.split(",")]
    elif "|" in text:
        parts = [p.strip() for p in text.split("|")]
    elif "  " in text:
        parts = [p.strip() for p in re.split(r"\s{2,}", text)]
    else:
        parts = [text]
    seen, out = set(), []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" .;-")
        if p and len(p) <= 60 and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return out[:10]


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def find_kaggle_csv() -> Path | None:
    if not DATA_DIR.exists():
        return None
    for name in ("coursera.csv", "Coursera.csv", "coursera_courses.csv"):
        p = DATA_DIR / name
        if p.exists():
            return p
    csvs = sorted(DATA_DIR.glob("*.csv"))
    return csvs[0] if csvs else None


def load_kaggle_coursera(csv_path: Path, max_rows: int = 1500) -> list[dict[str, Any]]:
    df = pd.read_csv(csv_path).head(max_rows)
    col_title = _pick_col(df, ["Course Name", "course_title", "title", "name"])
    col_univ = _pick_col(df, ["University", "course_organization", "organization", "institution"])
    col_diff = _pick_col(df, ["Difficulty Level", "course_difficulty", "difficulty", "level"])
    col_rate = _pick_col(df, ["Course Rating", "course_rating", "rating"])
    col_url = _pick_col(df, ["Course URL", "course_url", "url"])
    col_desc = _pick_col(df, ["Course Description", "course_description", "description", "summary"])
    col_skills = _pick_col(df, ["Skills", "skills", "tags"])

    if not col_title:
        raise ValueError(f"Column 'Course Name' or 'title' not found in {csv_path}")

    courses: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, row in df.iterrows():
        title = str(row[col_title]).strip() if pd.notna(row[col_title]) else ""
        if not title:
            continue
        cid = f"c_{idx:04d}"
        if cid in seen_ids:
            continue
        seen_ids.add(cid)

        univ = str(row[col_univ]).strip() if col_univ and pd.notna(row[col_univ]) else "Partner University"
        raw_diff = str(row[col_diff]).strip().lower() if col_diff and pd.notna(row[col_diff]) else "beginner"
        diff = DIFFICULTY_MAP.get(raw_diff, raw_diff.title() if raw_diff else "Mixed")
        rating = _parse_rating(row[col_rate]) if col_rate else 4.5
        url = str(row[col_url]).strip() if col_url and pd.notna(row[col_url]) else "https://www.coursera.org/"
        desc = str(row[col_desc]).strip() if col_desc and pd.notna(row[col_desc]) else title
        skills = _parse_skills(row[col_skills]) if col_skills else []
        if not skills:
            skills = [diff, "Computer Science"]

        courses.append({
            "id": cid,
            "title": title,
            "university": univ,
            "difficulty": diff,
            "rating": rating,
            "url": url,
            "description": desc,
            "skills": skills,
            "prerequisites": [],
        })

    # Infer lightweight skill-based progression edges for Intermediate/Advanced Kaggle courses
    beginner_by_skill: dict[str, str] = {}
    for c in courses:
        if c["difficulty"] == "Beginner":
            for sk in c["skills"]:
                beginner_by_skill.setdefault(sk.lower(), c["id"])
    for c in courses:
        if c["difficulty"] in ("Intermediate", "Advanced"):
            prereqs = []
            for sk in c["skills"]:
                bid = beginner_by_skill.get(sk.lower())
                if bid and bid != c["id"] and bid not in prereqs:
                    prereqs.append(bid)
                if len(prereqs) >= 2:
                    break
            c["prerequisites"] = prereqs

    return courses


def _build_fallback_courses() -> list[dict[str, Any]]:
    """60 realistic academic & tech courses modeled on Coursera curriculum catalogs."""
    specs = [
        # Python & Programming Foundations
        ("py_basics", "Python for Everybody: Programming Foundations", "University of Michigan", "Beginner", 4.8,
         ["Python", "Programming Logic", "Data Structures", "Loops"], [],
         "Learn core Python programming syntax, variables, conditionals, loops, functions, and basic file handling for beginners."),
        ("py_ds", "Python Data Structures and Algorithms", "University of Michigan", "Intermediate", 4.8,
         ["Python", "Data Structures", "Algorithms", "Hash Tables"], ["py_basics"],
         "Master lists, dictionaries, tuples, trees, graphs, sorting, and algorithmic complexity in Python."),
        ("oop_java", "Object-Oriented Programming in Java", "Duke University", "Beginner", 4.7,
         ["Java", "Object-Oriented Programming", "Software Design"], [],
         "Understand classes, inheritance, polymorphism, encapsulation, and clean object-oriented design patterns using Java."),
        ("git_workflow", "Version Control with Git and Collaborative Workflows", "Meta", "Beginner", 4.7,
         ["Git", "GitHub", "Branching", "Pull Requests"], [],
         "Practice Git commits, branching strategies, pull requests, merge conflict resolution, and team repository governance."),
        ("linux_shell", "Linux Command Line and Bash Scripting Essentials", "IBM", "Beginner", 4.6,
         ["Linux", "Bash", "Shell Scripting", "DevOps"], [],
         "Navigate Unix filesystems, manage permissions, automate tasks with shell scripts, and inspect system processes."),

        # Databases & NoSQL Track
        ("sql_intro", "Databases and SQL for Data Science", "IBM", "Beginner", 4.7,
         ["SQL", "Relational Databases", "PostgreSQL", "Query Optimization"], [],
         "Write SELECT, JOIN, GROUP BY, and aggregation queries in relational databases and integrate SQL with Python."),
        ("db_design", "Relational Database Design and Normalization", "University of Colorado", "Intermediate", 4.6,
         ["Database Design", "ER Modeling", "Normalization", "SQL"], ["sql_intro"],
         "Design normalized relational schemas, primary/foreign keys, B-tree indexes, and ACID transaction guarantees."),
        ("adv_nosql", "Advanced NoSQL Architectures: Key-Value, Document, and Graph", "Institut Teknologi Del", "Intermediate", 4.9,
         ["NoSQL", "Redis", "SurrealDB", "Data Modeling", "CAP Theorem"], ["sql_intro", "db_design"],
         "Compare key-value, document, wide-column, graph, and multi-model NoSQL engines including CAP trade-offs and sharding."),
        ("redis_perf", "In-Memory Data Systems and Semantic Caching with Redis 8", "Redis University", "Intermediate", 4.8,
         ["Redis", "In-Memory Caching", "Semantic Cache", "HNSW", "Python"], ["py_basics", "adv_nosql"],
         "Build sub-millisecond feature stores, TTL session memory, rate limiters, and HNSW vector caches using Redis Query Engine."),
        ("surreal_mm", "Multi-Model Databases and GraphRAG with SurrealDB", "SurrealDB Academy", "Intermediate", 4.8,
         ["SurrealDB", "SurrealQL", "Knowledge Graph", "Vector Search", "SurrealKV"], ["sql_intro", "adv_nosql"],
         "Model documents, RELATE graph edges, and persistent HNSW vector indexes inside a unified SurrealDB database."),
        ("graph_db", "Knowledge Graphs and Graph Traversal Algorithms", "Neo4j & Stanford Online", "Intermediate", 4.7,
         ["Knowledge Graph", "Graph Databases", "Graph Algorithms", "Cypher"], ["py_ds", "adv_nosql"],
         "Represent entities and multi-hop relationships as property graphs and execute PageRank, shortest path, and community queries."),
        ("dist_sys", "Distributed Systems, Replication, and Consensus", "MIT OpenCourseWare", "Advanced", 4.9,
         ["Distributed Systems", "CAP Theorem", "Replication", "Sharding", "Raft"], ["db_design", "adv_nosql"],
         "Deep dive into partition tolerance, leader election, Raft/Paxos consensus, LSM-tree storage, and eventual consistency."),

        # Data Science & Analytics
        ("pandas_da", "Data Analysis and Wrangling with Python and Pandas", "IBM", "Beginner", 4.7,
         ["Python", "Pandas", "NumPy", "Data Cleaning"], ["py_basics"],
         "Clean, transform, aggregate, and merge tabular datasets using NumPy and Pandas DataFrames."),
        ("stats_ds", "Applied Statistics and Probability for Data Science", "Johns Hopkins University", "Beginner", 4.6,
         ["Statistics", "Probability", "Hypothesis Testing", "Confidence Intervals"], [],
         "Master descriptive statistics, probability distributions, standard deviation, p-values, and experiment evaluation."),
        ("dataviz_mpl", "Data Visualization and Scientific Plotting in Python", "University of Michigan", "Beginner", 4.6,
         ["Data Visualization", "Matplotlib", "Python", "Chart Design"], ["pandas_da"],
         "Design publication-ready charts, error bars, log-scale comparisons, and visual storytelling with Matplotlib."),
        ("bi_sql", "Analytical SQL and Data Warehousing", "Duke University", "Intermediate", 4.7,
         ["SQL", "Data Warehousing", "OLAP", "Window Functions"], ["sql_intro"],
         "Build analytical pipelines using window functions, CTEs, star schemas, and columnar storage formats."),

        # Machine Learning & Feature Engineering
        ("ml_sup", "Supervised Machine Learning: Regression and Classification", "DeepLearning.AI & Stanford", "Beginner", 4.9,
         ["Machine Learning", "Python", "Scikit-Learn", "Linear Regression", "Classification"], ["py_basics", "stats_ds"],
         "Train linear regression, logistic regression, decision trees, and regularized classifiers using Python and scikit-learn."),
        ("ml_unsup", "Unsupervised Learning, Clustering, and Recommenders", "DeepLearning.AI & Stanford", "Intermediate", 4.8,
         ["Machine Learning", "Clustering", "Recommender Systems", "Dimensionality Reduction"], ["ml_sup"],
         "Implement K-means clustering, PCA, SVD dimensionality reduction, anomaly detection, and collaborative filtering."),
        ("feat_eng", "Feature Engineering and Real-Time Feature Stores", "DeepLearning.AI", "Intermediate", 4.7,
         ["Feature Engineering", "Feature Store", "Redis", "MLOps", "Real-Time Inference"], ["ml_sup", "redis_perf"],
         "Construct offline training features and low-latency online feature stores for sub-10ms real-time model inference."),
        ("mlops_prod", "Machine Learning Engineering for Production (MLOps)", "DeepLearning.AI", "Advanced", 4.8,
         ["MLOps", "Model Serving", "Monitoring", "Data Drift", "Docker"], ["ml_sup", "feat_eng"],
         "Deploy, monitor, and maintain production ML pipelines covering CI/CD, feature drift detection, and latency SLAs."),

        # Deep Learning, NLP, RAG & Agentic AI
        ("dl_nn", "Neural Networks and Deep Learning Foundations", "DeepLearning.AI", "Intermediate", 4.9,
         ["Deep Learning", "Neural Networks", "Backpropagation", "Python"], ["ml_sup"],
         "Understand forward/backward propagation, activation functions, gradient descent, and deep neural network architectures."),
        ("nlp_vec", "Natural Language Processing with Embeddings and Transformers", "DeepLearning.AI", "Intermediate", 4.8,
         ["NLP", "Word Embeddings", "Transformers", "Cosine Similarity"], ["dl_nn", "py_ds"],
         "Represent text as dense vector embeddings, compute cosine similarity, and fine-tune transformer encoders."),
        ("vec_db", "Vector Databases, HNSW Indexing, and Similarity Search", "DeepLearning.AI", "Intermediate", 4.8,
         ["Vector Search", "HNSW", "Embeddings", "Cosine Similarity", "Recall"], ["nlp_vec", "adv_nosql"],
         "Compare exact brute-force search against HNSW graph indexing, tune M/EF_CONSTRUCTION/EF_RUNTIME, and measure Recall@k."),
        ("rag_sys", "Building Production Retrieval-Augmented Generation (RAG)", "DeepLearning.AI", "Intermediate", 4.9,
         ["RAG", "LLM", "Vector Search", "Prompt Engineering", "Python"], ["nlp_vec", "vec_db"],
         "Design document chunking, dense retrieval, metadata filtering, and grounded LLM generation pipelines to cut hallucinations."),
        ("graphrag", "Hybrid GraphRAG and Knowledge-Grounded AI Agents", "DeepLearning.AI & SurrealDB", "Advanced", 4.9,
         ["GraphRAG", "Knowledge Graph", "SurrealDB", "Redis", "AI Agents"], ["rag_sys", "surreal_mm", "graph_db"],
         "Combine HNSW vector search with multi-hop knowledge graph traversal and Redis semantic caching for enterprise chatbots."),
        ("llm_eval", "Evaluating and Benchmarking Large Language Model Systems", "Stanford Online", "Advanced", 4.8,
         ["LLM Evaluation", "Benchmarking", "RAG", "Latency", "Recall"], ["rag_sys", "stats_ds"],
         "Measure retrieval recall, tail latency (p95/p99), groundedness, and cost-latency trade-offs in LLM serving systems."),
        ("agent_mem", "AI Agent Memory, Tool Calling, and Orchestration", "DeepLearning.AI", "Advanced", 4.8,
         ["AI Agents", "Agent Memory", "Redis", "SurrealDB", "Tool Calling"], ["rag_sys", "redis_perf"],
         "Architect short-term TTL session buffers in Redis alongside persistent long-term episodic memory in multi-model stores."),

        # Backend, Containers, Cloud & Web
        ("docker_app", "Containerization with Docker and Docker Compose", "IBM", "Beginner", 4.7,
         ["Docker", "Docker Compose", "Containers", "DevOps"], ["linux_shell"],
         "Package services in Docker containers, isolate workloads via Compose profiles, and enforce CPU and memory resource limits."),
        ("fastapi_be", "Building High-Performance REST and WebSocket APIs", "University of Michigan", "Intermediate", 4.7,
         ["Python", "REST API", "WebSocket", "Backend", "HTTP"], ["py_basics", "sql_intro"],
         "Develop asynchronous backend APIs, contrast stateless HTTP overhead with persistent WebSockets, and manage connection pools."),
        ("streamlit_ui", "Interactive Data and AI Web Apps with Streamlit", "Snowflake", "Beginner", 4.7,
         ["Streamlit", "Python", "UI Prototyping", "Chat UI"], ["py_basics", "pandas_da"],
         "Build interactive dashboards and conversational AI interfaces rapidly in pure Python with Streamlit."),
        ("cloud_arch", "Cloud-Native Microservices and Polyglot Persistence", "Google Cloud", "Advanced", 4.8,
         ["Cloud Architecture", "Microservices", "Polyglot Persistence", "Kubernetes"], ["docker_app", "adv_nosql", "fastapi_be"],
         "Design resilient microservice backends combining specialized databases for caching, transactional state, and analytics."),
        ("sys_perf", "Systems Performance Benchmarking and Profiling", "ETH Zurich", "Advanced", 4.8,
         ["Benchmarking", "Latency Analysis", "Profiling", "Docker"], ["docker_app", "stats_ds"],
         "Design reproducible controlled experiments, avoid warm-up bias, and analyze p95/p99 tail latency distributions."),

        # Cybersecurity, Math & Software Engineering
        ("sec_web", "Web Application Security and API Rate Limiting", "University of Maryland", "Intermediate", 4.7,
         ["Cybersecurity", "Rate Limiting", "Authentication", "Redis"], ["fastapi_be"],
         "Protect APIs against abuse using token-bucket rate limiting in Redis, input validation, and secure credential handling."),
        ("lin_alg", "Linear Algebra for Machine Learning and Embeddings", "Imperial College London", "Beginner", 4.8,
         ["Linear Algebra", "Vectors", "Dot Product", "Normalization"], [],
         "Build intuition for vector spaces, dot products, L2 norms, cosine similarity, and matrix decompositions like SVD."),
        ("calc_opt", "Calculus and Optimization for Neural Networks", "Imperial College London", "Intermediate", 4.7,
         ["Calculus", "Optimization", "Gradient Descent"], ["lin_alg"],
         "Understand gradients, Jacobians, and stochastic optimization techniques powering modern deep learning."),
        ("se_clean", "Software Architecture and Clean Code Practices", "University of Alberta", "Intermediate", 4.7,
         ["Software Engineering", "Design Patterns", "Testing", "Python"], ["py_ds", "git_workflow"],
         "Apply modular decomposition, automated testing, and maintainable code structure for collaborative engineering teams."),
        ("acad_write", "Scientific Writing and Reproducible Research Methods", "Stanford Online", "Beginner", 4.8,
         ["Academic Writing", "Literature Review", "APA Citations", "Reproducibility"], [],
         "Write structured IMRaD research papers, synthesize peer-reviewed literature critically, and publish reproducible artifacts."),

        # Applied Domains (Curriculum / Recommender / Search)
        ("search_ir", "Information Retrieval and Semantic Search Engines", "University of Illinois", "Intermediate", 4.7,
         ["Information Retrieval", "Inverted Index", "BM25", "Hybrid Search"], ["py_ds", "nlp_vec"],
         "Combine lexical inverted indexes with dense vector similarity for hybrid search and ranking."),
        ("rec_sys", "Knowledge-Aware Recommender Systems", "University of Minnesota", "Intermediate", 4.7,
         ["Recommender Systems", "Knowledge Graph", "Cosine Similarity", "Python"], ["ml_unsup", "graph_db"],
         "Build personalized course and content recommenders combining user history, vector similarity, and knowledge graphs."),
        ("prompt_eng", "Prompt Engineering and Grounded LLM Applications", "Vanderbilt University", "Beginner", 4.8,
         ["Prompt Engineering", "LLM", "Generative AI"], [],
         "Craft structured system prompts, few-shot templates, and grounded context injection patterns for reliable LLM outputs."),

        # Additional breadth to reach 60 courses
        ("py_async", "Asynchronous Python Programming and Concurrency", "University of Michigan", "Intermediate", 4.6,
         ["Python", "Asyncio", "Concurrency", "Networking"], ["py_ds"],
         "Write concurrent I/O applications using asyncio, connection pooling, and non-blocking network clients."),
        ("ts_web", "Full-Stack TypeScript and Modern Web Interfaces", "Meta", "Intermediate", 4.7,
         ["TypeScript", "React", "Web Development", "APIs"], ["fastapi_be"],
         "Build responsive frontends with TypeScript and connect to REST/WebSocket AI microservices."),
        ("data_eng", "Data Engineering Pipelines and ETL Automation", "DeepLearning.AI", "Intermediate", 4.8,
         ["Data Engineering", "ETL", "SQL", "Python", "JSON"], ["py_basics", "sql_intro"],
         "Ingest JSONL streams, validate schemas, and orchestrate reliable batch and streaming data pipelines."),
        ("mongo_doc", "Document Databases and Semi-Structured Modeling", "MongoDB University", "Beginner", 4.6,
         ["Document Database", "JSON", "Aggregation", "Indexing"], ["sql_intro"],
         "Model nested JSON documents, secondary indexes, and aggregation pipelines for semi-structured data."),
        ("ts_db", "Time-Series Data Storage and Telemetry Monitoring", "InfluxData Academy", "Intermediate", 4.5,
         ["Time Series", "Monitoring", "Observability", "Streams"], ["linux_shell", "sql_intro"],
         "Store high-frequency operational metrics, prediction logs, and latency telemetry with retention policies."),
        ("stream_proc", "Real-Time Stream Processing with Redis Streams and Kafka", "Confluent", "Intermediate", 4.7,
         ["Streaming", "Redis Streams", "Event-Driven", "Python"], ["redis_perf", "data_eng"],
         "Process real-time user events and AI agent telemetry using append-only streams and consumer groups."),
        ("onnx_inf", "Low-Latency Model Optimization and Quantization", "Hugging Face", "Advanced", 4.8,
         ["Model Optimization", "Quantization", "Real-Time Inference", "ONNX"], ["dl_nn", "mlops_prod"],
         "Compress transformer embeddings and accelerate CPU inference via ONNX Runtime and vector quantization."),
        ("fine_tune", "Fine-Tuning Embedding Models for Domain Retrieval", "DeepLearning.AI", "Advanced", 4.8,
         ["Embeddings", "Fine-Tuning", "Contrastive Learning", "RAG"], ["nlp_vec", "vec_db"],
         "Improve domain-specific Recall@10 on academic and technical corpora using contrastive embedding adaptation."),
        ("edu_ai", "AI in Higher Education: Academic Advising Systems", "Institut Teknologi Del", "Intermediate", 4.8,
         ["Academic Advising", "RAG", "Curriculum Design", "Chatbot"], ["rag_sys", "surreal_mm"],
         "Design curriculum-aware academic advising assistants respecting credit policies, prerequisites, and lecturer schedules."),
        ("ethics_ai", "Responsible AI, Privacy, and Academic Integrity", "Duke University", "Beginner", 4.7,
         ["AI Ethics", "Privacy", "Transparency", "Governance"], [],
         "Evaluate bias, hallucination risks, data privacy, and transparent disclosure guidelines in deployed AI systems."),
        ("test_auto", "Automated Testing and CI/CD with GitHub Actions", "GitHub", "Beginner", 4.7,
         ["CI/CD", "Automated Testing", "GitHub", "Python"], ["git_workflow", "py_basics"],
         "Automate unit tests, schema verification, and reproducible benchmark checks in collaborative repositories."),
        ("json_api", "Schema Validation and API Contracts with JSON Schema", "IBM", "Beginner", 4.5,
         ["JSON", "Schema Validation", "Python", "APIs"], ["py_basics"],
         "Enforce cross-service output contracts using JSON Schema for multi-language analytics pipelines."),
        ("rust_sys", "Systems Programming Concepts in Rust for Databases", "Duke University", "Intermediate", 4.8,
         ["Rust", "Memory Safety", "Storage Engines", "Concurrency"], ["py_ds"],
         "Explore zero-cost abstractions, ownership, and thread safety behind modern storage engines such as SurrealDB."),
        ("c_mem", "Memory Management and Cache Locality in C", "Duke University", "Intermediate", 4.7,
         ["C Programming", "Memory Management", "Hash Tables", "Performance"], ["py_ds"],
         "Understand pointer locality, slab allocators, and single-threaded event loops underlying in-memory servers like Redis."),
        ("comp_net", "Computer Networks: TCP, HTTP, and WebSockets", "Stanford Online", "Beginner", 4.8,
         ["Networking", "TCP", "HTTP", "WebSocket", "Latency"], [],
         "Analyze TCP handshakes, HTTP/1.1 vs keep-alive overhead, payload sizing, and persistent WebSocket framing."),
        ("graph_ml", "Graph Neural Networks and Relational Deep Learning", "Stanford Online", "Advanced", 4.8,
         ["Graph ML", "Knowledge Graph", "Deep Learning", "Python"], ["dl_nn", "graph_db"],
         "Learn node embeddings, message passing, and link prediction on heterogeneous academic and citation graphs."),
        ("text_sum", "Document Parsing and Multi-Document Summarization", "DeepLearning.AI", "Intermediate", 4.7,
         ["NLP", "Summarization", "Document Parsing", "LLM"], ["nlp_vec", "prompt_eng"],
         "Extract structured sections from PDFs and policies for accurate retrieval-grounded summarization."),
        ("cache_alg", "Caching Algorithms: LRU, LFU, and Semantic Eviction", "MIT OpenCourseWare", "Intermediate", 4.7,
         ["Caching", "Redis", "Eviction Policies", "Latency"], ["py_ds", "redis_perf"],
         "Compare exact-match LRU/LFU eviction with TTL expiration and semantic similarity caching for AI workloads."),
        ("sql_nosql_cap", "Database Internals: B-Trees, LSM-Trees, and HNSW", "Carnegie Mellon Online", "Advanced", 4.9,
         ["Storage Engines", "LSM-Tree", "B-Tree", "HNSW", "Indexing"], ["db_design", "dist_sys"],
         "Compare read/write amplification of B-trees and LSM-trees alongside navigable small-world vector graphs."),
        ("capstone_ai", "Capstone: End-to-End Polyglot AI Application", "Institut Teknologi Del", "Advanced", 4.9,
         ["Polyglot Persistence", "Redis", "SurrealDB", "GraphRAG", "Streamlit"], ["graphrag", "streamlit_ui", "docker_app"],
         "Integrate Redis semantic caching, SurrealDB multi-model storage, and Streamlit UI into a verified AI application."),
    ]

    courses: list[dict[str, Any]] = []
    for cid, title, univ, diff, rating, skills, prereqs, desc in specs:
        slug = cid.replace("_", "-")
        courses.append({
            "id": cid,
            "title": title,
            "university": univ,
            "difficulty": diff,
            "rating": rating,
            "skills": skills,
            "prerequisites": prereqs,
            "description": desc,
            "url": f"https://www.coursera.org/learn/{slug}",
        })
    return courses


def load_courses() -> tuple[list[dict[str, Any]], str]:
    """Return (courses, source_label). Uses Kaggle CSV if placed in chatbot/data/, else built-in 60-course catalog."""
    csv_path = find_kaggle_csv()
    if csv_path is not None:
        courses = load_kaggle_coursera(csv_path)
        return courses, f"Kaggle CSV ({csv_path.name}, {len(courses)} courses)"
    courses = _build_fallback_courses()
    return courses, f"Built-in Academic & Curriculum Catalog ({len(courses)} courses)"
