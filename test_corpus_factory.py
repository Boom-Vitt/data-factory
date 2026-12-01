"""Run: python test_corpus_factory.py (offline, temp dirs only, cross-platform)."""
import json
import tempfile
from pathlib import Path

import corpus_factory as cf

# 1. License gate checks
assert cf.classify_license("apache-2.0")[0] == "free_commercial"
assert cf.classify_license("MIT")[0] == "free_commercial"
assert cf.classify_license("other", notes="NVIDIA Open Model License")[0] == "free_commercial"
assert cf.classify_license("cc-by-sa-4.0")[0] == "free_sharealike"
assert cf.classify_license("cc-by-nc-4.0")[0] == "to_buy_or_restricted"
assert cf.classify_license("apache-2.0", gated=True)[0] == "to_buy_or_restricted"
assert cf.classify_license("")[0] == "to_buy_or_restricted"
assert cf.classify_license("research-use-rail-m")[0] == "to_buy_or_restricted"

# 2. End-to-end offline scraping round with license separation, secret redaction, quality & dedup
tmp = Path(tempfile.mkdtemp())
root = tmp / "nas-factory"
mirror = tmp / "mirror"
secret = "sk-" + "z" * 30

candidates = [
    {
        "canonical_id": "arxiv:2611.00001",
        "source": "arxiv",
        "category": "rag_frontier",
        "title": "Agentic GraphRAG with Hybrid Reranking and Citation Verification",
        "url": "https://arxiv.org/abs/2611.00001",
        "published": "2026-11-20",
        "authors": ["A. Researcher"],
        "tags": ["cs.CL", "cs.IR"],
        "license": "arxiv-cc-by-4.0",
        "gated": False,
        "signals": {"recency": "2026-11-20"},
        "content": (
            f"We introduce an agentic GraphRAG retrieval framework combining dense vectors, BM25, "
            f"and iterative query rewriting with citation verification. Key leak test: {secret}. "
            f"Evaluated across multi-hop QA benchmarks with +14.2% F1 gain over naive chunk retrieval."
        ),
    },
    # Exact duplicate of above
    {
        "canonical_id": "arxiv:2611.00001",
        "source": "arxiv",
        "category": "rag_frontier",
        "title": "Agentic GraphRAG with Hybrid Reranking and Citation Verification",
        "url": "https://arxiv.org/abs/2611.00001",
        "published": "2026-11-20",
        "authors": ["A. Researcher"],
        "tags": ["cs.CL"],
        "license": "arxiv-cc-by-4.0",
        "gated": False,
        "signals": {"recency": "2026-11-20"},
        "content": "Duplicate record should be dropped by canonical_id.",
    },
    # Near-duplicate title in same category
    {
        "canonical_id": "arxiv:2611.00099",
        "source": "arxiv",
        "category": "rag_frontier",
        "title": "Agentic GraphRAG with Hybrid Reranking and Citation Verification v2",
        "url": "https://arxiv.org/abs/2611.00099",
        "published": "2026-11-21",
        "authors": ["A. Researcher"],
        "tags": ["cs.CL"],
        "license": "arxiv-cc-by-4.0",
        "gated": False,
        "signals": {"recency": "2026-11-21"},
        "content": "Slightly modified abstract for near-duplicate check across the same RAG category with enough length." * 3,
    },
    # ShareAlike item -> goes to RAG only, NOT finetune/
    {
        "canonical_id": "github:org/blue-team-sigma-sa",
        "source": "github",
        "category": "cyber_blue",
        "title": "org/blue-team-sigma-sa",
        "url": "https://github.com/org/blue-team-sigma-sa",
        "published": "2026-11-15",
        "authors": ["org"],
        "tags": ["sigma", "blue-team"],
        "license": "cc-by-sa-4.0",
        "gated": False,
        "signals": {"stars": 2500, "recency": "2026-11-15"},
        "content": "Comprehensive Sigma detection engineering rules for SOC SIEM threat hunting and DFIR playbooks across Windows and Linux." * 3,
    },
    # Non-commercial item -> routed to to_buy_list, NEVER into rag/ or finetune/
    {
        "canonical_id": "hf-dataset:org/thai-ocr-nc",
        "source": "huggingface-datasets",
        "category": "thai_ocr",
        "title": "org/thai-ocr-nc",
        "url": "https://huggingface.co/datasets/org/thai-ocr-nc",
        "published": "2026-11-10",
        "authors": ["org"],
        "tags": ["th", "ocr"],
        "license": "cc-by-nc-4.0",
        "gated": False,
        "signals": {"downloads": 5000, "recency": "2026-11-10"},
        "content": "Large Thai OCR dataset restricted to non-commercial research use only." * 4,
    },
    # Too-short low-quality stub -> rejected
    {
        "canonical_id": "github:spam/empty",
        "source": "github",
        "category": "devsecops_coding",
        "title": "spam/empty",
        "url": "https://github.com/spam/empty",
        "published": "2020-01-01",
        "authors": ["spam"],
        "tags": ["devsecops"],
        "license": "mit",
        "gated": False,
        "signals": {"stars": 0, "recency": "2020-01-01"},
        "content": "tiny devsecops stub",
    },
    # Off-topic false positive (physics engine in cyber_purple) -> rejected
    {
        "canonical_id": "github:jrouwe/joltphysics",
        "source": "github",
        "category": "cyber_purple",
        "title": "jrouwe/JoltPhysics",
        "url": "https://github.com/jrouwe/JoltPhysics",
        "published": "2026-11-20",
        "authors": ["jrouwe"],
        "tags": ["physics", "simulation"],
        "license": "mit",
        "gated": False,
        "signals": {"stars": 9000, "recency": "2026-11-20"},
        "content": "A multi core friendly rigid body physics and collision detection library for games and VR simulations." * 4,
    },
]

res1 = cf.run_scrape_round(root=root, offline_candidates=candidates, mirror_dir=mirror)
st1 = res1["last_round_stats"]
assert st1["approved_free_commercial"] == 1, st1
assert st1["approved_sharealike"] == 1, st1
assert st1["duplicates"] == 2, st1
assert st1["rejected_quality"] == 2, st1
assert st1["routed_to_buy"] == len(cf.BASELINE_TO_BUY) + 1, st1

# Verify RAG vs SFT separation and secret redaction
rag_text = (root / "rag/rag_frontier/chunks.jsonl").read_text(encoding="utf-8")
sft_text = (root / "finetune/rag_frontier/sft.jsonl").read_text(encoding="utf-8")
assert secret not in rag_text and "[REDACTED]" in rag_text
assert secret not in sft_text and "[REDACTED]" in sft_text
assert (root / "rag/cyber_blue/chunks.jsonl").exists()
assert not (root / "finetune/cyber_blue/sft.jsonl").exists(), "ShareAlike must stay out of commercial SFT"
assert not (root / "rag/thai_ocr/chunks.jsonl").exists(), "NC data must stay out of free RAG"
assert "org/thai-ocr-nc" in (root / "to_buy/TO_BUY_LIST.md").read_text(encoding="utf-8")
assert (root / "distillation/DISTILLATION_AUDIT.md").exists()
assert (mirror / "index.json").exists()

# 3. Second round with identical candidates must insert ZERO new items (100% dedup)
res2 = cf.run_scrape_round(root=root, offline_candidates=candidates)
st2 = res2["last_round_stats"]
assert st2["approved_free_commercial"] == 0 and st2["approved_sharealike"] == 0, st2
assert st2["duplicates"] == len(candidates), st2

# 4. Staging-to-NAS sync test
nas_sim = tmp / "simulated-nas"
ok, copied, msg = cf.sync_staging_to_nas(staging_dir=root, nas_dir=nas_sim)
assert ok and copied >= 5 and (nas_sim / "index.json").exists(), (ok, copied, msg)

print("corpus_factory ok")
