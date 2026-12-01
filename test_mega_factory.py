"""Unit tests for Thai OCR Forge, Bulk Harvester, and Self-Improver (offline)."""
import json
import tempfile
from pathlib import Path

import bulk_harvester
import corpus_factory as cf
import self_improver
import thai_ocr_forge

tmp = Path(tempfile.mkdtemp())
staging = tmp / "staging"
repo = tmp / "repo"
staging.mkdir(parents=True, exist_ok=True)
repo.mkdir(parents=True, exist_ok=True)

# 1. RowDedupDB & row conversion + secret redaction
rdb = bulk_harvester.RowDedupDB(staging / "state" / "harvest_dedup.sqlite")
secret = "sk-" + "A" * 28
rag_txt, sft_msgs = bulk_harvester._row_to_rag_and_sft(
    "thai_nlp_code",
    "VISAI-AI/nitibench",
    "mit",
    0,
    {"question": "มาตรา 420 กำหนดความรับผิดเรื่องละเมิดไว้อย่างไร", "answer": f"ผู้ใดจงใจทำต่อบุคคลอื่นโดยผิดกฎหมาย key={secret}"},
)
assert rag_txt and secret not in rag_txt and "[REDACTED]" in rag_txt
assert sft_msgs and len(sft_msgs) == 2 and secret not in sft_msgs[1]["content"]
assert not rdb.seen_or_add("r1", rag_txt, "thai_nlp_code", "VISAI-AI/nitibench")
assert rdb.seen_or_add("r1", rag_txt, "thai_nlp_code", "VISAI-AI/nitibench")
assert rdb.seen_or_add("r2", rag_txt, "thai_nlp_code", "VISAI-AI/nitibench"), "Content SHA-256 must catch duplicate text"
assert rdb.total_rows() == 1
rdb.close()

# 2. Seed catalog and test self_improver query synthesis & priority gap detection
cf.run_scrape_round(
    root=staging,
    offline_candidates=[
        {
            "canonical_id": "hf-dataset:iapp/thai_handwriting_dataset",
            "source": "huggingface-datasets",
            "category": "thai_ocr",
            "title": "iapp/thai_handwriting_dataset",
            "url": "https://huggingface.co/datasets/iapp/thai_handwriting_dataset",
            "published": "2026-06-01",
            "authors": ["iapp"],
            "tags": ["th", "ocr"],
            "license": "apache-2.0",
            "gated": False,
            "signals": {"downloads": 3500, "likes": 45, "recency": "2026-06-01"},
            "content": "Dataset: iapp/thai_handwriting_dataset\nDescription: Large Thai handwriting recognition OCR dataset with 4,920 handwritten sentences across 2,026 writers." * 2,
        },
        {
            "canonical_id": "hf-dataset:iapp/thai_document_layout_ocr",
            "source": "huggingface-datasets",
            "category": "thai_ocr",
            "title": "iapp/thai_document_layout_ocr",
            "url": "https://huggingface.co/datasets/iapp/thai_document_layout_ocr",
            "published": "2026-07-01",
            "authors": ["iapp"],
            "tags": ["th", "ocr"],
            "license": "apache-2.0",
            "gated": False,
            "signals": {"downloads": 2100, "likes": 30, "recency": "2026-07-01"},
            "content": "Dataset: iapp/thai_document_layout_ocr\nDescription: Thai document parsing and layout OCR dataset with bounding boxes and ground truth." * 2,
        },
    ],
)

evo = self_improver.run_self_evolution(staging_dir=staging, repo_dir=repo, harvest_org_siblings=False)
assert evo["catalog_free_commercial"] == 2
assert (repo / "queries" / "auto_evolved_queries.json").exists()
assert (repo / "catalog" / "MEGA_STATS.json").exists()
assert (repo / "catalog" / "SELF_EVOLUTION.md").exists()
evolved_q = json.loads((repo / "queries" / "auto_evolved_queries.json").read_text(encoding="utf-8"))
assert any(q.get("author") == "iapp" for q in evolved_q.get("thai_ocr", {}).get("hf_datasets", [])), evolved_q

# 3. Synthetic Thai OCR sample builder produces all 4 Thai document/handwriting types
import random
rng = random.Random(42)
seen_types = set()
for i in range(60):
    s = thai_ocr_forge._build_synthetic_sample(i, rng, thai_ocr_forge.THAI_HANDWRITING_SENTENCES)
    seen_types.add(s["doc_type"])
    assert len(s["text"]) >= 20 and len(s["markdown"]) >= 20
assert seen_types == {"handwriting_line", "handwriting_form", "thai_receipt_invoice", "thai_technical_table"}, seen_types

# 4. DF-06 License Gate & CC0 Provenance regressions
# 4a. bulk_harvester must block quarantined proprietary-teacher tainted datasets, gated, NC, and ShareAlike
ok, _, _ = bulk_harvester._verify_hf_dataset_license("stockmark/OmniDocBench-JASyn")
assert not ok, "Claude-Sonnet tainted dataset must be blocked"
ok, _, _ = bulk_harvester._verify_hf_dataset_license("marin-community/mcp-atlas-easy")
assert not ok, "Claude-Sonnet synthetic dataset must be blocked"
ok, _, _ = bulk_harvester._verify_hf_dataset_license("Chalermdej/yodas2_sidon_th_tts")
assert not ok, "Gemini-merged TTS dataset must be blocked"
ok, _, _ = bulk_harvester._verify_hf_dataset_license("example/nc-ds", meta={"tags": ["license:cc-by-nc-4.0"], "gated": False}, readme_text="")
assert not ok, "NC dataset must be blocked"
ok, _, _ = bulk_harvester._verify_hf_dataset_license("example/sa-ds", meta={"tags": ["license:cc-by-sa-4.0"], "gated": False}, readme_text="")
assert not ok, "ShareAlike dataset must be blocked from bulk free_commercial harvester"
ok, _, _ = bulk_harvester._verify_hf_dataset_license("example/gated-ds", meta={"tags": ["license:apache-2.0"], "gated": True}, readme_text="")
assert not ok, "Gated dataset must be blocked"
ok, lic, _ = bulk_harvester._verify_hf_dataset_license("example/clean-ds", meta={"tags": ["license:apache-2.0"], "gated": False}, readme_text="Clean open corpus.")
assert ok and lic == "apache-2.0", (ok, lic)

# 4b. thai_ocr_forge must block ShareAlike/NC/gated from entering free_commercial
ok, _, _ = thai_ocr_forge._verify_ocr_dataset_meta("example/sa-ocr", "free_commercial", "apache-2.0", {"tags": ["license:cc-by-sa-4.0"], "gated": False})
assert not ok, "ShareAlike OCR dataset must not enter free_commercial"
ok, _, _ = thai_ocr_forge._verify_ocr_dataset_meta("example/nc-ocr", "free_commercial", "apache-2.0", {"tags": ["license:cc-by-nc-4.0"], "gated": False})
assert not ok, "NC OCR dataset must be blocked"
ok, _, _ = thai_ocr_forge._verify_ocr_dataset_meta("typhoon-ai/ThaiOCRBench", "free_sharealike", "cc-by-sa-4.0", {"tags": ["license:cc-by-sa-4.0"], "gated": False})
assert ok, "ShareAlike eval benchmark allowed in free_sharealike tier"

# 4c. CC0 synthetic OCR sentence miner must NOT strip CC-BY/Apache-2.0 attribution or pull code noise
rag_dir = staging / "rag" / "thai_nlp_code"
rag_dir.mkdir(parents=True, exist_ok=True)
(rag_dir / "chunks.jsonl").write_text(
    "\n".join([
        json.dumps({"license": "cc-by-4.0", "license_bucket": "free_commercial", "text": "ประโยคทดสอบจากสัญญาอนุญาตซีซีบายห้ามนำไปตีตราเป็นซีซีศูนย์"}, ensure_ascii=False),
        json.dumps({"license": "cc0-1.0", "license_bucket": "free_commercial", "text": "Console.WriteLine(x); // โค้ดทดสอบห้ามนำไปใช้เป็นลายมือไทย"}, ensure_ascii=False),
        json.dumps({"license": "cc0-1.0", "license_bucket": "free_commercial", "text": "ประโยคภาษาไทยสาธารณสมบัติที่ถูกต้องสมบูรณ์สำหรับการฝึกลายมือ"}, ensure_ascii=False),
    ]) + "\n",
    encoding="utf-8",
)
mined = thai_ocr_forge._mine_clean_thai_sentences(staging)
assert not any("ซีซีบาย" in s for s in mined), "CC-BY sentence must not enter CC0 synthetic OCR pool"
assert not any("Console.WriteLine" in s for s in mined), "Code snippet must not enter Thai handwriting OCR pool"
assert any("สาธารณสมบัติ" in s for s in mined), "Clean CC0 Thai sentence should be mined"

print("mega_factory ok")
