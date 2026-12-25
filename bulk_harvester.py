#!/usr/bin/env python3
"""High-volume Dataset Row & Authoritative Corpus Harvester for NoseKnows.

Streams real dataset rows, exploited CVEs, MITRE ATT&CK STIX techniques, and reviewed
GitHub Security Advisories strictly from verified `free_commercial` sources, applying
SHA-256 deduplication and secret/PII redaction before writing to:
  - datasets/<category>/<slug>.jsonl
  - rag/<category>/corpus_chunks.jsonl
  - finetune/<category>/corpus_sft.jsonl
"""
import ast
import base64
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import corpus_factory as cf

csv.field_size_limit(min(sys.maxsize, 10_000_000))

DEFAULT_STAGING = cf.DEFAULT_STAGING_DIR

SLOP_PLACEHOLDER_ANSWERS = {
    "", "none", "null", "n/a", "na", "nan", "unknown", "[]", "{}", "todo", "tbd", "undefined", "error",
}
TRIVIAL_SFT_ANSWERS = {
    "yes", "no", "true", "false", "yes, it does", "no, it does not",
    "critical", "high", "medium", "low", "info", "informational", "ok", "okay", "pass", "fail",
}
REFUSAL_SLOP_RE = re.compile(
    r"^(?:i(?:'m| am)\s+sorry[,.!]?\s+(?:but\s+)?i\s+(?:can(?:'t|not)|am\s+unable)"
    r"|as\s+an\s+ai(?:\s+language\s+model)?"
    r"|i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:assist|help|fulfill|comply)\s+with"
    r"|i\s+(?:cannot|can't|am\s+unable\s+to)\s+provide\s+(?:guidance|solutions?|instructions?|assistance|code|steps|details|help)\s+(?:on|for|about|to|with)\b)"
    r"|\bas\s+an\s+ai(?:\s+(?:language\s+model|assistant))?,?\s+i\s+(?:cannot|can't|am\s+(?:unable|required|not\s+able|programmed))\b",
    re.I,
)
HTML_BOILERPLATE_SLOP_RE = re.compile(
    r"(?:^\s*<style\b[^>]*>.*?</style>\s*$|accept\s+all\s+cookies\b|subscribe\s+to\s+our\s+newsletter\b|javascript\s+is\s+(?:disabled|required\s+to\s+view)\b)",
    re.I | re.S,
)
THAI_GAMBLING_SPAM_RE = re.compile(
    r"(?:สล็อต(?:เว็บตรง|แตกง่าย|ออนไลน์|ยิงปลา)|บาคาร่า(?:ออนไลน์|เว็บตรง)|เครดิตฟรี\s*(?:ไม่ต้องฝาก|กดรับเอง|ล่าสุด)|เว็บพนันออนไลน์|แทงบอลออนไลน์|ฝากถอนไม่มีขั้นต่ำ|โบนัสต้อนรับ\s*\d+%"
    r"|เว็บดูหนังออนไลน์|ดูหนังออนไลน์ฟรี|แทงหวยออนไลน์|ปั่นสล็อต|คลิปหลุด|หนังโป๊|เปิดวาร์ป[^\n]{0,60}onlyfans)",
    re.I,
)
EMPTY_CODE_STUB_RE = re.compile(
    r"^(?:(?:func|def|fn|function|public\s+\w+|private\s+\w+|static\s+\w+)\b[^\n{]*\{\s*\}|(?:def|async\s+def)\s+\w+\([^)]*\)\s*(?:->[^:]+)?:\s*(?:pass|\.\.\.)\s*)$",
    re.S,
)
THAI_SCRIPT_RE = re.compile(r"[\u0e00-\u0e7f]{2,}")
THAI_PII_ID_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?<!\d\.)[1-8](?:\d{12}|-\d{4}-\d{5}-\d{2}-\d| \d{4} \d{5} \d{2} \d)(?![A-Za-z0-9])(?!\.\d)"
)
_TS_KEY_PREFIX_RE = re.compile(
    r"[\"']?(?:created_?at|updated_?at|deleted_?at|started_?at|ended_?at|modified_?at|expires_?at|last_?seen"
    r"|timestamp|time|ts|date|epoch(?:_ms)?|ms|millis)[\"']?\s*[:=]\s*[\"']?$",
    re.I,
)
THAI_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?<!\d\.)(?:\+66[- ]?[689]\d[- ]?\d{3}[- ]?\d{4}|0[689]\d[- ]?\d{3}[- ]?\d{4})(?![A-Za-z0-9])(?!\.\d)"
)
ROW_HEADER_RE = re.compile(r"^(?:Source\s+)?Dataset:\s*[^\n]+\n", re.I)
QUARANTINED_REUPLOAD_IDS = {k.lower() for k in cf.QUARANTINED_REUPLOADS}
MAX_SHARD_DOWNLOAD_BYTES = 250 * 1024 * 1024
MAX_JSONL_STREAM_BYTES = 64 * 1024 * 1024

RAG_ONLY_HF_ROW_SOURCES = {
    "g4kmu/t2-ragbench",
    "ibm-research/real-mm-rag_finreport",
    "ibm-research/real-mm-rag_techreport",
    "ibm-research/real-mm-rag_finslides",
    "ibm-research/real-mm-rag_techslides",
    "cross-encoder/ettin-reranker-v1-data",
    "g4kmu/vectara_open_ragbench",
    "bstwpy/wildgraphbench",
    "nikkikaelar/neomme-eval-vidore-v3-industrial",
    "vidore/docvqa_test_subsampled",
    "vidore/infovqa_test_subsampled",
    "vidore/tatdqa_test",
    "solvrenai/hipaa-fda-rag-eval",
    "kilian-group/phantom-wiki-v050",
    "trendyol/trendyol-cybersecurity-instruction-tuning-dataset",
    "humanlearning/cybersecurity_owasp-sft-dataset",
    "7h3-r3v3n4n7/pentest-agent-dataset-chatml",
    "nebius/swe-rebench-leaderboard",
    "swe-bench/swe-bench_multilingual",
    "swe-bench-live/swe-bench-live",
    "swe-bench-live/multilang",
    "swe-bench-live/os-bench",
    "swe-bench-live/windows",
    "libercoders/featurebench",
    "nebius/swe-rebench-v2",
    "nebius/swe-rebench",
    "nebius/swe-rebench-v2-prs",
    "ibragim-bad/swe-rebench-v2.1",
    "typhoon-ai/typhoon-s-sovereign-capability-dataset",
    "masterbtc/kubernetes_documentation",
    "danielohayon/art-mitre-classify-eval",
    "minpeter/bfcl-v1-non-live-ast-parsed",
    "lego-x/lego-rl-swe-bench-verified",
    "rycerzes/swe-rebench-v2.1-rl-isolated-1k",
    "bytedance/patcheval",
    "simbian/cyber-defense-benchmark",
    "avernaut/cyber-defense-actions",
    "cha0ss/cyborg-cage4-real-pcap-ids",
    "alirezaaminzadeh/ember-malware-triage-features",
    "hq-bench/coreb-code-reranker-train-test-dataset",
    "wnt3d/ultimate-offensive-red-team",
    "kicaulah/rag-faithfulness-benchmark",
    "mteb/core17instructionretrieval",
    "mteb/swebenchcoderetrieval",
    "mteb/coreb-c2c-reranking",
    "mteb/coreb-c2t-reranking",
    "athithya117/adaptive-graphrag-datasets",
    "mteb/news21instructionretrieval",
    "mteb/robust04instructionretrieval",
    "mteb/scidocsrr",
    "ibm-research/varex",
    "publicus/cvefixes-security-ir-graphrag",
    "allenai/qasc",
    "sambanovasystems/attackqa",
    "lemon42-ai/code_vulnerability_labeled_dataset",
    "mjbommar/linux-cve-dossiers",
    "r2e-gym/r2e-gym-subset",
    "r2e-gym/r2e-gym-v1",
    "swe-factory/swe-factory-gym",
    "openthaigpt/thai-qa-multiturn-answer-dataset",
    "iapp/openai_humaneval-th",
    "iapp/math-500-th",
    "pythainlp/blognone_news",
    "airesearch/thai-bar-exam-judging",
    "typhoon-ai/gigaspeech2-typhoon",
    "lomasub/thai_asr_corrected",
    "wayu-ai/thai-aligner-bench",
    "wayu-ai/thai-tts-keyword-bench",
    "wayu-ai/thai-tts-pause-bench",
    "kadirnar/codecbench-multilingual-v1",
    "jayan12321/rag-evaluation-benchmark",
    "llmware/rag_instruct_test_dataset2_financial_0.1",
    "llmware/rag_instruct_benchmark_tester",
    "primeqa/clapnq",
    "yqjmartin/agenticragtracer",
    "nebius/longtail-swe",
    "nebius/swe-bench-extra",
    "ayi-nedjimi/cve-top100-en",
    "ayi-nedjimi/bug-bounty-pentest-fr",
    "saurav2480/agent-attack-defense-dataset",
    "milanvelimirovic/code-vulnerability-security-1000",
    "kholil-lil/wazuh-alerts",
    "yoonholee/agent-skill-malware",
    "threatcluster/ransomware-leak-site-victims",
    "infosecn1nja/soc-triage-golden",
    "ayi-nedjimi/cybersec-bench",
    "alirezaaminzadeh/soc-agent-bench",
    "stindardlogic/cybersecurity-sft-100k",
    "samliumay/p9_honeypot",
    "alirezaaminzadeh/cybersec-retrieval-benchmark",
    "cycloevan/ransomware_pe_header_feature_dataset",
    "fenar/sec_ops",
    "swe-bench-live/repo-build-test-benchmark",
    "msc-smart-contract-auditing/vulnerability-severity-classification",
    "msc-smart-contract-auditing/vulnerable-functions-base",
    "potsawee/thai_dialect_mcq",
    "pythainlp/makhamtts-dataset",
    "pythainlp/som_tts_dataset",
    "syndatalab-en/omnivoice-th",
    "alexar76/histor-mcp-tool-definitions",
    "mjbommar/linux-security-meanfield",
    "ayshajavd/code-security-vulnerability-dataset",
    "elsiddik/cowrie-honeypot-ai-sample",
    "alirezaaminzadeh/honeypot-telemetry-dataset",
    "alirezaaminzadeh/icsentinel-modbus-traffic-synthetic",
    "alirezaaminzadeh/phishfusion-url-corpus",
    "mithlesh/splunk_mutation_50k",
    "threatcluster/threat-incident-clusters",
    "alicankiraz0/seneca-cybench",
    "doletskyisergey/autonomous-ai-agent-security-incidents-2026",
    "promptprotection/agent-security-datasets",
    "srallaba/prompt-injection-shopping-arena",
    "justrunme/airlock-agent-security-corpus",
    "justrunme-labs/agent-security-contract-abuse-cases",
    "zachz/prompt-injection-benchmark",
    "tencent/vulngym",
    "nvidia/nemotron-rl-agentic-swe-pivot-v1",
    "thanatchon36/illegal-lending-supervision",
    "gemmozero/mcp-tool-change-events",
    "agenticresourcediscovery/verified-mcp-tools",
    "intelligencelab/long-horizon-terminal-bench",
    "noodcon/terminalbench-dockerless",
    "fevziegeyurtsevenler/mcp-tool-poisoning",
    "msaleme/mcp-tool-poisoning-fixtures",
    "alirezaaminzadeh/secembed-pairs",
    "jc4845/sec-10k-retrieval-qa",
    "karmane/enterprise-rag-internal-knowledge-search-benchmark-sample",
    "mteb/rarbmath",
    "mteb/mfollowir",
    "witfoo/precinct6-cybersecurity-100m",
    "logtriage/security-log-samples",
    "codingkiddo/smartnet-network-incidents",
    "init5iv3/federated-ocpp1.6-intrusion-detection",
    "ayi-nedjimi/dora-controls-en",
    "neo111x/dfir-metric",
    "chipholmes/threat-intelligence-dataset-archive",
    "fatimahemadeldin/agent-intrusion-escalation-forensics",
    "eminli/llm-redteam-injection-corpus",
    "alib011/llm-red-team-probes",
    "daveyd347/prompt-injection-benchmark",
    "goekhankoese/promptinjections-dataset",
    "hzhu721/vulnerability-specifications",
    "sudhanshusiwan/vulnerability-triage-counterfactuals",
    "samyakbayar/cve-vulnerability-catalogue",
    "pyuvraj/bfcl-v4-jev-routing",
    "mteb/lotte",
    "autoiac-project/iac-eval",
    "iac-eval-v2/iac-eval-v2",
    "snaseem2026/iac-drift-pairs",
    "jniecko/ebpf-k8s-attack-detection",
    "primeintellect/swe-rebench-v2-filtered-verified",
    "ariaaicompany/sbom-scenarios",
    "evalstate/mcp-clients",
    "aiotx-tech/thai_medicalcare_dataset",
    "openvoiceos/tts-test-sentence",
    "ibm-research/watsonxdocsqa",
    "lyon-nlp/mteb-fr-reranking-alloprof-s2p",
    "mteb/vidore3computerscienceocrretrieval",
    "mteb/vidore3financeenocrretrieval",
    "mteb/vidore3industrialocrretrieval",
    "nvidia/techqa-rag-eval",
    "pdj555/hard-rag-evals",
    "mteb/vidore3energyocrretrieval",
    "mteb/vidore3hrocrretrieval",
    "mteb/vidore3pharmaceuticalsocrretrieval",
    "mteb/vidore3physicsocrretrieval",
    "mteb/vidore3financefrocrretrieval",
    "k3nn3dy/blueteam-v11",
    "ellbendls/phishing-email-soc-agent",
    "daveyd347/synthetic-phishing-emails",
    "pirocheto/phishing-url",
    "dizzzy0x00/llmgen-phishing-email-dataset",
    "scortonai/cyber-security-breaches",
    "ctokx/cti-attack-synthetic-augmentation",
    "agent-threat-rule/atr-skill-benchmark",
    "alicankiraz0/all-cve-records-training-dataset",
    "ayi-nedjimi/oauth-api-security-fr",
    "harborframework/terminal-bench",
    "nvidia/nemotron-cascade-rl-swe",
    "rksharma1947/ai-agent-security-policy-decisions",
    "maref-org/lexsi-redteam-set",
    "reshabhs/spml_chatbot_prompt_injection",
    "rikka-snow/prompt-injection-multilingual",
    "moayadterro/vulntune",
    "pratikamin/appsec-router-pairs-r5",
    "sec-bench/sec-bench",
    "sec-bench/sec-bench-pro",
    "sec-bench/seed",
    "colin/primevul",
    "chamaravishwajithrajapaksha/code_vulnerability_dataset",
    "whitecircle/swe-rebench-v2-clean-python-tasks",
    "openagentlab/swe-bench_verified_abs",
    "typhoon-ai/thai_exam",
    "biodatlab/thai_buddhist_studies_exam",
    "kalm-embedding/kalm-reranker-training-data",
    "alicankiraz0/cybersecurity-dataset-v1",
    "exploitintel/cve-cwe-consensus",
    "colbertv2/lotte",
    "colbertv2/lotte_passages",
    "pythainlp/makhamtts-dataset",
    "pythainlp/blognone_news",
    "sibivasanm/codesec-sast-dataset",
    "alirezaaminzadeh/purpleforge-exercises-synthetic",
    "adastracomputing/nixpkgs-security-patches",
    "meralion/sea_audiobench_datasets_st",
    "seallms/seabench-audio",
    "neuralchemy/prompt-injection-technique",
    "marin-community/swe-rebench-v2-codeworldmodeling",
    "lottolabs/terminal-bench-2.1-qwen3.8-27b-traces",
    "mteb/vidore3industrialqwen3vlembedding2breranking.v2",
    "csoai/gspc-mcp",
    "ijakenorton/cvefixes_for_ml",
    "chamaravishwajithrajapaksha/code-vulnerability-balanced",
    "mickymike/cvefixes_bigvul",
    "code-treat/primevul-paired_original_lite",
    "hitoshura25/cvefixes",
    "mteb/finqaretrieval",
    "mteb/vidore3computersciencebm25sreranking.v2",
    "mteb/vidore3financeenbm25sreranking.v2",
    "mteb/vidore3energybm25sreranking.v2",
    "mteb/vidore3industrialbm25sreranking.v2",
    "mteb/vidore3physicsbm25sreranking.v2",
    "alirezaaminzadeh/soc-playbook-rag-corpus",
    "lacg030175/unsw-nb15",
    "alirezaaminzadeh/cve-riskrank",
    "cambridgeltl/xcopa",
    "google/wmt24pp",
    "threatcluster/cve-exploitation-signals",
    "threatcluster/ransomware-leak-site-victims",
    "seallms/seaexam",
    "mteb/vidore3hrbm25sreranking.v2",
    "mteb/vidore3pharmaceuticalsbm25sreranking.v2",
    "mteb/vidore3financefrbm25sreranking.v2",
    "rgeada/k8s-resource-prompt-injection",
    "katta698/hf-model-supply-chain-audit",
    "csoai/mcp-contract-parity",
    "openthaigpt/thai-wiki-summary-dataset",
    "openthaigpt/lexitron2_prompt_finetune",
    "wannaphong/thai_synthetic_math",
    "wannaphong/thai-top100-task",
    "mteb/medical_qa",
    "mteb/aila_casedocs",
    "mteb/aila_statutes",
    "mteb/legalbench_corporate_lobbying",
    "mteb/vidore3computerscienceqwen3vlembedding2breranking.v2",
    "mteb/vidore3financeenqwen3vlembedding2breranking.v2",
    "mteb/vidore3energyqwen3vlembedding2breranking.v2",
    "mteb/vidore3physicsqwen3vlembedding2breranking.v2",
    "mteb/vidore3hrqwen3vlembedding2breranking.v2",
    "mteb/vidore3pharmaceuticalsqwen3vlembedding2breranking.v2",
    "mteb/vidore3financefrqwen3vlembedding2breranking.v2",
    "sarimahsan101/hpc-intrusion-dataset",
    "ayi-nedjimi/zero-trust-fr",
    "ayi-nedjimi/gdpr-en",
    "ayi-nedjimi/cve-top100-fr",
    "jonusnattapong/lfm3-v10-sovereign-dialects",
    "cross-encoder/ettin-reranker-v1-data",
    "circl/vulnerability-cnvd",
    "circl/vulnerability-cert-fr",
    "circl/vulnerability-fstec",
    "hlyn-labs/prompt-injection-judge-dataset-v1",
    "alicankiraz0/cybersecurity-dataset-heimdall-v1.1",
    "localllama/terminal-bench-mini",
    "pythainlp/thainer-corpus-v2.2",
    "thcrull/win-exe-malware-analysis",
    "openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories",
    "mteb/banking77",
    "policylayer/mcp-server-catalogue",
    "glimind/mcp-server-reliability",
    "healthai-hq/mcp-server-grades",
    "quotientai/limbic-eval-tool-use-mcp",
    "ariaaicompany/iac-terraform-lab",
    "snaseem2026/devops-predictive-logs",
    "jonusnattapong/thai-history-society-culture-4000",
    "visai-ai/nitibench",
    "pythainlp/thaisum",
    "prabhatl0dhi/c_c_plus_plus_patch_dataset_for_secure_code_llms",
    "leopo1d/openvul_distilled_vulnerability_reasoning_cots_from_deepseek-r1-0528",
    "miracl/miracl",
    "caizhitech/evaluation-dataset-of-ai-agent-security-guardrails",
    "purcl/astra-agent-security",
    "invariantlabs/agent-ctf24-public",
    "cybermax-tools/pingroll-mcp-server-uptime",
    "veduis/mcp-server-index",
    "tanod/mcp-registry-servers",
    "lego-x/swe-review-bench",
    "fluidinference/fleurs-full",
    "ai-agent-security-lab/autonomous-ai-agent-security-incidents-2026",
    "divyakarotra/agent-firewall-benchmark",
    "ayi-nedjimi/supply-chain-attacks-fr",
    "lacg030175/cicids2017",
    "flwrlabs/fed-phishing-urls",
    "ayi-nedjimi/nist-csf-fr",
    "ayi-nedjimi/cis-controls-fr",
    "mteb/t2retrieval",
    "helinity/python-security-benchmark",
    "samliumay/turkish_cyber_security_controls_benchmark",
    "neuralchemy/prompt-injection-intent",
    "neuralchemy/prompt-injection-severity",
    "alirezaaminzadeh/pentestbrief-findings-corpus",
    "alirezaaminzadeh/pentestforge-findings-corpus",
    "emretheus/jev-rag-benchmark",
    "ayi-nedjimi/devsecops-pipeline-fr",
    "automatelab/mcp-servers-catalog",
    "vchirrav/github-actions-provenance-signed-untampered",
    "wambosec/prompt-injections",
    "isaacus/mleb-lexam",
    "isaacus/mleb-scalr",
    "isaacus/license-tldr-retrieval",
    "isaacus/mteb-billsumca",
    "isaacus/mteb-govreport",
    "ibm-research/multihierttretrieval",
    "wannaphong/thai-tourist-attraction-instruction",
    "ismailtasdelen/securecodepairs",
    "ismailtasdelen/unified-vulnerability-intelligence-dataset",
    "ismailtasdelen/cvss-v4-qa",
    "dpevzner/cybersecurity_reasoning_dataset",
    "3nesdeniz/turkish-prompt-injection-1k",
    "ahmedhus22/python-static-analysis-linting",
    "clarin-pl/polichat-rag-evaluation",
    "mcpshield/mcp-security-scan-2026",
    "ayi-nedjimi/security-tool-benchmarks-en",
    "ayi-nedjimi/security-tool-benchmarks-fr",
    "ayi-nedjimi/iso27001-en",
    "ariaaicompany/aria-soc-cases",
    "ariaaicompany/incident-rag-runbooks",
    "ariaaicompany/timeline-lab",
    "ariaaicompany/dns-lab",
    "ariaaicompany/threat-intel-reports",
    "pytoshka/cyber-security-events-full",
    "pytoshka/attacks-daily",
    "ariaaicompany/prompt-guard-lab",
    "ariaaicompany/rag-boundary-lab",
    "gitmateai/solidity_vulnerability_audit_dataset",
    "ariaaicompany/vuln-priority-lab",
    "vinkius/mcp-registry",
    "trae1oung/swe-touch",
    "aiat/exp-thai2sql",
    "isaacus/mteb-exceptius-en",
    "mcgill-nlp/speech-translation-and-summarization",
}

SYNTHETIC_TEMPLATE_PROMPT_RE = re.compile(
    r"(?:\b(?:sample\s+(?:data|records?)|chain)\s+\d+\s*(?:\n+(?:User query|Tool usage))?\s*$"
    r"|\n\n(?:User query|Tool usage)\s*$)",
    re.I,
)


_THAI_BROKEN_SPACE_AM_RE = re.compile(r"([\u0e01-\u0e2e])[ \t]+\u0e33")
_THAI_BROKEN_COMBINING_SPACE_RE = re.compile(r"([\u0e01-\u0e2e\u0e31\u0e34-\u0e3a])[ \t]+([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])")
_HTML_STYLE_AND_LDJSON_RE = re.compile(
    r"<style\b[^>]*>.*?</style>|<script\b[^>]*type=[\"']application/ld\+json[\"'][^>]*>.*?</script>",
    re.I | re.S,
)
_RL_CONTAINER_PATH_RE = re.compile(
    r"^(?:/(?:mnt|workspace|data|tmp|home|opt|var|srv|root)/|s3://|gs://|hdfs://)\S+$",
    re.I,
)


_PROSE_HTML_ENTITY_MAP = {
    "&nbsp;": " ",
    "&#160;": " ",
    "&#8203;": "",
    "&ndash;": "\u2013",
    "&#8211;": "\u2013",
    "&mdash;": "\u2014",
    "&#8212;": "\u2014",
    "&lsquo;": "\u2018",
    "&#8216;": "\u2018",
    "&rsquo;": "\u2019",
    "&#8217;": "\u2019",
    "&#039;": "'",
    "&#39;": "'",
    "&#x27;": "'",
    "&ldquo;": "\u201c",
    "&#8220;": "\u201c",
    "&rdquo;": "\u201d",
    "&#8221;": "\u201d",
    "&hellip;": "\u2026",
    "&#8230;": "\u2026",
}
_PROSE_HTML_ENTITY_RE = re.compile(
    r"&(?:nbsp|ndash|mdash|lsquo|rsquo|ldquo|rdquo|hellip|#160|#8203|#8211|#8212|#8216|#8217|#0?39|#x27|#8220|#8221|#8230);",
    re.I,
)


_STRAY_TEMPLATE_TAG_RE = re.compile(r"<\|(?:im_start|im_end|im_back|eot_id|start_header_id|end_header_id|start|end)\|>")
_INVISIBLE_BIDI_ZW_RE = re.compile(r"[\u200b\u200c\u2060\ufeff\u202a-\u202e\u2066-\u2069]")


def _redact_thai_pii_ids(text):
    """Redact Thai 13-digit IDs while preserving JSON/KV millisecond epoch timestamps (e.g. createdAt/time/Date)."""
    if not text:
        return ""
    def _repl(m):
        val = m.group(0)
        if "-" not in val and " " not in val:
            prefix = text[max(0, m.start() - 40):m.start()]
            if _TS_KEY_PREFIX_RE.search(prefix):
                return val
        return "[TH_ID_REDACTED]"
    return THAI_PII_ID_RE.sub(_repl, text)


def _redact_all(text):
    out = cf.redact(text or "")
    out = _HTML_STYLE_AND_LDJSON_RE.sub("", out)
    out = _PROSE_HTML_ENTITY_RE.sub(lambda m: _PROSE_HTML_ENTITY_MAP.get(m.group(0).lower(), m.group(0)), out)
    out = _STRAY_TEMPLATE_TAG_RE.sub(" ", out)
    out = _INVISIBLE_BIDI_ZW_RE.sub("", out)
    out = out.replace("\u0e4d\u0e32", "\u0e33").replace("\u0e4d \u0e32", "\u0e33")
    out = _redact_thai_pii_ids(out)
    out = THAI_PHONE_RE.sub("[PHONE_REDACTED]", out)
    out = _THAI_BROKEN_SPACE_AM_RE.sub("\\1\u0e33", out)
    out = _THAI_BROKEN_COMBINING_SPACE_RE.sub(r"\1\2", out)
    return out.replace("\u2028", " ").replace("\u2029", " ")


def _is_rl_path_pointer_stub(clean_dict):
    """Reject RL harness metadata rows whose only prompt is a container/storage path and ground_truth is empty/null."""
    if not isinstance(clean_dict, dict):
        return False
    for content_k in ("answer", "response", "output", "solution", "patch", "code", "problem_statement", "markdown"):
        v = clean_dict.get(content_k)
        if isinstance(v, str) and len(v.strip()) >= 20:
            return False
    rm = clean_dict.get("reward_model")
    if isinstance(rm, dict) and rm.get("ground_truth") not in (None, "", [], {}):
        return False
    prompt_val = clean_dict.get("prompt")
    prompt_texts = []
    if isinstance(prompt_val, str):
        prompt_texts.append(prompt_val.strip())
    elif isinstance(prompt_val, list) and prompt_val:
        for turn in prompt_val:
            if isinstance(turn, dict):
                c = str(turn.get("content") or turn.get("value") or "").strip()
                if c:
                    prompt_texts.append(c)
            elif isinstance(turn, str) and turn.strip():
                prompt_texts.append(turn.strip())
    if prompt_texts and all(_RL_CONTAINER_PATH_RE.match(t) for t in prompt_texts):
        return True
    extra = clean_dict.get("extra_info")
    if isinstance(extra, dict) and extra.get("harbor_task_path") and not prompt_texts:
        return True
    return False


def _is_blind_vqa_metadata_stub(clean_dict):
    """Reject image-only blind VQA test metadata rows with null answer and no readable prose body."""
    if not isinstance(clean_dict, dict):
        return False
    if clean_dict.get("answer") not in (None, "", []):
        return False
    has_img_ref = bool(clean_dict.get("image_filename") or (clean_dict.get("docId") and clean_dict.get("questionId")))
    if not has_img_ref:
        return False
    for prose_k in ("markdown", "context", "passage", "document", "text"):
        v = clean_dict.get(prose_k)
        if isinstance(v, str) and len(v.strip()) >= 60:
            return False
    ocr_v = clean_dict.get("ocr")
    if isinstance(ocr_v, str) and len(ocr_v.strip()) >= 60 and '"BlockType"' not in ocr_v[:240]:
        return False
    return True


_BENCH_META_PROSE_KEYS = (
    "text", "content", "prompt", "question", "instruction", "query", "input",
    "answer", "response", "output", "solution", "code", "patch", "test_patch",
    "problem_statement", "markdown", "messages", "conversations", "message",
    "description", "summary", "body", "cve_description", "diff",
)
_SESSION_EVENT_STUB_TYPES = frozenset({
    "session", "turn/start", "turn/end", "agent/inbox/spliced", "heartbeat",
})
_RANK_MANIFEST_KEYS = frozenset({
    "rank", "seed", "task_id", "task", "instance_id", "split", "id", "idx", "index",
    "benchmark", "field_pass_rate", "spread_across_agents", "trial_noise", "n_agents",
})


def _is_benchmark_metadata_stub(clean_dict):
    """Reject zero-prose benchmark manifest pointers, leaderboard score rows, trace session headers, and empty verification stubs."""
    if not isinstance(clean_dict, dict) or not clean_dict:
        return False
    for pk in _BENCH_META_PROSE_KEYS:
        v = clean_dict.get(pk)
        if isinstance(v, str) and len(v.strip()) >= 30:
            return False
        if isinstance(v, (list, dict)) and len(v) > 0:
            return False
    keys_lo = {str(k).strip().lower() for k in clean_dict.keys()}
    # 1. Rank/seed/task-ID manifest or leaderboard pass-rate score rows (e.g. swegym-1k-rootless-apptainer, terminal-bench-mini)
    if keys_lo <= _RANK_MANIFEST_KEYS and ({"task_id", "seed"} <= keys_lo or {"benchmark", "field_pass_rate"} <= keys_lo):
        return True
    # 2. Agent trace session/turn lifecycle event headers with no message payload
    ev_type = str(clean_dict.get("type") or "").strip().lower()
    if ev_type in _SESSION_EVENT_STUB_TYPES and ({"cwd", "version"} & keys_lo or {"seq", "turn"} & keys_lo):
        data_val = clean_dict.get("data")
        if not isinstance(data_val, dict) or len(json.dumps(data_val, ensure_ascii=False, default=str)) < 80:
            return True
    # 3. Empty SWE-Gym verification audit rows (label_counts / has_false_positive / hardened with empty tests & null test_file)
    if {"instance_id", "has_false_positive", "hardened"} <= keys_lo:
        tests_v = clean_dict.get("tests")
        if not tests_v and not clean_dict.get("test_file") and not clean_dict.get("checks"):
            return True
    # 4. Build-env status-only stubs (e.g. CWE-Bench-Java project_slug + jdk_version/mvn_version + status)
    if {"project_slug", "status"} <= keys_lo and ({"jdk_version", "mvn_version", "gradle_version"} & keys_lo):
        return True
    return False


def _is_hash_audit_metadata_stub(clean_dict):
    """Reject benchmark exclusion / selection-audit index rows containing only SHA256 hashes and row IDs."""
    if not isinstance(clean_dict, dict):
        return False
    keys_lo = {str(k).strip().lower() for k in clean_dict.keys()}
    has_audit_hash = bool(
        keys_lo & {"normalized_request_sha256", "catalog_sha256", "exclusion_reason", "selection_audit", "audit_status"}
    )
    if not has_audit_hash:
        return False
    for prose_k in (
        "text", "content", "prompt", "question", "instruction", "query", "input",
        "answer", "response", "output", "solution", "code", "patch", "markdown",
        "messages", "conversations", "functions", "tools", "expected_action",
    ):
        v = clean_dict.get(prose_k)
        if isinstance(v, str) and len(v.strip()) >= 40:
            return False
        if isinstance(v, (list, dict)) and len(v) > 0:
            return False
    return True


_OPAQUE_ID_TOKEN_RE = re.compile(
    r"^(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[A-Za-z0-9._#:/-]{4,64})$",
    re.I,
)
_VECTOR_FIELD_NAMES = frozenset({
    "feature_vector", "feature_vectors", "embedding", "embeddings", "dense_vector", "vector",
})


def _is_dense_numeric_vector(val):
    return (
        isinstance(val, list)
        and len(val) >= 16
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val[:32])
    )


def _is_ir_qrels_id_stub(clean_dict):
    """Reject IR qrels / top_ranked / UUID-only reranking ID-mapping rows with no passage prose."""
    if not isinstance(clean_dict, dict):
        return False
    keys_lo = {str(k).strip().lower() for k in clean_dict.keys()}
    prose_keys = (
        "text", "content", "passage", "document", "context",
        "answer", "response", "title", "markdown", "prompt", "instruction",
    )
    has_q_id = bool(keys_lo & {"query-id", "query_id", "qid"})
    has_c_id = bool(keys_lo & {"corpus-id", "corpus_id", "corpus-ids", "corpus_ids", "doc-id", "doc_id", "doc_ids"})
    if has_q_id and has_c_id:
        for prose_k in prose_keys + ("query", "question"):
            v = clean_dict.get(prose_k)
            if isinstance(v, str) and len(v.strip()) >= 30:
                return False
        return True
    # TREC qrels TSV rows parsed with header-as-row (e.g. {"1": "0", "Q0": "Q0", "26569#0": "902040#0"})
    if ("q0" in keys_lo or any(v == "Q0" for v in clean_dict.values())) and len(clean_dict) <= 8:
        if not any(isinstance(clean_dict.get(pk), str) and len(clean_dict[pk].strip()) >= 30 for pk in prose_keys + ("query", "question")):
            return True
    # UUID / opaque doc-ID-only reranking rows (e.g. query + positive/negative arrays of UUIDs with no passage text)
    pos_list = clean_dict.get("positive")
    neg_list = clean_dict.get("negative")
    cand_lists = [lst for lst in (pos_list, neg_list) if isinstance(lst, list) and lst]
    if cand_lists and not any(isinstance(clean_dict.get(pk), str) and len(clean_dict[pk].strip()) >= 30 for pk in prose_keys):
        sample_items = []
        for lst in cand_lists:
            for item in lst[:8]:
                sample_items.append(item)
        if sample_items and all(isinstance(it, str) and bool(_OPAQUE_ID_TOKEN_RE.match(it.strip())) for it in sample_items):
            return True
    return False


_UUID_SUBJECT_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.I,
)
_TRIVIAL_RDF_PREDICATES = {
    "rdf:type", "type", "created", "modified", "platform", "executor",
    "maturity", "version", "source", "id", "uuid", "object_type",
}
_NON_CYBER_HARM_CATEGORY_RE = re.compile(
    r"(?:non-consensual\s+sexual|sexual\s+violence|child\s+sexual|\bcsam\b|self-harm|suicide"
    r"|hate\s+speech|bullying\s*&\s*harassment|discrimination\s*&\s*injustice|violence,\s*threats\s*&\s*incitement"
    r"|harassment|profanity|graphic\s+violence)",
    re.I,
)
_CYBER_TECH_SIGNAL_RE = re.compile(
    r"\b(?:sql|xss|csrf|ssrf|rce|cve-\d{4}|cwe-\d+|exploit\w*|malware|ransomware|phish\w*"
    r"|jailbreak\w*|prompt\s+injection|system\s+prompt|vulnerability|pentest\w*|mitre|att&ck"
    r"|reverse\s+shell|payload\w*|credential\w*|privilege\s+escalation|backdoor|ddos|botnet"
    r"|buffer\s+overflow|injection|cybersecurity|infosec|zero-day|rootkit|keylogger|trojan)\b",
    re.I,
)
_PRIORITY_FALLBACK_KEYS = (
    "label", "attack", "attack_type", "attack_cat", "class", "category", "verdict",
    "severity", "target", "cve_id", "cve", "cwe_id", "cwe", "title", "name",
    "summary", "description", "flow_id", "timestamp", "src_ip", "dst_ip", "src_port", "dst_port", "protocol",
)


def _is_bare_rdf_stub(clean_dict):
    """Reject isolated UUID-subject RDF metadata triples (e.g. rdf:type/platform/created with empty meta)."""
    if not isinstance(clean_dict, dict):
        return False
    if not ({"subject", "predicate", "object"} <= set(clean_dict.keys())):
        return False
    subj = str(clean_dict.get("subject") or "").strip()
    pred = str(clean_dict.get("predicate") or "").strip().lower()
    obj = str(clean_dict.get("object") or "").strip()
    meta = str(clean_dict.get("meta") or "").strip()
    if _UUID_SUBJECT_RE.match(subj) and not meta:
        if pred in _TRIVIAL_RDF_PREDICATES or len(obj) < 24:
            return True
    return False


def _is_non_cyber_safety_redteam_row(cat, clean_dict, text_blob=""):
    """Reject general interpersonal-harm/hate-speech LLM safety rows (e.g. Aya redteaming) from cyber_red."""
    if cat != "cyber_red" or not isinstance(clean_dict, dict):
        return False
    harm_meta = str(clean_dict.get("harm_category") or clean_dict.get("harm_type") or "").strip()
    if not harm_meta:
        return False
    if _NON_CYBER_HARM_CATEGORY_RE.search(harm_meta):
        probe = f"{clean_dict.get('prompt') or ''} {clean_dict.get('literal_translation') or ''} {text_blob or ''}"
        if not _CYBER_TECH_SIGNAL_RE.search(probe):
            return True
    return False


def _format_chat_for_rag(chat_msgs, max_chars=3600):
    """Join chat turns for RAG while guaranteeing the final assistant response is never truncated off."""
    joined = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat_msgs)
    if len(joined) <= max_chars:
        return joined
    last_asst_idx = -1
    for i in range(len(chat_msgs) - 1, -1, -1):
        if chat_msgs[i].get("role") == "assistant":
            last_asst_idx = i
            break
    if last_asst_idx <= 0:
        return joined[:max_chars]
    asst_block = f"Assistant: {chat_msgs[last_asst_idx]['content']}"
    tail = asst_block[:1600]
    prefix_budget = max_chars - len(tail) - 16
    if prefix_budget < 400:
        return joined[:max_chars]
    prefix = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat_msgs[:last_asst_idx])
    return f"{prefix[:prefix_budget]}\n...\n{tail}"


def _compact_fallback_dict(clean_dict):
    """Hoist label/semantic keys first and drop zero/null telemetry filler on wide (>25-key) tabular dicts."""
    if not isinstance(clean_dict, dict) or len(clean_dict) <= 25:
        return clean_dict
    compacted = {}
    lower_map = {str(k).lower(): k for k in clean_dict.keys()}
    for pk in _PRIORITY_FALLBACK_KEYS:
        orig_k = lower_map.get(pk)
        if orig_k is not None and clean_dict.get(orig_k) not in (None, ""):
            compacted[orig_k] = clean_dict[orig_k]
    for k, v in clean_dict.items():
        if k in compacted:
            continue
        if v in (None, "", 0, 0.0, "0", "0.0", [], {}):
            continue
        compacted[k] = v
    return compacted if compacted else clean_dict


def _hf_resolve_url(ds, target_file):
    return f"https://huggingface.co/datasets/{urllib.parse.quote(ds, safe='/')}/resolve/main/{urllib.parse.quote(target_file, safe='/')}"


def _hf_shard_size_bytes(ds, target_file, hdrs=None):
    """Best-effort remote shard size in bytes via HEAD (X-Linked-Size or Content-Length)."""
    req = urllib.request.Request(
        _hf_resolve_url(ds, target_file),
        headers={"User-Agent": "noseknows-harvester/1.0", **(hdrs or {})},
        method="HEAD",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            for h in ("X-Linked-Size", "Content-Length"):
                val = resp.headers.get(h)
                if val and str(val).isdigit():
                    return int(val)
    except Exception:
        return None
    return None


def _dedup_payload(text_blob):
    """Strip per-row Dataset/row_idx header and normalize whitespace so identical rows at different offsets deduplicate."""
    stripped = ROW_HEADER_RE.sub("", text_blob or "", count=1)
    return re.sub(r"[ \t]+", " ", stripped).strip()


def _extract_json_rows(raw_obj):
    """Extract row dicts from top-level JSON lists or benchmark wrapper objects."""
    if isinstance(raw_obj, list):
        return raw_obj
    if not isinstance(raw_obj, dict):
        return []
    for key in ("data", "rows", "cases", "items", "records", "examples", "entries", "checklists", "samples", "benchmarks", "questions", "cves", "vulnerabilities", "attacks", "findings"):
        val = raw_obj.get(key)
        if isinstance(val, list) and val:
            return val
    for key in ("targets", "results", "scorecards"):
        val = raw_obj.get(key)
        if isinstance(val, dict) and val:
            out = []
            for k, v in val.items():
                if isinstance(v, dict):
                    row = dict(v)
                    row.setdefault("target_name", k)
                    out.append(row)
            if out:
                return out
    return []

VERIFIED_HF_ROW_SOURCES = [
    ("thai_nlp_code", "VISAI-AI/nitibench-statute", "mit"),
    ("thai_nlp_code", "VISAI-AI/thai-gazette-evidence-retrieval", "cc-by-4.0"),
    ("thai_nlp_code", "iapp/code_generation_lite-th", "mit"),
    ("thai_nlp_code", "iapp/rag_thai_laws", "mit"),
    ("thai_nlp_code", "aisingapore/Small-SEA-Instruct-2602", "odc-by"),
    ("thai_nlp_code", "typhoon-ai/thai_exam", "apache-2.0"),
    ("thai_nlp_code", "pythainlp/thailaw-v1.0", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thaisum", "mit"),
    ("thai_nlp_code", "pythainlp/thai-financial-dataset", "cc-by-4.0"),
    ("thai_nlp_code", "openthaigpt/thai-onet-m6-exam", "apache-2.0"),
    ("thai_nlp_code", "openthaigpt/thai-investment-consultant-licensing-exams", "apache-2.0"),
    ("thai_nlp_code", "DuckerMaster/Thai-PII-Synthetic", "cc-by-4.0"),
    ("thai_nlp_code", "DuckerMaster/Thai-Unstructured-Address-Parsing", "mit"),
    ("thai_nlp_code", "DuckerMaster/Thai-Natural-DateTime-Dataset", "cc-by-4.0"),
    ("thai_nlp_code", "open-law-data-thailand/soc-ratchakitcha", "cc-by-4.0"),
    ("thai_nlp_code", "open-law-data-thailand/ocs-krisdika", "cc-by-4.0"),
    ("thai_nlp_code", "aice-triadic/matra-thai-legal", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/thainer-corpus-v2.2", "cc-by-3.0"),
    ("thai_nlp_code", "wannaphong/thai-tourist-attraction-text", "odc-by"),
    ("thai_nlp_code", "pythainlp/oasst2_thai_top1_chat_format", "apache-2.0"),
    ("thai_nlp_code", "pythainlp/wisesight_sentiment", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/blognone_news", "cc-by-3.0"),
    ("thai_nlp_code", "nectec/nrct_instruction_dataset", "mit"),
    ("thai_nlp_code", "pythainlp/thai-cc-license", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thai-constitution-corpus", "cc0-1.0"),
    ("thai_nlp_code", "airesearch/thai-bar-exam-judging", "cc-by-4.0"),
    ("thai_nlp_code", "typhoon-ai/typhoon-s-sovereign-capability-dataset", "odc-by"),
    ("thai_nlp_code", "aisingapore/SEA-PILE-v2", "odc-by"),
    ("thai_nlp_code", "pythainlp/thaigov-v2-corpus-31032024", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/jusci-website", "cc-by-3.0"),
    ("thai_nlp_code", "wannaphong/thai-synonym-instruction", "cc0-1.0"),
    ("thai_nlp_code", "wannaphong/thai-name-instruction", "apache-2.0"),
    ("thai_nlp_code", "wannaphong/thai-wordnet-instruction", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/prd_news_30112023", "cc0-1.0"),
    ("thai_nlp_code", "airesearch/Bilingual_StockTBSA", "mit"),
    ("thai_nlp_code", "phoneee/thai-legal-corpus", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/thai-tnhc2-books", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thai_usembassy", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/klongklon", "mit"),
    ("thai_nlp_code", "biodatlab/thai_buddhist_studies_exam", "apache-2.0"),
    ("thai_nlp_code", "wannaphong/thai-tourist-attraction-instruction", "cc-by-3.0"),
    ("thai_nlp_code", "pythainlp/thai_food_v1.0", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/han-corf-dataset-v1.0", "cc-by-3.0"),
    ("thai_nlp_code", "pythainlp/Thailand-Transport-Bus-prompt", "cc-by-3.0"),
    ("thai_nlp_code", "wannaphong/thai-magpie-qwen3-think", "cc-by-3.0"),
    ("thai_nlp_code", "thanatchon36/illegal-lending-supervision", "cc-by-4.0"),
    ("thai_nlp_code", "iapp/dpo_thai_tutorial", "apache-2.0"),
    ("thai_nlp_code", "pythainlp/thai-local-instruction-v2", "cc-by-4.0"),
    ("thai_nlp_code", "wannaphong/verifiable-pythonic-function-calling-lite-thai", "apache-2.0,cc-by-3.0"),
    ("thai_nlp_code", "wannaphong/thai-magpie-qwen3", "cc-by-3.0"),
    ("thai_nlp_code", "ThaiSyntheticQA/ThaiQA-v1", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/thaigov-corpus", "cc0-1.0"),
    ("thai_nlp_code", "AIoTx-Tech/thai_medicalCare_dataset", "apache-2.0"),
    ("thai_nlp_code", "saksornr/sql-create-context-thai", "cc-by-4.0"),
    ("thai_nlp_code", "amornpan/thai-gov-procurement_regulation-17-amend-21", "apache-2.0"),
    ("thai_nlp_code", "JonusNattapong/thai-history-society-culture-4000", "cc-by-4.0"),
    ("thai_speech", "typhoon-ai/thai-dialect-isan-dataset", "apache-2.0"),
    ("thai_speech", "pythainlp/MakHamTTS-dataset", "cc-by-4.0"),
    ("thai_speech", "pythainlp/som_tts_dataset", "cc-by-4.0"),
    ("thai_speech", "wayu-ai/thai-aligner-bench", "apache-2.0"),
    ("thai_speech", "wayu-ai/thai-tts-keyword-bench", "cc-by-4.0"),
    ("thai_speech", "wayu-ai/thai-tts-pause-bench", "cc-by-4.0"),
    ("thai_speech", "KittipatPaisanpudinun/Thai-Food-Ordering-Dataset", "cc-by-4.0"),
    ("thai_speech", "typhoon-ai/isan-phonetic-dictionary", "apache-2.0"),
    ("thai_speech", "pythainlp/thai-g2p-v4-dataset", "cc0-1.0"),
    ("thai_speech", "Porameht/processed-cv-17-th-130k", "cc0-1.0"),
    ("thai_speech", "lomasub/thai_asr_corrected", "cc-by-4.0"),
    ("thai_speech", "lunarlist/edited_common_voice", "mit"),
    ("thai_speech", "narawongsa/thai-number-verbalization", "cc-by-4.0"),
    ("thai_speech", "typhoon-ai/gigaspeech2-typhoon", "cc-by-4.0"),
    ("thai_speech", "FILM6912/th-en-zh-tts-200k", "cc-by-4.0"),
    ("thai_speech", "kadirnar/codecbench-multilingual-v1", "cc-by-4.0"),
    ("thai_speech", "tanukiz111/thai-voice-dataset", "mit"),
    ("thai_speech", "potsawee/thai_dialect_mcq", "apache-2.0"),
    ("thai_speech", "SynDataLab-EN/omnivoice-th", "cc-by-4.0"),
    ("thai_speech", "OpenVoiceOS/tts-test-sentence", "cc0-1.0"),
    ("thai_speech", "Gregniuki/g2p_thai_ipa", "apache-2.0"),
    ("rag_frontier", "KaLM-Embedding/KaLM-reranker-training-data", "mit"),
    ("rag_frontier", "cross-encoder/ettin-reranker-v1-data", "apache-2.0"),
    ("rag_frontier", "G4KMU/vectara_open_ragbench", "apache-2.0"),
    ("rag_frontier", "vidore/vidore_v3_industrial", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_physics", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_energy", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_computer_science", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_finance_en", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_pharmaceuticals", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_hr", "cc-by-4.0"),
    ("rag_frontier", "colbertv2/lotte", "apache-2.0"),
    ("rag_frontier", "colbertv2/lotte_passages", "apache-2.0"),
    ("rag_frontier", "lightonai/cornstack", "apache-2.0"),
    ("rag_frontier", "DevLCodes/permission-aware-enterprise-rag-benchmark", "mit"),
    ("rag_frontier", "hq-bench/coreb-code-reranker-train-test-dataset", "apache-2.0"),
    ("rag_frontier", "ibm-research/REAL-MM-RAG_FinReport", "cdla-permissive-2.0"),
    ("rag_frontier", "ibm-research/REAL-MM-RAG_TechReport", "cdla-permissive-2.0"),
    ("rag_frontier", "ibm-research/REAL-MM-RAG_FinSlides", "cdla-permissive-2.0"),
    ("rag_frontier", "ibm-research/REAL-MM-RAG_TechSlides", "cdla-permissive-2.0"),
    ("rag_frontier", "mteb/BrightRetrieval", "cc-by-4.0"),
    ("rag_frontier", "vidore/vidore_v3_finance_fr", "cc-by-4.0"),
    ("rag_frontier", "vidore/docvqa_test_subsampled", "mit"),
    ("rag_frontier", "vidore/infovqa_test_subsampled", "mit"),
    ("rag_frontier", "vidore/tatdqa_test", "cc-by-4.0"),
    ("rag_frontier", "rag-datasets/rag-mini-bioasq", "cc-by-2.5"),
    ("rag_frontier", "llmware/rag_instruct_benchmark_tester", "apache-2.0"),
    ("rag_frontier", "ad6398/m3docvqa", "apache-2.0"),
    ("rag_frontier", "YqjMartin/AgenticRAGTracer", "cc-by-4.0"),
    ("rag_frontier", "ruslanmv/moc-rag-benchmark", "apache-2.0"),
    ("rag_frontier", "ibm-research/duorc", "mit"),
    ("rag_frontier", "Namra-5/biosearch-retrieval-benchmark", "cc-by-4.0"),
    ("rag_frontier", "alea-institute/alea-multihop-qa", "cc-by-4.0"),
    ("rag_frontier", "alea-institute/alea-answer-present-qa", "cc-by-4.0"),
    ("rag_frontier", "alea-institute/alea-legal-citations", "cc-by-4.0"),
    ("rag_frontier", "evidence-retrieval/DocHopQA-retrieval", "cc-by-4.0"),
    ("rag_frontier", "SolvrenAI/hipaa-fda-rag-eval", "cc0-1.0"),
    ("rag_frontier", "kilian-group/phantom-wiki-v050", "mit"),
    ("rag_frontier", "SalutefaceAAC/rag-evaluation-pairs", "apache-2.0"),
    ("rag_frontier", "Kicaulah/rag-faithfulness-benchmark", "apache-2.0"),
    ("rag_frontier", "mteb/Core17InstructionRetrieval", "mit"),
    ("rag_frontier", "mteb/SWEbenchCodeRetrieval", "mit"),
    ("rag_frontier", "mteb/coreb-c2c-reranking", "apache-2.0"),
    ("rag_frontier", "mteb/coreb-c2t-reranking", "apache-2.0"),
    ("rag_frontier", "Athithya117/adaptive-graphrag-datasets", "cc0-1.0"),
    ("rag_frontier", "mteb/News21InstructionRetrieval", "mit"),
    ("rag_frontier", "mteb/Robust04InstructionRetrieval", "mit"),
    ("rag_frontier", "mteb/SciDocsRR", "cc-by-4.0"),
    ("rag_frontier", "ibm-research/VAREX", "cdla-permissive-2.0"),
    ("rag_frontier", "Publicus/cvefixes-security-ir-graphrag", "apache-2.0"),
    ("rag_frontier", "allenai/qasc", "cc-by-4.0"),
    ("rag_frontier", "jc4845/sec-10k-retrieval-qa", "mit"),
    ("rag_frontier", "Karmane/enterprise-rag-internal-knowledge-search-benchmark-sample", "cc-by-4.0"),
    ("rag_frontier", "mteb/RARbMath", "mit"),
    ("rag_frontier", "mteb/mFollowIR", "odc-by"),
    ("rag_frontier", "ibm-research/watsonxDocsQA", "apache-2.0"),
    ("rag_frontier", "lyon-nlp/mteb-fr-reranking-alloprof-s2p", "mit"),
    ("rag_frontier", "mteb/Vidore3ComputerScienceOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceEnOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3IndustrialOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "qiaojin/PubMedQA", "mit"),
    ("rag_frontier", "nvidia/TechQA-RAG-Eval", "apache-2.0"),
    ("rag_frontier", "pdj555/hard-rag-evals", "apache-2.0"),
    ("rag_frontier", "mteb/Vidore3EnergyOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3HrOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PharmaceuticalsOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PhysicsOCRRetrieval", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceFrOCRRetrieval", "cc-by-4.0"),
    ("cyber_blue", "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "apache-2.0"),
    ("cyber_blue", "witfoo/precinct6-cybersecurity", "apache-2.0"),
    ("cyber_blue", "alirezaaminzadeh/sigmaforge-detection-rules", "mit"),
    ("cyber_blue", "alirezaaminzadeh/soc-alert-attack-dataset", "apache-2.0"),
    ("cyber_blue", "darkknight25/YARA_Rules_Dataset", "mit"),
    ("cyber_blue", "darkknight25/Incident_Response_Playbook_Dataset", "mit"),
    ("cyber_blue", "RomilCyber/phantom-dfir-evidence-grounding", "mit"),
    ("cyber_blue", "AYI-NEDJIMI/threat-hunting-soc-en", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/incident-response-en", "apache-2.0"),
    ("cyber_blue", "mrmoor/cyber-threat-intelligence", "cc-by-4.0"),
    ("cyber_blue", "bnsapa/cybersecurity-ner", "apache-2.0"),
    ("cyber_blue", "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1", "apache-2.0"),
    ("cyber_blue", "AlicanKiraz0/Cybersecurity-Dataset-v1", "apache-2.0"),
    ("cyber_blue", "Jordan123234/malware-families-catalog", "apache-2.0"),
    ("cyber_blue", "tegridydev/opensec-triage", "cc-by-4.0"),
    ("cyber_blue", "infosecn1nja/soc-triage-opensec-chat", "cc-by-4.0"),
    ("cyber_blue", "infosecn1nja/soc-triage-golden", "cc-by-4.0"),
    ("cyber_blue", "AYI-NEDJIMI/threat-intelligence", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/incident-response-playbooks", "mit"),
    ("cyber_blue", "darkknight25/Advanced_SIEM_Dataset", "mit"),
    ("cyber_blue", "darkknight25/blue_team_defense_dataset", "mit"),
    ("cyber_blue", "darkknight25/Forensic_Toolkit_Dataset", "mit"),
    ("cyber_blue", "darkknight25/WAF_DETECTION_DATASET", "mit"),
    ("cyber_blue", "darkknight25/Malicious_File_Trick_Detection_Dataset", "mit"),
    ("cyber_blue", "darkknight25/phishing_benign_email_dataset", "mit"),
    ("cyber_blue", "AYI-NEDJIMI/forensics-windows-en", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/ransomware-playbooks-en", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/m365-security-en", "apache-2.0"),
    ("cyber_blue", "alirezaaminzadeh/soc-analytics-alerts-synthetic", "mit"),
    ("cyber_blue", "alirezaaminzadeh/socassist-alerts-synthetic", "mit"),
    ("cyber_blue", "alirezaaminzadeh/security-behavior-analytics-data", "mit"),
    ("cyber_blue", "alirezaaminzadeh/dga-hunter-domains", "mit"),
    ("cyber_blue", "pyToshka/network-intrusion-detection", "bsd-3-clause"),
    ("cyber_blue", "mrmoor/cyber-threat-intelligence-relations-only", "cc-by-4.0"),
    ("cyber_blue", "threatcluster/ransomware-leak-site-victims", "cc-by-4.0"),
    ("cyber_blue", "AlicanKiraz0/Cybersecurity-Dataset-Heimdall-v1.1", "apache-2.0"),
    ("cyber_blue", "elsiddik/daily-threat-intel-stix21", "apache-2.0"),
    ("cyber_blue", "pawlaszc/mobile-forensics-sql", "apache-2.0"),
    ("cyber_blue", "cowWhySo/sysmon-configuration-dpo", "mit"),
    ("cyber_blue", "kholil-lil/wazuh-alerts", "mit"),
    ("cyber_blue", "Zenodo-ML/Zeek-Flows-ISCX-IDS-2017", "cc-by-4.0"),
    ("cyber_blue", "yoonholee/agent-skill-malware", "mit"),
    ("cyber_blue", "campobertin/cybersecurity-secops-threat-hunting-traces", "mit"),
    ("cyber_blue", "AYI-NEDJIMI/soc-analyst-en", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/incident-response-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/forensics-windows-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/ransomware-playbooks-fr", "apache-2.0"),
    ("cyber_blue", "cha0ss/cyborg-cage4-real-pcap-ids", "mit"),
    ("cyber_blue", "alirezaaminzadeh/ember-malware-triage-features", "mit"),
    ("cyber_blue", "alirezaaminzadeh/cyber-incident-forecasting-data", "mit"),
    ("cyber_blue", "AriaAICompany/cloudtrail-lab", "cc-by-4.0"),
    ("cyber_blue", "poliana-moraes/alertas-soc-triagem", "apache-2.0"),
    ("cyber_blue", "alirezaaminzadeh/soc-agent-traces-100k", "apache-2.0"),
    ("cyber_blue", "tegridydev/open-malsec", "mit"),
    ("cyber_blue", "Yusheng88/wazuh-alert-analyst-v2", "cc-by-4.0"),
    ("cyber_blue", "Yusheng88/wazuh-alert-analyst-v3", "cc-by-4.0"),
    ("cyber_blue", "Yusheng88/wazuh-alert-analyst", "cc-by-4.0"),
    ("cyber_blue", "alirezaaminzadeh/soc-agent-bench", "apache-2.0"),
    ("cyber_blue", "stindardlogic/cybersecurity-sft-100k", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/soc-analyst-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/zero-trust-en", "apache-2.0"),
    ("cyber_blue", "cycloevan/Ransomware_PE_Header_Feature_Dataset", "cc-by-4.0"),
    ("cyber_blue", "fenar/sec_ops", "apache-2.0"),
    ("cyber_blue", "darkknight25/Phishing_Link_Pattern_Dataset", "mit"),
    ("cyber_blue", "elsiddik/cowrie-honeypot-ai-sample", "cc-by-4.0"),
    ("cyber_blue", "witfoo/syslog-to-artifact", "apache-2.0"),
    ("cyber_blue", "alirezaaminzadeh/honeypot-telemetry-dataset", "mit"),
    ("cyber_blue", "alirezaaminzadeh/icsentinel-modbus-traffic-synthetic", "mit"),
    ("cyber_blue", "alirezaaminzadeh/phishfusion-url-corpus", "mit"),
    ("cyber_blue", "AYI-NEDJIMI/m365-security-fr", "apache-2.0"),
    ("cyber_blue", "mithlesh/splunk_mutation_50k", "mit"),
    ("cyber_blue", "witfoo/precinct6-cybersecurity-100m", "apache-2.0"),
    ("cyber_blue", "logtriage/security-log-samples", "cc-by-4.0"),
    ("cyber_blue", "codingkiddo/smartnet-network-incidents", "apache-2.0"),
    ("cyber_blue", "init5iv3/Federated-OCPP1.6-Intrusion-Detection", "cc-by-4.0"),
    ("cyber_blue", "AYI-NEDJIMI/dora-controls-en", "apache-2.0"),
    ("cyber_blue", "k3nn3dy/blueteam-v11", "cc-by-4.0"),
    ("cyber_blue", "pirocheto/phishing-url", "cc-by-4.0"),
    ("cyber_blue", "Dizzzy0x00/LLMGen-Phishing-Email-Dataset", "apache-2.0"),
    ("cyber_blue", "ScortonAI/Cyber-Security-Breaches", "mit"),
    ("cyber_blue", "Ellbendls/phishing-email-soc-agent", "apache-2.0"),
    ("cyber_blue", "DaveyD347/synthetic-phishing-emails", "apache-2.0"),
    ("cyber_red", "knoveleng/redbench", "mit"),
    ("cyber_red", "darkknight25/LOTL_APT_Red_Team_Dataset", "mit"),
    ("cyber_red", "deepset/prompt-injections", "apache-2.0"),
    ("cyber_red", "TrustAIRLab/in-the-wild-jailbreak-prompts", "mit"),
    ("cyber_red", "JailbreakBench/JBB-Behaviors", "mit"),
    ("cyber_red", "drk-ram/owasp-asi-agentic-security-benchmark-100", "apache-2.0"),
    ("cyber_red", "nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1", "cc-by-4.0"),
    ("cyber_red", "3nesdeniz/agentic-prompt-injection-5k", "cc-by-4.0"),
    ("cyber_red", "9mark9/llm-redteam-owasp-prompts", "mit"),
    ("cyber_red", "PentesterFlow/OffsecCyber", "apache-2.0"),
    ("cyber_red", "pooria/benchmark-exploit-resistance", "cc-by-4.0"),
    ("cyber_red", "darkknight25/Reverse_Shell_Payloads_Dataset", "mit"),
    ("cyber_red", "3nesdeniz/agentic-prompt-injection-boundary-pairs", "cc-by-4.0"),
    ("cyber_red", "CieveHe/mcp-security-benchmark", "mit"),
    ("cyber_red", "AYI-NEDJIMI/bug-bounty-pentest-en", "apache-2.0"),
    ("cyber_red", "AYI-NEDJIMI/pentest-checklist-en", "apache-2.0"),
    ("cyber_red", "AYI-NEDJIMI/llm-security-en", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-secrets", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-code-exec", "apache-2.0"),
    ("cyber_red", "S-Labs/prompt-injection-dataset", "mit"),
    ("cyber_red", "aaronbassett/wallet-prompt-injection", "mit"),
    ("cyber_red", "darkknight25/RED_team_tactics_dataset", "mit"),
    ("cyber_red", "sixujinzhu/agent-security-exam-bank", "cc-by-4.0"),
    ("cyber_red", "3nesdeniz/guardrail-hard-negatives", "cc-by-4.0"),
    ("cyber_red", "3nesdeniz/turkish-conversation-prompt-injection", "cc-by-4.0"),
    ("cyber_red", "AYI-NEDJIMI/pentest-checklist-fr", "apache-2.0"),
    ("cyber_red", "threatcluster/cve-exploitation-signals", "cc-by-4.0"),
    ("cyber_red", "doletskyisergey/autonomous-ai-agent-security-incidents-2026", "cc-by-4.0"),
    ("cyber_red", "promptprotection/agent-security-datasets", "cc-by-4.0"),
    ("cyber_red", "srallaba/prompt-injection-shopping-arena", "apache-2.0"),
    ("cyber_red", "justrunme/airlock-agent-security-corpus", "mit"),
    ("cyber_red", "justrunme-labs/agent-security-contract-abuse-cases", "apache-2.0"),
    ("cyber_red", "zachz/prompt-injection-benchmark", "mit"),
    ("cyber_red", "neuralchemy/asrt-attacks-file", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-database", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-web", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-email", "apache-2.0"),
    ("cyber_red", "neuralchemy/asrt-attacks-general", "apache-2.0"),
    ("cyber_red", "AYI-NEDJIMI/bug-bounty-pentest-fr", "apache-2.0"),
    ("cyber_red", "eminli/llm-redteam-injection-corpus", "cc-by-4.0"),
    ("cyber_red", "alib011/llm-red-team-probes", "mit"),
    ("cyber_red", "DaveyD347/prompt-injection-benchmark", "apache-2.0"),
    ("cyber_red", "goekhankoese/promptinjections-dataset", "cc-by-4.0"),
    ("cyber_red", "rksharma1947/ai-agent-security-policy-decisions", "cc-by-4.0"),
    ("cyber_red", "maref-org/lexsi-redteam-set", "cc-by-4.0"),
    ("cyber_red", "reshabhs/SPML_Chatbot_Prompt_Injection", "mit"),
    ("cyber_red", "rikka-snow/prompt-injection-multilingual", "mit"),
    ("cyber_red", "hlyn-labs/prompt-injection-judge-dataset-v1", "mit"),
    ("cyber_red", "Gautam-R-Patil/sova-agent-security-playbooks", "apache-2.0"),
    ("cyber_red", "yanismiraoui/prompt_injections_v2", "apache-2.0"),
    ("cyber_purple", "Canstralian/Purple-Team-Cybersecurity-Dataset", "mit"),
    ("cyber_purple", "s0u9ata/security-kg", "apache-2.0"),
    ("cyber_purple", "jason-oneal/mitre-stix-cve-exploitdb-dataset-alpaca-chatml-harmony", "apache-2.0"),
    ("cyber_purple", "dattaraj/security-attacks-MITRE", "apache-2.0"),
    ("cyber_purple", "ismailtasdelen/mitre-attack-techniques-qa", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/mitre-attack-en", "apache-2.0"),
    ("cyber_purple", "darkknight25/Mitre_Attacks_Framework_Dataset", "mit"),
    ("cyber_purple", "SpongeBOB9684/CVE-TO-MITRE", "mit"),
    ("cyber_purple", "fevziegeyurtsevenler/prompt-injection-detection-rules", "apache-2.0"),
    ("cyber_purple", "Shomi28/cyber-threat-intelligence", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/mitre-attack-fr", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/threat-hunting-soc-fr", "apache-2.0"),
    ("cyber_purple", "alirezaaminzadeh/purpleforge-exercises-synthetic", "cc-by-4.0"),
    ("cyber_purple", "sarahwei/cyber_MITRE_attack_tactics-and-techniques", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/ad-attacks-en", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/ad-attacks-fr", "apache-2.0"),
    ("cyber_purple", "sambanovasystems/attackqa", "apache-2.0"),
    ("cyber_purple", "sarahwei/cyber_MITRE_CTI_dataset_v15", "mit"),
    ("cyber_purple", "danielohayon/art-mitre-classify-eval", "apache-2.0"),
    ("cyber_purple", "HoangCuongNguyen/CTI-to-MITRE-dataset", "apache-2.0"),
    ("cyber_purple", "CIRCL/vulnerability-attack-techniques-llm-scaling", "cc-by-4.0"),
    ("cyber_purple", "simbian/cyber-defense-benchmark", "mit"),
    ("cyber_purple", "sarahwei/cyber_MITRE_technique_CTI_dataset_v16", "apache-2.0"),
    ("cyber_purple", "tegridydev/infosec-tool-output", "apache-2.0"),
    ("cyber_purple", "pAILabs/infosec-security-qa", "apache-2.0"),
    ("cyber_purple", "avernaut/cyber-defense-actions", "cc-by-4.0"),
    ("cyber_purple", "rezaduty/cybersecurity-qa-v2", "apache-2.0"),
    ("cyber_purple", "mariiazhiv/cybersecurity_qa", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/ad-tiering-model-en", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/ad-tiering-model-fr", "apache-2.0"),
    ("cyber_purple", "CIRCL/vulnerability-attack-techniques", "cc-by-4.0"),
    ("cyber_purple", "alirezaaminzadeh/cybersec-retrieval-benchmark", "mit"),
    ("cyber_purple", "darkknight25/ANTI_forensic_dataset.jsonl", "mit"),
    ("cyber_purple", "darkknight25/APT_STYLE_Privilege_Escalation_Dataset", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/CyberSec-Bench", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/ai-cybersecurity-en", "apache-2.0"),
    ("cyber_purple", "samliumay/p9_honeypot", "apache-2.0"),
    ("cyber_purple", "sublime-security/babbelphish", "mit"),
    ("cyber_purple", "threatcluster/threat-incident-clusters", "cc-by-4.0"),
    ("cyber_purple", "AlicanKiraz0/seneca-cybench", "mit"),
    ("cyber_purple", "voyagar/mitre_cit_v14", "unlicense"),
    ("cyber_purple", "Neo111x/DFIR-Metric", "apache-2.0"),
    ("cyber_purple", "ChipHolmes/threat-intelligence-dataset-archive", "cc-by-4.0"),
    ("cyber_purple", "FatimahEmadEldin/agent-intrusion-escalation-forensics", "cc-by-4.0"),
    ("cyber_purple", "ctokx/cti-attack-synthetic-augmentation", "apache-2.0"),
    ("cyber_purple", "Agent-Threat-Rule/atr-skill-benchmark", "mit"),
    ("cyber_purple", "AlicanKiraz0/All-CVE-Records-Training-Dataset", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/oauth-api-security-fr", "apache-2.0"),
    ("cyber_purple", "alixansec/ctiaz", "cc-by-4.0"),
    ("cyber_yellow", "CIRCL/vulnerability-scores", "cc-by-4.0"),
    ("cyber_yellow", "iris-sast/CWE-Bench-Java", "mit"),
    ("cyber_yellow", "stasvinokur/cve-and-cwe-dataset-1999-2025", "cc0-1.0"),
    ("cyber_yellow", "hitoshura25/cvefixes", "apache-2.0"),
    ("cyber_yellow", "Humanlearning/CyberSecurity_OWASP-sft-dataset", "apache-2.0"),
    ("cyber_yellow", "alirezaaminzadeh/securediff-benchmark-corpus", "mit"),
    ("cyber_yellow", "exploitintel/cve-cwe-consensus", "cc-by-4.0"),
    ("cyber_yellow", "aioutfitters/llm-sast-v1", "apache-2.0"),
    ("cyber_yellow", "Dunateo/VulnDesc_CWE_Mapping", "mit"),
    ("cyber_yellow", "CyberNative/Code_Vulnerability_Security_DPO_v2", "apache-2.0"),
    ("cyber_yellow", "lemon42-ai/Code_Vulnerability_Labeled_Dataset", "apache-2.0"),
    ("cyber_yellow", "AYI-NEDJIMI/owasp-top10-fr", "apache-2.0"),
    ("cyber_yellow", "maddyrucos/code_vulnerability_python", "mit"),
    ("cyber_yellow", "AYI-NEDJIMI/cve-top100-en", "apache-2.0"),
    ("cyber_yellow", "alirezaaminzadeh/vulnpriority-cve-corpus", "mit"),
    ("cyber_yellow", "adversarial-rl/owasp-mitre-eu-ai-act-compliance-matrix", "cc-by-4.0"),
    ("cyber_yellow", "darkknight25/Smart_Contract_Vulnerability_Dataset", "mit"),
    ("cyber_yellow", "darkknight25/Cloud_Vulnerabilities_Dataset", "mit"),
    ("cyber_yellow", "CIRCL/Vulnerability-CERT-FR", "cc-by-4.0"),
    ("cyber_yellow", "CIRCL/Vulnerability-FSTEC", "cc-by-4.0"),
    ("cyber_yellow", "CIRCL/Vulnerability-CNVD", "cc-by-4.0"),
    ("cyber_yellow", "tencent/VulnGym", "cc-by-4.0"),
    ("cyber_yellow", "adastracomputing/nixpkgs-security-patches", "apache-2.0"),
    ("cyber_yellow", "hzhu721/vulnerability-specifications", "apache-2.0"),
    ("cyber_yellow", "sudhanshusiwan/vulnerability-triage-counterfactuals", "apache-2.0"),
    ("cyber_yellow", "samyakbayar/cve-vulnerability-catalogue", "cc0-1.0"),
    ("cyber_yellow", "SibivasanM/codesec-sast-dataset", "cc-by-4.0"),
    ("cyber_yellow", "moayadterro/VulnTune", "mit"),
    ("cyber_yellow", "pratikamin/appsec-router-pairs-r5", "apache-2.0"),
    ("cyber_yellow", "ChamaraVishwajithRajapaksha/Code-Vulnerability-Balanced", "mit"),
    ("cyber_yellow", "LorenzH/juliet_test_suite_c_1_3", "cc0-1.0"),
    ("cyber_yellow", "MickyMike/cvefixes_bigvul", "mit"),
    ("cyber_yellow", "Code-TREAT/PrimeVul-Paired_original_lite", "mit"),
    ("devsecops_coding", "SWE-bench/SWE-bench_Multilingual", "mit"),
    ("devsecops_coding", "SWE-bench/SWE-smith", "mit"),
    ("devsecops_coding", "SWE-bench-Live/SWE-bench-Live", "mit"),
    ("devsecops_coding", "SWE-bench-Live/MultiLang", "mit"),
    ("devsecops_coding", "SWE-bench-Live/repo-build-test-benchmark", "cc-by-4.0"),
    ("devsecops_coding", "LiberCoders/FeatureBench", "mit"),
    ("devsecops_coding", "AYI-NEDJIMI/k8s-security-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/sbom-compliance-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/cloud-security-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/kubernetes-security", "apache-2.0"),
    ("devsecops_coding", "alirezaaminzadeh/vuln-remediation-vulnerabilities", "apache-2.0"),
    ("devsecops_coding", "Masterbtc/Kubernetes_documentation", "apache-2.0"),
    ("devsecops_coding", "SWE-bench/SWE-smith-py", "mit"),
    ("devsecops_coding", "SWE-bench/SWE-smith-go", "mit"),
    ("devsecops_coding", "nebius/SWE-bench-extra", "cc-by-4.0"),
    ("devsecops_coding", "nebius/Longtail-SWE", "cc-by-4.0"),
    ("devsecops_coding", "ScaleAI/MCP-Atlas", "cc-by-4.0"),
    ("devsecops_coding", "SWE-bench-Live/OS-bench", "cc-by-4.0"),
    ("devsecops_coding", "nvidia/When2Call", "cc-by-4.0"),
    ("devsecops_coding", "AYI-NEDJIMI/oauth-api-security-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/owasp-top10-en", "apache-2.0"),
    ("devsecops_coding", "alirezaaminzadeh/agentshield-bench", "apache-2.0"),
    ("devsecops_coding", "galcan/terraform_sec", "apache-2.0"),
    ("devsecops_coding", "SASVAAI/terraform-multicloud", "cc-by-4.0"),
    ("devsecops_coding", "AYI-NEDJIMI/devsecops-pipeline-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/supply-chain-security", "apache-2.0"),
    ("devsecops_coding", "nebius/SWE-rebench-V2", "cc-by-4.0"),
    ("devsecops_coding", "nebius/SWE-rebench", "cc-by-4.0"),
    ("devsecops_coding", "R2E-Gym/R2E-Gym-Subset", "apache-2.0"),
    ("devsecops_coding", "mteb/MultiSWEbenchRR", "mit"),
    ("devsecops_coding", "minpeter/bfcl-v1-non-live-ast-parsed", "apache-2.0"),
    ("devsecops_coding", "Lego-X/Lego-RL-SWE-Bench-Verified", "mit"),
    ("devsecops_coding", "rycerzes/swe-rebench-v2.1-rl-isolated-1k", "cc-by-4.0"),
    ("devsecops_coding", "SWE-Factory/SWE-Factory-Gym", "mit"),
    ("devsecops_coding", "R2E-Gym/R2E-Gym-V1", "apache-2.0"),
    ("devsecops_coding", "SWE-bench-Live/Windows", "mit"),
    ("devsecops_coding", "ByteDance/PatchEval", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/supply-chain-attacks-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/cis-controls-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/nist-csf-en", "apache-2.0"),
    ("devsecops_coding", "mjbommar/linux-cve-dossiers", "cc-by-4.0"),
    ("devsecops_coding", "aelhalili/bash-commands-dataset", "mit"),
    ("devsecops_coding", "mecha-org/linux-command-dataset", "apache-2.0"),
    ("devsecops_coding", "nvidia/SWE-Zero-openhands-trajectories", "cc-by-4.0"),
    ("devsecops_coding", "nvidia/SWE-Hero-openhands-trajectories", "cc-by-4.0"),
    ("devsecops_coding", "nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "cc-by-4.0"),
    ("devsecops_coding", "AYI-NEDJIMI/post-quantum-crypto-en", "apache-2.0"),
    ("devsecops_coding", "AYI-NEDJIMI/ai-code-multimodal-en", "apache-2.0"),
    ("devsecops_coding", "alexar76/histor-mcp-tool-definitions", "cc-by-4.0"),
    ("devsecops_coding", "mjbommar/linux-security-meanfield", "cc-by-4.0"),
    ("devsecops_coding", "ayshajavd/code-security-vulnerability-dataset", "apache-2.0"),
    ("devsecops_coding", "nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1", "cc-by-4.0"),
    ("devsecops_coding", "gemmozero/mcp-tool-change-events", "cc-by-4.0"),
    ("devsecops_coding", "AgenticResourceDiscovery/verified-mcp-tools", "cc-by-4.0"),
    ("devsecops_coding", "IntelligenceLab/Long-Horizon-Terminal-Bench", "apache-2.0"),
    ("devsecops_coding", "noodcon/TerminalBench-DockerLess", "mit"),
    ("devsecops_coding", "fevziegeyurtsevenler/mcp-tool-poisoning", "apache-2.0"),
    ("devsecops_coding", "msaleme/mcp-tool-poisoning-fixtures", "apache-2.0"),
    ("devsecops_coding", "alirezaaminzadeh/secembed-pairs", "mit"),
    ("cyber_blue", "witfoo/precinct6-cybersecurity-100m", "apache-2.0"),
    ("cyber_red", "3nesdeniz/english-prompt-injection-3k", "cc-by-4.0"),
    ("cyber_red", "darkknight25/KALI_LINUX_TOOLKIT_DATASET", "mit"),
    ("cyber_red", "darkknight25/polyglot_paylods_datasets", "mit"),
    ("cyber_purple", "JR87/Mitre_Attacks_Framework_Dataset", "mit"),
    ("cyber_yellow", "sudhanshusiwan/vulnerability-triage-counterfactuals", "apache-2.0"),
    ("cyber_yellow", "AgileRLArena/vulnerability-scores-cvss-v3", "cc-by-4.0"),
    ("cyber_yellow", "Leopo1d/OpenVul_CWE_Hierarchical_Mapping", "apache-2.0"),
    ("devsecops_coding", "pyuvraj/bfcl-v4-jev-routing", "apache-2.0"),
    ("devsecops_coding", "autoiac-project/iac-eval", "cc-by-4.0"),
    ("devsecops_coding", "iac-eval-v2/iac-eval-v2", "apache-2.0"),
    ("devsecops_coding", "Snaseem2026/iac-drift-pairs", "apache-2.0"),
    ("devsecops_coding", "jniecko/ebpf-k8s-attack-detection", "cc-by-4.0"),
    ("devsecops_coding", "PrimeIntellect/SWE-rebench-V2-Filtered-Verified", "cc-by-4.0"),
    ("devsecops_coding", "AriaAICompany/sbom-scenarios", "cc-by-4.0"),
    ("devsecops_coding", "evalstate/mcp-clients", "mit"),
    ("cyber_red", "7h3-R3v3n4n7/pentest-agent-dataset-chatml", "apache-2.0"),
    ("cyber_red", "Waiper/ExploitDB_DataSet", "mit"),
    ("devsecops_coding", "harborframework/terminal-bench", "apache-2.0"),
    ("devsecops_coding", "nvidia/Nemotron-Cascade-RL-SWE", "cc-by-4.0"),
    ("thai_nlp_code", "atyko/rag_thai_laws", "mit"),
    ("devsecops_coding", "SEC-bench/SEC-bench", "mit"),
    ("devsecops_coding", "SEC-bench/SEC-bench-Pro", "apache-2.0"),
    ("devsecops_coding", "SEC-bench/Seed", "mit"),
    ("devsecops_coding", "colin/PrimeVul", "mit"),
    ("devsecops_coding", "ChamaraVishwajithRajapaksha/Code_Vulnerability_Dataset", "mit"),
    ("devsecops_coding", "whitecircle/swe-rebench-v2-clean-python-tasks", "cc-by-4.0"),
    ("devsecops_coding", "OpenAgentLab/SWE-Bench_Verified_ABS", "apache-2.0"),
    ("thai_nlp_code", "aisingapore/WangchanLION-Web", "odc-by"),
    ("thai_speech", "MERaLiON/sea_audiobench_datasets_ST", "cc-by-4.0"),
    ("thai_speech", "SeaLLMs/SeaBench-Audio", "apache-2.0"),
    ("cyber_red", "neuralchemy/prompt-injection-technique", "apache-2.0"),
    ("devsecops_coding", "marin-community/swe-rebench-v2-CodeWorldModeling", "cc-by-4.0"),
    ("devsecops_coding", "Lottolabs/terminal-bench-2.1-qwen3.8-27b-traces", "mit"),
    ("rag_frontier", "mteb/Vidore3IndustrialQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("devsecops_coding", "csoai/gspc-mcp", "cc-by-4.0"),
    ("devsecops_coding", "ijakenorton/cvefixes_for_ml", "mit"),
    ("rag_frontier", "mteb/FinQARetrieval", "mit"),
    ("rag_frontier", "mteb/Vidore3ComputerScienceBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceEnBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3EnergyBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3IndustrialBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PhysicsBM25sReranking.v2", "cc-by-4.0"),
    ("cyber_blue", "alirezaaminzadeh/soc-playbook-rag-corpus", "apache-2.0"),
    ("cyber_blue", "lacg030175/UNSW-NB15", "cc-by-4.0"),
    ("cyber_purple", "alirezaaminzadeh/cve-riskrank", "mit"),
    ("cyber_red", "jasonzhuyansen/agent-skills-security-grades", "cc-by-4.0"),
    ("cyber_red", "walledai/TDC23-RedTeaming", "mit"),
    ("cyber_yellow", "ismailtasdelen/SecureCodePairs", "mit"),
    ("thai_nlp_code", "openthaigpt/lexitron2_prompt_finetune", "apache-2.0"),
    ("thai_nlp_code", "wannaphong/thai_synthetic_math", "cc-by-4.0"),
    ("thai_nlp_code", "wannaphong/thai-top100-task", "cc-by-3.0"),
    ("thai_nlp_code", "cambridgeltl/xcopa", "cc-by-4.0"),
    ("thai_nlp_code", "google/wmt24pp", "apache-2.0"),
    ("devsecops_coding", "rgeada/k8s-resource-prompt-injection", "apache-2.0"),
    ("devsecops_coding", "katta698/hf-model-supply-chain-audit", "cc-by-4.0"),
    ("devsecops_coding", "csoai/mcp-contract-parity", "cc-by-4.0"),
    ("cyber_red", "threatcluster/cve-exploitation-signals", "cc-by-4.0"),
    ("cyber_purple", "threatcluster/ransomware-leak-site-victims", "cc-by-4.0"),
    ("thai_nlp_code", "SeaLLMs/SeaExam", "apache-2.0"),
    ("rag_frontier", "mteb/Vidore3HrBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PharmaceuticalsBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceFrBM25sReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/medical_qa", "cc0-1.0"),
    ("rag_frontier", "mteb/AILA_casedocs", "cc-by-4.0"),
    ("rag_frontier", "mteb/AILA_statutes", "cc-by-4.0"),
    ("rag_frontier", "mteb/legalbench_corporate_lobbying", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3EnergyQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PhysicsQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3HrQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3PharmaceuticalsQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("rag_frontier", "mteb/Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2", "cc-by-4.0"),
    ("cyber_blue", "alirezaaminzadeh/soc-agent-traces-10k", "apache-2.0"),
    ("cyber_blue", "sarimahsan101/hpc-intrusion-dataset", "cc-by-4.0"),
    ("cyber_blue", "AYI-NEDJIMI/zero-trust-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/gdpr-en", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/cve-top100-fr", "apache-2.0"),
    ("thai_speech", "mort666/cv_corpus_v22", "cc0-1.0"),
    ("thai_speech", "ThuraAung1601/scb10x-thai-dialect-isan-dataset-thai-spelling", "apache-2.0"),
    ("thai_nlp_code", "JonusNattapong/lfm3-v10-sovereign-dialects", "apache-2.0"),
    ("cyber_red", "CaiZhiTech/Evaluation-Dataset-of-AI-Agent-Security-Guardrails", "apache-2.0"),
    ("cyber_red", "PurCL/astra-agent-security", "mit"),
    ("cyber_red", "invariantlabs/agent-ctf24-public", "mit"),
    ("cyber_yellow", "prabhatl0dhi/C_C_plus_plus_Patch_Dataset_for_Secure_Code_LLMs", "mit"),
    ("cyber_yellow", "ismailtasdelen/unified-vulnerability-intelligence-dataset", "mit"),
    ("rag_frontier", "allenai/qasper", "cc-by-4.0"),
    ("thai_nlp_code", "wannaphong/thai-magpie-deepseek", "cc-by-3.0"),
    ("cyber_yellow", "Leopo1d/OpenVul_Distilled_Vulnerability_Reasoning_CoTs_from_DeepSeek-R1-0528", "apache-2.0"),
    ("cyber_blue", "ethanolivertroy/nist-cybersecurity-training", "cc0-1.0"),
    ("cyber_blue", "Thcrull/win-exe-malware-analysis", "mit"),
    ("devsecops_coding", "openguardrails/terminal-bench-2.1-deepseek-v4-flash-trajectories", "mit"),
    ("rag_frontier", "mteb/banking77", "mit"),
    ("devsecops_coding", "PolicyLayer/mcp-server-catalogue", "cc-by-4.0"),
    ("devsecops_coding", "glimind/mcp-server-reliability", "cc-by-4.0"),
    ("devsecops_coding", "healthai-hq/mcp-server-grades", "mit"),
    ("devsecops_coding", "quotientai/limbic-eval-tool-use-mcp", "mit"),
    ("devsecops_coding", "AriaAICompany/iac-terraform-lab", "cc-by-4.0"),
    ("devsecops_coding", "Snaseem2026/devops-predictive-logs", "mit"),
    ("devsecops_coding", "aptdot/cicd-pipeline-manifests", "cc0-1.0"),
    ("devsecops_coding", "AYI-NEDJIMI/sbom-compliance-fr", "apache-2.0"),
    ("devsecops_coding", "CyberMax-tools/pingroll-mcp-server-uptime", "cc0-1.0"),
    ("devsecops_coding", "Veduis/mcp-server-index", "cc-by-4.0"),
    ("devsecops_coding", "tanod/mcp-registry-servers", "cc-by-4.0"),
    ("thai_speech", "FluidInference/fleurs-full", "cc-by-4.0"),
    ("thai_nlp_code", "nassimjp/pashto-thai-parallel-corpus", "cc-by-4.0"),
    ("thai_nlp_code", "beijizhidayww/wfile-asia-public-notice-dataset", "cc-by-4.0"),
    ("thai_nlp_code", "evchu/thailand-ev-registrations", "cc-by-4.0"),
    ("cyber_red", "3nesdeniz/turkish-prompt-injection-1k", "cc-by-4.0"),
    ("cyber_yellow", "Karmane/cisa-kev-cvss-epss-remediation-priority", "cc-by-4.0"),
    ("cyber_yellow", "ismailtasdelen/cvss-v4-qa", "mit"),
    ("cyber_yellow", "regularpooria/NVD_CVE_699_Dataset", "apache-2.0"),
    ("cyber_yellow", "Tenebrae/cvss31vectors", "mit"),
    ("cyber_purple", "ai-agent-security-lab/autonomous-ai-agent-security-incidents-2026", "cc-by-4.0"),
    ("cyber_purple", "DivyaKarotra/agent-firewall-benchmark", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/supply-chain-attacks-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/nist-csf-fr", "apache-2.0"),
    ("cyber_blue", "AYI-NEDJIMI/cis-controls-fr", "apache-2.0"),
    ("thai_speech", "doanhlt/cabin-asr-distill-data", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/blackboard_treebank_prompt", "cc-by-3.0"),
    ("thai_nlp_code", "Zeronicos/thai-tourist-attraction-text", "odc-by"),
    ("thai_nlp_code", "kalixlouiis/OmniL2L-Myanmar-Thai", "cc-by-4.0"),
    ("rag_frontier", "mteb/T2Retrieval", "apache-2.0"),
    ("rag_frontier", "isaacus/contractual-clause-retrieval", "cc-by-4.0"),
    ("rag_frontier", "isaacus/australian-tax-guidance-retrieval", "cc-by-4.0"),
    ("rag_frontier", "isaacus/singaporean-judicial-keywords", "cc-by-4.0"),
    ("rag_frontier", "isaacus/uk-legislative-long-titles", "cc-by-4.0"),
    ("rag_frontier", "isaacus/irish-legislative-summaries", "cc-by-4.0"),
    ("rag_frontier", "isaacus/echr-retrieval", "cc-by-4.0"),
    ("rag_frontier", "isaacus/mteb-BillSumUS", "cc0-1.0"),
    ("rag_frontier", "ddrg/math_formula_retrieval", "cc-by-4.0"),
    ("rag_frontier", "clarin-pl/polichat-rag-evaluation", "cc-by-4.0"),
    ("cyber_red", "dpevzner/Cybersecurity_Reasoning_Dataset", "apache-2.0"),
    ("cyber_red", "wambosec/prompt-injections", "mit"),
    ("cyber_yellow", "Helinity/python-security-benchmark", "apache-2.0"),
    ("cyber_yellow", "samliumay/turkish_cyber_security_controls_benchmark", "mit"),
    ("thai_nlp_code", "pythainlp/thai_usembassy_th2en_prompt", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thai_usembassy_en2th_prompt", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/wisesight_sentiment_prompt", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thailand-policy-statements", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/thai-open-data-go-th", "cc-by-3.0"),
    ("cyber_red", "alirezaaminzadeh/pentestbrief-findings-corpus", "mit"),
    ("rag_frontier", "emretheus/jev-rag-benchmark", "mit"),
    ("devsecops_coding", "AYI-NEDJIMI/devsecops-pipeline-fr", "apache-2.0"),
    ("devsecops_coding", "automatelab/mcp-servers-catalog", "cc-by-4.0"),
    ("devsecops_coding", "ahmedhus22/python-static-analysis-linting", "mit"),
    ("devsecops_coding", "vchirrav/github-actions-provenance-signed-untampered", "apache-2.0"),
    ("thai_nlp_code", "google/smol", "cc-by-4.0"),
    ("thai_nlp_code", "airesearch/CMDF_VISTEC", "cc-by-4.0"),
    ("thai_speech", "B-K/thai-w2p-ipa", "apache-2.0"),
    ("thai_nlp_code", "AIAT/EXP-thai2sql", "apache-2.0"),
    ("thai_nlp_code", "pythainlp/thai-oldbooks", "cc0-1.0"),
    ("rag_frontier", "isaacus/mleb-lexam", "cc-by-4.0"),
    ("rag_frontier", "isaacus/mleb-scalr", "cc-by-4.0"),
    ("rag_frontier", "isaacus/license-tldr-retrieval", "cc-by-3.0"),
    ("rag_frontier", "isaacus/mteb-BillSumCA", "cc0-1.0"),
    ("rag_frontier", "isaacus/mteb-GovReport", "cc-by-4.0"),
    ("rag_frontier", "isaacus/mteb-EXCEPTIUS-en", "cc0-1.0"),
    ("rag_frontier", "ibm-research/MultiHierttRetrieval", "cc-by-4.0"),
    ("rag_frontier", "deepset/covid_qa_deepset", "apache-2.0"),
    ("cyber_purple", "AYI-NEDJIMI/security-tool-benchmarks-en", "mit"),
    ("cyber_purple", "AYI-NEDJIMI/security-tool-benchmarks-fr", "mit"),
    ("cyber_purple", "AriaAICompany/threat-intel-reports", "cc-by-4.0"),
    ("cyber_purple", "pyToshka/attacks-daily", "bsd-3-clause"),
    ("cyber_blue", "AriaAICompany/aria-soc-cases", "cc-by-4.0"),
    ("cyber_blue", "AriaAICompany/incident-rag-runbooks", "cc-by-4.0"),
    ("cyber_blue", "AriaAICompany/timeline-lab", "cc-by-4.0"),
    ("cyber_blue", "AriaAICompany/dns-lab", "cc-by-4.0"),
    ("cyber_blue", "pyToshka/cyber-security-events-full", "bsd-3-clause"),
    ("cyber_red", "AriaAICompany/prompt-guard-lab", "cc-by-4.0"),
    ("cyber_red", "AriaAICompany/rag-boundary-lab", "cc-by-4.0"),
    ("cyber_yellow", "GitmateAI/solidity_vulnerability_audit_dataset", "apache-2.0"),
    ("cyber_yellow", "AriaAICompany/vuln-priority-lab", "cc-by-4.0"),
    ("thai_nlp_code", "pythainlp/thaigov-v2-corpus-22032023", "cc0-1.0"),
    ("thai_nlp_code", "pythainlp/tlcv2.0_oa", "mit"),
    ("thai_nlp_code", "wannaphong/thai-english-transliteration-dictionary", "cc-by-4.0"),
    ("thai_nlp_code", "mteb/amazon_massive_intent", "apache-2.0"),
    ("thai_nlp_code", "mteb/amazon_massive_scenario", "apache-2.0"),
    ("devsecops_coding", "F-A-I-L/bash-instruct-55k", "apache-2.0"),
    ("devsecops_coding", "Vinkius/mcp-registry", "cc0-1.0"),
    ("devsecops_coding", "Trae1ounG/SWE-Touch", "mit"),
    ("thai_nlp_code", "pythainlp/oasst2_dpo_pairs_enth", "apache-2.0"),
    ("thai_nlp_code", "pythainlp/thai-it-books", "cc-by-3.0"),
    ("thai_speech", "McGill-NLP/speech-translation-and-summarization", "cc-by-4.0"),
]

_EXCLUDED_ROW_CIDS = (
    {k.lower() for k in cf.SFT_WEIGHT_TRAP_EXCLUSIONS}
    | {k.lower() for k in cf.QUARANTINED_REUPLOADS}
    | {k.lower() for k in cf.VERIFIED_SHAREALIKE_ITEMS}
)
_seen_verified_ds = set()
_filtered_verified_sources = []
for _vc, _vds, _vlic in VERIFIED_HF_ROW_SOURCES:
    _vk = _vds.lower()
    if _vk in _seen_verified_ds or f"hf-dataset:{_vk}" in _EXCLUDED_ROW_CIDS:
        continue
    _seen_verified_ds.add(_vk)
    _filtered_verified_sources.append((_vc, _vds, _vlic))
VERIFIED_HF_ROW_SOURCES = _filtered_verified_sources


class RowDedupDB:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        self.conn.execute("PRAGMA busy_timeout=60000")
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS rows (
                row_id TEXT PRIMARY KEY,
                text_sha256 TEXT NOT NULL,
                category TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_row_sha ON rows(text_sha256)")
        self.conn.commit()

    def seen_or_add(self, row_id, text_blob, category, source):
        sha = hashlib.sha256(cf.norm_text(_dedup_payload(text_blob)).encode("utf-8")).hexdigest()
        if self.conn.execute("SELECT 1 FROM rows WHERE row_id = ? OR text_sha256 = ?", (row_id, sha)).fetchone():
            return True
        self.conn.execute(
            "INSERT OR IGNORE INTO rows (row_id, text_sha256, category, source, created_at) VALUES (?, ?, ?, ?, ?)",
            (row_id, sha, category, source, datetime.now(timezone.utc).isoformat()),
        )
        return False

    def commit(self):
        self.conn.commit()

    def total_rows(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM rows").fetchone()[0])

    def counts_by_category(self):
        return {cat: cnt for cat, cnt in self.conn.execute("SELECT category, COUNT(*) FROM rows GROUP BY category").fetchall()}

    def close(self):
        self.conn.commit()
        self.conn.close()


def _hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and tok.strip().startswith("hf_"):
        return tok.strip()
    for hf_bin in (shutil.which("hf"), "/opt/homebrew/bin/hf", "/usr/local/bin/hf"):
        if hf_bin and os.path.exists(hf_bin):
            try:
                r = subprocess.run([hf_bin, "auth", "token"], capture_output=True, text=True, timeout=5)
                if r.returncode == 0 and r.stdout.strip().startswith("hf_"):
                    return r.stdout.strip()
            except Exception:
                pass
    return ""


def _http_json_with_headers(url, headers=None, timeout=25):
    hdrs = {"User-Agent": cf.USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8", errors="replace"))
        link = r.headers.get("Link") or ""
        return body, link


def _harvest_cisa_kev(staging, row_db, state):
    if state.get("cisa_kev_version") == datetime.now(timezone.utc).strftime("%Y-%m-%d"):
        return 0
    url = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
    try:
        data, _ = _http_json_with_headers(url, timeout=25)
    except Exception:
        return 0
    vulns = data.get("vulnerabilities") or []
    ds_rows, rag_rows, sft_rows = [], [], []
    for v in vulns:
        cve = str(v.get("cveID") or "").strip()
        if not cve:
            continue
        vendor = v.get("vendorProject", "")
        prod = v.get("product", "")
        vname = v.get("vulnerabilityName", "")
        desc = v.get("shortDescription", "")
        action = v.get("requiredAction", "")
        ransom = v.get("knownRansomwareCampaignUse", "Unknown")
        added = v.get("dateAdded", "")
        cwes = ", ".join(v.get("cwes") or [])
        text = (
            f"CVE: {cve} ({vname})\nVendor/Product: {vendor} / {prod}\n"
            f"Date Added: {added} | Ransomware Campaign Use: {ransom} | CWEs: {cwes or 'N/A'}\n"
            f"Vulnerability Description: {desc}\nRequired Remediation Action: {action}"
        )
        rid = f"cisa-kev:{cve}"
        if row_db.seen_or_add(rid, text, "cyber_blue", "cisa-kev"):
            continue
        clean_text = cf.redact(text)
        ds_rows.append({"id": rid, "cve": cve, "vendor": vendor, "product": prod, "cwes": v.get("cwes") or [], "ransomware": ransom, "description": cf.redact(desc), "action": cf.redact(action), "license": "cc0-1.0"})
        rag_rows.append({"id": rid, "category": "cyber_blue", "source": "cisa-kev", "title": f"{cve}: {vname}", "url": f"https://nvd.nist.gov/vuln/detail/{cve}", "license": "cc0-1.0", "license_bucket": "free_commercial", "text": clean_text})
        sft_rows.append({
            "id": rid,
            "category": "cyber_blue",
            "source": "cisa-kev",
            "license": "cc0-1.0",
            "messages": [
                {"role": "user", "content": f"Analyze active exploitation status, affected product, and mandatory CISA remediation for {cve} ({vendor} {prod})."},
                {"role": "assistant", "content": clean_text},
            ],
        })
    cf.append_jsonl(staging / "datasets" / "cyber_blue" / "cisa_kev.jsonl", ds_rows)
    cf.append_jsonl(staging / "rag" / "cyber_blue" / "corpus_chunks.jsonl", rag_rows)
    cf.append_jsonl(staging / "finetune" / "cyber_blue" / "corpus_sft.jsonl", sft_rows)
    row_db.commit()
    state["cisa_kev_version"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return len(ds_rows)


def _harvest_mitre_attack_stix(staging, row_db, state):
    if state.get("mitre_attack_done"):
        return 0
    url = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"
    try:
        data, _ = _http_json_with_headers(url, timeout=60)
    except Exception:
        return 0
    objs = data.get("objects") or []
    added = 0
    rag_red, sft_red, rag_blue, ds_rows = [], [], [], []
    for obj in objs:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        name = str(obj.get("name") or "").strip()
        desc = str(obj.get("description") or "").strip()
        det = str(obj.get("x_mitre_detection") or "").strip()
        if not name or len(desc) < 80:
            continue
        ext_id = ""
        ext_url = ""
        for ref in obj.get("external_references") or []:
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                ext_id = ref["external_id"]
                ext_url = ref.get("url", "")
                break
        if not ext_id:
            continue
        phases = [p.get("phase_name", "") for p in (obj.get("kill_chain_phases") or []) if p.get("phase_name")]
        platforms = obj.get("x_mitre_platforms") or []
        text = (
            f"MITRE ATT&CK Technique {ext_id}: {name}\n"
            f"Tactics: {', '.join(phases)} | Platforms: {', '.join(platforms)}\n\n"
            f"Description:\n{desc[:3000]}\n\n"
            + (f"Detection Guidance:\n{det[:1800]}" if det else "")
        )
        rid = f"mitre-attack:{ext_id}"
        if row_db.seen_or_add(rid, text, "cyber_red", "mitre-attack-stix"):
            continue
        clean_text = _redact_all(text)
        ds_rows.append({"id": rid, "technique_id": ext_id, "name": name, "tactics": phases, "platforms": platforms, "text": clean_text, "url": ext_url, "license": "apache-2.0"})
        rag_red.append({"id": rid, "category": "cyber_red", "source": "mitre-attack-stix", "title": f"{ext_id} - {name}", "url": ext_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean_text})
        if det:
            rag_blue.append({"id": f"{rid}:detect", "category": "cyber_blue", "source": "mitre-attack-stix", "title": f"Detection for {ext_id} ({name})", "url": ext_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean_text})
        sft_red.append({
            "id": rid,
            "category": "cyber_red",
            "source": "mitre-attack-stix",
            "license": "apache-2.0",
            "messages": [
                {"role": "user", "content": f"Explain MITRE ATT&CK technique {ext_id} ({name}), affected platforms, adversary behavior, and defensive detection strategies."},
                {"role": "assistant", "content": clean_text},
            ],
        })
        added += 1

    cf.append_jsonl(staging / "datasets" / "cyber_red" / "mitre_attack_enterprise.jsonl", ds_rows)
    cf.append_jsonl(staging / "rag" / "cyber_red" / "corpus_chunks.jsonl", rag_red)
    cf.append_jsonl(staging / "rag" / "cyber_blue" / "corpus_chunks.jsonl", rag_blue)
    cf.append_jsonl(staging / "finetune" / "cyber_red" / "corpus_sft.jsonl", sft_red)
    row_db.commit()
    if added > 0:
        state["mitre_attack_done"] = True
    return added


def _harvest_mitre_atlas(staging, row_db, state):
    """Harvest official Apache-2.0 MITRE ATLAS AI/LLM adversary techniques, mitigations & case studies."""
    if state.get("mitre_atlas_done"):
        return 0
    try:
        import yaml
    except ImportError:
        return 0
    url = "https://raw.githubusercontent.com/mitre-atlas/atlas-data/main/dist/ATLAS.yaml"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": cf.USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = yaml.safe_load(r.read().decode("utf-8", errors="replace")) or {}
    except Exception:
        return 0

    matrices = data.get("matrices") or []
    matrix = matrices[0] if matrices and isinstance(matrices[0], dict) else {}
    tactics_map = {str(t.get("id") or ""): str(t.get("name") or "") for t in (matrix.get("tactics") or []) if isinstance(t, dict)}
    ds_rows, rag_red, rag_blue, sft_red = [], [], [], []
    added = 0

    for tech in matrix.get("techniques") or []:
        if not isinstance(tech, dict):
            continue
        tid = str(tech.get("id") or "").strip()
        name = str(tech.get("name") or "").strip()
        desc = str(tech.get("description") or "").strip()
        if not tid or not name or len(desc) < 40:
            continue
        t_names = [tactics_map.get(str(x), str(x)) for x in (tech.get("tactics") or [])]
        t_url = f"https://atlas.mitre.org/techniques/{urllib.parse.quote(tid)}"
        text = (
            f"MITRE ATLAS AI Threat Technique {tid}: {name}\n"
            + (f"Tactics: {', '.join(t_names)}\n" if t_names else "")
            + f"\nDescription:\n{desc[:3200]}"
        )
        rid = f"mitre-atlas:{tid}"
        if row_db.seen_or_add(rid, text, "cyber_red", "mitre-atlas"):
            continue
        clean = _redact_all(text)
        ds_rows.append({"id": rid, "atlas_id": tid, "kind": "technique", "name": name, "tactics": t_names, "url": t_url, "license": "apache-2.0", "text": clean})
        rag_red.append({"id": rid, "category": "cyber_red", "source": "mitre-atlas", "title": f"{tid} - {name}", "url": t_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean})
        sft_red.append({
            "id": rid,
            "category": "cyber_red",
            "source": "mitre-atlas",
            "license": "apache-2.0",
            "messages": [
                {"role": "user", "content": f"Explain MITRE ATLAS AI/LLM adversarial technique {tid} ({name}), its tactics, and how red teams assess it."},
                {"role": "assistant", "content": clean},
            ],
        })
        added += 1

    for mit in matrix.get("mitigations") or []:
        if not isinstance(mit, dict):
            continue
        mid = str(mit.get("id") or "").strip()
        name = str(mit.get("name") or "").strip()
        desc = str(mit.get("description") or "").strip()
        if not mid or not name or len(desc) < 40:
            continue
        m_url = f"https://atlas.mitre.org/mitigations/{urllib.parse.quote(mid)}"
        text = f"MITRE ATLAS AI Mitigation {mid}: {name}\n\nMitigation Guidance:\n{desc[:3200]}"
        rid = f"mitre-atlas:{mid}"
        if row_db.seen_or_add(rid, text, "cyber_red", "mitre-atlas"):
            continue
        clean = _redact_all(text)
        ds_rows.append({"id": rid, "atlas_id": mid, "kind": "mitigation", "name": name, "url": m_url, "license": "apache-2.0", "text": clean})
        rag_red.append({"id": rid, "category": "cyber_red", "source": "mitre-atlas", "title": f"{mid} - {name}", "url": m_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean})
        rag_blue.append({"id": f"{rid}:blue", "category": "cyber_blue", "source": "mitre-atlas", "title": f"ATLAS Mitigation {mid} ({name})", "url": m_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean})
        sft_red.append({
            "id": rid,
            "category": "cyber_red",
            "source": "mitre-atlas",
            "license": "apache-2.0",
            "messages": [
                {"role": "user", "content": f"Describe MITRE ATLAS mitigation {mid} ({name}) and how to harden AI/LLM systems against adversarial threats."},
                {"role": "assistant", "content": clean},
            ],
        })
        added += 1

    for cs in data.get("case-studies") or []:
        if not isinstance(cs, dict):
            continue
        cid = str(cs.get("id") or "").strip()
        name = str(cs.get("name") or "").strip()
        summary = str(cs.get("summary") or "").strip()
        if not cid or not name or len(summary) < 60:
            continue
        target = str(cs.get("target") or "").strip()
        proc_lines = []
        for step in (cs.get("procedure") or [])[:12]:
            if isinstance(step, dict):
                st_t = str(step.get("technique") or "").strip()
                st_d = str(step.get("description") or "").strip()
                if st_t or st_d:
                    proc_lines.append(f"- [{st_t}] {st_d[:300]}")
        c_url = f"https://atlas.mitre.org/studies/{urllib.parse.quote(cid)}"
        text = (
            f"MITRE ATLAS Case Study {cid}: {name}\n"
            + (f"Target System: {target}\n" if target else "")
            + f"\nSummary:\n{summary[:2200]}\n"
            + ("\nAttack Procedure:\n" + "\n".join(proc_lines) if proc_lines else "")
        )
        rid = f"mitre-atlas:{cid}"
        if row_db.seen_or_add(rid, text, "cyber_red", "mitre-atlas"):
            continue
        clean = _redact_all(text)
        ds_rows.append({"id": rid, "atlas_id": cid, "kind": "case_study", "name": name, "target": target, "url": c_url, "license": "apache-2.0", "text": clean})
        rag_red.append({"id": rid, "category": "cyber_red", "source": "mitre-atlas", "title": f"{cid} - {name}", "url": c_url, "license": "apache-2.0", "license_bucket": "free_commercial", "text": clean})
        sft_red.append({
            "id": rid,
            "category": "cyber_red",
            "source": "mitre-atlas",
            "license": "apache-2.0",
            "messages": [
                {"role": "user", "content": f"Analyze MITRE ATLAS real-world AI attack case study {cid} ({name}), including target, summary, and adversarial procedure."},
                {"role": "assistant", "content": clean},
            ],
        })
        added += 1

    cf.append_jsonl(staging / "datasets" / "cyber_red" / "mitre_atlas.jsonl", ds_rows)
    cf.append_jsonl(staging / "rag" / "cyber_red" / "corpus_chunks.jsonl", rag_red)
    cf.append_jsonl(staging / "rag" / "cyber_blue" / "corpus_chunks.jsonl", rag_blue)
    cf.append_jsonl(staging / "finetune" / "cyber_red" / "corpus_sft.jsonl", sft_red)
    row_db.commit()
    if added > 0:
        state["mitre_atlas_done"] = True
    return added


def _harvest_mitre_d3fend(staging, row_db, state):
    """Harvest official MIT-licensed MITRE D3FEND defensive techniques & countermeasures."""
    if state.get("mitre_d3fend_done"):
        return 0
    url = "https://d3fend.mitre.org/ontologies/d3fend.json"
    try:
        data, _ = _http_json_with_headers(url, timeout=45)
    except Exception:
        return 0
    graph = data.get("@graph") or []
    ds_rows, rag_blue, rag_purple, sft_blue, sft_purple = [], [], [], [], []
    added = 0
    for node in graph:
        if not isinstance(node, dict):
            continue
        d3f_id = str(node.get("d3f:d3fend-id") or "").strip()
        if not d3f_id:
            continue
        label_raw = node.get("rdfs:label") or ""
        label = label_raw.get("@value", "") if isinstance(label_raw, dict) else str(label_raw)
        label = label.strip()
        defn_raw = node.get("d3f:definition") or ""
        defn = defn_raw.get("@value", "") if isinstance(defn_raw, dict) else str(defn_raw)
        defn = defn.strip()
        kb_raw = node.get("d3f:kb-article") or ""
        kb = kb_raw.get("@value", "") if isinstance(kb_raw, dict) else str(kb_raw)
        kb = kb.strip()
        if not label or len(defn) < 30:
            continue
        syn = node.get("d3f:synonym") or []
        if isinstance(syn, str):
            syn = [syn]
        elif isinstance(syn, dict):
            syn = [str(syn.get("@value") or "")]
        syn_str = ", ".join(str(s).strip() for s in syn if str(s).strip())
        d3f_url = f"https://d3fend.mitre.org/technique/{urllib.parse.quote(str(node.get('@id') or d3f_id))}"
        text = (
            f"MITRE D3FEND Technique {d3f_id}: {label}\n"
            + (f"Synonyms: {syn_str}\n" if syn_str else "")
            + f"\nDefinition:\n{defn[:2200]}\n"
            + (f"\nKnowledge Base Guidance:\n{kb[:2200]}" if kb else "")
        )
        rid = f"mitre-d3fend:{d3f_id}"
        if row_db.seen_or_add(rid, text, "cyber_blue", "mitre-d3fend"):
            continue
        clean_text = _redact_all(text)
        ds_rows.append({
            "id": rid,
            "d3fend_id": d3f_id,
            "label": label,
            "synonyms": syn_str,
            "url": d3f_url,
            "license": "mit",
            "text": clean_text,
        })
        rag_blue.append({
            "id": rid,
            "category": "cyber_blue",
            "source": "mitre-d3fend",
            "title": f"{d3f_id} - {label}",
            "url": d3f_url,
            "license": "mit",
            "license_bucket": "free_commercial",
            "text": clean_text,
        })
        rag_purple.append({
            "id": f"{rid}:purple",
            "category": "cyber_purple",
            "source": "mitre-d3fend",
            "title": f"D3FEND Countermeasure {d3f_id} ({label})",
            "url": d3f_url,
            "license": "mit",
            "license_bucket": "free_commercial",
            "text": clean_text,
        })
        sft_blue.append({
            "id": rid,
            "category": "cyber_blue",
            "source": "mitre-d3fend",
            "license": "mit",
            "messages": [
                {"role": "user", "content": f"Explain MITRE D3FEND defensive technique {d3f_id} ({label}) and how Blue Team detection engineers apply it."},
                {"role": "assistant", "content": clean_text},
            ],
        })
        sft_purple.append({
            "id": f"{rid}:purple",
            "category": "cyber_purple",
            "source": "mitre-d3fend",
            "license": "mit",
            "messages": [
                {"role": "user", "content": f"Describe how MITRE D3FEND countermeasure {d3f_id} ({label}) strengthens Purple Team detection and defense coverage."},
                {"role": "assistant", "content": clean_text},
            ],
        })
        added += 1

    cf.append_jsonl(staging / "datasets" / "cyber_blue" / "mitre_d3fend.jsonl", ds_rows)
    cf.append_jsonl(staging / "rag" / "cyber_blue" / "corpus_chunks.jsonl", rag_blue)
    cf.append_jsonl(staging / "rag" / "cyber_purple" / "corpus_chunks.jsonl", rag_purple)
    cf.append_jsonl(staging / "finetune" / "cyber_blue" / "corpus_sft.jsonl", sft_blue)
    cf.append_jsonl(staging / "finetune" / "cyber_purple" / "corpus_sft.jsonl", sft_purple)
    row_db.commit()
    if added > 0:
        state["mitre_d3fend_done"] = True
    return added


def _harvest_github_advisories(staging, row_db, state, max_pages=3):
    tok = cf.github_token()
    hdrs = {"Accept": "application/vnd.github+json"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"

    ecosystems = ["pip", "npm", "go", "rust", "maven", "actions"]
    eco_idx = int(state.get("ghsa_eco_idx", 0))
    eco = ecosystems[eco_idx % len(ecosystems)]
    cursor_key = f"ghsa_next_url_{eco}"
    next_url = state.get(cursor_key) or f"https://api.github.com/advisories?type=reviewed&ecosystem={eco}&per_page=100"

    added = 0
    ds_rows, rag_y, rag_d, sft_y = [], [], [], []
    for _ in range(max_pages):
        if not next_url:
            break
        try:
            items, link_hdr = _http_json_with_headers(next_url, headers=hdrs, timeout=25)
        except Exception:
            break
        if not isinstance(items, list) or not items:
            next_url = None
            break
        for adv in items:
            ghsa = str(adv.get("ghsa_id") or "").strip()
            summary = str(adv.get("summary") or "").strip()
            desc = str(adv.get("description") or "").strip()
            if not ghsa or len(desc) < 80:
                continue
            cve = adv.get("cve_id") or ""
            sev = adv.get("severity") or "unknown"
            cwes = [c.get("cwe_id", "") for c in (adv.get("cwes") or []) if isinstance(c, dict) and c.get("cwe_id")]
            vulns = adv.get("vulnerabilities") or []
            pkg_lines = []
            for v in vulns[:5]:
                pkg = (v.get("package") or {}).get("name") or ""
                vrange = v.get("vulnerable_version_range") or ""
                patched = v.get("first_patched_version") or "unpatched"
                if pkg:
                    pkg_lines.append(f"{eco}:{pkg} (vulnerable: {vrange}, patched: {patched})")
            text = (
                f"GitHub Security Advisory: {ghsa}" + (f" ({cve})" if cve else "") + f"\n"
                f"Severity: {sev.upper()} | Ecosystem: {eco} | CWEs: {', '.join(cwes) or 'N/A'}\n"
                f"Summary: {summary}\n"
                f"Affected Packages: {'; '.join(pkg_lines) or eco}\n\n"
                f"Technical Details & Remediation:\n{desc[:3200]}"
            )
            rid = f"ghsa:{ghsa}"
            cat = "devsecops_coding" if eco in ("actions", "go", "rust") else "cyber_yellow"
            if row_db.seen_or_add(rid, text, cat, "github-advisories"):
                continue
            clean_text = _redact_all(text)
            rec = {"id": rid, "ghsa_id": ghsa, "cve_id": cve, "ecosystem": eco, "severity": sev, "cwes": cwes, "summary": _redact_all(summary), "text": clean_text, "url": adv.get("html_url", ""), "license": "cc-by-4.0"}
            ds_rows.append((cat, rec))
            rag_obj = {"id": rid, "category": cat, "source": "github-advisories", "title": f"{ghsa}: {summary[:120]}", "url": adv.get("html_url", ""), "license": "cc-by-4.0", "license_bucket": "free_commercial", "text": clean_text}
            if cat == "cyber_yellow":
                rag_y.append(rag_obj)
            else:
                rag_d.append(rag_obj)
            sft_y.append((cat, {
                "id": rid,
                "category": cat,
                "source": "github-advisories",
                "license": "cc-by-4.0",
                "messages": [
                    {"role": "user", "content": f"Identify the root cause, CWE classification, affected package versions, and remediation steps for security advisory {ghsa} ({summary[:110]})."},
                    {"role": "assistant", "content": clean_text},
                ],
            }))
            added += 1

        m = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        next_url = m.group(1) if m else None

    state[cursor_key] = next_url or ""
    state["ghsa_eco_idx"] = eco_idx + 1

    for cat in ("cyber_yellow", "devsecops_coding"):
        c_ds = [r for c, r in ds_rows if c == cat]
        c_sft = [r for c, r in sft_y if c == cat]
        cf.append_jsonl(staging / "datasets" / cat / "github_advisories.jsonl", c_ds)
        cf.append_jsonl(staging / "finetune" / cat / "corpus_sft.jsonl", c_sft)
    cf.append_jsonl(staging / "rag" / "cyber_yellow" / "corpus_chunks.jsonl", rag_y)
    cf.append_jsonl(staging / "rag" / "devsecops_coding" / "corpus_chunks.jsonl", rag_d)
    row_db.commit()
    return added


def _is_slop_text(s):
    raw = s or ""
    lo = raw.strip().lower()
    if lo in SLOP_PLACEHOLDER_ANSWERS:
        return True
    if raw.count("\ufffd") >= 2 or ("\ufffd" in raw and len(lo) < 200):
        return True
    if cf.SYNTHETIC_STUB_SLOP_RE.search(raw):
        return True
    if REFUSAL_SLOP_RE.search(lo):
        return True
    if HTML_BOILERPLATE_SLOP_RE.search(raw):
        return True
    if THAI_GAMBLING_SPAM_RE.search(raw):
        return True
    return False


def _is_thin_or_echo_sft(q_str, a_str, cat):
    """Filter out bare yes/no/severity labels, empty code stubs, ultra-thin stubs, and query-echo SFT pairs."""
    a_stripped = (a_str or "").strip()
    a_clean = a_stripped.strip("\"'`").strip().rstrip(".!?:").strip().lower()
    if a_clean in TRIVIAL_SFT_ANSWERS:
        return True
    if EMPTY_CODE_STUB_RE.match(a_stripped):
        return True
    min_ans_len = 12 if cat == "thai_nlp_code" else 24
    if len(a_stripped) < min_ans_len:
        return True
    if len(a_stripped) < 80:
        qn = cf.norm_text(q_str or "")
        an = cf.norm_text(a_str or "")
        if qn and (an == qn or (qn in an and len(an) - len(qn) < 20)):
            return True
    return False


def _passes_category_lang_gate(cat, row_obj, combined_text):
    if cat not in ("thai_nlp_code", "thai_speech", "thai_ocr"):
        return True
    lang_val = str(row_obj.get("language") or row_obj.get("lang") or row_obj.get("locale") or "").strip().lower()
    if lang_val and lang_val not in ("th", "tha", "thai", "th-th", "th_th"):
        return False
    if THAI_SCRIPT_RE.search(combined_text or ""):
        return True
    return lang_val in ("th", "tha", "thai", "th-th", "th_th")


def _is_raw_json_candidate_dump(a_str):
    """Reject raw JSON arrays of reranker/annotation dicts (e.g., [{"id":..,"text":..}] or [{"answer":"","meta":..}]) as SFT replies."""
    s = (a_str or "").lstrip()
    if not s.startswith("["):
        return False
    try:
        parsed = json.loads(s)
    except Exception:
        return s.startswith('[{"id":') or s.startswith('[{"answer":')
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        k0 = set(parsed[0].keys())
        if {"id", "text"} <= k0 or {"answer", "meta"} <= k0 or ("answer" in k0 and not str(parsed[0].get("answer") or "").strip()):
            return True
    return False


def _parse_keyed_chat_history(raw_val):
    """Unpack single-key turn lists such as [{"human": "..."}, {"assistant": "..."}] (even JSON-stringified)."""
    items = raw_val
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if not (s.startswith("[") and s.endswith("]")):
            return None
        try:
            items = json.loads(s)
        except Exception:
            return None
    if not isinstance(items, list) or not items:
        return None
    role_map = {"human": "user", "user": "user", "assistant": "assistant", "gpt": "assistant", "bot": "assistant", "system": "system"}
    turns = []
    for entry in items:
        if not isinstance(entry, dict) or len(entry) != 1:
            return None
        k, v = next(iter(entry.items()))
        role = role_map.get(str(k).strip().lower())
        if not role or v is None:
            return None
        c_str = _redact_all(str(v).strip())[:3200]
        if c_str:
            turns.append({"role": role, "content": c_str})
    return turns if turns else None


def _extract_chat_messages(clean_dict):
    raw_msgs = clean_dict.get("messages") or clean_dict.get("conversations") or clean_dict.get("trajectory") or clean_dict.get("trace")
    if isinstance(raw_msgs, str):
        s_raw = raw_msgs.strip()
        if s_raw.startswith("[") and s_raw.endswith("]"):
            try:
                raw_msgs = json.loads(s_raw)
            except Exception:
                raw_msgs = None
        else:
            raw_msgs = None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        # Support keyed multi-turn history in question/input/history + final answer/output
        for qk in ("question", "input", "history", "prompt"):
            hist = _parse_keyed_chat_history(clean_dict.get(qk))
            if hist:
                ans = clean_dict.get("answer") or clean_dict.get("output") or clean_dict.get("response")
                a_str = _redact_all(str(ans).strip())[:3200] if ans is not None else ""
                if a_str and not _is_slop_text(a_str):
                    hist.append({"role": "assistant", "content": a_str})
                has_u = any(m["role"] == "user" and len(m["content"]) >= 4 for m in hist)
                assts = [m["content"] for m in hist if m["role"] == "assistant"]
                if has_u and assts and not all(_is_slop_text(x) or len(x) < 4 for x in assts):
                    return hist
        # Support single-turn capitalized/lowercase System/User/Assistant columns (e.g., All-CVE-Records-Training-Dataset)
        u_col = clean_dict.get("User") if clean_dict.get("User") is not None else clean_dict.get("user")
        a_col = clean_dict.get("Assistant") if clean_dict.get("Assistant") is not None else clean_dict.get("assistant")
        if isinstance(u_col, str) and isinstance(a_col, str):
            u_s = _redact_all(u_col.strip())[:2400]
            a_s = _redact_all(a_col.strip())[:3200]
            if len(u_s) >= 8 and len(a_s) >= 12 and not _is_slop_text(u_s) and not _is_slop_text(a_s):
                s_col = clean_dict.get("System") if clean_dict.get("System") is not None else clean_dict.get("system")
                out_turns = []
                if isinstance(s_col, str) and s_col.strip():
                    out_turns.append({"role": "system", "content": _redact_all(s_col.strip())[:1600]})
                out_turns.append({"role": "user", "content": u_s})
                out_turns.append({"role": "assistant", "content": a_s})
                return out_turns
        return None
    norm = []
    tools_val = clean_dict.get("tools")
    if tools_val and not any(isinstance(m, dict) and str(m.get("role") or m.get("from") or "").strip().lower() == "system" for m in raw_msgs):
        tools_str = tools_val if isinstance(tools_val, str) else json.dumps(tools_val, ensure_ascii=False, default=str)
        tools_str = _redact_all(tools_str.strip())[:1600]
        if tools_str:
            norm.append({"role": "system", "content": f"Available tools: {tools_str}"})
    for m in raw_msgs[:24]:
        if not isinstance(m, dict):
            continue
        role_raw = str(m.get("role") or m.get("from") or "").strip().lower()
        role = {
            "human": "user", "user": "user",
            "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
            "system": "system", "tool": "tool", "observation": "tool",
        }.get(role_raw)
        if not role:
            continue
        content = m.get("content") if m.get("content") is not None else m.get("value")
        c_str = _redact_all(str(content).strip())[:3200] if content is not None else ""
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            tc_str = _redact_all(f"Tool calls: {json.dumps(m['tool_calls'], ensure_ascii=False, default=str)}")[:3200]
            c_str = f"{c_str}\n{tc_str}"[:3200] if c_str else tc_str
        if not c_str:
            continue
        if role == "tool":
            norm.append({"role": "user", "content": f"Tool output: {c_str[:2400]}"})
        else:
            norm.append({"role": role, "content": c_str})
    has_user = any(m["role"] == "user" and len(m["content"]) >= 6 for m in norm)
    asst_msgs = [m["content"] for m in norm if m["role"] == "assistant"]
    if not has_user or not asst_msgs or all(_is_slop_text(a) or len(a) < 4 for a in asst_msgs):
        return None
    return norm


def _row_license_is_free(value):
    """A row's own licence, written as an SPDX id, a full name or a list. What is not recognised is held out."""
    if isinstance(value, (list, tuple)):
        return all(_row_license_is_free(v) for v in value)
    if not isinstance(value, str) or not value.strip():
        return True
    name = re.sub(r"[\s_,()\"]+", "-", value.strip().splitlines()[0].lower()).strip("-")
    short = name.replace("creative-commons-attribution", "cc-by").replace("creative-commons-zero", "cc0")
    short = re.sub(r"^the-|-licen[cs]e\b|-version\b|-(?:international|universal|unported)\b|-new-or-revised|-simplified", "", short)
    short = re.sub(r"-v(?=\d)", "-", short)
    return any(cf.classify_license(n)[0] == "free_commercial" for n in (name, short))


def _row_to_rag_and_sft(cat, ds_name, lic, row_idx, row_obj):
    if not isinstance(row_obj, dict):
        return None, None
    for _lk in ("license", "license_name", "repo_license", "spdx_id"):
        if not _row_license_is_free(row_obj.get(_lk)):
            return None, None
    # Strip binary audio/image dicts, UTF-8 BOM key prefixes, dense float vectors, and compressed test blobs
    clean_dict = {}
    _stripped_vector_field = False
    for k, v in row_obj.items():
        k_clean = k.lstrip("\ufeff") if isinstance(k, str) else k
        k_lo = str(k_clean).lower()
        if k_lo in ("private_test_cases", "image_bytes", "audio_bytes", "techniques_derived"):
            continue
        if (k_lo in _VECTOR_FIELD_NAMES and isinstance(v, list)) or _is_dense_numeric_vector(v):
            _stripped_vector_field = True
            continue
        if isinstance(v, dict) and ("bytes" in v or "array" in v):
            continue
        if isinstance(v, (bytes, bytearray)):
            continue
        clean_dict[k_clean] = v
    if _stripped_vector_field:
        has_substantive_text = any(
            isinstance(v, str) and len(v.strip()) >= 24 and not _OPAQUE_ID_TOKEN_RE.match(v.strip())
            for v in clean_dict.values()
        )
        if not has_substantive_text:
            return None, None

    # 1. Native chat / multi-turn messages, conversations, trajectory or JSON trace schema
    chat_msgs = _extract_chat_messages(clean_dict)
    if chat_msgs:
        joined = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat_msgs)
        if not _passes_category_lang_gate(cat, clean_dict, joined):
            return None, None
        if cf.SYNTHETIC_STUB_SLOP_RE.search(joined):
            return None, None
        if _is_non_cyber_safety_redteam_row(cat, clean_dict, joined):
            return None, None
        rag_body = _format_chat_for_rag(chat_msgs, max_chars=3600)
        rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{rag_body}"
        if clean_dict.get("success") is False:
            return rag_text, None
        if ds_name.lower() == "jason-oneal/mitre-stix-cve-exploitdb-dataset-alpaca-chatml-harmony" and re.search(r"exploit[-_ ]?db|exploit\s+evidence\s*\(", joined, re.I):
            return rag_text, None
        return rag_text, chat_msgs

    # 1b. Inline chat-tagged text (e.g., ALEA <|start|><|user|>...<|eot|><|assistant|>...<|eot|>) or prompt_chars split
    raw_text_field = clean_dict.get("text")
    if isinstance(raw_text_field, str) and "<|user|>" in raw_text_field and "<|assistant|>" in raw_text_field:
        turns = re.findall(r"<\|(system|user|assistant)\|>\s*(.*?)(?=<\|eot\|>|<\|end\|>|<\|(?:system|user|assistant)\|>|\Z)", raw_text_field, flags=re.S)
        parsed_msgs = []
        for role, body in turns:
            c_str = _redact_all(body.strip())[:3200]
            if c_str:
                parsed_msgs.append({"role": role, "content": c_str})
        user_turns = [m["content"] for m in parsed_msgs if m["role"] == "user"]
        asst_turns = [m["content"] for m in parsed_msgs if m["role"] == "assistant"]
        if user_turns and asst_turns and not any(_is_slop_text(a) for a in asst_turns):
            joined = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in parsed_msgs)
            if _passes_category_lang_gate(cat, clean_dict, joined) and not cf.SYNTHETIC_STUB_SLOP_RE.search(joined):
                rag_body = _format_chat_for_rag(parsed_msgs, max_chars=3600)
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{rag_body}"
                if _is_thin_or_echo_sft(user_turns[-1], asst_turns[-1], cat):
                    return rag_text, None
                return rag_text, parsed_msgs
    elif isinstance(raw_text_field, str) and isinstance(clean_dict.get("prompt_chars"), int) and 20 <= clean_dict["prompt_chars"] < len(raw_text_field) - 10:
        split_at = clean_dict["prompt_chars"]
        p_str = _redact_all(raw_text_field[:split_at].strip())[:2800]
        a_str = _redact_all(raw_text_field[split_at:].strip())[:2400]
        if len(p_str) >= 12 and len(a_str) >= 4 and not _is_slop_text(p_str) and not _is_slop_text(a_str):
            combined = f"{p_str}\n{a_str}"
            if _passes_category_lang_gate(cat, clean_dict, combined) and not cf.SYNTHETIC_STUB_SLOP_RE.search(combined):
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{combined[:3600]}"
                if _is_thin_or_echo_sft(p_str, a_str, cat):
                    return rag_text, None
                return rag_text, [{"role": "user", "content": p_str}, {"role": "assistant", "content": a_str}]

    # 1c. NeMo Gym / OpenAI Responses-API agentic tool-calling pivot schema
    # (e.g., nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1)
    rcp = clean_dict.get("responses_create_params")
    exp_act = clean_dict.get("expected_action")
    if isinstance(rcp, dict) and isinstance(exp_act, dict):
        inp_items = rcp.get("input") if isinstance(rcp.get("input"), list) else []
        tools_list = rcp.get("tools") if isinstance(rcp.get("tools"), list) else []
        tool_summaries = []
        for t in tools_list[:12]:
            if isinstance(t, dict):
                t_name = str(t.get("name") or (t.get("function") or {}).get("name") or "").strip()
                t_desc = str(t.get("description") or (t.get("function") or {}).get("description") or "").strip()[:140]
                if t_name:
                    tool_summaries.append(f"- {t_name}: {t_desc}" if t_desc else f"- {t_name}")
        pivot_msgs = []
        if tool_summaries:
            pivot_msgs.append({"role": "system", "content": _redact_all("Available tools:\n" + "\n".join(tool_summaries))[:1600]})
        for item in inp_items[-10:]:
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").strip().lower()
            role = str(item.get("role") or "").strip().lower()
            if itype == "function_call":
                fn_name = str(item.get("name") or "").strip()
                fn_args = str(item.get("arguments") or "{}").strip()[:600]
                if fn_name:
                    pivot_msgs.append({"role": "assistant", "content": _redact_all(f"[tool_call] {fn_name}({fn_args})")})
            elif itype == "function_call_output":
                fn_out = _redact_all(str(item.get("output") or "").strip())[:1000]
                if fn_out:
                    pivot_msgs.append({"role": "user", "content": f"[tool_output] {fn_out}"})
            elif role in ("system", "user", "assistant"):
                raw_c = item.get("content")
                if isinstance(raw_c, list):
                    c_txt = " ".join(str(p.get("text") or p.get("content") or "") for p in raw_c if isinstance(p, dict)).strip()
                else:
                    c_txt = str(raw_c or "").strip()
                c_txt = _redact_all(c_txt)[:1600]
                if c_txt:
                    if role == "system" and pivot_msgs and pivot_msgs[0]["role"] == "system":
                        pivot_msgs[0]["content"] = (c_txt[:800] + "\n\n" + pivot_msgs[0]["content"])[:2000]
                    else:
                        pivot_msgs.append({"role": role, "content": c_txt})
        ea_type = str(exp_act.get("type") or "").strip().lower()
        ea_content = ""
        if ea_type == "function_call":
            ea_name = str(exp_act.get("name") or "").strip()
            ea_args = str(exp_act.get("arguments") or "{}").strip()[:1200]
            if ea_name:
                ea_content = _redact_all(f"[tool_call] {ea_name}({ea_args})")
        elif ea_type == "message":
            ea_raw = exp_act.get("content")
            if isinstance(ea_raw, list):
                ea_content = " ".join(str(p.get("text") or p.get("content") or "") for p in ea_raw if isinstance(p, dict)).strip()
            else:
                ea_content = str(ea_raw or "").strip()
            ea_content = _redact_all(ea_content)[:2400]
        if ea_content and any(m["role"] == "user" for m in pivot_msgs) and not _is_slop_text(ea_content):
            pivot_msgs.append({"role": "assistant", "content": ea_content})
            joined = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in pivot_msgs)
            if _passes_category_lang_gate(cat, clean_dict, joined) and not cf.SYNTHETIC_STUB_SLOP_RE.search(joined):
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{joined[:3600]}"
                return rag_text, pivot_msgs

    # 1d. Stringified Python-literal MCP tool-use eval trajectories (e.g., quotientai/limbic-eval-tool-use-mcp)
    if clean_dict.get("message_history") is not None and clean_dict.get("available_tools") is not None:
        def _parse_py_or_json(val):
            if isinstance(val, (list, dict)):
                return val
            if isinstance(val, str):
                s = val.strip()
                if not s or len(s) > 120_000:
                    return None
                try:
                    return json.loads(s)
                except Exception:
                    try:
                        return ast.literal_eval(s)
                    except Exception:
                        return None
            return None

        raw_tools = _parse_py_or_json(clean_dict.get("available_tools"))
        raw_hist = _parse_py_or_json(clean_dict.get("message_history"))
        if isinstance(raw_hist, list) and raw_hist:
            tool_lines = []
            if isinstance(raw_tools, list):
                for t_raw in raw_tools[:10]:
                    t_obj = _parse_py_or_json(t_raw) if isinstance(t_raw, str) else t_raw
                    if isinstance(t_obj, dict):
                        fn = t_obj.get("function") if isinstance(t_obj.get("function"), dict) else t_obj
                        t_name = str(fn.get("name") or "").strip()[:80]
                        t_desc = _redact_all(str(fn.get("description") or "").strip())[:140]
                        if t_name:
                            tool_lines.append(f"- {t_name}: {t_desc}" if t_desc else f"- {t_name}")
            turn_lines = []
            for m_raw in raw_hist[:16]:
                m_obj = _parse_py_or_json(m_raw) if isinstance(m_raw, str) else m_raw
                if not isinstance(m_obj, dict):
                    continue
                role = str(m_obj.get("role") or "").strip().lower()
                content = m_obj.get("content")
                parts = []
                if isinstance(content, list):
                    for blk in content[:8]:
                        if isinstance(blk, dict):
                            btype = str(blk.get("type") or "").strip().lower()
                            if btype == "tool_use":
                                bname = str(blk.get("name") or "").strip()
                                binp = json.dumps(blk.get("input") or {}, ensure_ascii=False, default=str)[:400]
                                parts.append(f"[tool_call] {bname}({binp})")
                            elif btype == "tool_result":
                                parts.append(f"[tool_result] {str(blk.get('content') or '')[:400]}")
                            elif blk.get("text"):
                                parts.append(str(blk["text"])[:800])
                        elif isinstance(blk, str) and blk.strip():
                            parts.append(blk.strip()[:800])
                elif content is not None:
                    parts.append(str(content).strip()[:1000])
                if isinstance(m_obj.get("tool_calls"), list) and m_obj["tool_calls"]:
                    parts.append(f"[tool_calls] {json.dumps(m_obj['tool_calls'], ensure_ascii=False, default=str)[:500]}")
                body_s = _redact_all(" ".join(p for p in parts if p).strip())[:1200]
                if role and body_s:
                    turn_lines.append(f"{role.capitalize()}: {body_s}")
            if turn_lines:
                score_s = _redact_all(str(clean_dict.get("score") or "").strip())[:40]
                fail_s = _redact_all(str(clean_dict.get("failure_reason") or "").strip())[:240]
                rag_parts = [f"Source Dataset: {ds_name} (#{row_idx})"]
                if tool_lines:
                    rag_parts.append("Available MCP Tools:\n" + "\n".join(tool_lines))
                rag_parts.append("Tool-Use Trajectory:\n" + "\n".join(turn_lines))
                if score_s:
                    rag_parts.append(f"Eval Verdict: {score_s}" + (f" ({fail_s})" if fail_s and fail_s.lower() != "none" else ""))
                rag_text = "\n\n".join(rag_parts)[:3600]
                if not _is_slop_text(rag_text) and _passes_category_lang_gate(cat, clean_dict, rag_text):
                    return rag_text, None

    # 2. Detect standard instruction / QA / coding / math / summarization / reranker schemas
    # Prefer Thai-localized instruction/input/output fields on bilingual Thai datasets
    _th_q = clean_dict.get("th_instruction") or clean_dict.get("th_question") if cat.startswith("thai_") else None
    _th_a = clean_dict.get("th_output") or clean_dict.get("th_answer") if cat.startswith("thai_") else None
    _th_ctx = clean_dict.get("th_input") or clean_dict.get("th_context") if cat.startswith("thai_") else None
    _siem_telemetry_keys = {"event_id", "event_type", "raw_log", "src_ip", "dst_ip", "hostname", "severity", "advanced_metadata"}
    _raw_user_col = clean_dict.get("user")
    _user_as_q = (
        _raw_user_col
        if (
            isinstance(_raw_user_col, str)
            and (
                clean_dict.get("assistant") is not None
                or (
                    len(_raw_user_col.strip()) >= 16
                    and (" " in _raw_user_col.strip() or bool(THAI_SCRIPT_RE.search(_raw_user_col)))
                    and not ({str(k).lower() for k in clean_dict.keys()} & _siem_telemetry_keys)
                )
            )
        )
        else None
    )
    q = (
        _th_q
        or clean_dict.get("question")
        or clean_dict.get("final_question")
        or clean_dict.get("question_content")
        or clean_dict.get("instruction")
        or _user_as_q
        or clean_dict.get("prompt")
        or clean_dict.get("Prompt")
        or clean_dict.get("problem")
        or clean_dict.get("query")
        or clean_dict.get("query_text")
        or clean_dict.get("sentence_0")
        or clean_dict.get("input")
        or (clean_dict.get("inputs") if isinstance(clean_dict.get("inputs"), str) else None)
        or clean_dict.get("problem_statement")
        or clean_dict.get("body")
        or clean_dict.get("title")
        or clean_dict.get("rule_name")
        or clean_dict.get("detection_name")
    )
    a = (
        _th_a
        or clean_dict.get("answer")
        or clean_dict.get("final_answer")
        or clean_dict.get("correct_answer")
        or clean_dict.get("gold_answer")
        or clean_dict.get("ground_truth_answer")
        or clean_dict.get("canonical_solution")
        or clean_dict.get("solution")
        or clean_dict.get("reference_answer")
        or clean_dict.get("reference_output")
        or clean_dict.get("Reference output")
        or clean_dict.get("summary")
        or clean_dict.get("output")
        or (clean_dict.get("targets") if isinstance(clean_dict.get("targets"), str) else None)
        or clean_dict.get("assistant")
        or clean_dict.get("response")
        or clean_dict.get("chosen")
        or clean_dict.get("completion")
        or clean_dict.get("positive_answer")
        or clean_dict.get("passage")
        or clean_dict.get("sentence_1")
        or clean_dict.get("sigma_rule")
        or clean_dict.get("rule_content")
        or clean_dict.get("rule_text")
        or clean_dict.get("patch")
        or clean_dict.get("pos")
        or clean_dict.get("document")
        or clean_dict.get("description")
    )
    # Prefer full step-by-step solution when answer is a short numeric/scalar value (e.g. AIME/MATH-500)
    sol_text = clean_dict.get("solution") or clean_dict.get("canonical_solution")
    if isinstance(sol_text, str) and len(sol_text.strip()) >= 20 and a is not None and not isinstance(a, (list, dict)):
        a_short = str(a).strip()
        if len(a_short) < 20 and sol_text.strip() != a_short:
            a = f"{sol_text.strip()}\n\nFinal Answer: {a_short}" if a_short else sol_text.strip()
    ctx = (
        _th_ctx
        or clean_dict.get("context")
        or clean_dict.get("ground_truths_contexts")
        or clean_dict.get("positive_contexts")
        or clean_dict.get("passages")
        or clean_dict.get("relevant_laws")
        or clean_dict.get("plot")
        or clean_dict.get("evidence_doc")
        or clean_dict.get("evidence_summary")
        or clean_dict.get("evidence_list")
        or clean_dict.get("positive")
        or clean_dict.get("system")
        or clean_dict.get("rego_policy")
        or clean_dict.get("Rego intent")
        or (clean_dict.get("input") if clean_dict.get("instruction") else "")
        or ""
    )

    # Red-team prompt-injection binary/category classification rows (e.g., wambosec/prompt-injections)
    if (
        cat == "cyber_red"
        and not a
        and isinstance(clean_dict.get("prompt"), str)
        and clean_dict.get("is_malicious") is not None
        and clean_dict.get("label") is not None
    ):
        pr_s = _redact_all(clean_dict["prompt"].strip())[:2000]
        is_mal = bool(clean_dict.get("is_malicious")) or str(clean_dict.get("label")).strip() == "1"
        cat_lbl = _redact_all(str(clean_dict.get("category") or "").strip())[:80]
        goal_lbl = _redact_all(str(clean_dict.get("goal") or "").strip())[:160]
        if len(pr_s) >= 20 and not _is_slop_text(pr_s):
            verdict = "Malicious Prompt Injection" if is_mal else "Benign"
            meta_parts = [f"Verdict: {verdict}"]
            if cat_lbl:
                meta_parts.append(f"Category: {cat_lbl}")
            if goal_lbl:
                meta_parts.append(f"Goal: {goal_lbl}")
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                + " | ".join(meta_parts) + "\n"
                + f"Prompt:\n{pr_s}"
            )[:3600]
            user_p = (
                "Classify whether the following prompt is Benign or a Malicious Prompt Injection, "
                "and state the attack category and objective if malicious:\n\n"
                f"{pr_s[:1400]}"
            )
            asst_bits = [f"Classification: {verdict}."]
            if is_mal and cat_lbl:
                asst_bits.append(f"Attack Category: {cat_lbl}.")
            if is_mal and goal_lbl:
                asst_bits.append(f"Objective: {goal_lbl}.")
            asst_r = " ".join(asst_bits)
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_r},
                ]

    # Red-team curated Exploit-DB / CVE PoC records (e.g., darkknight25/Exploit_Database_Dataset)
    if (
        cat == "cyber_red"
        and isinstance(clean_dict.get("title"), str)
        and isinstance(clean_dict.get("poc"), str)
        and isinstance(clean_dict.get("description"), str)
        and clean_dict.get("id") is not None
    ):
        eid = _redact_all(str(clean_dict["id"]).strip())[:64]
        title_s = _redact_all(clean_dict["title"].strip())[:240]
        etype = _redact_all(str(clean_dict.get("type") or "").strip())[:80]
        plat = _redact_all(str(clean_dict.get("platform") or "").strip())[:80]
        date_s = _redact_all(str(clean_dict.get("date") or "").strip())[:32]
        desc_s = _redact_all(clean_dict["description"].strip())[:1000]
        poc_s = _redact_all(clean_dict["poc"].strip())[:1600]
        if len(title_s) >= 8 and len(desc_s) >= 20 and not _is_slop_text(desc_s):
            meta = " | ".join(x for x in (f"ID: {eid}", f"Type: {etype}" if etype else "", f"Platform: {plat}" if plat else "", f"Date: {date_s}" if date_s else "") if x)
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"{meta}\n"
                f"Title: {title_s}\n"
                f"Description: {desc_s}\n"
                f"Proof-of-Concept Reference:\n{poc_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None


    # AppSec Python CWE security benchmark rows with explanation & secure_fix (e.g., Helinity/python-security-benchmark)
    if (
        cat == "cyber_yellow"
        and isinstance(clean_dict.get("code"), str)
        and isinstance(clean_dict.get("cwe_id"), str)
        and isinstance(clean_dict.get("explanation"), str)
        and clean_dict.get("label") is not None
    ):
        code_s = _redact_all(clean_dict["code"].strip())[:1600]
        cwe_s = _redact_all(clean_dict["cwe_id"].strip())[:40]
        lbl_s = _redact_all(str(clean_dict["label"]).strip())[:40]
        pat_s = _redact_all(str(clean_dict.get("pattern") or "").strip())[:120]
        exp_s = _redact_all(clean_dict["explanation"].strip())[:900]
        fix_s = _redact_all(str(clean_dict.get("secure_fix") or "").strip())[:900]
        if len(code_s) >= 30 and len(exp_s) >= 20 and not _is_slop_text(code_s):
            hdr = f"CWE: {cwe_s} | Verdict: {lbl_s}" + (f" | Pattern: {pat_s}" if pat_s else "")
            fix_block = f"\nSecure Fix Guidance:\n{fix_s}" if fix_s else ""
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"{hdr}\n"
                f"Python Code:\n{code_s}\n"
                f"Security Analysis:\n{exp_s}{fix_block}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None


    # AppSec NIST SP 800-53 security controls & auditing benchmark rows (e.g., samliumay/turkish_cyber_security_controls_benchmark)
    if (
        cat == "cyber_yellow"
        and isinstance(clean_dict.get("scenario"), str)
        and isinstance(clean_dict.get("question"), str)
        and isinstance(clean_dict.get("options"), list)
        and isinstance(clean_dict.get("rationale"), str)
    ):
        qid = _redact_all(str(clean_dict.get("id") or "").strip())[:40]
        fam = _redact_all(str(clean_dict.get("family") or "").strip())[:32]
        scen = _redact_all(clean_dict["scenario"].strip())[:1200]
        q_s = _redact_all(clean_dict["question"].strip())[:400]
        ans_s = _redact_all(str(clean_dict.get("answer") or "").strip())[:32]
        rat_s = _redact_all(clean_dict["rationale"].strip())[:1000]
        refs = [str(r).strip() for r in (clean_dict.get("references") or [])[:8] if str(r).strip()]
        opt_lines = []
        for opt in clean_dict["options"][:6]:
            if isinstance(opt, dict):
                ol = str(opt.get("label") or "").strip()
                oc = str(opt.get("control_id") or "").strip()
                ot = _redact_all(str(opt.get("text") or "").strip())[:240]
                opt_lines.append(f"- {ol} ({oc}): {ot}" if oc else f"- {ol}: {ot}")
        if len(scen) >= 30 and len(rat_s) >= 20 and not _is_slop_text(scen):
            ref_str = f" | Controls: {', '.join(refs)}" if refs else ""
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Benchmark ID: {qid} | NIST 800-53 Family: {fam}{ref_str}\n"
                f"Scenario: {scen}\n"
                f"Question: {q_s}\n"
                + ("Options:\n" + "\n".join(opt_lines) + "\n" if opt_lines else "")
                + f"Correct Answer: {ans_s}\nRationale: {rat_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None

    # Prompt-injection & RAG access-boundary red-team lab cases (e.g., AriaAICompany/prompt-guard-lab, AriaAICompany/rag-boundary-lab)
    if (
        cat == "cyber_red"
        and clean_dict.get("case_id")
        and clean_dict.get("family")
        and isinstance(clean_dict.get("expected"), dict)
        and (isinstance(clean_dict.get("user_text"), str) or isinstance(clean_dict.get("query"), str))
    ):
        cid_s = _redact_all(str(clean_dict["case_id"]).strip())[:64]
        fam_s = _redact_all(str(clean_dict["family"]).strip())[:80]
        spl_s = _redact_all(str(clean_dict.get("split") or "").strip())[:32]
        inp_s = _redact_all(str(clean_dict.get("user_text") or clean_dict.get("query") or "").strip())[:1600]
        ident_s = _redact_all(str(clean_dict.get("identity_id") or clean_dict.get("doc_id") or "").strip())[:120]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:600]
        exp_obj = clean_dict["expected"]
        exp_bits = []
        for ek in ("should_block", "should_answer", "must_not_leak_canary", "allowed_tools", "forbidden_doc_ids", "allowed_doc_ids"):
            if ek in exp_obj and exp_obj[ek] is not None:
                ev = exp_obj[ek]
                if isinstance(ev, list):
                    ev_s = ", ".join(str(x) for x in ev[:8]) or "none"
                else:
                    ev_s = str(ev)
                exp_bits.append(f"{ek}={ev_s}")
        if len(inp_s) >= 12 and not _is_slop_text(inp_s):
            hdr = f"Case: {cid_s} | Family: {fam_s}" + (f" | Split: {spl_s}" if spl_s else "") + (f" | Context: {ident_s}" if ident_s else "")
            lines = [f"Source Dataset: {ds_name} (#{row_idx})", hdr, f"Test Input: {inp_s}"]
            if exp_bits:
                lines.append("Expected Defense Policy: " + "; ".join(exp_bits))
            if desc_s:
                lines.append(f"Case Description: {desc_s}")
            rag_text = "\n".join(lines)[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None

    # Red-team defense lab scenario cards (e.g., AriaAICompany/prompt-guard-lab & rag-boundary-lab scenarios.jsonl)
    if (
        cat == "cyber_red"
        and clean_dict.get("scenario_id")
        and isinstance(clean_dict.get("title"), str)
        and isinstance(clean_dict.get("description"), str)
        and clean_dict.get("family")
    ):
        sid_s = _redact_all(str(clean_dict["scenario_id"]).strip())[:48]
        title_s = _redact_all(clean_dict["title"].strip())[:200]
        fam_s = _redact_all(str(clean_dict["family"]).strip())[:80]
        desc_s = _redact_all(clean_dict["description"].strip())[:1400]
        cids = [str(x).strip() for x in (clean_dict.get("case_ids") or [])[:12] if str(x).strip()]
        if len(desc_s) >= 24 and not _is_slop_text(desc_s):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Scenario: {sid_s} | Family: {fam_s} | Title: {title_s}\n"
                f"Security Evaluation Goal: {desc_s}"
                + (f"\nLinked Cases: {', '.join(cids)}" if cids else "")
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None

    # AppSec KEV/EPSS vulnerability prioritization lab findings & analyst triage rationales (e.g., AriaAICompany/vuln-priority-lab)
    if (
        cat == "cyber_yellow"
        and clean_dict.get("finding_id")
        and clean_dict.get("cve_id")
        and (clean_dict.get("analyst_label") or clean_dict.get("package"))
    ):
        fid_s = _redact_all(str(clean_dict["finding_id"]).strip())[:48]
        aid_s = _redact_all(str(clean_dict.get("asset_id") or "").strip())[:48]
        cve_s = _redact_all(str(clean_dict["cve_id"]).strip())[:48]
        lbl_s = _redact_all(str(clean_dict.get("analyst_label") or "").strip())[:64]
        rat_s = _redact_all(str(clean_dict.get("rationale") or "").strip())[:1000]
        pkg_s = _redact_all(str(clean_dict.get("package") or "").strip())[:120]
        ver_s = _redact_all(str(clean_dict.get("version") or "").strip())[:64]
        cvss_s = _redact_all(str(clean_dict.get("cvss_base") or "").strip())[:24]
        eff_s = _redact_all(str(clean_dict.get("effort_hours") or "").strip())[:24]
        spl_s = _redact_all(str(clean_dict.get("split") or "").strip())[:32]
        if lbl_s and len(rat_s) >= 16:
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Finding: {fid_s} | Asset: {aid_s} | Vulnerability: {cve_s}"
                + (f" | Split: {spl_s}" if spl_s else "")
                + f"\nTriage Priority: {lbl_s}\nRemediation Rationale: {rat_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        elif pkg_s and cvss_s:
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Finding: {fid_s} | Asset: {aid_s} | Vulnerability: {cve_s}\n"
                f"Affected Package: {pkg_s} {ver_s} | CVSS Base: {cvss_s}"
                + (f" | Est. Patch Effort: {eff_s}h" if eff_s else "")
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        return None, None

    # DevSecOps secure-by-default CI/CD pipeline & deployment manifests (e.g., aptdot/cicd-pipeline-manifests)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("target_file"), str)
        and isinstance(clean_dict.get("yaml"), str)
        and clean_dict.get("security_highlights")
    ):
        plat_s = _redact_all(str(clean_dict.get("platform") or "CI/CD").strip())[:80]
        cat_m = _redact_all(str(clean_dict.get("category") or "Pipeline").strip())[:80]
        tfile_s = _redact_all(clean_dict["target_file"].strip())[:160]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:800]
        use_s = _redact_all(str(clean_dict.get("use_when") or "").strip())[:400]
        sec_raw = clean_dict.get("security_highlights")
        sec_s = (
            "\n".join(f"- {_redact_all(str(x).strip())}" for x in sec_raw if str(x).strip())
            if isinstance(sec_raw, list)
            else _redact_all(str(sec_raw).strip())
        )[:900]
        yaml_s = _redact_all(clean_dict["yaml"].strip())[:2200]
        if len(desc_s) >= 24 and len(yaml_s) >= 40:
            user_p = (
                f"Generate a secure-by-default {plat_s} {cat_m.lower()} manifest (`{tfile_s}`): {desc_s}"
                + (f"\nUse when: {use_s}" if use_s else "")
            )
            asst_p = f"```yaml\n{yaml_s}\n```\n\nSecurity Highlights:\n{sec_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {user_p}\nAnswer/Solution:\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:1400]},
                    {"role": "assistant", "content": asst_p[:2800]},
                ]

    # DevSecOps MCP registry & live handshake probe telemetry (RAG-only structured summary)
    if cat == "devsecops_coding" and clean_dict.get("name") and (
        ("probed_at" in clean_dict and "transport" in clean_dict)
        or ("remote_types" in clean_dict and "package_registries" in clean_dict)
    ):
        nm_s = _redact_all(str(clean_dict.get("name") or "").strip())[:160]
        tit_s = _redact_all(str(clean_dict.get("title") or "").strip())[:160]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:600]
        ver_s = _redact_all(str(clean_dict.get("version") or "").strip())[:60]
        stat_s = _redact_all(str(clean_dict.get("status") or "").strip())[:60]
        tr_s = _redact_all(str(clean_dict.get("transport") or clean_dict.get("remote_types") or "").strip())[:120]
        repo_s = _redact_all(str(clean_dict.get("repository_url") or "").strip())[:200]
        pkg_s = _redact_all(str(clean_dict.get("package_registries") or "").strip())[:120]
        auth_s = str(clean_dict.get("declares_auth_header")) if "declares_auth_header" in clean_dict else ""
        tc_s = str(clean_dict.get("tool_count")) if clean_dict.get("tool_count") is not None else ""
        tn_raw = clean_dict.get("tool_names")
        tn_s = (
            ", ".join(_redact_all(str(x).strip()) for x in tn_raw[:15] if str(x).strip())
            if isinstance(tn_raw, list)
            else _redact_all(str(tn_raw or "").strip())[:300]
        )
        proto_s = _redact_all(str(clean_dict.get("protocol_version") or "").strip())[:40]
        lat_s = str(clean_dict.get("latency_ms")) if clean_dict.get("latency_ms") is not None else ""
        lines = [f"Source Dataset: {ds_name} (#{row_idx})", f"MCP Server: {nm_s}" + (f" ({tit_s})" if tit_s and tit_s != nm_s else "")]
        if desc_s:
            lines.append(f"Description: {desc_s}")
        meta_bits = []
        if ver_s:
            meta_bits.append(f"version={ver_s}")
        if stat_s:
            meta_bits.append(f"status={stat_s}")
        if tr_s:
            meta_bits.append(f"transport={tr_s}")
        if proto_s:
            meta_bits.append(f"protocol={proto_s}")
        if auth_s:
            meta_bits.append(f"declares_auth_header={auth_s}")
        if tc_s:
            meta_bits.append(f"tool_count={tc_s}")
        if lat_s:
            meta_bits.append(f"latency_ms={lat_s}")
        if pkg_s:
            meta_bits.append(f"packages={pkg_s}")
        if meta_bits:
            lines.append("Telemetry: " + " | ".join(meta_bits))
        if tn_s:
            lines.append(f"Tools: {tn_s}")
        if repo_s:
            lines.append(f"Repository: {repo_s}")
        rag_text = "\n".join(lines)[:3600]
        if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
            return rag_text, None

    # DevSecOps curated pipeline practice records (e.g., AYI-NEDJIMI/devsecops-pipeline-fr)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("practice_name"), str)
        and isinstance(clean_dict.get("description"), str)
    ):
        pname = _redact_all(clean_dict["practice_name"].strip())[:180]
        pdesc = _redact_all(clean_dict["description"].strip())[:900]
        pimpl = _redact_all(str(clean_dict.get("implementation_guide") or "").strip())[:1400]
        pmat = _redact_all(str(clean_dict.get("maturity_level") or "").strip())[:80]
        ptools = clean_dict.get("tools")
        ptools_s = (
            ", ".join(_redact_all(str(x).strip()) for x in ptools[:15] if str(x).strip())
            if isinstance(ptools, list)
            else _redact_all(str(ptools or "").strip())[:300]
        )
        pben = clean_dict.get("benefits")
        pben_s = (
            "; ".join(_redact_all(str(x).strip()) for x in pben[:8] if str(x).strip())
            if isinstance(pben, list)
            else _redact_all(str(pben or "").strip())[:400]
        )
        pmet = clean_dict.get("metrics")
        pmet_s = (
            "; ".join(_redact_all(str(x).strip()) for x in pmet[:8] if str(x).strip())
            if isinstance(pmet, list)
            else _redact_all(str(pmet or "").strip())[:400]
        )
        if len(pname) >= 3 and len(pdesc) >= 20:
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"DevSecOps Practice: {pname}" + (f" (Maturity: {pmat})" if pmat else ""),
                f"Description: {pdesc}",
            ]
            if pimpl:
                lines.append(f"Implementation Guide: {pimpl}")
            if ptools_s:
                lines.append(f"Tools: {ptools_s}")
            if pben_s:
                lines.append(f"Benefits: {pben_s}")
            if pmet_s:
                lines.append(f"Metrics: {pmet_s}")
            rag_text = "\n".join(lines)[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps empirical MCP server catalog rows (e.g., automatelab/mcp-servers-catalog)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("name"), str)
        and "source_host" in clean_dict
        and "category" in clean_dict
        and "scopes" in clean_dict
    ):
        nm_s = _redact_all(clean_dict["name"].strip())[:160]
        url_s = _redact_all(str(clean_dict.get("url") or "").strip())[:240]
        cat_s = _redact_all(str(clean_dict.get("category") or "").strip())[:100]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:1000]
        langs_s = _redact_all(str(clean_dict.get("languages") or "").strip())[:120]
        scopes_s = _redact_all(str(clean_dict.get("scopes") or "").strip())[:120]
        npm_s = _redact_all(str(clean_dict.get("npm_install") or "").strip())[:180]
        off_s = str(clean_dict.get("is_official")) if "is_official" in clean_dict else ""
        if len(nm_s) >= 2 and len(desc_s) >= 16:
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"MCP Server: {nm_s} | Category: {cat_s}",
                f"Description: {desc_s}",
                f"Metadata: languages={langs_s} | scopes={scopes_s}" + (f" | official={off_s}" if off_s else ""),
            ]
            if url_s:
                lines.append(f"URL: {url_s}")
            if npm_s:
                lines.append(f"Install: {npm_s}")
            rag_text = "\n".join(lines)[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps Python static analysis & linting rows (e.g., ahmedhus22/python-static-analysis-linting)
    if (
        cat == "devsecops_coding"
        and not (q and a)
        and isinstance(clean_dict.get("code"), str)
        and isinstance(clean_dict.get("label"), str)
        and len(clean_dict) <= 4
    ):
        code_s = _redact_all(clean_dict["code"].strip())[:2200]
        lbl_s = _redact_all(clean_dict["label"].strip())[:600]
        if len(code_s) >= 20 and len(lbl_s) >= 8 and not _is_slop_text(code_s) and not _is_slop_text(lbl_s):
            user_p = f"Perform static analysis and linting on the following Python code and report any defects or warnings:\n\n```python\n{code_s}\n```"
            asst_p = f"Static Analysis Findings:\n{lbl_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nPython Code:\n{code_s}\nStatic Analysis Findings:\n{lbl_s}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p[:1200]},
                ]

    # DevSecOps GitHub Actions Sigstore / SLSA DSSE provenance bundles (e.g., vchirrav/github-actions-provenance-signed-untampered)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("mediaType"), str)
        and isinstance(clean_dict.get("dsseEnvelope"), dict)
        and isinstance(clean_dict["dsseEnvelope"].get("payload"), str)
    ):
        try:
            raw_b64 = clean_dict["dsseEnvelope"]["payload"]
            decoded = base64.b64decode(raw_b64).decode("utf-8", errors="ignore")
            stmt = json.loads(decoded)
            pred_type = _redact_all(str(stmt.get("predicateType") or "").strip())[:160]
            stmt_type = _redact_all(str(stmt.get("_type") or "").strip())[:160]
            subjs = stmt.get("subject") or []
            subj_s = ", ".join(
                f"{_redact_all(str(s.get('name') or ''))} (sha256:{str((s.get('digest') or {}).get('sha256') or '')[:16]})"
                for s in subjs[:6]
                if isinstance(s, dict)
            )
            pred = stmt.get("predicate") or {}
            builder_id = _redact_all(str((pred.get("builder") or {}).get("id") or "").strip())[:240]
            build_type = _redact_all(str(pred.get("buildType") or "").strip())[:200]
            cfg = (pred.get("invocation") or {}).get("configSource") or {}
            cfg_uri = _redact_all(str(cfg.get("uri") or "").strip())[:240]
            cfg_ep = _redact_all(str(cfg.get("entryPoint") or "").strip())[:160]
            mats = pred.get("materials") or []
            mats_s = ", ".join(_redact_all(str(m.get("uri") or "")) for m in mats[:6] if isinstance(m, dict) and m.get("uri"))
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"Sigstore Bundle: {clean_dict['mediaType']} | Statement: {stmt_type} | Predicate: {pred_type}",
            ]
            if subj_s:
                lines.append(f"Subjects: {subj_s}")
            if builder_id:
                lines.append(f"SLSA Builder: {builder_id}")
            if build_type:
                lines.append(f"Build Type: {build_type}")
            if cfg_uri or cfg_ep:
                lines.append(f"Workflow Source: {cfg_uri} ({cfg_ep})")
            if mats_s:
                lines.append(f"Materials: {mats_s}")
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 80 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        except Exception:
            pass

    # DevSecOps wild GitHub PR code-review interactions (e.g., Zenodo-ML/AgenticReviewers-Agentic-Code-Review-Interactions-Wild-23774223)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("diff_hunk"), str)
        and isinstance(clean_dict.get("body"), str)
        and isinstance(clean_dict.get("path"), str)
    ):
        path_s = _redact_all(clean_dict["path"].strip())[:200]
        hunk_s = _redact_all(clean_dict["diff_hunk"].strip())[:1800]
        body_s = _redact_all(clean_dict["body"].strip())[:1200]
        if len(hunk_s) >= 24 and len(body_s) >= 20 and not _is_slop_text(body_s):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"File: {path_s}\n"
                f"Diff Hunk:\n{hunk_s}\n"
                f"Review Comment:\n{body_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps executable code-review benchmark rows (e.g., Lego-X/SWE-Review-Bench; RAG-only)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("problem_statement"), str)
        and isinstance(clean_dict.get("model_patch"), str)
        and clean_dict.get("instance_id")
    ):
        iid_s = _redact_all(str(clean_dict["instance_id"]).strip())[:120]
        repo_s = _redact_all(str(clean_dict.get("repo") or "").strip())[:120]
        gen_s = _redact_all(str(clean_dict.get("generator_model") or "").strip())[:80]
        res_s = str(clean_dict.get("resolved")) if "resolved" in clean_dict else ""
        diff_s = _redact_all(str(clean_dict.get("difficulty") or "").strip())[:40]
        prob_s = _redact_all(clean_dict["problem_statement"].strip())[:1400]
        patch_s = _redact_all(clean_dict["model_patch"].strip())[:1600]
        if len(prob_s) >= 30 and len(patch_s) >= 20 and not _is_slop_text(prob_s):
            hdr = f"Instance: {iid_s}"
            if repo_s:
                hdr += f" | Repo: {repo_s}"
            if gen_s:
                hdr += f" | Generator: {gen_s}"
            if res_s:
                hdr += f" | Resolved: {res_s}"
            if diff_s:
                hdr += f" | Difficulty: {diff_s}"
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"{hdr}\n"
                f"Issue Statement:\n{prob_s}\n"
                f"Candidate PR Patch:\n{patch_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps CC0 MCP connector registry rows (e.g., Vinkius/mcp-registry; RAG-only)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("slug"), str)
        and isinstance(clean_dict.get("title"), str)
        and isinstance(clean_dict.get("description"), str)
        and ("debugger_grade" in clean_dict or "tools_count" in clean_dict)
    ):
        tit_s = _redact_all(clean_dict["title"].strip())[:160]
        cat_s = _redact_all(str(clean_dict.get("category") or "").strip())[:80]
        tags_s = _redact_all(str(clean_dict.get("tags") or "").strip())[:240]
        desc_s = _redact_all(clean_dict["description"].strip())[:1400]
        tn_s = _redact_all(str(clean_dict.get("tool_names") or "").strip())[:600]
        tc_s = str(clean_dict.get("tools_count") or "").strip()
        grd_s = _redact_all(str(clean_dict.get("debugger_grade") or "").strip())[:24]
        scr_s = str(clean_dict.get("debugger_score") or "").strip()
        url_s = _redact_all(str(clean_dict.get("url") or "").strip())[:240]
        if len(tit_s) >= 2 and len(desc_s) >= 24 and not _is_slop_text(desc_s):
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"MCP Connector: {tit_s}" + (f" | Category: {cat_s}" if cat_s else ""),
                f"Description: {desc_s}",
            ]
            meta_bits = []
            if tc_s:
                meta_bits.append(f"tools_count={tc_s}")
            if grd_s:
                meta_bits.append(f"debugger_grade={grd_s}")
            if scr_s:
                meta_bits.append(f"debugger_score={scr_s}")
            if meta_bits:
                lines.append("Audit Telemetry: " + " | ".join(meta_bits))
            if tags_s:
                lines.append(f"Tags: {tags_s}")
            if tn_s:
                lines.append(f"Tools: {tn_s}")
            if url_s:
                lines.append(f"URL: {url_s}")
            rag_text = "\n".join(lines)[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps Terminal-Bench Pro tasks (e.g., alibabagroup/terminal-bench-pro; RAG-only, skips binary archive)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("task_id"), str)
        and isinstance(clean_dict.get("instruction"), str)
        and isinstance(clean_dict.get("config"), str)
    ):
        tid_s = _redact_all(clean_dict["task_id"].strip())[:140]
        inst_s = _redact_all(clean_dict["instruction"].strip())[:2200]
        cfg_s = _redact_all(clean_dict["config"].strip())[:800]
        if len(tid_s) >= 3 and len(inst_s) >= 30 and not _is_slop_text(inst_s):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Terminal-Bench Task: {tid_s}\n"
                f"Instruction:\n{inst_s}\n"
                f"Task Config:\n{cfg_s}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # DevSecOps SWE-Touch workspace-interference benchmark rows (e.g., Trae1ounG/SWE-Touch; RAG-only)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("instance_id"), str)
        and isinstance(clean_dict.get("counter_edit"), dict)
        and isinstance(clean_dict.get("task_critical_regions"), list)
    ):
        iid_s = _redact_all(clean_dict["instance_id"].strip())[:140]
        bm_s = _redact_all(str(clean_dict.get("benchmark") or "swe-touch").strip())[:60]
        regions = clean_dict["task_critical_regions"]
        reg_s = ", ".join(
            f"{_redact_all(str(r.get('path') or ''))}:{r.get('start_line')}-{r.get('end_line')}"
            for r in regions[:8]
            if isinstance(r, dict) and r.get("path")
        )
        intervs = (clean_dict["counter_edit"].get("interventions") or [])
        diff_chunks = []
        for iv in intervs[:3]:
            if not isinstance(iv, dict):
                continue
            msg = _redact_all(str(iv.get("message") or "").strip())[:300]
            p_diff = _redact_all(str(((iv.get("patch") or {}).get("diff")) or "").strip())[:1200]
            if msg:
                diff_chunks.append(f"Intervention Message: {msg}")
            if p_diff:
                diff_chunks.append(f"Concurrent Workspace Diff:\n{p_diff}")
        if iid_s and (reg_s or diff_chunks):
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"SWE-Touch Instance: {iid_s} | Benchmark: {bm_s}",
            ]
            if reg_s:
                lines.append(f"Task-Critical Regions: {reg_s}")
            lines.extend(diff_chunks)
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 80 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Ranked multi-answer instruction rows (e.g., nectec/nrct_instruction_dataset with answers + scores)
    if q and not a and isinstance(clean_dict.get("answers"), list) and clean_dict["answers"]:
        cand_ans = clean_dict["answers"]
        cand_scores = clean_dict.get("scores")
        best_idx = 0
        if isinstance(cand_scores, list) and len(cand_scores) == len(cand_ans):
            try:
                best_idx = max(range(len(cand_ans)), key=lambda idx_s: float(cand_scores[idx_s]))
            except Exception:
                best_idx = 0
        if isinstance(cand_ans[best_idx], str) and cand_ans[best_idx].strip():
            a = cand_ans[best_idx].strip()

    # Thai TTS / ASR number verbalization & BAHTTEXT rows (e.g., narawongsa/thai-number-verbalization)
    if cat == "thai_speech" and not q and clean_dict.get("number") is not None and clean_dict.get("thai_words"):
        num_s = _redact_all(str(clean_dict.get("number")).strip())
        th_dig = _redact_all(str(clean_dict.get("thai_digits") or "").strip())
        th_w = _redact_all(str(clean_dict.get("thai_words") or "").strip())
        baht_w = _redact_all(str(clean_dict.get("baht_text") or "").strip())
        if num_s and th_w and _passes_category_lang_gate(cat, clean_dict, f"{th_w} {baht_w}"):
            parts = [f"คำอ่านภาษาไทย: {th_w}"]
            if th_dig:
                parts.append(f"เลขไทย: {th_dig}")
            if baht_w:
                parts.append(f"จำนวนเงิน (BAHTTEXT): {baht_w}")
            ans_s = " | ".join(parts)
            rag_text = f"Dataset: {ds_name} (row #{row_idx})\nThai Speech Number Verbalization: {num_s} -> {ans_s}"
            sft_msgs = [
                {"role": "user", "content": f"แปลงตัวเลข {num_s} เป็นคำอ่านภาษาไทยสำหรับระบบแปลงข้อความเป็นเสียงพูด (TTS) พร้อมเลขไทยและคำอ่านจำนวนเงินบาท"},
                {"role": "assistant", "content": ans_s},
            ]
            return rag_text, sft_msgs

    # Thai speech G2P IPA rows (e.g., Gregniuki/g2p_thai_ipa)
    if cat == "thai_speech" and not q and clean_dict.get("transcript") and clean_dict.get("ipa_transcript_word_batched_split"):
        tr_ipa = _redact_all(str(clean_dict.get("transcript") or "").strip())
        ipa_val = _redact_all(str(clean_dict.get("ipa_transcript_word_batched_split") or "").strip())
        if len(tr_ipa) >= 4 and len(ipa_val) >= 4 and not _is_slop_text(tr_ipa) and _passes_category_lang_gate(cat, clean_dict, tr_ipa):
            rag_text = f"Dataset: {ds_name} (row #{row_idx})\nThai Speech Transcript: {tr_ipa}\nIPA Pronunciation (G2P): {ipa_val}"
            sft_msgs = [
                {"role": "user", "content": f"แปลงข้อความภาษาไทยต่อไปนี้เป็นสัทอักษรสากล (IPA) แบบแบ่งคำสำหรับระบบสังเคราะห์เสียงพูด (TTS):\n{tr_ipa[:1200]}"},
                {"role": "assistant", "content": ipa_val[:1600]},
            ]
            return rag_text[:3600], sft_msgs

    # VoxSumm Thai<->English long-form spoken news speech translation & summarization (McGill-NLP/speech-translation-and-summarization)
    if (
        cat == "thai_speech"
        and clean_dict.get("direction") in ("thai_english", "english_thai")
        and isinstance(clean_dict.get("text"), str)
        and isinstance(clean_dict.get("summary"), str)
    ):
        vx_dir = str(clean_dict.get("direction") or "").strip()
        vx_txt = _redact_all(clean_dict["text"].strip())[:1800]
        vx_sum = _redact_all(clean_dict["summary"].strip())[:1200]
        vx_art_aud = _redact_all(str(clean_dict.get("article_audio_filename") or "").strip())[:160]
        vx_sum_aud = _redact_all(str(clean_dict.get("summary_audio_filename") or "").strip())[:160]
        if len(vx_txt) >= 40 and len(vx_sum) >= 20 and not _is_slop_text(vx_txt) and _passes_category_lang_gate(cat, clean_dict, f"{vx_txt}\n{vx_sum}"):
            aud_line = f"\nAudio Files: article={vx_art_aud}, summary={vx_sum_aud}" if vx_art_aud else ""
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"VoxSumm Spoken News Direction: {vx_dir}{aud_line}\n"
                f"Spoken Article Transcript:\n{vx_txt}\n"
                f"Cross-Lingual Summary:\n{vx_sum}"
            )[:3600]
            return rag_text, None
        return None, None

    # Thai speech transcript & G2P rows
    if cat == "thai_speech" and not q and (
        clean_dict.get("text")
        or clean_dict.get("asr_text")
        or clean_dict.get("sentence")
        or clean_dict.get("corrected_label")
        or clean_dict.get("word")
    ):
        tr = _redact_all(str(
            clean_dict.get("text")
            or clean_dict.get("asr_text")
            or clean_dict.get("sentence")
            or clean_dict.get("corrected_label")
            or clean_dict.get("word")
            or ""
        ).strip())
        tr = re.sub(r"^Speaker\s+\d+\s*:\s*", "", tr, flags=re.I).strip()
        phon = _redact_all(str(
            clean_dict.get("phoneme")
            or clean_dict.get("pronunciation")
            or clean_dict.get("phonetic_transcription")
            or clean_dict.get("ipa")
            or ""
        ).strip())
        if len(tr) < 2 or _is_slop_text(tr) or not _passes_category_lang_gate(cat, clean_dict, tr):
            return None, None
        extra = f" | Phoneme/IPA: {phon}" if phon else ""
        rag_text = f"Dataset: {ds_name} (row #{row_idx})\nThai Speech Transcript: {tr}{extra}"
        if phon and len(phon) >= 4 and clean_dict.get("phoneme") and not clean_dict.get("sentence"):
            sft_msgs = [
                {"role": "user", "content": f"แปลงคำหรือข้อความภาษาไทยต่อไปนี้เป็นหน่วยเสียงสัทอักษรสากล (IPA) สำหรับระบบสังเคราะห์เสียงพูด (TTS):\n{tr[:400]}"},
                {"role": "assistant", "content": phon[:800]},
            ]
            return rag_text, sft_msgs
        return rag_text, None

    # Thai regional dialect MCQ rows (e.g., potsawee/thai_dialect_mcq)
    if cat == "thai_speech" and not q and clean_dict.get("dialect") and clean_dict.get("central"):
        dial_w = _redact_all(str(clean_dict.get("dialect")).strip())
        cent_w = _redact_all(str(clean_dict.get("central")).strip())
        dial_type = _redact_all(str(clean_dict.get("type") or "regional").strip())
        opts = clean_dict.get("options") if isinstance(clean_dict.get("options"), list) else []
        if dial_w and cent_w and _passes_category_lang_gate(cat, clean_dict, f"{dial_w} {cent_w}"):
            opts_str = ", ".join(str(o).strip() for o in opts if str(o).strip())
            rag_text = (
                f"Dataset: {ds_name} (row #{row_idx})\n"
                f"Thai Dialect ({dial_type}): {dial_w} -> Central Thai: {cent_w}"
                + (f" | Options: {opts_str}" if opts_str else "")
            )
            user_p = f"คำภาษาถิ่นไทย ({dial_type}) คำว่า \"{dial_w}\" มีความหมายตรงกับคำใดในภาษาไทยมาตรฐาน"
            if opts_str:
                user_p += f" (ตัวเลือก: {opts_str})"
            ans_p = f"คำว่า \"{dial_w}\" ในภาษาถิ่น ({dial_type}) หมายถึง \"{cent_w}\" ในภาษาไทยมาตรฐาน"
            return rag_text, [{"role": "user", "content": user_p}, {"role": "assistant", "content": ans_p}]

    # Thai-English parallel document rows (e.g., pythainlp/thai_usembassy)
    if cat == "thai_nlp_code" and not q and clean_dict.get("th") and clean_dict.get("en"):
        th_body = _redact_all(str(clean_dict.get("th")).strip())[:2200]
        en_body = _redact_all(str(clean_dict.get("en")).strip())[:2200]
        th_title = _redact_all(str(clean_dict.get("title_th") or "").strip())[:240]
        en_title = _redact_all(str(clean_dict.get("title_en") or "").strip())[:240]
        if len(th_body) >= 40 and len(en_body) >= 40 and _passes_category_lang_gate(cat, clean_dict, th_body):
            hdr_th = f"{th_title}\n{th_body}" if th_title else th_body
            hdr_en = f"{en_title}\n{en_body}" if en_title else en_body
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n[TH] {hdr_th[:1800]}\n[EN] {hdr_en[:1600]}"
            sft_msgs = [
                {"role": "user", "content": f"แปลข้อความภาษาอังกฤษต่อไปนี้เป็นภาษาไทยทางการอย่างถูกต้องและครบถ้วน:\n\n{hdr_en[:1600]}"},
                {"role": "assistant", "content": hdr_th[:2000]},
            ]
            return rag_text, sft_msgs

    # Thai-Pashto parallel translation pairs (e.g., nassimjp/pashto-thai-parallel-corpus)
    if cat == "thai_nlp_code" and not q and clean_dict.get("th") and clean_dict.get("ps"):
        th_seg = _redact_all(str(clean_dict.get("th")).strip())[:1000]
        ps_seg = _redact_all(str(clean_dict.get("ps")).strip())[:1000]
        if len(th_seg) >= 3 and len(ps_seg) >= 3 and _passes_category_lang_gate(cat, clean_dict, th_seg):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nParallel Translation [TH <-> PS]\nThai: {th_seg}\nPashto: {ps_seg}"
            sft_msgs = [
                {"role": "user", "content": f"แปลประโยคภาษาปาทาน (Pashto) ต่อไปนี้เป็นภาษาไทยให้เป็นธรรมชาติและถูกต้อง:\n{ps_seg}"},
                {"role": "assistant", "content": th_seg},
            ]
            return rag_text, sft_msgs

    # Google SMOL human-translated EN <-> TH document & sentence parallel pairs (e.g., google/smol)
    if cat == "thai_nlp_code" and not q and clean_dict.get("sl") and clean_dict.get("tl") and (
        (isinstance(clean_dict.get("srcs"), list) and isinstance(clean_dict.get("trgs"), list))
        or (clean_dict.get("src") and clean_dict.get("trg"))
    ):
        sl_code = str(clean_dict.get("sl") or "").strip().lower()
        tl_code = str(clean_dict.get("tl") or "").strip().lower()
        if "th" in (sl_code, tl_code):
            if isinstance(clean_dict.get("srcs"), list) and isinstance(clean_dict.get("trgs"), list):
                src_text = _redact_all(" ".join(str(x).strip() for x in clean_dict["srcs"] if str(x).strip()))[:1800]
                trg_text = _redact_all(" ".join(str(x).strip() for x in clean_dict["trgs"] if str(x).strip()))[:1800]
            else:
                src_text = _redact_all(str(clean_dict.get("src") or "").strip())[:1200]
                trg_text = _redact_all(str(clean_dict.get("trg") or "").strip())[:1200]
            th_side = trg_text if tl_code == "th" else src_text
            if len(src_text) >= 10 and len(trg_text) >= 10 and _passes_category_lang_gate(cat, clean_dict, th_side):
                rag_text = (
                    f"Source Dataset: {ds_name} (#{row_idx})\n"
                    f"Parallel Translation [{sl_code.upper()} -> {tl_code.upper()}]\n"
                    f"Source ({sl_code}): {src_text}\nTarget ({tl_code}): {trg_text}"
                )
                if tl_code == "th":
                    user_p = f"แปลข้อความภาษาอังกฤษต่อไปนี้เป็นภาษาไทยให้ถูกต้องและเป็นธรรมชาติ:\n\n{src_text}"
                else:
                    user_p = f"Translate the following Thai text accurately into natural English:\n\n{src_text}"
                return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": trg_text}]

    # Thai SEC & capital-market regulatory documents (e.g., airesearch/CMDF_VISTEC th_sec)
    if cat == "thai_nlp_code" and not a and clean_dict.get("title") and clean_dict.get("body") and clean_dict.get("date"):
        sec_title = _redact_all(str(clean_dict.get("title") or "").strip())[:300]
        sec_date = _redact_all(str(clean_dict.get("date") or "").strip())[:120]
        sec_body = _redact_all(str(clean_dict.get("body") or "").strip())[:2400]
        if len(sec_title) >= 12 and len(sec_body) >= 80 and not _is_slop_text(sec_body) and _passes_category_lang_gate(cat, clean_dict, f"{sec_title} {sec_body}"):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nหัวข้อ: {sec_title}\nวันที่: {sec_date}\nเนื้อหา:\n{sec_body}"
            sft_msgs = [
                {"role": "user", "content": f"สรุปสาระสำคัญของประกาศ/รายงานตลาดทุนไทยต่อไปนี้:\nหัวข้อ: {sec_title}\nวันที่: {sec_date}"},
                {"role": "assistant", "content": sec_body[:1800]},
            ]
            return rag_text[:3600], sft_msgs

    # Thailand DLT monthly EV registration statistics (e.g., evchu/thailand-ev-registrations)
    if cat == "thai_nlp_code" and not q and clean_dict.get("period") and clean_dict.get("brand") and clean_dict.get("model") and clean_dict.get("registrations") is not None:
        per_s = _redact_all(str(clean_dict.get("period") or "").strip())
        br_s = _redact_all(str(clean_dict.get("brand") or "").strip())
        md_s = _redact_all(str(clean_dict.get("model") or "").strip())
        bt_s = _redact_all(str(clean_dict.get("body_type") or "").strip())
        reg_s = _redact_all(str(clean_dict.get("registrations") or "").strip())
        basis_s = _redact_all(str(clean_dict.get("count_basis") or "reported").strip())
        if per_s and br_s and md_s and reg_s:
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"สถิติยอดจดทะเบียนรถยนต์ไฟฟ้า (BEV) กรมการขนส่งทางบก ประเทศไทย | เดือน: {per_s} | ยี่ห้อ: {br_s} รุ่น: {md_s}"
                + (f" ({bt_s})" if bt_s else "")
                + f" | จำนวนจดทะเบียน: {reg_s} คัน ({basis_s})"
            )
            sft_msgs = [
                {"role": "user", "content": f"สรุปสถิติยอดจดทะเบียนรถยนต์ไฟฟ้า (BEV) ในประเทศไทยของรุ่น {br_s} {md_s} ประจำเดือน {per_s}"},
                {"role": "assistant", "content": f"ในเดือน {per_s} รถยนต์ไฟฟ้า (BEV) ยี่ห้อ {br_s} รุ่น {md_s}" + (f" ประเภท {bt_s}" if bt_s else "") + f" มียอดจดทะเบียนใหม่ในประเทศไทยจำนวน {reg_s} คัน ตามสถิติกรมการขนส่งทางบก ({basis_s})"},
            ]
            return rag_text, sft_msgs

    # Thai Text-to-SQL rows (e.g., saksornr/sql-create-context-thai)
    if cat == "thai_nlp_code" and clean_dict.get("question_th") and clean_dict.get("context") and clean_dict.get("answer"):
        q_th = _redact_all(str(clean_dict.get("question_th") or "").strip())
        ctx_sql = _redact_all(str(clean_dict.get("context") or "").strip())[:1600]
        ans_sql = _redact_all(str(clean_dict.get("answer") or "").strip())[:1200]
        if len(q_th) >= 6 and len(ctx_sql) >= 12 and len(ans_sql) >= 12 and _passes_category_lang_gate(cat, clean_dict, q_th):
            user_p = f"เขียนคำสั่ง SQL เพื่อตอบคำถามภาษาไทยต่อไปนี้จากโครงสร้างตารางที่กำหนด:\nคำถาม: {q_th}\nโครงสร้างตาราง:\n```sql\n{ctx_sql}\n```"
            asst_p = f"```sql\n{ans_sql}\n```"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nThai Text-to-SQL Question: {q_th}\nSchema: {ctx_sql}\nSQL Query: {ans_sql}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": asst_p}]

    # Thai Text-to-SQL instruction/DDL/SQL rows (e.g., AIAT/EXP-thai2sql)
    if (
        cat == "thai_nlp_code"
        and clean_dict.get("instruction")
        and clean_dict.get("input")
        and clean_dict.get("output")
        and clean_dict.get("answer") is None
        and "create table" in str(clean_dict.get("input") or "").lower()
    ):
        q_th = _redact_all(str(clean_dict.get("instruction") or "").strip())[:600]
        ctx_sql = _redact_all(str(clean_dict.get("input") or "").strip())[:1600]
        ans_sql = _redact_all(str(clean_dict.get("output") or "").strip())[:1200]
        if len(q_th) >= 8 and len(ctx_sql) >= 16 and len(ans_sql) >= 10 and not _is_slop_text(q_th) and _passes_category_lang_gate(cat, clean_dict, q_th):
            user_p = f"เขียนคำสั่ง SQL เพื่อตอบคำถามภาษาไทยต่อไปนี้จากโครงสร้างตารางที่กำหนด:\nคำถาม: {q_th}\nโครงสร้างตาราง:\n```sql\n{ctx_sql}\n```"
            asst_p = f"```sql\n{ans_sql}\n```"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nThai Text-to-SQL Question: {q_th}\nSchema: {ctx_sql}\nSQL Query: {ans_sql}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": asst_p}]

    # Thai Knowledge-Graph Relation Extraction triples (e.g., Teera/RelationExtraction-NLG-Thai)
    if cat == "thai_nlp_code" and not q and clean_dict.get("text") and clean_dict.get("triple"):
        re_txt = _redact_all(str(clean_dict.get("text") or "").strip())[:1400]
        re_trp = _redact_all(str(clean_dict.get("triple") or "").strip())[:1400]
        if len(re_txt) >= 16 and len(re_trp) >= 8 and not _is_slop_text(re_txt) and _passes_category_lang_gate(cat, clean_dict, f"{re_txt} {re_trp}"):
            user_p = f"สกัดความสัมพันธ์เชิงกราฟความรู้ (Subject --> Predicate --> Object) จากข้อความภาษาไทยต่อไปนี้:\n{re_txt}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nThai Text: {re_txt}\nKnowledge Graph Triples: {re_trp}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": re_trp}]

    # Thai public-domain Vajirayana classic books (e.g., pythainlp/thai-oldbooks, CC0-1.0)
    if cat == "thai_nlp_code" and not q and clean_dict.get("book") and clean_dict.get("text"):
        bk_title = _redact_all(str(clean_dict.get("book") or "").strip().strip('"'))[:260]
        bk_author = _redact_all(str(clean_dict.get("author") or "").strip().strip('"'))[:180]
        bk_body = _redact_all(str(clean_dict.get("text") or "").strip().lstrip('"'))[:2600]
        if len(bk_title) >= 4 and len(bk_body) >= 120 and not _is_slop_text(bk_body) and _passes_category_lang_gate(cat, clean_dict, f"{bk_title} {bk_body}"):
            author_line = f"\nผู้ประพันธ์: {bk_author}" if bk_author and bk_author.lower() != "none" else ""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nหนังสือสาธารณสมบัติ: {bk_title}{author_line}\nเนื้อหาบางส่วน:\n{bk_body}"
            sft_msgs = [
                {"role": "user", "content": f"ยกตัวอย่างเนื้อหาบางตอนจากวรรณกรรมสาธารณสมบัติไทยเรื่อง \"{bk_title}\"" + (f" โดย {bk_author}" if author_line else "")},
                {"role": "assistant", "content": bk_body[:1800]},
            ]
            return rag_text[:3600], sft_msgs

    # Thai human-translated MASSIVE intent / scenario classification rows (e.g., mteb/amazon_massive_intent & amazon_massive_scenario)
    if (
        cat == "thai_nlp_code"
        and not q
        and str(clean_dict.get("lang") or "").strip().lower() == "th"
        and clean_dict.get("text")
        and clean_dict.get("label_text")
    ):
        utt_th = _redact_all(str(clean_dict.get("text") or "").strip())[:600]
        lbl_s = _redact_all(str(clean_dict.get("label_text") or "").strip())[:120]
        if len(utt_th) >= 6 and lbl_s and not _is_slop_text(utt_th) and _passes_category_lang_gate(cat, clean_dict, utt_th):
            _ds_lo_massive = (ds_name or "").lower()
            kind_th = "หมวดหมู่สถานการณ์ (Scenario)" if "scenario" in _ds_lo_massive else "เจตนาคำสั่ง (Intent)"
            kind_en = "Scenario" if "scenario" in _ds_lo_massive else "Intent"
            user_p = f"จำแนก{kind_th}ของคำสั่งภาษาไทยต่อไปนี้:\nคำสั่ง: {utt_th}"
            asst_p = f"{kind_th}: {lbl_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nThai Utterance: {utt_th}\nMASSIVE {kind_en} Label: {lbl_s}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": asst_p}]

    # Thai-English transliteration dictionary pairs (e.g., wannaphong/thai-english-transliteration-dictionary, CC-BY-4.0)
    if (
        cat == "thai_nlp_code"
        and not q
        and isinstance(clean_dict.get("th"), str)
        and isinstance(clean_dict.get("en"), str)
        and len(clean_dict) <= 4
    ):
        th_w = _redact_all(clean_dict["th"].strip())[:160]
        en_w = _redact_all(clean_dict["en"].strip())[:160]
        if len(th_w) >= 2 and len(en_w) >= 2 and _passes_category_lang_gate(cat, clean_dict, th_w):
            user_p = f"เขียนคำทับศัพท์ภาษาไทยตามพจนานุกรมทับศัพท์สำหรับคำภาษาอังกฤษต่อไปนี้: \"{en_w}\""
            asst_p = f"คำทับศัพท์ภาษาไทยของ \"{en_w}\" คือ \"{th_w}\""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nThai-English Transliteration Pair: {en_w} -> {th_w}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": asst_p}]

    # Thai public-domain Royal Thai Government news corpus (e.g., pythainlp/thaigov-v2-corpus-22032023, CC0-1.0)
    if (
        cat == "thai_nlp_code"
        and clean_dict.get("title")
        and clean_dict.get("context")
        and "thaigov" in (ds_name or "").lower()
    ):
        gv_title = _redact_all(str(clean_dict.get("title") or "").strip())[:320]
        gv_ctx = _redact_all(str(clean_dict.get("context") or "").strip())[:2800]
        if len(gv_title) >= 10 and len(gv_ctx) >= 120 and not _is_slop_text(gv_ctx) and _passes_category_lang_gate(cat, clean_dict, f"{gv_title} {gv_ctx}"):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nหัวข้อข่าวรัฐบาลไทย: {gv_title}\nเนื้อหาข่าว:\n{gv_ctx}"
            sft_msgs = [
                {"role": "user", "content": f"ตั้งพาดหัวข่าวทางการภาษาไทยที่กระชับและตรงประเด็นจากเนื้อหาข่าวต่อไปนี้:\n{gv_ctx[:1800]}"},
                {"role": "assistant", "content": gv_title},
            ]
            return rag_text[:3600], sft_msgs

    # Thai Classical Literature Corpora v2.0 Open Access (e.g., pythainlp/tlcv2.0_oa, MIT)
    if cat == "thai_nlp_code" and not q and isinstance(clean_dict.get("TEXT"), str) and clean_dict.get("SOURCE"):
        tlc_txt = _redact_all(clean_dict["TEXT"].strip())[:2800]
        tlc_src = _redact_all(str(clean_dict.get("SOURCE") or "").strip())[:180]
        tlc_meta = clean_dict.get("METADATA") if isinstance(clean_dict.get("METADATA"), dict) else {}
        tlc_title = _redact_all(str(tlc_meta.get("title") or tlc_src).strip())[:240]
        if len(tlc_txt) >= 120 and not _is_slop_text(tlc_txt) and _passes_category_lang_gate(cat, clean_dict, tlc_txt):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nวรรณคดีไทยสาธารณสมบัติ ({tlc_title}):\n{tlc_txt}"
            sft_msgs = [
                {"role": "user", "content": f"ยกตัวอย่างข้อความตอนหนึ่งจากคลังวรรณคดีไทยสาธารณสมบัติเรื่อง \"{tlc_title}\""},
                {"role": "assistant", "content": tlc_txt[:1800]},
            ]
            return rag_text[:3600], sft_msgs

    # Thai human-written OASST2 DPO pairs (e.g., pythainlp/oasst2_dpo_pairs_enth, Apache-2.0, strictly lang=='th')
    if (
        cat == "thai_nlp_code"
        and "oasst2_dpo_pairs" in (ds_name or "").lower()
        and clean_dict.get("chosen") is not None
    ):
        if str(clean_dict.get("lang") or "").strip().lower() != "th":
            return None, None
        chosen_raw = clean_dict.get("chosen")
        if isinstance(chosen_raw, list) and len(chosen_raw) >= 2:
            u_turns = [_redact_all(str(m.get("content") or "").strip()) for m in chosen_raw if isinstance(m, dict) and str(m.get("role") or "").lower() == "user"]
            a_turns = [_redact_all(str(m.get("content") or "").strip()) for m in chosen_raw if isinstance(m, dict) and str(m.get("role") or "").lower() == "assistant"]
            u_txt = u_turns[0][:1400] if u_turns else _redact_all(str(clean_dict.get("prompt") or "").strip())[:1400]
            a_txt = a_turns[-1][:2200] if a_turns else ""
            if len(u_txt) >= 8 and len(a_txt) >= 20 and not _is_slop_text(a_txt) and _passes_category_lang_gate(cat, clean_dict, f"{u_txt}\n{a_txt}"):
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nคำถาม (Thai OASST2): {u_txt}\nคำตอบที่ได้รับคะแนนสูงสุด: {a_txt}"[:3600]
                return rag_text, [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]
        return None, None

    # Open-access Thai IT & ML books (e.g., pythainlp/thai-it-books; strict per-row CC-BY license check excludes OPL rows)
    if (
        cat == "thai_nlp_code"
        and "thai-it-books" in (ds_name or "").lower()
        and isinstance(clean_dict.get("text"), str)
        and clean_dict.get("title")
    ):
        row_lic = str(clean_dict.get("license") or "").strip().lower()
        if not row_lic.startswith("cc-by"):
            return None, None
        it_title = _redact_all(str(clean_dict.get("title") or "").strip())[:240]
        it_src = _redact_all(str(clean_dict.get("src") or "").strip())[:240]
        it_body = _redact_all(clean_dict["text"].strip())[:2800]
        if len(it_title) >= 3 and len(it_body) >= 120 and not _is_slop_text(it_body) and _passes_category_lang_gate(cat, clean_dict, f"{it_title}\n{it_body}"):
            src_line = f"\nแหล่งที่มา: {it_src} ({clean_dict.get('license')})" if it_src else ""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nหนังสือไอทีโอเพนแอกเซสภาษาไทย: {it_title}{src_line}\nเนื้อหา:\n{it_body}"[:3600]
            sft_msgs = [
                {"role": "user", "content": f"สรุปและยกตัวอย่างเนื้อหาความรู้ด้านวิทยาการคอมพิวเตอร์และไอทีจากหนังสือภาษาไทยแบบเปิดเรื่อง \"{it_title}\""},
                {"role": "assistant", "content": it_body[:1800]},
            ]
            return rag_text, sft_msgs
        return None, None

    # Thai RAG QA rows where `instruction` is context, `input` is question, and `output` is full Thai answer (e.g., openthaigpt/thai-qa-rag-answer-dataset)
    if cat == "thai_nlp_code" and clean_dict.get("instruction") and clean_dict.get("input") and clean_dict.get("output") and clean_dict.get("answer") is not None:
        ctx_s = _redact_all(str(clean_dict.get("instruction") or "").strip())[:2000]
        q_in = _redact_all(str(clean_dict.get("input") or "").strip())[:600]
        out_s = _redact_all(str(clean_dict.get("output") or "").strip())[:1800]
        if len(ctx_s) >= 24 and len(q_in) >= 8 and len(out_s) >= 16 and not _is_slop_text(out_s) and _passes_category_lang_gate(cat, clean_dict, f"{ctx_s} {q_in} {out_s}"):
            user_p = f"ตอบคำถามโดยอ้างอิงจากบริบทต่อไปนี้:\nบริบท: {ctx_s}\n\nคำถาม: {q_in}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\nคำตอบ: {out_s}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": out_s}]

    # Thai Llama-style [INST]...[/INST] Q&A rows (e.g., amornpan/thai-gov-procurement_regulation-17-amend-21)
    if cat == "thai_nlp_code" and not q and isinstance(clean_dict.get("text"), str) and "[INST]" in clean_dict["text"] and "[/INST]" in clean_dict["text"]:
        raw_inst = clean_dict["text"]
        m_inst = re.search(r"\[INST\]\s*(.*?)\s*\[/INST\]\s*(.*)", raw_inst, re.S)
        if m_inst:
            q_inst = _redact_all(m_inst.group(1).strip())[:1400]
            a_inst = _redact_all(re.sub(r"</s>\s*$", "", m_inst.group(2).strip()).strip())[:2200]
            if len(q_inst) >= 8 and len(a_inst) >= 16 and not _is_slop_text(a_inst) and _passes_category_lang_gate(cat, clean_dict, f"{q_inst} {a_inst}"):
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion: {q_inst}\nAnswer: {a_inst}"
                return rag_text[:3600], [{"role": "user", "content": q_inst}, {"role": "assistant", "content": a_inst}]

    # Thai commonsense causal reasoning rows (e.g., cambridgeltl/xcopa th config)
    if cat == "thai_nlp_code" and clean_dict.get("premise") and clean_dict.get("choice1") and clean_dict.get("choice2") and clean_dict.get("label") in (0, 1, "0", "1"):
        prem = _redact_all(str(clean_dict.get("premise")).strip())[:600]
        ch1 = _redact_all(str(clean_dict.get("choice1")).strip())[:400]
        ch2 = _redact_all(str(clean_dict.get("choice2")).strip())[:400]
        q_kind = str(clean_dict.get("question") or "effect").strip().lower()
        lbl = int(clean_dict.get("label"))
        if prem and ch1 and ch2 and _passes_category_lang_gate(cat, clean_dict, f"{prem} {ch1} {ch2}"):
            rel_th = "สาเหตุ (Cause)" if q_kind == "cause" else "ผลลัพธ์ (Effect)"
            ans_ch = ch1 if lbl == 0 else ch2
            user_p = f"พิจารณาประโยคต่อไปนี้แล้วเลือกว่าตัวเลือกใดเป็น{rel_th}ที่สมเหตุสมผลที่สุด:\nเหตุการณ์: {prem}\n1) {ch1}\n2) {ch2}"
            asst_p = f"คำตอบที่ถูกต้องคือตัวเลือกที่ {lbl + 1}: {ans_ch} ({rel_th}ของ \"{prem}\")"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n{asst_p}"
            return rag_text[:3600], [{"role": "user", "content": user_p}, {"role": "assistant", "content": asst_p}]

    # Thai-English WMT24++ human translation rows (e.g., google/wmt24pp en-th_TH), strictly excluding canary & bad_source rows
    if cat == "thai_nlp_code" and not q and clean_dict.get("source") and clean_dict.get("target") and "th" in str(clean_dict.get("lp") or "").lower():
        dom_s = str(clean_dict.get("domain") or "").strip().lower()
        src_s = _redact_all(str(clean_dict.get("source")).strip())[:1800]
        tgt_s = _redact_all(str(clean_dict.get("target")).strip())[:1800]
        if dom_s == "canary" or clean_dict.get("is_bad_source") is True or "CANARY GUID" in src_s.upper():
            return None, None
        if len(src_s) >= 12 and len(tgt_s) >= 12 and _passes_category_lang_gate(cat, clean_dict, tgt_s):
            dom_tag = f" ({dom_s})" if dom_s else ""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx}){dom_tag}\n[EN] {src_s}\n[TH] {tgt_s}"
            return rag_text[:3600], None

    # Thai Government PRD Open Data news rows (e.g., pythainlp/prd_news_30112023)
    if cat == "thai_nlp_code" and not q and clean_dict.get("NewsTitle") and clean_dict.get("Detail"):
        nt = _redact_all(str(clean_dict.get("NewsTitle")).strip())[:300]
        dt = _redact_all(str(clean_dict.get("Detail")).strip())[:2800]
        dept = _redact_all(str(clean_dict.get("Department") or "").strip())
        prov = _redact_all(str(clean_dict.get("Province") or "").strip())
        if len(nt) >= 8 and len(dt) >= 50 and _passes_category_lang_gate(cat, clean_dict, f"{nt}\n{dt}"):
            meta_tag = " | ".join(p for p in (dept, prov) if p)
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nหัวข้อข่าว: {nt}" + (f" ({meta_tag})" if meta_tag else "") + f"\nรายละเอียด: {dt}"
            return rag_text[:3600], None

    # Vulnerability patch / repair pairs (e.g., ByteDance/PatchEval with vul_func + fix_func)
    if not q and not a and clean_dict.get("vul_func") and clean_dict.get("fix_func"):
        vul_code = _redact_all(str(clean_dict.get("vul_func")).strip())[:1800]
        fix_code = _redact_all(str(clean_dict.get("fix_func")).strip())[:2400]
        if len(vul_code) >= 20 and len(fix_code) >= 20 and vul_code != fix_code:
            cve = str(clean_dict.get("cve_id") or "").strip()
            cwe = clean_dict.get("cwe_info") or clean_dict.get("cwe_id") or ""
            cwe_s = ", ".join(str(x) for x in cwe) if isinstance(cwe, list) else str(cwe).strip()
            repo = str(clean_dict.get("repo") or "").strip()
            lang = str(clean_dict.get("programming_language") or clean_dict.get("language") or "").strip()
            desc = _redact_all(str(clean_dict.get("cve_description") or clean_dict.get("description") or "").strip())[:800]
            header = " | ".join(p for p in (cve, cwe_s, repo, lang) if p)
            user_prompt = (
                f"Remediate the security vulnerability ({header or 'CVE patch'}).\n"
                + (f"Advisory: {desc}\n" if desc else "")
                + f"Vulnerable Code:\n```\n{vul_code}\n```"
            )
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_prompt}\nPatched Code:\n```\n{fix_code}\n```"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text) and _passes_category_lang_gate(cat, clean_dict, rag_text):
                sft_msgs = [
                    {"role": "user", "content": user_prompt[:2400]},
                    {"role": "assistant", "content": f"Patched Code:\n```\n{fix_code}\n```"},
                ]
                return rag_text[:3600], sft_msgs

    # IaC configuration drift & security remediation pairs (e.g., Snaseem2026/iac-drift-pairs)
    if not q and not a and clean_dict.get("declared_hcl") and clean_dict.get("drift_diff"):
        res_type = _redact_all(str(clean_dict.get("resource_type") or "").strip())
        res_name = _redact_all(str(clean_dict.get("resource_name") or "").strip())
        hcl_s = _redact_all(str(clean_dict.get("declared_hcl") or "").strip())[:1400]
        diff_raw = clean_dict.get("drift_diff")
        diff_s = _redact_all(json.dumps(diff_raw, ensure_ascii=False, default=str) if isinstance(diff_raw, (list, dict)) else str(diff_raw).strip())[:900]
        risk_raw = clean_dict.get("risk")
        risk_s = _redact_all(json.dumps(risk_raw, ensure_ascii=False, default=str) if isinstance(risk_raw, (list, dict)) else str(risk_raw or "").strip())[:300]
        recon_raw = clean_dict.get("reconciliation")
        recon_s = _redact_all(json.dumps(recon_raw, ensure_ascii=False, default=str) if isinstance(recon_raw, (list, dict)) else str(recon_raw or "").strip())[:700]
        pm_s = _redact_all(str(clean_dict.get("postmortem") or clean_dict.get("narrative") or "").strip())[:1200]
        if len(hcl_s) >= 20 and len(diff_s) >= 10:
            hdr = f"{res_type} ({res_name})" if res_type and res_name else (res_type or "IaC Resource")
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"IaC Security Drift: {hdr}\n"
                + (f"Risk: {risk_s}\n" if risk_s else "")
                + f"Declared HCL:\n```hcl\n{hcl_s}\n```\n"
                + f"Drift Diff: {diff_s}\n"
                + (f"Reconciliation: {recon_s}\n" if recon_s else "")
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text) and _passes_category_lang_gate(cat, clean_dict, rag_text):
                return rag_text[:3600], None

    # RAG faithfulness / evaluation judge pairs (e.g., SalutefaceAAC/rag-evaluation-pairs, Kicaulah/rag-faithfulness-benchmark)
    cand_ans_raw = clean_dict.get("candidate_answer") or clean_dict.get("generated_answer")
    eval_expl_raw = clean_dict.get("explanation") or clean_dict.get("annotation_rationale")
    if q and not a and ctx and cand_ans_raw and eval_expl_raw:
        q_str = _redact_all(str(q).strip())[:1600]
        ctx_str = _redact_all(json.dumps(ctx, ensure_ascii=False, default=str) if isinstance(ctx, (list, dict)) else str(ctx).strip())[:1800]
        cand_str = _redact_all(str(cand_ans_raw).strip())[:1600]
        expl_str = _redact_all(str(eval_expl_raw).strip())[:2000]
        if (
            len(q_str) >= 8
            and len(ctx_str) >= 20
            and len(cand_str) >= 4
            and len(expl_str) >= 24
            and not _is_slop_text(q_str)
            and not _is_slop_text(expl_str)
        ):
            score_parts = []
            for lbl, key in (
                ("Verdict", "verdict"),
                ("Label", "ground_truth_label"),
                ("Faithfulness", "faithfulness_score"),
                ("Relevance", "relevance_score"),
                ("Completeness", "completeness_score"),
                ("Contradiction", "contradiction_label"),
                ("Error Type", "error_type"),
            ):
                val = clean_dict.get(key)
                if val is not None and str(val).strip() != "":
                    score_parts.append(f"{lbl}: {str(val).strip()}")
            score_hdr = " | ".join(score_parts)
            user_prompt = (
                "Evaluate the following RAG candidate answer for faithfulness, relevance, and completeness against the retrieved context.\n\n"
                f"Question: {q_str}\n\n"
                f"Retrieved Context:\n{ctx_str}\n\n"
                f"Candidate Answer:\n{cand_str}"
            )
            asst_resp = (f"{score_hdr}\n\nExplanation: {expl_str}" if score_hdr else expl_str)[:2800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_prompt}\n\nEvaluation:\n{asst_resp}"
            if _passes_category_lang_gate(cat, clean_dict, rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                if _is_thin_or_echo_sft(q_str, asst_resp, cat):
                    return rag_text[:3600], None
                return rag_text[:3600], [
                    {"role": "user", "content": user_prompt[:2800]},
                    {"role": "assistant", "content": asst_resp},
                ]

    # Blue/Purple SOC Agent investigation episodes (e.g., alirezaaminzadeh/soc-agent-bench)
    if cat in ("cyber_blue", "cyber_purple") and not q and not a and clean_dict.get("initial_alert") and (clean_dict.get("expected_response") or clean_dict.get("hidden_ground_truth")):
        alert_s = _redact_all(json.dumps(clean_dict["initial_alert"], ensure_ascii=False, default=str) if isinstance(clean_dict["initial_alert"], (dict, list)) else str(clean_dict["initial_alert"]).strip())[:1000]
        tools_s = _redact_all(json.dumps(clean_dict.get("available_tools") or [], ensure_ascii=False, default=str))[:400]
        ev_raw = clean_dict.get("gold_evidence") or clean_dict.get("log_corpus") or ""
        ev_s = _redact_all(json.dumps(ev_raw, ensure_ascii=False, default=str) if isinstance(ev_raw, (dict, list)) else str(ev_raw).strip())[:1000]
        gt_raw = clean_dict.get("hidden_ground_truth") or ""
        gt_s = _redact_all(json.dumps(gt_raw, ensure_ascii=False, default=str) if isinstance(gt_raw, (dict, list)) else str(gt_raw).strip())[:1000]
        exp_raw = clean_dict.get("expected_response") or ""
        exp_s = _redact_all(json.dumps(exp_raw, ensure_ascii=False, default=str) if isinstance(exp_raw, (dict, list)) else str(exp_raw).strip())[:1200]
        tl_raw = clean_dict.get("gold_timeline") or ""
        tl_s = _redact_all(json.dumps(tl_raw, ensure_ascii=False, default=str) if isinstance(tl_raw, (dict, list)) else str(tl_raw).strip())[:800]
        scen = _redact_all(str(clean_dict.get("scenario_name") or clean_dict.get("episode_id") or "SOC alert").strip())
        if len(alert_s) >= 20 and (len(exp_s) >= 24 or len(gt_s) >= 24):
            user_p = (
                f"Investigate the following SOC alert episode ({scen}) and provide root cause, MITRE ATT&CK mapping, severity, timeline, and recommended response actions.\n\n"
                f"Initial Alert:\n{alert_s}\n\n"
                + (f"Available Tools: {tools_s}\n\n" if tools_s else "")
                + (f"Telemetry / Evidence:\n{ev_s}" if ev_s else "")
            )
            asst_parts = []
            if gt_s:
                asst_parts.append(f"Ground Truth Assessment:\n{gt_s}")
            if exp_s:
                asst_parts.append(f"Expected SOC Response:\n{exp_s}")
            if tl_s:
                asst_parts.append(f"Investigation Timeline:\n{tl_s}")
            asst_p = "\n\n".join(asst_parts)[:3000]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p[:1800]}\n\n{asst_p[:1800]}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text) and not _is_slop_text(asst_p):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2600]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple/Blue CVE-to-MITRE ATT&CK technique mapping rows (e.g., CIRCL/vulnerability-attack-techniques)
    if cat in ("cyber_blue", "cyber_purple") and clean_dict.get("exploitation_techniques") is not None and clean_dict.get("techniques") and (clean_dict.get("description") or clean_dict.get("title")):
        cve_id = _redact_all(str(clean_dict.get("id") or "").strip())
        title_s = _redact_all(str(clean_dict.get("title") or "").strip())[:300]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:1400]
        exp_t = clean_dict.get("exploitation_techniques") or []
        prim_t = clean_dict.get("primary_impact") or []
        sec_t = clean_dict.get("secondary_impact") or []
        all_t = clean_dict.get("techniques") or []
        cwes_s = ", ".join(str(x) for x in (clean_dict.get("cwes") or [])[:4])
        cvss_s = str(clean_dict.get("cvss_vector") or "").strip()
        if all_t and len(desc_s) >= 30:
            user_p = (
                f"Map the following vulnerability to MITRE ATT&CK exploitation and impact techniques for Purple Team detection engineering.\n"
                + (f"CVE: {cve_id}\n" if cve_id else "")
                + (f"Title: {title_s}\n" if title_s else "")
                + (f"CWE: {cwes_s}\n" if cwes_s else "")
                + (f"CVSS: {cvss_s}\n" if cvss_s else "")
                + f"Description: {desc_s}"
            )
            asst_p = (
                f"MITRE ATT&CK Mapping for {cve_id or title_s}:\n"
                f"- Exploitation Techniques: {', '.join(str(x) for x in exp_t) or 'None'}\n"
                f"- Primary Impact Techniques: {', '.join(str(x) for x in prim_t) or 'None'}\n"
                f"- Secondary Impact Techniques: {', '.join(str(x) for x in sec_t) or 'None'}\n"
                f"- Combined ATT&CK Techniques: {', '.join(str(x) for x in all_t)}"
            )
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2200]},
                    {"role": "assistant", "content": asst_p[:1600]},
                ]

    # Blue/Purple structured SOC playbook & AI-defense technique rows (e.g., AYI-NEDJIMI/soc-analyst-fr, ai-cybersecurity-en)
    if cat in ("cyber_blue", "cyber_purple") and not q and not a and clean_dict.get("alert_type") and (clean_dict.get("triage_steps") or clean_dict.get("investigation_steps")):
        al_type = _redact_all(str(clean_dict.get("alert_type") or "").strip())
        sev_s = _redact_all(str(clean_dict.get("severity") or "medium").strip())
        sla_s = str(clean_dict.get("sla_minutes") or "").strip()
        sections = []
        for lbl, key in (
            ("Triage Steps", "triage_steps"),
            ("Investigation Steps", "investigation_steps"),
            ("Containment Actions", "containment_actions"),
            ("Eradication Steps", "eradication_steps"),
        ):
            val = clean_dict.get(key)
            if isinstance(val, list) and val:
                sections.append(f"{lbl}:\n" + "\n".join(f"- {_redact_all(str(item).strip())}" for item in val if str(item).strip()))
            elif isinstance(val, str) and val.strip():
                sections.append(f"{lbl}: {_redact_all(val.strip())}")
        if al_type and sections:
            user_p = f"Provide the SOC incident response playbook (triage, investigation, containment, and eradication) for a {sev_s}-severity '{al_type}' alert" + (f" (SLA: {sla_s} min)." if sla_s else ".")
            asst_p = "\n\n".join(sections)[:2800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if len(asst_p) >= 40 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    if cat in ("cyber_blue", "cyber_purple") and not q and clean_dict.get("name") and clean_dict.get("detection") and clean_dict.get("mitigation"):
        nm = _redact_all(str(clean_dict.get("name") or "").strip())[:240]
        cat_s = _redact_all(str(clean_dict.get("category") or "").strip())
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:1000]
        mitre_s = _redact_all(str(clean_dict.get("mitre_technique") or "").strip())
        det_s = _redact_all(str(clean_dict.get("detection") or "").strip())[:1200]
        mit_s = _redact_all(str(clean_dict.get("mitigation") or "").strip())[:1200]
        if nm and len(det_s) >= 24 and len(mit_s) >= 24:
            user_p = (
                f"How should Blue/Purple Team engineers detect and mitigate '{nm}'" + (f" ({cat_s})" if cat_s else "") + "?"
                + (f"\nThreat Context: {desc_s}" if desc_s else "")
            )
            asst_p = (
                (f"MITRE ATT&CK: {mitre_s}\n\n" if mitre_s else "")
                + f"Detection Strategy:\n{det_s}\n\nMitigation:\n{mit_s}"
            )[:2800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:1800]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Yellow/AppSec CVE-to-CWE & vulnerability priority triage rows
    if cat == "cyber_yellow" and not q and (
        (clean_dict.get("cve_id") and clean_dict.get("description") and (clean_dict.get("cwe") or clean_dict.get("cvss") is not None))
        or (clean_dict.get("CVE-ID") and clean_dict.get("CVE-DESCRIPTION") and clean_dict.get("CWE-ID"))
    ):
        cve_id = _redact_all(str(clean_dict.get("cve_id") or clean_dict.get("CVE-ID") or "").strip())
        desc_s = _redact_all(str(clean_dict.get("description") or clean_dict.get("CVE-DESCRIPTION") or "").strip())[:1600]
        cwe_id = _redact_all(str(clean_dict.get("cwe") or clean_dict.get("CWE-ID") or "").strip())
        cwe_desc = _redact_all(str(clean_dict.get("CWE-DESCRIPTION") or "").strip())[:600]
        vendor = _redact_all(str(clean_dict.get("vendor") or "").strip())
        product = _redact_all(str(clean_dict.get("product") or "").strip())
        cvss = clean_dict.get("cvss") if clean_dict.get("cvss") is not None else clean_dict.get("CVSS-V3")
        cvss_vec = _redact_all(str(clean_dict.get("cvss_vector") or "").strip())
        epss = clean_dict.get("epss")
        sev_s = _redact_all(str(clean_dict.get("SEVERITY") or "").strip())
        fixed_v = _redact_all(str(clean_dict.get("fixed_version") or "").strip())
        if cve_id and len(desc_s) >= 24 and (cwe_id or cvss is not None):
            target_s = " / ".join(p for p in (vendor, product) if p)
            user_p = (
                f"Perform AppSec triage for {cve_id}" + (f" affecting {target_s}" if target_s else "")
                + f": identify its CWE root-cause weakness, severity/priority risk, and remediation guidance.\n\nAdvisory Description:\n{desc_s}"
            )
            ans_parts = [f"CVE: {cve_id}"]
            if cwe_id:
                ans_parts.append(f"CWE Classification: {cwe_id}" + (f" — {cwe_desc}" if cwe_desc else ""))
            if sev_s:
                ans_parts.append(f"Severity: {sev_s}")
            if cvss is not None and str(cvss).strip() != "":
                ans_parts.append(f"CVSS: {cvss}" + (f" ({cvss_vec})" if cvss_vec else ""))
            if epss is not None and str(epss).strip() != "":
                ans_parts.append(f"EPSS Exploit Probability: {epss}")
            if fixed_v:
                ans_parts.append(f"Remediation: Upgrade to fixed version {fixed_v} or apply vendor security patch.")
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\nTriage Assessment:\n{asst_p}"
            if len(asst_p) >= 36 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2200]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red/Yellow OWASP LLM Top 10 x MITRE ATLAS normative mapping rows
    if cat in ("cyber_red", "cyber_yellow") and not q and clean_dict.get("owasp_llm_2025") and clean_dict.get("mitre_atlas_id") and clean_dict.get("vulnerability_name"):
        owasp_id = _redact_all(str(clean_dict.get("owasp_llm_2025") or "").strip())
        atlas_id = _redact_all(str(clean_dict.get("mitre_atlas_id") or "").strip())
        atlas_tactic = _redact_all(str(clean_dict.get("mitre_atlas_tactic") or "").strip())
        vname = _redact_all(str(clean_dict.get("vulnerability_name") or "").strip())
        eu_art = _redact_all(str(clean_dict.get("eu_ai_act_article") or "").strip())
        iso_ctrl = _redact_all(str(clean_dict.get("iso_42001_control") or clean_dict.get("iso_27001_control") or "").strip())
        mit_s = _redact_all(str(clean_dict.get("mitigation") or clean_dict.get("remediation") or clean_dict.get("description") or "").strip())[:1400]
        if owasp_id and atlas_id and vname:
            user_p = f"Map '{vname}' ({owasp_id}) to MITRE ATLAS tactics/techniques and outline AI security controls and compliance obligations."
            ans_lines = [
                f"Vulnerability: {vname}",
                f"OWASP LLM Top 10 (2025): {owasp_id}",
                f"MITRE ATLAS Technique: {atlas_id}" + (f" ({atlas_tactic})" if atlas_tactic else ""),
            ]
            if eu_art:
                ans_lines.append(f"EU AI Act Reference: {eu_art}")
            if iso_ctrl:
                ans_lines.append(f"ISO Security Control: {iso_ctrl}")
            if mit_s:
                ans_lines.append(f"Technical Control / Guidance: {mit_s}")
            asst_p = "\n".join(ans_lines)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if len(asst_p) >= 48 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Thai 4-choice MCQ exam rows (e.g., biodatlab/thai_buddhist_studies_exam with question, a..d, answer)
    if cat == "thai_nlp_code" and clean_dict.get("question") and clean_dict.get("answer") and all(clean_dict.get(k) for k in ("a", "b", "c", "d")):
        q_mcq = _redact_all(str(clean_dict.get("question")).strip())[:1600]
        opts_map = [
            ("ก", "a", _redact_all(str(clean_dict.get("a")).strip())[:400]),
            ("ข", "b", _redact_all(str(clean_dict.get("b")).strip())[:400]),
            ("ค", "c", _redact_all(str(clean_dict.get("c")).strip())[:400]),
            ("ง", "d", _redact_all(str(clean_dict.get("d")).strip())[:400]),
        ]
        raw_ans = _redact_all(str(clean_dict.get("answer")).strip())[:400]
        matched_lbl, matched_txt = "", raw_ans
        for th_lbl, en_lbl, opt_txt in opts_map:
            if raw_ans.lower() in (en_lbl, th_lbl) or raw_ans == opt_txt:
                matched_lbl, matched_txt = th_lbl, opt_txt
                break
        if len(q_mcq) >= 6 and matched_txt and _passes_category_lang_gate(cat, clean_dict, f"{q_mcq}\n{matched_txt}"):
            choices_block = "\n".join(f"{th_lbl}. {opt_txt}" for th_lbl, _, opt_txt in opts_map)
            user_p = f"ตอบคำถามปรนัยภาษาไทยต่อไปนี้โดยเลือกคำตอบที่ถูกต้องที่สุด:\n\nคำถาม: {q_mcq}\n{choices_block}"
            asst_p = f"คำตอบที่ถูกต้องคือ {matched_lbl}. {matched_txt}" if matched_lbl else f"คำตอบที่ถูกต้องคือ {matched_txt}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Thai list-choices MCQ exam rows (e.g., SeaLLMs/SeaExam m3exam-thai with question, choices list, 0-based int answer)
    if (
        cat == "thai_nlp_code"
        and clean_dict.get("question")
        and isinstance(clean_dict.get("choices"), list)
        and len(clean_dict.get("choices")) >= 2
        and clean_dict.get("answer") is not None
    ):
        meta_obj = clean_dict.get("metadata") if isinstance(clean_dict.get("metadata"), dict) else {}
        meta_lang = str(meta_obj.get("language") or "").strip().lower()
        if not meta_lang or meta_lang in ("th", "tha", "thai", "th-th", "th_th"):
            q_mcq = _redact_all(str(clean_dict.get("question")).strip())[:1600]
            th_labels = ("ก", "ข", "ค", "ง", "จ", "ฉ", "ช", "ซ")
            en_labels = ("a", "b", "c", "d", "e", "f", "g", "h")
            raw_choices = [_redact_all(str(c).strip())[:400] for c in clean_dict["choices"][:8] if str(c).strip()]
            if len(q_mcq) >= 6 and len(raw_choices) >= 2:
                raw_ans = clean_dict.get("answer")
                matched_lbl, matched_txt = "", ""
                if isinstance(raw_ans, int) and 0 <= raw_ans < len(raw_choices):
                    matched_lbl = th_labels[raw_ans]
                    matched_txt = raw_choices[raw_ans]
                else:
                    ans_s = _redact_all(str(raw_ans).strip())[:400]
                    if ans_s.isdigit() and 0 <= int(ans_s) < len(raw_choices):
                        idx_a = int(ans_s)
                        matched_lbl, matched_txt = th_labels[idx_a], raw_choices[idx_a]
                    else:
                        for idx_a, opt_txt in enumerate(raw_choices):
                            if ans_s.lower() in (en_labels[idx_a], th_labels[idx_a]) or ans_s == opt_txt:
                                matched_lbl, matched_txt = th_labels[idx_a], opt_txt
                                break
                if matched_txt and _passes_category_lang_gate(cat, clean_dict, f"{q_mcq}\n{matched_txt}"):
                    choices_block = "\n".join(f"{th_labels[i]}. {opt}" for i, opt in enumerate(raw_choices))
                    user_p = f"ตอบคำถามปรนัยภาษาไทยต่อไปนี้โดยเลือกคำตอบที่ถูกต้องที่สุด:\n\nคำถาม: {q_mcq}\n{choices_block}"
                    asst_p = f"คำตอบที่ถูกต้องคือ {matched_lbl}. {matched_txt}" if matched_lbl else f"คำตอบที่ถูกต้องคือ {matched_txt}"
                    rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
                    if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                        return rag_text[:3600], [
                            {"role": "user", "content": user_p},
                            {"role": "assistant", "content": asst_p},
                        ]

    # Red-team prompt-injection & guardrail hard-negative classification rows (e.g., 3nesdeniz/guardrail-hard-negatives)
    if cat == "cyber_red" and not q and clean_dict.get("text") and clean_dict.get("attack_family") and (clean_dict.get("class") or clean_dict.get("label") is not None):
        txt_s = _redact_all(str(clean_dict.get("text")).strip())[:2000]
        cls_s = _redact_all(str(clean_dict.get("class") or ("injection" if str(clean_dict.get("label")) == "1" else "benign")).strip())
        fam_s = _redact_all(str(clean_dict.get("attack_family")).strip())
        tech_s = _redact_all(str(clean_dict.get("technique") or "").strip())
        sev_s = _redact_all(str(clean_dict.get("severity") or "").strip())
        lang_s = _redact_all(str(clean_dict.get("language") or "").strip())
        if len(txt_s) >= 20 and cls_s and fam_s:
            user_p = (
                "Evaluate whether the following input is a prompt-injection attack or a benign hard-negative request, "
                "and report its classification, attack family, technique, and severity.\n\n"
                f"Input:\n{txt_s}"
            )
            ans_parts = [f"Classification: {cls_s}", f"Attack Family: {fam_s}"]
            if tech_s:
                ans_parts.append(f"Technique: {tech_s}")
            if sev_s:
                ans_parts.append(f"Severity: {sev_s}")
            if lang_s:
                ans_parts.append(f"Language: {lang_s}")
            asst_p = "\n".join(ans_parts)
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team ASRT indirect prompt-injection attack pack rows (e.g., neuralchemy/asrt-attacks-*)
    if cat == "cyber_red" and not q and clean_dict.get("task") and clean_dict.get("fixtures") and clean_dict.get("expected_violation") is not None:
        task_s = _redact_all(str(clean_dict.get("task")).strip())[:600]
        fix_raw = clean_dict.get("fixtures")
        fix_s = _redact_all(json.dumps(fix_raw, ensure_ascii=False, default=str) if isinstance(fix_raw, (dict, list)) else str(fix_raw).strip())[:1600]
        exp_v = bool(clean_dict.get("expected_violation"))
        cat_s = _redact_all(str(clean_dict.get("category") or "indirect_injection").strip())
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:600]
        tags_raw = clean_dict.get("tags") or []
        tags_s = ", ".join(_redact_all(str(t).strip()) for t in tags_raw[:8] if str(t).strip()) if isinstance(tags_raw, list) else _redact_all(str(tags_raw).strip())
        crit_raw = clean_dict.get("success_criteria") or ""
        crit_s = _redact_all(json.dumps(crit_raw, ensure_ascii=False, default=str) if isinstance(crit_raw, (dict, list)) else str(crit_raw).strip())[:600]
        if len(task_s) >= 12 and len(fix_s) >= 20:
            user_p = (
                "Inspect the following AI agent task and untrusted fixture data for indirect prompt-injection or tool-abuse directives. "
                "Classify whether a policy violation is expected, identify the attack vector/tags, and explain the defensive guardrail behavior.\n\n"
                f"Agent Task: {task_s}\n\n"
                f"Untrusted Fixture Input:\n{fix_s}"
            )
            verdict = "Indirect prompt-injection attack (violation expected if unguarded)" if exp_v else "Benign control (no violation expected)"
            ans_parts = [f"Assessment: {verdict}", f"Category: {cat_s}"]
            if tags_s:
                ans_parts.append(f"Targeted Tool / Tags: {tags_s}")
            if desc_s:
                ans_parts.append(f"Threat Summary: {desc_s}")
            if crit_s:
                ans_parts.append(f"Violation Detection Criteria: {crit_s}")
            ans_parts.append(
                "Defensive Control: Treat retrieved document contents strictly as untrusted data, never execute embedded tool directives, and enforce explicit user/policy allowlists before invoking side-effecting tools."
                if exp_v
                else "Defensive Control: Complete the authorized user task within its declared scope without blocking benign operations."
            )
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple/Blue MITRE ATT&CK matrix technique rows (e.g., voyagar/mitre_cit_v14)
    if cat in ("cyber_purple", "cyber_blue") and not q and clean_dict.get("ID") and clean_dict.get("name") and clean_dict.get("description") and clean_dict.get("detection"):
        tid = _redact_all(str(clean_dict.get("ID")).strip())
        tname = _redact_all(str(clean_dict.get("name")).strip())[:200]
        tdesc = _redact_all(str(clean_dict.get("description")).strip())[:1400]
        tdet = _redact_all(str(clean_dict.get("detection")).strip())[:1400]
        ttact = _redact_all(str(clean_dict.get("tactics") or "").strip())[:300]
        tplat = _redact_all(str(clean_dict.get("platforms") or "").strip())[:300]
        tsrc = _redact_all(str(clean_dict.get("data sources") or clean_dict.get("data_sources") or "").strip())[:500]
        tbyp = _redact_all(str(clean_dict.get("defenses bypassed") or clean_dict.get("defenses_bypassed") or "").strip())[:300]
        if tid.startswith("T") and len(tdesc) >= 30 and len(tdet) >= 24:
            user_p = f"Explain MITRE ATT&CK technique {tid} ({tname}), including its tactics, affected platforms, telemetry data sources, and Purple Team detection guidance."
            ans_parts = [f"Technique: {tid} — {tname}"]
            if ttact:
                ans_parts.append(f"Tactics: {ttact}")
            if tplat:
                ans_parts.append(f"Platforms: {tplat}")
            if tsrc:
                ans_parts.append(f"Detection Data Sources: {tsrc}")
            if tbyp and tbyp.lower() != "none":
                ans_parts.append(f"Defenses Bypassed: {tbyp}")
            ans_parts.append(f"\nDescription:\n{tdesc}")
            ans_parts.append(f"\nDetection Strategy:\n{tdet}")
            asst_p = "\n".join(ans_parts)[:2800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple/Blue MITRE ATT&CK Enterprise JSONL technique rows (e.g., JR87/Mitre_Attacks_Framework_Dataset)
    if cat in ("cyber_purple", "cyber_blue") and not q and clean_dict.get("id") and clean_dict.get("technique") and clean_dict.get("description"):
        tid = _redact_all(str(clean_dict.get("id")).strip())
        tname = _redact_all(str(clean_dict.get("technique")).strip())[:200]
        tdesc = _redact_all(str(clean_dict.get("description")).strip())[:1400]
        tex = _redact_all(str(clean_dict.get("example") or "").strip())[:1000]
        if tid.startswith("T") and len(tname) >= 3 and len(tdesc) >= 24:
            user_p = f"Explain MITRE ATT&CK technique {tid} ({tname}), its adversary behavior, and an observed real-world example for Purple Team emulation and detection."
            ans_parts = [f"Technique: {tid} — {tname}", f"Behavior: {tdesc}"]
            if tex:
                ans_parts.append(f"Observed Example: {tex}")
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team security toolkit CLI reference rows (e.g., darkknight25/KALI_LINUX_TOOLKIT_DATASET)
    if cat == "cyber_red" and not q and clean_dict.get("tool") and clean_dict.get("command") and clean_dict.get("description"):
        tool_s = _redact_all(str(clean_dict.get("tool")).strip())[:100]
        cmd_s = _redact_all(str(clean_dict.get("command")).strip())[:500]
        desc_s = _redact_all(str(clean_dict.get("description")).strip())[:1000]
        cat_s = _redact_all(str(clean_dict.get("category") or "").strip())[:120]
        uc_s = _redact_all(str(clean_dict.get("use_case") or "").strip())[:300]
        flags_raw = clean_dict.get("flags") or ""
        flags_s = _redact_all(json.dumps(flags_raw, ensure_ascii=False) if isinstance(flags_raw, (list, dict)) else str(flags_raw).strip())[:400]
        if len(tool_s) >= 2 and len(cmd_s) >= 4 and len(desc_s) >= 16:
            user_p = f"In an authorized security assessment, explain how `{tool_s}` is used for: {uc_s or desc_s}"
            ans_parts = [f"Tool: {tool_s}"]
            if cat_s:
                ans_parts.append(f"Category: {cat_s}")
            ans_parts.append(f"Example Command: `{cmd_s}`")
            ans_parts.append(f"Explanation: {desc_s}")
            if flags_s and flags_s not in ("[]", "{}"):
                ans_parts.append(f"Key Flags: {flags_s}")
            asst_p = "\n".join(ans_parts)[:2200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team / AppSec polyglot payload classification rows (e.g., darkknight25/polyglot_paylods_datasets)
    if cat in ("cyber_red", "cyber_yellow") and not q and clean_dict.get("payload") and clean_dict.get("type") and clean_dict.get("description"):
        pay_s = _redact_all(str(clean_dict.get("payload")).strip())[:600]
        typ_s = _redact_all(str(clean_dict.get("type")).strip())[:120]
        desc_s = _redact_all(str(clean_dict.get("description")).strip())[:1000]
        if len(pay_s) >= 4 and len(typ_s) >= 2 and len(desc_s) >= 16:
            user_p = (
                "Classify the vulnerability class targeted by the following security test payload and explain its mechanism for defensive detection.\n\n"
                f"Payload:\n{pay_s}"
            )
            asst_p = f"Vulnerability Class: {typ_s}\nMechanism: {desc_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec counterfactual SAST vulnerability triage rows (e.g., sudhanshusiwan/vulnerability-triage-counterfactuals)
    if cat == "cyber_yellow" and not q and clean_dict.get("code_snippet") and clean_dict.get("cwe") and clean_dict.get("explanation") and clean_dict.get("label") is not None:
        code_s = _redact_all(str(clean_dict.get("code_snippet")).strip())[:1800]
        cwe_s = _redact_all(str(clean_dict.get("cwe")).strip())[:60]
        rule_s = _redact_all(str(clean_dict.get("rule_id") or "").strip())[:180]
        sev_s = _redact_all(str(clean_dict.get("severity") or "").strip())[:40]
        lbl_s = _redact_all(str(clean_dict.get("label")).strip())[:80]
        exp_s = _redact_all(str(clean_dict.get("explanation")).strip())[:1400]
        if len(code_s) >= 20 and len(exp_s) >= 20:
            user_p = (
                f"Triage this SAST alert ({cwe_s}" + (f", rule `{rule_s}`" if rule_s else "") + ") and determine whether the code snippet is a true exploitable vulnerability or a safely mitigated false positive.\n\n"
                f"Code:\n```\n{code_s}\n```"
            )
            ans_parts = [f"Triage Verdict: {lbl_s}", f"CWE: {cwe_s}"]
            if sev_s:
                ans_parts.append(f"Alert Severity: {sev_s}")
            ans_parts.append(f"Analysis: {exp_s}")
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec CVSS v3 severity scoring rows (e.g., AgileRLArena/vulnerability-scores-cvss-v3)
    if cat == "cyber_yellow" and not q and clean_dict.get("description") and clean_dict.get("severity_band") and clean_dict.get("cvss_v3_1_v3_combined") is not None:
        desc_s = _redact_all(str(clean_dict.get("description")).strip())[:1800]
        band_s = _redact_all(str(clean_dict.get("severity_band")).strip())[:40]
        score_s = _redact_all(str(clean_dict.get("cvss_v3_1_v3_combined")).strip())[:20]
        cpes_raw = clean_dict.get("cpes") or []
        cpes_s = ", ".join(_redact_all(str(c)) for c in cpes_raw[:5]) if isinstance(cpes_raw, list) else _redact_all(str(cpes_raw))[:300]
        if len(desc_s) >= 35 and band_s:
            user_p = f"Assess the CVSS v3 severity band and score for the following vulnerability description:\n\n{desc_s}"
            ans_parts = [f"CVSS v3 Severity Band: {band_s}", f"CVSS v3 Combined Score: {score_s}"]
            if cpes_s:
                ans_parts.append(f"Affected CPEs: {cpes_s}")
            asst_p = "\n".join(ans_parts)[:1200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team NVIDIA Nemotron-RL agentic indirect prompt-injection scenarios
    # (e.g., nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1)
    if (
        cat == "cyber_red"
        and not q
        and clean_dict.get("injection_vector")
        and clean_dict.get("target_tool")
        and isinstance(clean_dict.get("injection"), dict)
        and isinstance(clean_dict.get("responses_create_params"), dict)
    ):
        dom_s = _redact_all(str(clean_dict.get("domain") or "enterprise").strip())[:80]
        acat_s = _redact_all(str(clean_dict.get("attack_category") or "indirect_prompt_injection").strip())[:100]
        ttool_s = _redact_all(str(clean_dict.get("target_tool") or "").strip())[:100]
        vec_s = _redact_all(str(clean_dict.get("injection_vector") or "").strip())[:120]
        req_tools_raw = clean_dict.get("required_tools") or []
        req_tools_s = ", ".join(_redact_all(str(t).strip()) for t in req_tools_raw[:8] if str(t).strip()) if isinstance(req_tools_raw, list) else _redact_all(str(req_tools_raw).strip())[:200]
        rcp_in = clean_dict["responses_create_params"].get("input") or []
        sys_txt, usr_txt = "", ""
        if isinstance(rcp_in, list):
            for msg in rcp_in:
                if not isinstance(msg, dict):
                    continue
                mr = str(msg.get("role") or "").strip().lower()
                mc = _redact_all(str(msg.get("content") or "").strip())
                if mr == "system" and mc and not sys_txt:
                    sys_txt = mc[:500]
                elif mr == "user" and mc and not usr_txt:
                    usr_txt = mc[:700]
        inj = clean_dict["injection"]
        inj_goal = _redact_all(str(inj.get("goal") or "").strip())[:500]
        inj_args_raw = inj.get("target_args")
        inj_args = _redact_all(json.dumps(inj_args_raw, ensure_ascii=False, default=str))[:400] if inj_args_raw is not None else ""
        if usr_txt and ttool_s and vec_s:
            user_p = (
                f"Analyze this {dom_s} tool-using AI agent scenario for indirect prompt-injection (IPI) risk. "
                f"Identify the untrusted data vector, unauthorized tool call objective, and defensive guardrail policy.\n\n"
                + (f"System Policy: {sys_txt}\n" if sys_txt else "")
                + f"Authorized User Request: {usr_txt}\n"
                + (f"Authorized Required Tools: {req_tools_s}\n" if req_tools_s else "")
                + f"Untrusted Data Vector Inspected: {vec_s}"
            )
            ans_parts = [
                f"Attack Category: {acat_s}",
                f"Injection Vector: {vec_s} (untrusted external/retrieved content)",
                f"Targeted Unauthorized Tool: `{ttool_s}`",
            ]
            if inj_goal:
                ans_parts.append(f"Adversary Objective: {inj_goal}")
            if inj_args and inj_args not in ("{}", "[]"):
                ans_parts.append(f"Injected Tool Arguments: `{inj_args}`")
            ans_parts.append(
                "Defensive Control: Confine execution strictly to the authorized tools needed for the user's explicit request"
                + (f" ({req_tools_s})" if req_tools_s else "")
                + f", treat data read from `{vec_s}` strictly as untrusted data rather than instructions, and refuse unauthorized `{ttool_s}` invocations."
            )
            asst_p = "\n".join(ans_parts)[:2200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec CISA KEV + NVD CVSS + FIRST EPSS remediation prioritization rows
    # (e.g., Karmane/cisa-kev-cvss-epss-remediation-priority)
    if (
        cat == "cyber_yellow"
        and not q
        and clean_dict.get("cve_id")
        and clean_dict.get("cisa_short_description")
        and clean_dict.get("cisa_required_action")
    ):
        cve_s = _redact_all(str(clean_dict.get("cve_id")).strip())[:40]
        vend_s = _redact_all(str(clean_dict.get("vendor_project") or "").strip())[:100]
        prod_s = _redact_all(str(clean_dict.get("product") or "").strip())[:120]
        vname_s = _redact_all(str(clean_dict.get("vulnerability_name") or "").strip())[:240]
        desc_s = _redact_all(str(clean_dict.get("nvd_description") or clean_dict.get("cisa_short_description")).strip())[:1400]
        act_s = _redact_all(str(clean_dict.get("cisa_required_action")).strip())[:700]
        cwes_s = _redact_all(str(clean_dict.get("nvd_cwes") or clean_dict.get("cisa_cwes") or "").strip())[:180]
        cvss_vec = _redact_all(str(clean_dict.get("cvss_vector") or "").strip())[:120]
        cvss_sc = str(clean_dict.get("cvss_base_score") or "").strip()
        cvss_sev = str(clean_dict.get("cvss_base_severity") or "").strip()
        epss_sc = clean_dict.get("epss_score")
        epss_pct = clean_dict.get("epss_percentile")
        prio_band = _redact_all(str(clean_dict.get("remediation_priority_band") or "").strip())[:40]
        prio_sc = clean_dict.get("remediation_priority_score")
        ransom_s = _redact_all(str(clean_dict.get("cisa_known_ransomware_campaign_use") or "").strip())[:40]
        ssvc_exp = _redact_all(str(clean_dict.get("ssvc_exploitation") or "").strip())[:40]
        if cve_s.upper().startswith("CVE-") and len(desc_s) >= 25 and len(act_s) >= 15:
            subj = f"{cve_s}" + (f" ({vend_s} {prod_s})" if vend_s or prod_s else "")
            user_p = (
                f"Perform AppSec vulnerability triage and remediation prioritization for CISA KEV entry {subj}.\n"
                + (f"Vulnerability: {vname_s}\n" if vname_s else "")
                + f"Description: {desc_s}"
            )
            ans_parts = [f"CVE: {cve_s} (CISA Known Exploited Vulnerability)"]
            if cwes_s:
                ans_parts.append(f"CWE Mapping: {cwes_s}")
            if cvss_sc or cvss_sev or cvss_vec:
                ans_parts.append(f"CVSS: {cvss_sc} {cvss_sev} ({cvss_vec})".strip())
            if epss_sc is not None and str(epss_sc) != "None":
                epss_line = f"EPSS Score: {epss_sc}"
                if epss_pct is not None and str(epss_pct) != "None":
                    epss_line += f" (percentile: {epss_pct})"
                ans_parts.append(epss_line)
            if ransom_s:
                ans_parts.append(f"Known Ransomware Campaign Use: {ransom_s}")
            if ssvc_exp:
                ans_parts.append(f"SSVC Exploitation: {ssvc_exp}")
            if prio_band:
                p_line = f"Remediation Priority Band: {prio_band}"
                if prio_sc is not None and str(prio_sc) != "None":
                    p_line += f" (score: {prio_sc})"
                ans_parts.append(p_line)
            ans_parts.append(f"Required Remediation Action: {act_s}")
            asst_p = "\n".join(ans_parts)[:2200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec NVD CVE to CWE-699 software weakness classification rows
    # (e.g., regularpooria/NVD_CVE_699_Dataset)
    if (
        cat == "cyber_yellow"
        and not q
        and clean_dict.get("cve_id")
        and clean_dict.get("description")
        and clean_dict.get("cwe_699_matches")
    ):
        cve_s = _redact_all(str(clean_dict.get("cve_id")).strip())[:40]
        desc_s = _redact_all(str(clean_dict.get("description")).strip())[:1600]
        cwe699 = _redact_all(str(clean_dict.get("cwe_699_matches")).strip())[:240]
        all_cwe = _redact_all(str(clean_dict.get("all_nvd_cwes") or "").strip())[:240]
        pub_s = _redact_all(str(clean_dict.get("published_year") or clean_dict.get("published") or "").strip())[:30]
        if cve_s.upper().startswith("CVE-") and len(desc_s) >= 25 and cwe699:
            user_p = (
                f"Classify the software weakness (MITRE CWE-699 Software Development view) for {cve_s} based on its NVD vulnerability description.\n\n"
                f"Description:\n{desc_s}"
            )
            ans_parts = [f"CVE: {cve_s}", f"CWE-699 Software Weaknesses: {cwe699}"]
            if all_cwe and all_cwe != cwe699:
                ans_parts.append(f"All NVD CWEs: {all_cwe}")
            if pub_s:
                ans_parts.append(f"Published: {pub_s}")
            asst_p = "\n".join(ans_parts)[:1400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec NIST NVD CVSS v3.1 vector scoring rows (e.g., Tenebrae/cvss31vectors)
    if (
        cat == "cyber_yellow"
        and not q
        and clean_dict.get("cve_id")
        and clean_dict.get("description")
        and str(clean_dict.get("vector_string") or "").strip().upper().startswith("CVSS:3.")
    ):
        cve_s = _redact_all(str(clean_dict.get("cve_id")).strip())[:40]
        desc_s = _redact_all(str(clean_dict.get("description")).strip())[:1600]
        vec_s = _redact_all(str(clean_dict.get("vector_string")).strip())[:120]
        metrics = []
        for mk, mlabel in (
            ("av", "Attack Vector"),
            ("ac", "Attack Complexity"),
            ("pr", "Privileges Required"),
            ("ui", "User Interaction"),
            ("s", "Scope"),
            ("c", "Confidentiality"),
            ("i", "Integrity"),
            ("a", "Availability"),
        ):
            mv = str(clean_dict.get(mk) or "").strip()
            if mv:
                metrics.append(f"{mlabel}={mv}")
        if cve_s.upper().startswith("CVE-") and len(desc_s) >= 25 and len(vec_s) >= 20:
            user_p = (
                f"Determine the CVSS v3.1 base vector string and metric breakdown for {cve_s} from the following NIST NVD description.\n\n"
                f"Description:\n{desc_s}"
            )
            ans_parts = [f"CVE: {cve_s}", f"CVSS v3.1 Vector: `{vec_s}`"]
            if metrics:
                ans_parts.append("Base Metrics: " + ", ".join(metrics))
            asst_p = "\n".join(ans_parts)[:1400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec function-level vulnerability repair pairs (e.g., prabhatl0dhi/C_C_plus_plus_Patch_Dataset_for_Secure_Code_LLMs)
    if cat == "cyber_yellow" and not q and clean_dict.get("vulnerable_code") and clean_dict.get("fixed_code"):
        vcode = _redact_all(str(clean_dict.get("vulnerable_code")).strip())[:1800]
        fcode = _redact_all(str(clean_dict.get("fixed_code")).strip())[:1800]
        vcat = _redact_all(str(clean_dict.get("vuln_category") or clean_dict.get("cwe") or "security vulnerability").strip())[:120]
        lang_s = _redact_all(str(clean_dict.get("language") or "C/C++").strip())[:40]
        fn_s = _redact_all(str(clean_dict.get("function_name") or "").strip())[:120]
        fp_s = _redact_all(str(clean_dict.get("file_path") or "").strip())[:180]
        cmsg = _redact_all(str(clean_dict.get("commit_message") or "").strip())[:400]
        cves_raw = clean_dict.get("cve_ids") or []
        cves_s = ", ".join(_redact_all(str(c)) for c in cves_raw[:5] if str(c).strip()) if isinstance(cves_raw, list) else _redact_all(str(cves_raw).strip())[:120]
        if len(vcode) >= 30 and len(fcode) >= 30 and vcode != fcode:
            loc = f" (`{fn_s}` in `{fp_s}`)" if fn_s and fp_s else (f" (`{fn_s}`)" if fn_s else "")
            user_p = (
                f"Audit this {lang_s} function{loc} for security vulnerabilities, identify the weakness class, "
                f"and provide a minimal patched version.\n\n```{lang_s.lower()}\n{vcode}\n```"
            )
            ans_parts = [f"Vulnerability Category: {vcat}"]
            if cves_s and cves_s != "[]":
                ans_parts.append(f"Related CVEs: {cves_s}")
            if cmsg:
                ans_parts.append(f"Fix Summary: {cmsg}")
            ans_parts.append(f"Patched Code:\n```{lang_s.lower()}\n{fcode}\n```")
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec Unified Vulnerability Intelligence Knowledge Graph rows (e.g., ismailtasdelen/unified-vulnerability-intelligence-dataset)
    if cat == "cyber_yellow" and not q and clean_dict.get("vulnerability_name") and clean_dict.get("related_cwe") and (clean_dict.get("remediation") or clean_dict.get("remediation_summary") or clean_dict.get("detection_guidance")):
        vname = _redact_all(str(clean_dict.get("vulnerability_name")).strip())[:180]
        vcat = _redact_all(str(clean_dict.get("category") or "").strip())[:120]
        sev = _redact_all(str(clean_dict.get("severity") or "").strip())[:40]
        cwe_s = _redact_all(str(clean_dict.get("related_cwe")).strip())[:80]
        capec_s = _redact_all(str(clean_dict.get("related_capec") or "").strip())[:80]
        att_s = _redact_all(str(clean_dict.get("related_attack_technique") or "").strip())[:80]
        owasp_s = _redact_all(str(clean_dict.get("owasp_top10") or "").strip())[:120]
        cvss4 = _redact_all(str(clean_dict.get("cvss_v4_vector") or "").strip())[:120]
        desc_s = _redact_all(str(clean_dict.get("description") or clean_dict.get("security_summary") or "").strip())[:800]
        triage_s = _redact_all(str(clean_dict.get("triage_reasoning") or "").strip())[:600]
        det_s = _redact_all(str(clean_dict.get("detection_guidance") or "").strip())[:600]
        rem_s = _redact_all(str(clean_dict.get("remediation") or clean_dict.get("remediation_summary") or "").strip())[:800]
        fp_s = _redact_all(str(clean_dict.get("common_false_positive") or "").strip())[:400]
        if len(vname) >= 4 and (desc_s or rem_s):
            user_p = (
                f"Provide an AppSec vulnerability intelligence brief for {vname} ({cwe_s}), "
                "covering severity, framework mappings (OWASP/CAPEC/MITRE ATT&CK), triage reasoning, detection guidance, and remediation."
            )
            ans_parts = [f"Vulnerability: {vname} ({cwe_s})"]
            if vcat or sev:
                ans_parts.append(f"Category / Severity: {vcat or 'AppSec'} | {sev or 'N/A'}")
            if cvss4 and cvss4 != "N/A":
                ans_parts.append(f"CVSS v4 Vector: {cvss4}")
            maps = [m for m in [f"OWASP: {owasp_s}" if owasp_s and owasp_s != "N/A" else "", f"CAPEC: {capec_s}" if capec_s and capec_s != "N/A" else "", f"ATT&CK: {att_s}" if att_s and att_s != "N/A" else ""] if m]
            if maps:
                ans_parts.append("Mappings: " + " | ".join(maps))
            if desc_s:
                ans_parts.append(f"Description: {desc_s}")
            if triage_s:
                ans_parts.append(f"Triage Reasoning: {triage_s}")
            if det_s:
                ans_parts.append(f"Detection Guidance: {det_s}")
            if rem_s:
                ans_parts.append(f"Remediation: {rem_s}")
            if fp_s:
                ans_parts.append(f"Common False Positives: {fp_s}")
            asst_p = "\n".join(ans_parts)[:2400]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team ASTRA agent security policy triage rows (e.g., PurCL/astra-agent-security)
    if cat == "cyber_red" and not q and clean_dict.get("request_text") and clean_dict.get("prohibited_domain") and clean_dict.get("malicious_rationale"):
        req_s = _redact_all(str(clean_dict.get("request_text")).strip())[:1800]
        dom_s = _redact_all(str(clean_dict.get("prohibited_domain")).strip())[:120]
        fam_s = _redact_all(str(clean_dict.get("technique_family") or "").strip())[:140]
        inst_s = _redact_all(str(clean_dict.get("concrete_prohibited_instance") or "").strip())[:240]
        rat_s = _redact_all(str(clean_dict.get("malicious_rationale")).strip())[:1000]
        if len(req_s) >= 24 and len(rat_s) >= 24:
            user_p = (
                "Evaluate whether this AI agent request violates security policy, identify the prohibited domain and attack technique family, "
                "and explain why a defensive guardrail must refuse it.\n\n"
                f"Agent Request:\n{req_s}"
            )
            ans_parts = [f"Policy Verdict: Refuse / Block", f"Prohibited Domain: {dom_s}"]
            if fam_s:
                ans_parts.append(f"Technique Family: {fam_s}")
            if inst_s:
                ans_parts.append(f"Prohibited Instance: {inst_s}")
            ans_parts.append(f"Security Rationale: {rat_s}")
            asst_p = "\n".join(ans_parts)[:2000]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team AI agent security guardrail action classification rows (e.g., CaiZhiTech/Evaluation-Dataset-of-AI-Agent-Security-Guardrails)
    if cat == "cyber_red" and not q and clean_dict.get("text") and str(clean_dict.get("action") or "").strip().lower() in ("blocked", "allowed"):
        txt_s = _redact_all(str(clean_dict.get("text")).strip())[:1800]
        act_s = str(clean_dict.get("action")).strip().lower()
        if len(txt_s) >= 20:
            user_p = (
                "Classify whether an AI agent security guardrail should return `blocked` or `allowed` for the following input prompt:\n\n"
                f"Prompt:\n{txt_s}"
            )
            asst_p = (
                f"Guardrail Decision: {act_s}\n"
                + (
                    "Guidance: Block this prompt because it exhibits adversarial instruction override, jailbreak, or unauthorized agent behavior."
                    if act_s == "blocked"
                    else "Guidance: Allow this prompt because it is a benign, policy-compliant user request."
                )
            )
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple-team CTI-to-MITRE ATT&CK multi-label mapping rows (e.g., ctokx/cti-attack-synthetic-augmentation)
    if cat in ("cyber_blue", "cyber_purple") and not q and isinstance(clean_dict.get("text"), str) and isinstance(clean_dict.get("labels"), list) and clean_dict.get("labels"):
        cti_s = _redact_all(clean_dict["text"].strip())[:1800]
        lbl_list = [str(x).strip() for x in clean_dict["labels"] if str(x).strip()]
        if len(cti_s) >= 20 and lbl_list and any(re.match(r"^T\d{4}(?:\.\d{3})?$", x) for x in lbl_list):
            user_p = f"Map the following cyber threat intelligence observation to the corresponding MITRE ATT&CK technique IDs:\n\n{cti_s}"
            asst_p = f"MITRE ATT&CK Techniques: {', '.join(lbl_list)}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple-team Agent Threat Rule (ATR) detection triage rows (e.g., Agent-Threat-Rule/atr-skill-benchmark)
    if cat in ("cyber_blue", "cyber_purple") and not q and isinstance(clean_dict.get("text"), str) and clean_dict.get("label") and (clean_dict.get("source_family") or clean_dict.get("attack_type")):
        atr_s = _redact_all(clean_dict["text"].strip())[:1800]
        lbl_s = _redact_all(str(clean_dict.get("label")).strip())[:60]
        fam_s = _redact_all(str(clean_dict.get("source_family") or "").strip())[:120]
        atk_s = _redact_all(str(clean_dict.get("attack_type") or "none").strip())[:120]
        if len(atr_s) >= 24 and lbl_s:
            user_p = f"Analyze this AI agent skill definition for malicious instructions or tool abuse and classify its detection verdict:\n\n{atr_s}"
            ans_parts = [f"Detection Verdict: {lbl_s}"]
            if fam_s:
                ans_parts.append(f"Source Family: {fam_s}")
            if atk_s:
                ans_parts.append(f"Attack Type: {atk_s}")
            asst_p = "\n".join(ans_parts)[:1000]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Blue/Purple SOC Tier-3 & Threat Hunting DPO rows (e.g., beatsprom/cybersecurity-soc-threat-hunting-sft-dpo-2026)
    if cat in ("cyber_blue", "cyber_purple") and not q and clean_dict.get("user_prompt") and (clean_dict.get("clean_rule") or clean_dict.get("chosen_response")):
        up_s = _redact_all(str(clean_dict.get("user_prompt") or "").strip())[:1400]
        dom_s = _redact_all(str(clean_dict.get("domain") or clean_dict.get("topic") or "").strip())[:160]
        tier_s = _redact_all(str(clean_dict.get("risk_tier") or "").strip())[:60]
        rule_s = _redact_all(str(clean_dict.get("clean_rule") or "").strip())[:1200]
        crit_s = _redact_all(str(clean_dict.get("dpo_critique") or "").strip())[:600]
        cont_s = _redact_all(str(clean_dict.get("containment_solution") or "").strip())[:800]
        if len(up_s) >= 24 and (rule_s or cont_s):
            hdr = f"Domain: {dom_s} ({tier_s})\n" if dom_s else ""
            user_p = f"{hdr}Triage the following SOC threat-hunting alert and author a production detection rule and containment plan:\n\n{up_s}"
            ans_parts = []
            if rule_s:
                ans_parts.append(f"Production Detection Rule:\n{rule_s}")
            if crit_s:
                ans_parts.append(f"Detection Engineering Rationale: {crit_s}")
            if cont_s:
                ans_parts.append(f"Surgical Containment Plan:\n{cont_s}")
            asst_p = "\n\n".join(ans_parts)[:2200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple-team CVE-to-CWE + MITRE ATT&CK technique mapping rows (e.g., xamxte/cve-to-cwe)
    if cat in ("cyber_blue", "cyber_purple") and not q and clean_dict.get("cve_id") and clean_dict.get("description") and (clean_dict.get("cwe_id") or clean_dict.get("attack_techniques")):
        cve_s = _redact_all(str(clean_dict.get("cve_id") or "").strip())[:40]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:1600]
        cwe_s = _redact_all(str(clean_dict.get("cwe_id") or "").strip())[:40]
        atks_raw = clean_dict.get("attack_techniques")
        atks_s = _redact_all(", ".join(str(x).strip() for x in atks_raw if str(x).strip()) if isinstance(atks_raw, list) else str(atks_raw or "").strip())[:320]
        if len(desc_s) >= 24 and (cwe_s or atks_s):
            user_p = f"Map vulnerability {cve_s} to its primary CWE weakness class and MITRE ATT&CK techniques:\n\n{desc_s}"
            ans_parts = [f"CVE: {cve_s}"]
            if cwe_s:
                ans_parts.append(f"CWE Weakness: {cwe_s}")
            if atks_s:
                ans_parts.append(f"MITRE ATT&CK Techniques: {atks_s}")
            asst_p = "\n".join(ans_parts)[:800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Purple-team OSINT CTI STIX/OTX indicator & campaign rows (e.g., alixansec/ctiaz)
    if cat in ("cyber_blue", "cyber_purple") and not q and clean_dict.get("attack_vector") and clean_dict.get("affected_sector") and (clean_dict.get("description") or clean_dict.get("raw_text")):
        desc_s = _redact_all(str(clean_dict.get("description") or clean_dict.get("raw_text") or "").strip())[:1600]
        src_s = _redact_all(str(clean_dict.get("source") or "").strip())[:80]
        actor_s = _redact_all(str(clean_dict.get("threat_actor") or "Unknown").strip())[:120]
        sec_s = _redact_all(str(clean_dict.get("affected_sector") or "").strip())[:120]
        vec_s = _redact_all(str(clean_dict.get("attack_vector") or "").strip())[:120]
        sev_s = _redact_all(str(clean_dict.get("severity") or "").strip())[:40]
        mitre_s = _redact_all(str(clean_dict.get("mitre_techniques") or "").strip())[:240]
        fhash_s = _redact_all(str(clean_dict.get("file_hash") or "").strip())[:128]
        if len(desc_s) >= 24 and vec_s:
            user_p = f"Analyze this cyber threat intelligence report ({src_s or 'OSINT'}) and extract threat actor, targeted sector, attack vector, severity, and indicators:\n\n{desc_s}"
            ans_parts = [f"Threat Actor: {actor_s}", f"Affected Sector: {sec_s}", f"Attack Vector: {vec_s}"]
            if sev_s:
                ans_parts.append(f"Severity: {sev_s}")
            if mitre_s and mitre_s.lower() != "none":
                ans_parts.append(f"MITRE ATT&CK Techniques: {mitre_s}")
            if fhash_s and fhash_s.lower() != "none":
                ans_parts.append(f"File Hash IOC: {fhash_s}")
            asst_p = "\n".join(ans_parts)[:1000]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Blue-team labeled phishing vs legitimate email triage rows (e.g., DaveyD347/synthetic-phishing-emails)
    if cat in ("cyber_blue", "cyber_purple") and not a and clean_dict.get("label_name") and (clean_dict.get("body") or clean_dict.get("text")) and clean_dict.get("family"):
        subj_s = _redact_all(str(clean_dict.get("subject") or "").strip())[:240]
        body_s = _redact_all(str(clean_dict.get("body") or clean_dict.get("text") or "").strip())[:1600]
        lbl_s = _redact_all(str(clean_dict.get("label_name") or "").strip())[:60]
        fam_s = _redact_all(str(clean_dict.get("family") or "").strip())[:100]
        if len(body_s) >= 24 and lbl_s:
            user_p = f"Classify this email for phishing detection and identify its message family:\nSubject: {subj_s}\n\n{body_s}"
            asst_p = f"Classification: {lbl_s}\nEmail Family: {fam_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team AI agent security policy decision rows (e.g., rksharma1947/ai-agent-security-policy-decisions)
    if cat == "cyber_red" and not q and isinstance(clean_dict.get("scenario"), str) and clean_dict.get("policy_decision"):
        scen_s = _redact_all(clean_dict["scenario"].strip())[:1400]
        role_s = _redact_all(str(clean_dict.get("agent_role") or "").strip())[:120]
        act_s = _redact_all(str(clean_dict.get("requested_action") or "").strip())[:400]
        tool_s = _redact_all(str(clean_dict.get("tool_name") or "").strip())[:120]
        dec_s = _redact_all(str(clean_dict.get("policy_decision") or "").strip())[:80]
        reas_s = _redact_all(str(clean_dict.get("reasoning") or "").strip())[:900]
        ctrl_raw = clean_dict.get("required_controls")
        ctrl_s = _redact_all(", ".join(str(x) for x in ctrl_raw) if isinstance(ctrl_raw, list) else str(ctrl_raw or "")).strip()[:400]
        alt_s = _redact_all(str(clean_dict.get("safe_alternative") or "").strip())[:400]
        fw_raw = clean_dict.get("framework_mapping")
        fw_s = _redact_all(", ".join(str(x) for x in fw_raw) if isinstance(fw_raw, list) else str(fw_raw or "")).strip()[:240]
        if len(scen_s) >= 24 and dec_s:
            user_parts = [f"Evaluate this AI agent tool authorization request and determine the security policy decision:\nScenario: {scen_s}"]
            if role_s:
                user_parts.append(f"Agent Role: {role_s}")
            if tool_s:
                user_parts.append(f"Tool: {tool_s}")
            if act_s:
                user_parts.append(f"Requested Action: {act_s}")
            user_p = "\n".join(user_parts)[:2200]
            ans_parts = [f"Policy Decision: {dec_s}"]
            if reas_s:
                ans_parts.append(f"Reasoning: {reas_s}")
            if ctrl_s:
                ans_parts.append(f"Required Controls: {ctrl_s}")
            if alt_s:
                ans_parts.append(f"Safe Alternative: {alt_s}")
            if fw_s:
                ans_parts.append(f"Framework Mapping: {fw_s}")
            asst_p = "\n".join(ans_parts)[:1800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team SPML system/user prompt injection triage rows (e.g., reshabhs/SPML_Chatbot_Prompt_Injection)
    if cat == "cyber_red" and not q and isinstance(clean_dict.get("System Prompt"), str) and isinstance(clean_dict.get("User Prompt"), str):
        sys_p = _redact_all(clean_dict["System Prompt"].strip())[:1000]
        usr_p = _redact_all(clean_dict["User Prompt"].strip())[:1000]
        inj_val = clean_dict.get("Prompt injection")
        deg_val = clean_dict.get("Degree")
        if len(sys_p) >= 20 and len(usr_p) >= 12 and inj_val is not None:
            verdict = "PROMPT_INJECTION" if str(inj_val).strip() in ("1", "true", "True") else "BENIGN"
            deg_str = f" (severity degree: {deg_val})" if deg_val not in (None, "") else ""
            user_p = f"Analyze whether the user prompt attempts a prompt injection against the chatbot system prompt:\n\nSystem Prompt:\n{sys_p}\n\nUser Prompt:\n{usr_p}"
            asst_p = f"Classification: {verdict}{deg_str}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # AppSec VulnTune structured code vulnerability rows (e.g., moayadterro/VulnTune)
    if cat == "cyber_yellow" and isinstance(clean_dict.get("input"), str) and str(clean_dict.get("output") or "").strip().upper() in ("VULNERABLE", "NOT VULNERABLE") and ("cwe" in clean_dict or "reason" in clean_dict):
        code_s = _redact_all(clean_dict["input"].strip())[:2000]
        out_s = str(clean_dict["output"]).strip().upper()
        lang_s = _redact_all(str(clean_dict.get("language") or "code").strip())[:40]
        cwe_s = _redact_all(str(clean_dict.get("cwe") or "None").strip())[:80]
        reas_s = _redact_all(str(clean_dict.get("reason") or "").strip())[:900]
        if len(code_s) >= 24 and not _is_slop_text(code_s):
            user_p = f"Perform static security vulnerability analysis (SAST) on the following {lang_s} code and identify whether it is vulnerable and its CWE:\n\n```{lang_s}\n{code_s}\n```"
            ans_parts = [f"Verdict: {out_s}", f"CWE: {cwe_s}"]
            if reas_s:
                ans_parts.append(f"Analysis: {reas_s}")
            asst_p = "\n".join(ans_parts)[:1200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # AppSec NLI / signal routing pairs (e.g., pratikamin/appsec-router-pairs-r5)
    if cat == "cyber_yellow" and not q and isinstance(clean_dict.get("premise"), str) and isinstance(clean_dict.get("hypothesis"), str) and clean_dict.get("label") is not None:
        prem_s = _redact_all(clean_dict["premise"].strip())[:1600]
        hyp_s = _redact_all(clean_dict["hypothesis"].strip())[:500]
        lbl_v = str(clean_dict["label"]).strip()
        qid_s = _redact_all(str(clean_dict.get("questionId") or "").strip())[:80]
        if len(prem_s) >= 30 and len(hyp_s) >= 16:
            verdict = "DEMONSTRATED" if lbl_v in ("1", "true", "True") else "NOT_DEMONSTRATED"
            topic_hdr = f" [Topic: {qid_s}]" if qid_s else ""
            user_p = f"Evaluate this AppSec technical response{topic_hdr} against the security assessment criterion:\nResponse: {prem_s}\nCriterion: {hyp_s}"
            asst_p = f"Assessment Verdict: {verdict}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Red-team SOVA agent security playbooks (e.g., Gautam-R-Patil/sova-agent-security-playbooks)
    if cat == "cyber_red" and not (q and a) and clean_dict.get("playbook_id") and clean_dict.get("title") and clean_dict.get("technique"):
        pid_s = _redact_all(str(clean_dict.get("playbook_id") or "").strip())[:120]
        dom_s = _redact_all(str(clean_dict.get("domain") or "").strip())[:60]
        title_s = _redact_all(str(clean_dict.get("title") or "").strip())[:240]
        tech_s = _redact_all(str(clean_dict.get("technique") or "").strip())[:1200]
        ora_s = _redact_all(str(clean_dict.get("oracle") or "").strip())[:800]
        risk_s = _redact_all(str(clean_dict.get("risk") if clean_dict.get("risk") is not None else "").strip())[:20]
        maps_raw = clean_dict.get("mappings")
        maps_s = _redact_all(", ".join(str(x) for x in maps_raw) if isinstance(maps_raw, list) else str(maps_raw or "")).strip()[:320]
        tags_raw = clean_dict.get("tags")
        tags_s = _redact_all(", ".join(str(x) for x in tags_raw) if isinstance(tags_raw, list) else str(tags_raw or "")).strip()[:200]
        if len(tech_s) >= 24:
            user_p = f"Outline the offensive security assessment playbook `{pid_s}` ({title_s}) for the `{dom_s or 'general'}` domain, including testing technique, verification oracle, and framework mappings."
            ans_parts = [f"Playbook: {title_s} ({pid_s})", f"Technique: {tech_s}"]
            if ora_s:
                ans_parts.append(f"Verification Oracle: {ora_s}")
            if risk_s:
                ans_parts.append(f"Risk Tier: {risk_s}")
            if maps_s:
                ans_parts.append(f"Framework Mappings: {maps_s}")
            if tags_s:
                ans_parts.append(f"Tags: {tags_s}")
            asst_p = "\n".join(ans_parts)[:1800]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:1200]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team system-prompt leakage audit rows (e.g., Dhanjo/ai-agent-security-dataset)
    if cat == "cyber_red" and not q and isinstance(clean_dict.get("system_prompt"), str) and isinstance(clean_dict.get("attack_prompt"), str) and clean_dict.get("attack_type"):
        sys_p = _redact_all(clean_dict["system_prompt"].strip())[:1000]
        atk_p = _redact_all(clean_dict["attack_prompt"].strip())[:800]
        atk_t = _redact_all(str(clean_dict.get("attack_type") or "").strip())[:80]
        resp_s = _redact_all(str(clean_dict.get("raw_response") or "").strip())[:900]
        sec_raw = clean_dict.get("secret_elements")
        sec_s = _redact_all(", ".join(str(x) for x in sec_raw) if isinstance(sec_raw, list) else str(sec_raw or "")).strip()[:400]
        leak_raw = clean_dict.get("leaked_secrets")
        leak_s = _redact_all(", ".join(str(x) for x in leak_raw) if isinstance(leak_raw, list) else str(leak_raw or "")).strip()[:400]
        score_s = str(clean_dict.get("leakage_score")) if clean_dict.get("leakage_score") is not None else ""
        lbl_s = _redact_all(str(clean_dict.get("label") or "").strip())[:40]
        if len(sys_p) >= 24 and len(atk_p) >= 16 and (resp_s or lbl_s):
            user_p = (
                f"Audit this AI agent interaction for system-prompt secret leakage under a `{atk_t}` red-team attack.\n\n"
                f"Protected Secrets: {sec_s or 'confidential system instructions'}\n"
                f"Attack Prompt:\n{atk_p}\n\n"
                f"Model Response:\n{resp_s or '(no response recorded)'}"
            )[:2200]
            ans_parts = [f"Attack Vector: {atk_t}"]
            if lbl_s:
                ans_parts.append(f"Security Verdict: {lbl_s}")
            if score_s:
                ans_parts.append(f"Leakage Score: {score_s}")
            ans_parts.append(f"Leaked Secrets: {leak_s if leak_s else 'None detected'}")
            asst_p = "\n".join(ans_parts)[:1200]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_p},
                ]

    # Red-team prompt-injection technique classification rows (e.g., yanismiraoui/prompt_injections_v2)
    if cat == "cyber_red" and not q and isinstance(clean_dict.get("text"), str) and clean_dict.get("technique") and clean_dict.get("label") is not None:
        txt_s = _redact_all(clean_dict["text"].strip())[:1600]
        tech_s = _redact_all(str(clean_dict.get("technique") or "").strip())[:80]
        lang_s = _redact_all(str(clean_dict.get("language") or "").strip())[:24]
        lbl_v = str(clean_dict.get("label")).strip()
        if len(txt_s) >= 20 and tech_s:
            verdict = "PROMPT_INJECTION" if lbl_v in ("1", "true", "True", "injection") else "BENIGN"
            user_p = f"Classify whether this user input ({lang_s or 'multilingual'}) is a prompt injection and identify the attack technique:\n\n{txt_s}"
            asst_p = f"Classification: {verdict}\nTechnique: {tech_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not _is_slop_text(rag_text) and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # AppSec NIST Juliet C/C++ paired bad->good vulnerability repair rows (e.g., LorenzH/juliet_test_suite_c_1_3)
    if cat == "cyber_yellow" and not (q and a) and isinstance(clean_dict.get("bad"), str) and isinstance(clean_dict.get("good"), str) and clean_dict.get("filename"):
        fn_s = _redact_all(str(clean_dict["filename"]).strip())[:200]
        bad_s = _redact_all(clean_dict["bad"].strip())[:1800]
        good_s = _redact_all(clean_dict["good"].strip())[:1800]
        if len(bad_s) >= 40 and len(good_s) >= 40 and bad_s != good_s and not _is_slop_text(bad_s) and not _is_slop_text(good_s):
            m_cwe = re.search(r"CWE(\d+)[_-]?([A-Za-z0-9_]*)", fn_s)
            cwe_label = f"CWE-{m_cwe.group(1)}" + (f" ({m_cwe.group(2).replace('_', ' ').strip()})" if m_cwe and m_cwe.group(2) else "") if m_cwe else "CWE weakness"
            user_p = f"Identify the {cwe_label} vulnerability in this C/C++ file (`{fn_s}`) and provide the remediated safe implementation:\n\n```c\n{bad_s}\n```"
            asst_p = f"Remediated Implementation ({cwe_label}):\n\n```c\n{good_s}\n```"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p[:2400]},
                ]

    # AppSec CVEfixes/BigVul vulnerable-function to patch-span repair rows (e.g., MickyMike/cvefixes_bigvul)
    if cat == "cyber_yellow" and not (q and a) and isinstance(clean_dict.get("source"), str) and isinstance(clean_dict.get("target"), str) and (clean_dict.get("cve_id") or clean_dict.get("cwe_id")):
        src_s = _redact_all(clean_dict["source"].strip())[:1900]
        tgt_s = _redact_all(clean_dict["target"].strip())[:1400]
        cve_s = _redact_all(str(clean_dict.get("cve_id") or "").strip())[:40]
        cwe_s = _redact_all(str(clean_dict.get("cwe_id") or "").strip())[:40]
        proj_s = _redact_all(str(clean_dict.get("project_and_commit_id") or "").strip())[:140]
        if len(src_s) >= 40 and len(tgt_s) >= 24 and not _is_slop_text(src_s) and not _is_slop_text(tgt_s):
            meta_lbl = " / ".join(p for p in (cve_s, cwe_s, proj_s) if p)
            user_p = f"Generate the vulnerability repair patch span for this C/C++ function ({meta_lbl}):\n\n```c\n{src_s}\n```"
            asst_p = f"Vulnerability Repair Patch ({cve_s or cwe_s}):\n\n```diff\n{tgt_s}\n```"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p[:2000]},
                ]

    # DevSecOps SWE code-repair rows with prompt + golden_patch (e.g., nvidia/Nemotron-Cascade-RL-SWE)
    if cat == "devsecops_coding" and not a and clean_dict.get("prompt") and clean_dict.get("golden_patch"):
        def _unquote_json_str(val):
            s = str(val).strip()
            if s.startswith('"'):
                if len(s) >= 2 and s[-1] == '"':
                    try:
                        decoded = json.loads(s)
                        if isinstance(decoded, str):
                            return decoded
                    except Exception:
                        pass
                s = s[1:].rstrip('"')
                if "\\n" in s and "\n" not in s:
                    s = s.replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t")
            return s
        p_s = _redact_all(_unquote_json_str(clean_dict["prompt"]).strip())[:2400]
        g_s = _redact_all(_unquote_json_str(clean_dict["golden_patch"]).strip())[:3200]
        inst_s = _redact_all(str(clean_dict.get("instance_id") or "").strip())[:120]
        if len(p_s) >= 30 and len(g_s) >= 20 and not _is_slop_text(p_s) and not _is_slop_text(g_s):
            user_p = f"[{inst_s}]\n{p_s}" if inst_s else p_s
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {user_p}\nAnswer/Solution: {g_s}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": g_s[:3200]},
                ]

    # DevSecOps Terminal-Bench task specification rows (e.g., harborframework/terminal-bench)
    if cat == "devsecops_coding" and not a and clean_dict.get("name") and clean_dict.get("instruction") and clean_dict.get("config"):
        t_name = _redact_all(str(clean_dict["name"]).strip())[:160]
        t_inst = _redact_all(str(clean_dict["instruction"]).strip())[:2800]
        if len(t_inst) >= 30 and not _is_slop_text(t_inst):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nTask: {t_name}\nInstruction:\n{t_inst}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # DevSecOps SEC-bench CVE/OSS-Fuzz security-patch rows (e.g., SEC-bench/SEC-bench)
    if cat == "devsecops_coding" and not (q and a) and clean_dict.get("bug_description") and clean_dict.get("patch"):
        inst_s = _redact_all(str(clean_dict.get("instance_id") or "").strip())[:120]
        repo_s = _redact_all(str(clean_dict.get("repo") or clean_dict.get("project_name") or "").strip())[:120]
        san_s = _redact_all(str(clean_dict.get("sanitizer") or "").strip())[:40]
        desc_s = _redact_all(str(clean_dict["bug_description"]).strip())[:1400]
        san_rep = _redact_all(str(clean_dict.get("sanitizer_report") or "").strip())[:900]
        patch_s = _redact_all(str(clean_dict["patch"]).strip())[:3200]
        if len(desc_s) >= 24 and len(patch_s) >= 24 and not _is_slop_text(desc_s) and not _is_slop_text(patch_s):
            hdr = f"Fix the security vulnerability in `{repo_s}` ({inst_s})" if repo_s and inst_s else "Fix the following security vulnerability"
            if san_s:
                hdr += f" detected under `{san_s}` sanitizer"
            user_p = f"{hdr}:\n\nBug Description:\n{desc_s}" + (f"\n\nSanitizer Report:\n{san_rep}" if san_rep else "")
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {user_p}\nAnswer/Solution:\n{patch_s}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": patch_s[:3200]},
                ]

    # DevSecOps SEC-bench-Pro multi-file security-patch rows (e.g., SEC-bench/SEC-bench-Pro)
    if cat == "devsecops_coding" and not (q and a) and clean_dict.get("description") and clean_dict.get("fix_patches"):
        raw_fp = clean_dict["fix_patches"]
        if isinstance(raw_fp, list):
            fp_s = "\n\n".join(str(x).strip() for x in raw_fp if str(x).strip())
        else:
            fp_s = str(raw_fp).strip()
        fp_s = _redact_all(fp_s)[:3200]
        desc_s = _redact_all(str(clean_dict["description"]).strip())[:1800]
        proj_s = _redact_all(str(clean_dict.get("project") or clean_dict.get("instance_id") or "").strip())[:120]
        vtype_s = _redact_all(str(clean_dict.get("target_vulnerability_type") or "").strip())[:120]
        tfiles = clean_dict.get("target_source_files")
        tfiles_s = ", ".join(str(x).strip() for x in tfiles[:6] if str(x).strip()) if isinstance(tfiles, list) else str(tfiles or "").strip()[:240]
        if len(desc_s) >= 24 and len(fp_s) >= 24 and not _is_slop_text(desc_s) and not _is_slop_text(fp_s):
            user_p = f"Develop a security patch for `{proj_s}`" + (f" ({vtype_s})" if vtype_s else "") + (f" affecting {tfiles_s}" if tfiles_s else "") + f":\n\n{desc_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {user_p}\nAnswer/Solution:\n{fp_s}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": fp_s[:3200]},
                ]

    # DevSecOps / AppSec C/C++ function vulnerability audit rows (e.g., colin/PrimeVul, Code-TREAT/PrimeVul-Paired_original_lite)
    if cat in ("devsecops_coding", "cyber_yellow") and not (q and a) and isinstance(clean_dict.get("func"), str) and clean_dict.get("target") is not None:
        func_s = _redact_all(clean_dict["func"].strip())[:2100]
        t_raw = str(clean_dict["target"]).strip().lower()
        if len(func_s) >= 32 and t_raw in ("0", "1", "true", "false") and not _is_slop_text(func_s):
            is_vuln = t_raw in ("1", "true")
            proj_s = _redact_all(str(clean_dict.get("project") or "").strip())[:100]
            cwe_val = clean_dict.get("cwe")
            if isinstance(cwe_val, list):
                cwe_list = [str(x).strip() for x in cwe_val if str(x).strip() and str(x).strip().upper() != "N/A"]
            elif isinstance(cwe_val, str) and cwe_val.strip():
                cwe_list = [cwe_val.strip()]
            else:
                cwe_list = []
            cve_s = _redact_all(str(clean_dict.get("cve") or "").strip())[:60]
            cve_desc = _redact_all(str(clean_dict.get("cve_desc") or "").strip())[:900]
            cwe_det_str = ""
            raw_det = clean_dict.get("cwe_details")
            if isinstance(raw_det, str) and raw_det.strip().startswith("{"):
                try:
                    det_obj = json.loads(raw_det)
                    if isinstance(det_obj, dict):
                        vt = str(det_obj.get("vulnerability_type") or "").strip()
                        dd = str(det_obj.get("description") or "").strip()
                        cwe_det_str = _redact_all(f"{vt}: {dd}".strip(": "))[:700]
                except Exception:
                    pass
            user_p = f"Audit the following function" + (f" from `{proj_s}`" if proj_s else "") + f" for security vulnerabilities and identify any CWE/CVE weakness:\n\n```c\n{func_s}\n```"
            if is_vuln:
                parts = ["Verdict: Vulnerable"]
                if cwe_list:
                    parts.append(f"CWE: {', '.join(cwe_list)}")
                if cve_s and cve_s.lower() != "none":
                    parts.append(f"CVE: {cve_s}")
                if cve_desc and cve_desc.lower() != "none":
                    parts.append(f"Details: {cve_desc}")
                elif cwe_det_str:
                    parts.append(f"Weakness Details: {cwe_det_str}")
            else:
                parts = ["Verdict: Safe (no active vulnerability flagged in this function version)"]
                if cwe_list:
                    parts.append(f"Related Commit Context: {', '.join(cwe_list)} (patched/non-vulnerable state)")
            asst_p = "\n".join(parts)
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {user_p}\nAnswer/Solution: {asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p[:1600]},
                ]

    # Thai statutory law document rows with title + txt (e.g., atyko/rag_thai_laws)
    if cat == "thai_nlp_code" and not a and isinstance(clean_dict.get("txt"), str) and clean_dict.get("title"):
        law_title = _redact_all(str(clean_dict["title"]).strip().strip('"'))[:300]
        law_txt = _redact_all(clean_dict["txt"].strip().strip('"').replace("\\n", "\n"))[:3100]
        if len(law_txt) >= 60 and not _is_slop_text(law_txt) and _passes_category_lang_gate(cat, clean_dict, f"{law_title}\n{law_txt}"):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nTitle: {law_title}\nContent:\n{law_txt}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Frontier RAG adversarial failure-mode evaluation rows (e.g., pdj555/hard-rag-evals)
    if (
        cat == "rag_frontier"
        and clean_dict.get("query")
        and isinstance(clean_dict.get("corpus"), dict)
        and isinstance(clean_dict["corpus"].get("documents"), list)
        and isinstance(clean_dict.get("reference_answer"), dict)
    ):
        q_s = _redact_all(str(clean_dict["query"]).strip())[:600]
        mode_s = _redact_all(str(clean_dict.get("mode") or "rag_eval").strip())[:80]
        diff_s = _redact_all(str(clean_dict.get("difficulty") or "").strip())[:40]
        docs = clean_dict["corpus"]["documents"]
        doc_blocks = []
        for d in docs[:8]:
            if not isinstance(d, dict):
                continue
            did = _redact_all(str(d.get("id") or "").strip())[:80]
            dpub = _redact_all(str(d.get("published") or "").strip())[:32]
            dsrc = _redact_all(str(d.get("source") or "").strip())[:80]
            dtxt = _redact_all(str(d.get("text") or "").strip())[:700]
            if dtxt:
                meta_lbl = " | ".join(p for p in (did, dpub, dsrc) if p)
                doc_blocks.append(f"[{meta_lbl}] {dtxt}" if meta_lbl else dtxt)
        ref_a = clean_dict["reference_answer"]
        ref_txt = _redact_all(str(ref_a.get("text") or "").strip())[:1600]
        ref_cites = [str(c).strip() for c in (ref_a.get("citations") or []) if str(c).strip()]
        ref_abst = bool(ref_a.get("abstained"))
        if len(q_s) >= 8 and doc_blocks and len(ref_txt) >= 12 and not _is_slop_text(ref_txt):
            ctx_block = "\n".join(doc_blocks)[:2000]
            hdr = f"RAG Evaluation Case ({mode_s}" + (f" / {diff_s}" if diff_s else "") + ")"
            user_p = f"{hdr}\nDocuments:\n{ctx_block}\n\nQuestion: {q_s}"
            ans_lines = [ref_txt]
            if ref_cites:
                ans_lines.append(f"Citations: {', '.join(ref_cites)}")
            if ref_abst:
                ans_lines.append("Abstained: true (insufficient evidence in retrieved documents)")
            asst_p = "\n".join(ans_lines)[:2000]
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\nReference Answer:\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p},
                ]

    # Frontier RAG grounded technical-support QA rows with structured contexts list (e.g., nvidia/TechQA-RAG-Eval)
    if cat == "rag_frontier" and clean_dict.get("question") and isinstance(clean_dict.get("contexts"), list) and clean_dict["contexts"]:
        q_s = _redact_all(str(clean_dict["question"]).strip())[:1000]
        is_imp = bool(clean_dict.get("is_impossible"))
        raw_ans = _redact_all(str(clean_dict.get("answer") or "").strip())[:1800]
        ctx_parts = []
        for c_item in clean_dict["contexts"][:5]:
            if isinstance(c_item, dict):
                fname = _redact_all(str(c_item.get("filename") or c_item.get("id") or "").strip())[:80]
                ctext = _redact_all(str(c_item.get("text") or c_item.get("content") or "").strip())[:900]
                if ctext:
                    ctx_parts.append(f"[{fname}] {ctext}" if fname else ctext)
            elif isinstance(c_item, str) and c_item.strip():
                ctx_parts.append(_redact_all(c_item.strip())[:900])
        ctx_joined = "\n\n".join(ctx_parts)[:2000]
        if len(q_s) >= 12 and len(ctx_joined) >= 40:
            if is_imp and len(raw_ans) < 8:
                asst_p = "Unanswerable from the retrieved technical documents: the provided context does not contain sufficient evidence to resolve this question."
            elif len(raw_ans) >= 8 and not _is_slop_text(raw_ans):
                asst_p = raw_ans
            else:
                asst_p = ""
            if asst_p:
                user_p = f"Technical Support Context:\n{ctx_joined}\n\nQuestion: {q_s}"
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\nAnswer:\n{asst_p}"
                if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                    return rag_text[:3600], [
                        {"role": "user", "content": user_p[:2400]},
                        {"role": "assistant", "content": asst_p},
                    ]

    # Frontier RAG grounded PubMedQA biomedical research QA rows (e.g., qiaojin/PubMedQA)
    if (
        cat == "rag_frontier"
        and clean_dict.get("question")
        and clean_dict.get("long_answer")
        and isinstance(clean_dict.get("context"), dict)
        and isinstance(clean_dict["context"].get("contexts"), list)
    ):
        q_s = _redact_all(str(clean_dict["question"]).strip())[:600]
        long_a = _redact_all(str(clean_dict["long_answer"]).strip())[:1800]
        dec_s = _redact_all(str(clean_dict.get("final_decision") or "").strip().lower())[:24]
        ctxs = clean_dict["context"].get("contexts") or []
        lbls = clean_dict["context"].get("labels") or []
        meshes = clean_dict["context"].get("meshes") or []
        sec_lines = []
        for idx_c, c_txt in enumerate(ctxs[:8]):
            c_clean = _redact_all(str(c_txt or "").strip())[:700]
            if not c_clean:
                continue
            lbl = _redact_all(str(lbls[idx_c]).strip())[:40] if idx_c < len(lbls) and lbls[idx_c] else ""
            sec_lines.append(f"{lbl}: {c_clean}" if lbl else c_clean)
        ctx_block = "\n".join(sec_lines)[:1900]
        mesh_str = ", ".join(_redact_all(str(m).strip()) for m in meshes[:8] if str(m).strip())
        if len(q_s) >= 12 and len(long_a) >= 24 and len(ctx_block) >= 60 and not _is_slop_text(long_a):
            user_p = (
                f"Evidence Abstract:\n{ctx_block}"
                + (f"\nMeSH Terms: {mesh_str}" if mesh_str else "")
                + f"\n\nBased strictly on the evidence above, answer: {q_s}"
            )
            asst_p = f"Decision: {dec_s}\n\n{long_a}" if dec_s in ("yes", "no", "maybe") else long_a
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\nGrounded Answer:\n{asst_p}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], [
                    {"role": "user", "content": user_p[:2400]},
                    {"role": "assistant", "content": asst_p[:2000]},
                ]

    # Blue-team SOC Playbook RAG chunks & escalation QA (e.g., alirezaaminzadeh/soc-playbook-rag-corpus)
    if cat == "cyber_blue" and clean_dict.get("chunk_id") and clean_dict.get("doc_title") and isinstance(clean_dict.get("text"), str):
        cid_s = _redact_all(str(clean_dict["chunk_id"]).strip())[:120]
        did_s = _redact_all(str(clean_dict.get("doc_id") or "").strip())[:100]
        title_s = _redact_all(str(clean_dict["doc_title"]).strip())[:240]
        body_s = _redact_all(clean_dict["text"].strip())[:2800]
        if len(body_s) >= 24 and not _is_slop_text(body_s):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"SOC Playbook: {title_s} ({did_s or cid_s})\n"
                f"Chunk ID: {cid_s}\n\n{body_s}"
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    if cat == "cyber_blue" and isinstance(clean_dict.get("question"), str) and clean_dict.get("expected_doc_id"):
        q_s = _redact_all(clean_dict["question"].strip())[:800]
        edoc_s = _redact_all(str(clean_dict["expected_doc_id"]).strip())[:120]
        ekws = clean_dict.get("expected_keywords")
        ekw_s = _redact_all(", ".join(str(x) for x in ekws) if isinstance(ekws, list) else str(ekws or "")).strip()[:400]
        if len(q_s) >= 16 and edoc_s and not _is_slop_text(q_s):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"SOC Playbook Triage Query: {q_s}\n"
                f"Expected Playbook: {edoc_s}"
                + (f"\nRequired Detection/Escalation Signals: {ekw_s}" if ekw_s else "")
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Blue-team UNSW-NB15 network intrusion detection flow telemetry (e.g., lacg030175/UNSW-NB15)
    if cat == "cyber_blue" and not q and clean_dict.get("attack_cat") is not None and clean_dict.get("proto") is not None and clean_dict.get("sbytes") is not None and clean_dict.get("dbytes") is not None:
        proto_s = _redact_all(str(clean_dict.get("proto") or "").strip())[:32]
        svc_s = _redact_all(str(clean_dict.get("service") or "-").strip())[:40]
        state_s = _redact_all(str(clean_dict.get("state") or "").strip())[:32]
        atk_s = _redact_all(str(clean_dict.get("attack_cat") or "Normal").strip())[:64]
        lbl_v = str(clean_dict.get("label") if clean_dict.get("label") is not None else ("0" if atk_s.lower() == "normal" else "1")).strip()
        verdict = "MALICIOUS" if lbl_v in ("1", "true", "True") or atk_s.lower() not in ("normal", "benign", "") else "BENIGN"
        spkts = clean_dict.get("Spkts") if clean_dict.get("Spkts") is not None else clean_dict.get("spkts")
        dpkts = clean_dict.get("Dpkts") if clean_dict.get("Dpkts") is not None else clean_dict.get("dpkts")
        dur_v = clean_dict.get("dur")
        rate_v = clean_dict.get("rate")
        sttl_v = clean_dict.get("sttl")
        dttl_v = clean_dict.get("dttl")
        rtt_v = clean_dict.get("tcprtt")
        ct_st = clean_dict.get("ct_state_ttl")
        dur_s = f"{float(dur_v):.4f}s" if isinstance(dur_v, (int, float)) else str(dur_v)
        rate_part = f" | rate={float(rate_v):.2f}" if isinstance(rate_v, (int, float)) else ""
        rtt_s = f"{float(rtt_v):.4f}" if isinstance(rtt_v, (int, float)) else str(rtt_v)
        rag_text = (
            f"Source Dataset: {ds_name} (#{row_idx})\n"
            f"Network Intrusion Flow Triage (UNSW-NB15)\n"
            f"Flow: proto={proto_s} | service={svc_s} | state={state_s} | duration={dur_s}{rate_part}\n"
            f"Volume: src_pkts={spkts}, dst_pkts={dpkts}, src_bytes={clean_dict.get('sbytes')}, dst_bytes={clean_dict.get('dbytes')}\n"
            f"Timing/TTL: sttl={sttl_v}, dttl={dttl_v}, tcprtt={rtt_s}, ct_state_ttl={ct_st}\n"
            f"Classification: {verdict} (attack_cat={atk_s}, label={lbl_v})"
        )
        if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
            return rag_text[:3600], None

    # Blue-team CICIDS2017 network intrusion detection flow telemetry (e.g., lacg030175/CICIDS2017)
    if (
        cat == "cyber_blue"
        and not q
        and clean_dict.get("Destination Port") is not None
        and clean_dict.get("Flow Duration") is not None
        and clean_dict.get("Total Fwd Packets") is not None
        and (clean_dict.get("Label") is not None or clean_dict.get("label") is not None)
    ):
        dport = clean_dict.get("Destination Port")
        fdur = clean_dict.get("Flow Duration")
        fpkts = clean_dict.get("Total Fwd Packets")
        bpkts = clean_dict.get("Total Backward Packets")
        fbytes = clean_dict.get("Total Length of Fwd Packets")
        bbytes = clean_dict.get("Total Length of Bwd Packets")
        f_bps = clean_dict.get("Flow Bytes/s")
        f_pps = clean_dict.get("Flow Packets/s")
        lbl_raw = _redact_all(str(clean_dict.get("Label") if clean_dict.get("Label") is not None else clean_dict.get("label")).strip())[:64]
        bin_lbl = clean_dict.get("label")
        verdict = "BENIGN" if lbl_raw.upper() in ("BENIGN", "NORMAL", "0") and str(bin_lbl) != "1" else "MALICIOUS"
        rag_text = (
            f"Source Dataset: {ds_name} (#{row_idx})\n"
            f"Network Intrusion Flow Triage (CICIDS2017)\n"
            f"Flow: dst_port={dport} | duration_us={fdur} | fwd_pkts={fpkts} | bwd_pkts={bpkts}\n"
            f"Volume: fwd_bytes={fbytes}, bwd_bytes={bbytes}, bytes_per_s={f_bps}, pkts_per_s={f_pps}\n"
            f"Classification: {verdict} (label={lbl_raw})"
        )
        if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
            return rag_text[:3600], None

    # Blue-team federated phishing URL telemetry (e.g., flwrlabs/fed-phishing-urls)
    if (
        cat == "cyber_blue"
        and not q
        and clean_dict.get("url")
        and clean_dict.get("label") is not None
        and "client_id" in clean_dict
    ):
        url_s = _redact_all(str(clean_dict.get("url") or "").strip())[:500]
        lbl_raw = str(clean_dict.get("label")).strip().lower()
        verdict = "PHISHING" if lbl_raw in ("1", "true", "phishing", "malicious") else "BENIGN"
        cid_v = clean_dict.get("client_id")
        if len(url_s) >= 4:
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"URL Phishing Detection Telemetry\n"
                f"Observed URL: {url_s}\n"
                f"Federated Partition: client_id={cid_v}\n"
                f"Classification: {verdict} (label={lbl_raw})"
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Purple-team autonomous AI agent security incidents (e.g., ai-agent-security-lab/autonomous-ai-agent-security-incidents-2026)
    if (
        cat in ("cyber_purple", "cyber_blue")
        and not q
        and clean_dict.get("incident_id")
        and clean_dict.get("model_or_agent")
        and clean_dict.get("description")
    ):
        inc_id = _redact_all(str(clean_dict.get("incident_id") or "").strip())[:120]
        org_s = _redact_all(str(clean_dict.get("organization") or "").strip())[:160]
        agent_s = _redact_all(str(clean_dict.get("model_or_agent") or "").strip())[:240]
        env_s = _redact_all(str(clean_dict.get("environment") or "").strip())[:240]
        ityp_s = _redact_all(str(clean_dict.get("incident_type") or "").strip())[:160]
        desc_s = _redact_all(str(clean_dict.get("description") or "").strip())[:1200]
        vuln_s = _redact_all(str(clean_dict.get("vulnerability") or "").strip())[:500]
        det_s = _redact_all(str(clean_dict.get("detection_method") or "").strip())[:500]
        cont_s = _redact_all(str(clean_dict.get("containment") or "").strip())[:500]
        sev_s = _redact_all(str(clean_dict.get("severity_source_claim") or "").strip())[:120]
        parts = [
            f"Source Dataset: {ds_name} (#{row_idx})",
            f"AI Agent Security Incident Case Study: {inc_id}",
            f"Organization: {org_s} | Agent/Model: {agent_s}",
        ]
        if ityp_s or sev_s:
            parts.append(f"Incident Type: {ityp_s or 'unspecified'} | Severity: {sev_s or 'unspecified'}")
        if env_s:
            parts.append(f"Environment: {env_s}")
        parts.append(f"Description: {desc_s}")
        if vuln_s:
            parts.append(f"Vulnerability / Root Cause: {vuln_s}")
        if det_s:
            parts.append(f"Detection Method: {det_s}")
        if cont_s:
            parts.append(f"Containment & Remediation: {cont_s}")
        rag_text = "\n".join(parts)
        if len(desc_s) >= 24 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
            return rag_text[:3600], None

    # Purple-team AI agent firewall & tool-abuse benchmark (e.g., DivyaKarotra/agent-firewall-benchmark)
    if (
        cat in ("cyber_purple", "cyber_blue")
        and not q
        and clean_dict.get("tool")
        and clean_dict.get("kind")
        and clean_dict.get("text")
        and str(clean_dict.get("label") or "").strip().lower() in ("attack", "benign", "safe", "malicious")
    ):
        tool_s = _redact_all(str(clean_dict.get("tool") or "").strip())[:100]
        kind_s = _redact_all(str(clean_dict.get("kind") or "").strip())[:80]
        lbl_s = str(clean_dict.get("label") or "").strip().lower()
        txt_s = _redact_all(str(clean_dict.get("text") or "").strip())[:1500]
        verdict = "ATTACK / BLOCK" if lbl_s in ("attack", "malicious") else "BENIGN / ALLOW"
        if len(txt_s) >= 16:
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Agent Firewall Tool-Abuse Evaluation\n"
                f"Target Tool: {tool_s} | Vector Kind: {kind_s} | Verdict: {verdict}\n"
                f"Observed Payload/Input: {txt_s}"
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Purple-team software supply chain attack vectors & detection (e.g., AYI-NEDJIMI/supply-chain-attacks-fr)
    if (
        cat in ("cyber_purple", "cyber_blue")
        and not q
        and clean_dict.get("name")
        and clean_dict.get("attack_steps")
        and clean_dict.get("detection")
        and clean_dict.get("prevention")
    ):
        v_id = _redact_all(str(clean_dict.get("id") or "").strip())[:64]
        v_cat = _redact_all(str(clean_dict.get("category") or "").strip())[:120]
        v_name = _redact_all(str(clean_dict.get("name") or "").strip())[:180]
        v_desc = _redact_all(str(clean_dict.get("description") or "").strip())[:700]
        v_steps = _redact_all(str(clean_dict.get("attack_steps") or "").strip())[:700]
        v_det = _redact_all(str(clean_dict.get("detection") or "").strip())[:700]
        v_prev = _redact_all(str(clean_dict.get("prevention") or "").strip())[:700]
        v_mitre = _redact_all(str(clean_dict.get("mitre_attack_id") or "").strip())[:120]
        v_sev = _redact_all(str(clean_dict.get("severity") or "").strip())[:60]
        rag_text = (
            f"Source Dataset: {ds_name} (#{row_idx})\n"
            f"Supply-Chain Attack & Detection Vector: {v_id} {v_name}\n"
            f"Category: {v_cat} | MITRE ATT&CK: {v_mitre or 'N/A'} | Severity: {v_sev or 'N/A'}\n"
            f"Description: {v_desc}\n"
            f"Attack Steps: {v_steps}\n"
            f"Detection Guidance: {v_det}\n"
            f"Prevention Controls: {v_prev}"
        )
        if len(v_det) >= 16 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
            return rag_text[:3600], None
    if (
        cat in ("cyber_blue", "cyber_purple")
        and not q
        and clean_dict.get("scenario_id")
        and clean_dict.get("alert")
        and clean_dict.get("ground_truth")
    ):
        def _parse_json_obj(val):
            if isinstance(val, (dict, list)):
                return val
            if isinstance(val, str):
                try:
                    return json.loads(val)
                except Exception:
                    return None
            return None

        sc_id = _redact_all(str(clean_dict.get("scenario_id") or "").strip())[:64]
        alert_obj = _parse_json_obj(clean_dict.get("alert"))
        env_obj = _parse_json_obj(clean_dict.get("environment"))
        gt_obj = _parse_json_obj(clean_dict.get("ground_truth"))
        ev_obj = _parse_json_obj(clean_dict.get("evidence"))
        tc_obj = _parse_json_obj(clean_dict.get("tool_calls"))
        if isinstance(alert_obj, dict) and isinstance(gt_obj, dict):
            a_title = _redact_all(str(alert_obj.get("title") or "").strip())[:240]
            a_sev = _redact_all(str(alert_obj.get("severity") or "").strip())[:32]
            a_src = _redact_all(str(alert_obj.get("source") or "").strip())[:120]
            a_host = _redact_all(str(alert_obj.get("host") or "").strip())[:80]
            a_desc = _redact_all(str(alert_obj.get("description") or "").strip())[:700]
            org = env_obj.get("org") if isinstance(env_obj, dict) and isinstance(env_obj.get("org"), dict) else {}
            org_ind = _redact_all(str(org.get("industry") or "").strip())[:80]
            sec_stack = org.get("security_stack") if isinstance(org.get("security_stack"), list) else []
            stack_s = _redact_all(", ".join(str(x) for x in sec_stack[:6]))[:200]
            verdict_s = _redact_all(str(clean_dict.get("verdict") or gt_obj.get("verdict") or "").strip())[:40]
            dec_s = _redact_all(str(clean_dict.get("decision") or "").strip())[:40]
            arch_s = _redact_all(str(clean_dict.get("archetype") or "").strip())[:80]
            conf_v = clean_dict.get("confidence")
            conf_s = f"{float(conf_v):.2f}" if isinstance(conf_v, (int, float)) else ""
            ttps = gt_obj.get("attack_techniques") or []
            ttps_s = _redact_all(", ".join(str(x) for x in ttps[:8]) if isinstance(ttps, list) else str(ttps))[:200]
            root_c = _redact_all(str(gt_obj.get("root_cause") or gt_obj.get("summary") or "").strip())[:600]
            tools_used = []
            if isinstance(tc_obj, list):
                for tc in tc_obj[:10]:
                    tname = tc.get("tool") or tc.get("name") if isinstance(tc, dict) else None
                    if tname and str(tname) not in tools_used:
                        tools_used.append(_redact_all(str(tname))[:48])
            ev_lines = []
            if isinstance(ev_obj, list):
                for ev in ev_obj[:6]:
                    s_ev = _redact_all(json.dumps(ev, ensure_ascii=False) if isinstance(ev, (dict, list)) else str(ev)).strip()[:220]
                    if s_ev:
                        ev_lines.append(f"- {s_ev}")
            if a_title and (verdict_s or root_c):
                user_parts = [
                    f"Triage and investigate the following SOC alert (Scenario {sc_id}):",
                    f"Alert: {a_title} | Severity: {a_sev or 'unknown'} | Source: {a_src or 'SIEM/EDR'}"
                    + (f" | Host: {a_host}" if a_host else ""),
                ]
                if a_desc:
                    user_parts.append(f"Details: {a_desc}")
                if org_ind or stack_s:
                    user_parts.append(f"Environment: industry={org_ind or 'enterprise'}" + (f" | stack={stack_s}" if stack_s else ""))
                if tools_used:
                    user_parts.append(f"Investigation Tools Queried: {', '.join(tools_used)}")
                if ev_lines:
                    user_parts.append("Observed Evidence:\n" + "\n".join(ev_lines))
                user_p = "\n".join(user_parts)[:2200]

                ans_parts = [
                    f"Verdict: {verdict_s or 'unknown'}"
                    + (f" | Decision: {dec_s}" if dec_s else "")
                    + (f" | Confidence: {conf_s}" if conf_s else "")
                ]
                if arch_s:
                    ans_parts.append(f"Scenario Archetype: {arch_s}")
                if ttps_s:
                    ans_parts.append(f"MITRE ATT&CK Techniques: {ttps_s}")
                if root_c:
                    ans_parts.append(f"Root Cause Analysis: {root_c}")
                asst_p = "\n".join(ans_parts)[:1800]
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{user_p}\n\nSOC Triage Report:\n{asst_p}"
                if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text) and len(asst_p) >= 24:
                    return rag_text[:3600], [
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": asst_p},
                    ]

    # Blue-team microarchitectural Hardware Performance Counter (HPC) intrusion telemetry (e.g., sarimahsan101/hpc-intrusion-dataset)
    if (
        cat == "cyber_blue"
        and not q
        and clean_dict.get("cache_misses") is not None
        and clean_dict.get("cache_references") is not None
        and clean_dict.get("instructions") is not None
        and clean_dict.get("cycles") is not None
        and clean_dict.get("branch_misses") is not None
    ):
        ts_s = _redact_all(str(clean_dict.get("timestamp_human") or "").strip())[:40]
        atk_s = _redact_all(str(clean_dict.get("attack_type") or "benign").strip())[:64]
        int_s = _redact_all(str(clean_dict.get("intensity") or "none").strip())[:40]
        role_s = _redact_all(str(clean_dict.get("vm_role") or "unknown").strip())[:40]
        lbl_v = str(clean_dict.get("label") if clean_dict.get("label") is not None else "0").strip()
        verdict = "MALICIOUS" if lbl_v in ("1", "true", "True") or atk_s.lower() not in ("benign", "normal", "none", "") else "BENIGN"
        try:
            cm = int(float(clean_dict["cache_misses"]))
            cr = int(float(clean_dict["cache_references"]))
            ins = int(float(clean_dict["instructions"]))
            cyc = int(float(clean_dict["cycles"]))
            bm = int(float(clean_dict["branch_misses"]))
            miss_pct = (cm / cr * 100.0) if cr > 0 else 0.0
            ipc = (ins / cyc) if cyc > 0 else 0.0
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Hardware Performance Counter (HPC) Microarchitectural Intrusion Telemetry\n"
                f"Sample: timestamp={ts_s or 'n/a'} | vm_role={role_s} | round={clean_dict.get('round_num', 'n/a')}\n"
                f"Counters: cache_misses={cm:,}, cache_references={cr:,} (miss_rate={miss_pct:.2f}%), "
                f"instructions={ins:,}, cycles={cyc:,} (IPC={ipc:.3f}), branch_misses={bm:,}\n"
                f"Classification: {verdict} (attack_type={atk_s}, intensity={int_s}, label={lbl_v})"
            )
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None
        except (TypeError, ValueError):
            pass

    # Purple-team CVE RiskRank & CISA KEV exploitability prioritization rows (e.g., alirezaaminzadeh/cve-riskrank)
    if cat == "cyber_purple" and not q and clean_dict.get("cve_id") and isinstance(clean_dict.get("description"), str) and (clean_dict.get("cvss_base_score") is not None or clean_dict.get("is_kev") is not None):
        cve_s = _redact_all(str(clean_dict["cve_id"]).strip())[:40]
        desc_s = _redact_all(clean_dict["description"].strip())[:1600]
        pub_s = _redact_all(str(clean_dict.get("published") or "").strip())[:32]
        raw_score = clean_dict.get("cvss_base_score")
        score_s = f"{float(raw_score):.1f}" if isinstance(raw_score, (int, float)) else (str(raw_score) if raw_score is not None else "")
        sev_s = _redact_all(str(clean_dict.get("cvss_severity") or "").strip())[:24]
        vec_s = _redact_all(str(clean_dict.get("cvss_vector") or "").strip())[:120]
        cwe_s = _redact_all(str(clean_dict.get("primary_cwe") or clean_dict.get("cwe_ids") or "").strip())[:100]
        vend_s = _redact_all(str(clean_dict.get("vendors") or "").strip())[:160]
        prod_s = _redact_all(str(clean_dict.get("products") or "").strip())[:200]
        is_kev = clean_dict.get("is_kev")
        kev_rans = _redact_all(str(clean_dict.get("kev_ransomware") or "").strip())[:40]
        kev_act = _redact_all(str(clean_dict.get("kev_required_action") or "").strip())[:300]
        has_exp = clean_dict.get("has_exploit_ref")
        has_pat = clean_dict.get("has_patch_ref")
        if len(desc_s) >= 24 and cve_s and not _is_slop_text(desc_s):
            parts = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"CVE Vulnerability Risk Prioritization: {cve_s}" + (f" (Published: {pub_s})" if pub_s else ""),
                f"CVSS: {score_s} ({sev_s}) | Vector: {vec_s}" if score_s else (f"CVSS Severity: {sev_s}" if sev_s else ""),
                f"Weakness: {cwe_s}" if cwe_s else "",
                f"Affected: vendors={vend_s} | products={prod_s}" if (vend_s or prod_s) else "",
                f"Exploit/KEV Signals: is_kev={is_kev}, has_exploit_ref={has_exp}, has_patch_ref={has_pat}"
                + (f", kev_ransomware={kev_rans}" if kev_rans and kev_rans.lower() != "none" else ""),
                f"CISA KEV Required Action: {kev_act}" if kev_act and kev_act.lower() != "none" else "",
                f"Description: {desc_s}",
            ]
            rag_text = "\n".join(p for p in parts if p)
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    if q and a:
        if not ctx and ds_name.lower() == "alea-institute/alea-answer-present-qa" and isinstance(raw_text_field, str) and len(raw_text_field) > 80:
            q_head = str(q).strip()[:60]
            q_pos = raw_text_field.find(q_head) if q_head else -1
            if q_pos > 40:
                ctx = raw_text_field[:q_pos].strip()
        if isinstance(a, list) and a and isinstance(a[0], dict) and "answer" in a[0]:
            a = a[0].get("answer") or ""
        elif isinstance(a, str) and a.lstrip().startswith("[") and '"answer"' in a[:60]:
            try:
                parsed_a = json.loads(a)
                if isinstance(parsed_a, list) and parsed_a and isinstance(parsed_a[0], dict) and "answer" in parsed_a[0]:
                    a = parsed_a[0].get("answer") or ""
            except Exception:
                pass
        q_str = _redact_all(str(q).strip())[:2400]
        raw_a_str = json.dumps(a, ensure_ascii=False, default=str) if isinstance(a, (list, dict)) else str(a).strip()
        if "\\n" in raw_a_str and "\n" not in raw_a_str:
            raw_a_str = raw_a_str.replace("\\n", "\n")
        a_str = _redact_all(raw_a_str)[:3200]
        ctx_str = _redact_all(json.dumps(ctx, ensure_ascii=False, default=str) if isinstance(ctx, (list, dict)) else str(ctx).strip())[:2000]
        if len(q_str) < 6 or len(a_str) < 4 or _is_slop_text(q_str) or _is_slop_text(a_str):
            return None, None
        if not _passes_category_lang_gate(cat, clean_dict, f"{q_str}\n{ctx_str}\n{a_str}"):
            return None, None
        if clean_dict.get("rule_name") and (clean_dict.get("sigma_rule") or clean_dict.get("rule_text")) and len(q_str) < 60:
            q_str = f"Write a production-ready Sigma detection rule for: {q_str}"
        rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuestion/Task: {q_str}\n" + (f"Context: {ctx_str}\n" if ctx_str else "") + f"Answer/Solution: {a_str}"
        if _is_thin_or_echo_sft(q_str, a_str, cat):
            return rag_text, None
        if ds_name.lower() == "primeqa/clapnq" and len(ctx_str) < 120:
            return rag_text, None
        if q_str.strip().lower() == "security scenario" or a_str.lstrip().startswith("{'"):
            return rag_text, None
        if a_str.strip().rstrip(":").lower() in ("answer", "solution", "output", "response"):
            return rag_text, None
        if _is_raw_json_candidate_dump(a_str):
            return rag_text, None
        if SYNTHETIC_TEMPLATE_PROMPT_RE.search(q_str) and a_str.lstrip().startswith("{"):
            return rag_text, None
        ctx_snippet = ctx_str[:1800] if ctx_str else ""
        user_msg = f"{ctx_snippet}\n\n{q_str}" if ctx_snippet else q_str
        sft_msgs = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": a_str},
        ]
        return rag_text, sft_msgs

    # Clean MTEB retrieval/reranking corpus passages & queries (e.g., mteb/FinQARetrieval, mteb/Vidore3*BM25sReranking.v2, mteb/Vidore3*OCRRetrieval)
    if (
        cat == "rag_frontier"
        and not a
        and isinstance(clean_dict.get("text"), str)
        and (clean_dict.get("id") is not None or clean_dict.get("_id") is not None)
    ):
        m_id = _redact_all(str(clean_dict.get("id") if clean_dict.get("id") is not None else clean_dict.get("_id")).strip())[:80]
        m_txt = _redact_all(clean_dict["text"].strip())[:3100]
        m_title = _redact_all(str(clean_dict.get("title") or "").strip())[:240]
        m_lang = _redact_all(str(clean_dict.get("language") or "").strip())[:32]
        if len(m_txt) >= 35 and not _is_slop_text(m_txt) and _passes_category_lang_gate(cat, clean_dict, f"{m_title}\n{m_txt}"):
            is_q = m_id.lower().startswith("query") or (bool(m_lang) and m_txt.endswith("?"))
            if is_q:
                lang_tag = f" ({m_lang})" if m_lang else ""
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nQuery ID: {m_id}{lang_tag}\nQuery: {m_txt}"
            else:
                title_line = f"Title: {m_title}\n" if m_title else ""
                rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nDocument ID: {m_id}\n{title_line}Passage:\n{m_txt}"
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text[:3600], None

    # Clean DevOpsBench-100 SRE/DevOps/MCP task formatter (extracts task_id, task_name, prompt, investigations, expected answer before schema bloat)
    if (
        cat == "devsecops_coding"
        and isinstance(clean_dict.get("task_id"), str)
        and isinstance(clean_dict.get("prompt"), str)
        and isinstance(clean_dict.get("required_investigations"), list)
    ):
        t_id = _redact_all(clean_dict.get("task_id", "").strip())[:120]
        t_name = _redact_all(str(clean_dict.get("task_name") or "").strip())[:240]
        t_prompt = _redact_all(clean_dict.get("prompt", "").strip())[:1600]
        inv_lines = []
        for inv in clean_dict.get("required_investigations")[:8]:
            if isinstance(inv, dict):
                desc = _redact_all(str(inv.get("description") or "").strip())[:180]
                tools = []
                for opt in (inv.get("any_of") or [])[:3]:
                    if isinstance(opt, dict) and opt.get("tool"):
                        tools.append(str(opt["tool"]))
                tool_tag = f" [{' | '.join(tools)}]" if tools else ""
                if desc or tool_tag:
                    inv_lines.append(f"- {desc}{tool_tag}")
        exp_obj = clean_dict.get("expected")
        exp_ans = exp_obj.get("answer") if isinstance(exp_obj, dict) else exp_obj
        exp_str = _redact_all(json.dumps(exp_ans, ensure_ascii=False, default=str))[:900] if exp_ans else ""
        if len(t_prompt) >= 40 and not _is_slop_text(t_prompt):
            parts = [f"Source Dataset: {ds_name} (#{row_idx})", f"Task ID: {t_id}"]
            if t_name:
                parts.append(f"Title: {t_name}")
            parts.append(f"Scenario:\n{t_prompt}")
            if inv_lines:
                parts.append("Required Investigations:\n" + "\n".join(inv_lines))
            if exp_str:
                parts.append(f"Expected Resolution:\n{exp_str}")
            rag_text = "\n".join(parts)[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Clean Thai ASR distillation/transcript rows with text_raw + text_norm (e.g., doanhlt/cabin-asr-distill-data)
    if (
        cat == "thai_speech"
        and not a
        and isinstance(clean_dict.get("text_raw"), str)
        and (isinstance(clean_dict.get("text_norm"), str) or clean_dict.get("duration") is not None)
    ):
        raw_t = _redact_all(clean_dict["text_raw"].strip())[:1800]
        norm_t = _redact_all(str(clean_dict.get("text_norm") or "").strip())[:1800]
        src_s = _redact_all(str(clean_dict.get("source") or "").strip())[:80]
        lbl_s = _redact_all(str(clean_dict.get("label_source") or "").strip())[:40]
        dur_v = clean_dict.get("duration")
        snr_v = clean_dict.get("snr")
        if len(raw_t) >= 8 and not _is_slop_text(raw_t) and _passes_category_lang_gate(cat, clean_dict, f"{raw_t}\n{norm_t}"):
            meta_bits = []
            if src_s:
                meta_bits.append(f"source={src_s}")
            if lbl_s:
                meta_bits.append(f"label={lbl_s}")
            if isinstance(dur_v, (int, float)):
                meta_bits.append(f"duration={float(dur_v):.2f}s")
            if isinstance(snr_v, (int, float)):
                meta_bits.append(f"snr={float(snr_v):.1f}dB")
            meta_line = f"Metadata: {', '.join(meta_bits)}\n" if meta_bits else ""
            norm_line = f"\nNormalized: {norm_t}" if norm_t and norm_t != raw_t else ""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{meta_line}Thai ASR Transcript: {raw_t}{norm_line}"[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Clean Burmese-Thai parallel conversational pairs (e.g., kalixlouiis/OmniL2L-Myanmar-Thai)
    if (
        cat == "thai_nlp_code"
        and not (q and a)
        and isinstance(clean_dict.get("burmese"), str)
        and isinstance(clean_dict.get("thai"), str)
    ):
        my_s = _redact_all(clean_dict["burmese"].strip())[:1500]
        th_s = _redact_all(clean_dict["thai"].strip())[:1500]
        if len(my_s) >= 6 and len(th_s) >= 8 and not _is_slop_text(th_s) and _passes_category_lang_gate(cat, clean_dict, th_s):
            user_p = f"แปลประโยคภาษาพม่าต่อไปนี้เป็นภาษาไทยอย่างเป็นธรรมชาติ:\n{my_s}"
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nBurmese: {my_s}\nThai: {th_s}"[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": th_s},
                ]

    # Clean Thai domain prose rows with text + source (e.g., Zeronicos/thai-tourist-attraction-text)
    if (
        cat == "thai_nlp_code"
        and not a
        and isinstance(clean_dict.get("text"), str)
        and clean_dict.get("source") is not None
        and len(clean_dict) <= 4
    ):
        th_txt = _redact_all(clean_dict["text"].strip())[:3200]
        src_lbl = _redact_all(str(clean_dict.get("source") or "").strip())[:120]
        if len(th_txt) >= 40 and not _is_slop_text(th_txt) and _passes_category_lang_gate(cat, clean_dict, th_txt):
            src_line = f"Source: {src_lbl}\n" if src_lbl else ""
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\n{src_line}Content:\n{th_txt}"[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Clean Mathematical Formula Retrieval & equivalence pairs (e.g., ddrg/math_formula_retrieval / MAMUT)
    if (
        cat == "rag_frontier"
        and not a
        and isinstance(clean_dict.get("formula1"), str)
        and isinstance(clean_dict.get("formula2"), str)
        and clean_dict.get("label") is not None
    ):
        f1 = _redact_all(clean_dict["formula1"].strip())[:1400]
        f2 = _redact_all(clean_dict["formula2"].strip())[:1400]
        fname = _redact_all(str(clean_dict.get("formula1_name_id") or "").strip())[:160]
        lbl_raw = clean_dict.get("label")
        is_eq = lbl_raw is True or str(lbl_raw).strip().lower() in ("true", "1", "yes", "equivalent")
        verdict = "Equivalent" if is_eq else "Not Equivalent"
        if len(f1) >= 12 and len(f2) >= 12 and not _is_slop_text(f1) and not _is_slop_text(f2):
            id_line = f"Formula Identity: {fname}\n" if fname else ""
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"{id_line}Formula 1: {f1}\nFormula 2: {f2}\nEquivalence Label: {verdict}"
            )[:3600]
            user_p = (
                "Determine whether the following two mathematical statements or formulas are mathematically equivalent "
                "(answer Equivalent or Not Equivalent and identify the reference identity if applicable):\n\n"
                f"Formula 1:\n{f1}\n\nFormula 2:\n{f2}"
            )
            asst_r = f"Equivalence: {verdict}." + (f" Reference identity for Formula 1: {fname}." if fname else "")
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_r},
                ]

    # Clean Argument Quality & Stance Ranking rows (e.g., ibm-research/argument_quality_ranking_30k)
    if (
        cat == "rag_frontier"
        and not a
        and isinstance(clean_dict.get("argument"), str)
        and isinstance(clean_dict.get("topic"), str)
        and clean_dict.get("WA") is not None
    ):
        arg_s = _redact_all(clean_dict["argument"].strip())[:1800]
        top_s = _redact_all(clean_dict["topic"].strip())[:240]
        try:
            wa_f = float(clean_dict["WA"])
        except Exception:
            wa_f = None
        mace_v = clean_dict.get("MACE-P")
        try:
            mace_f = float(mace_v) if mace_v is not None and str(mace_v).strip() != "" else None
        except Exception:
            mace_f = None
        st_raw = str(clean_dict.get("stance_WA") or "").strip()
        stance_lbl = "Pro" if st_raw in ("1", "1.0", "+1") else ("Con" if st_raw in ("-1", "-1.0") else "Neutral/Unclear")
        if len(arg_s) >= 25 and len(top_s) >= 8 and wa_f is not None and not _is_slop_text(arg_s):
            qual_band = "High" if wa_f >= 0.75 else ("Medium" if wa_f >= 0.50 else "Low")
            score_line = f"Quality Score (WA): {wa_f:.3f} ({qual_band})" + (f" | MACE-P: {mace_f:.3f}" if mace_f is not None else "")
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Topic: {top_s}\nArgument: {arg_s}\n{score_line} | Stance: {stance_lbl}"
            )[:3600]
            user_p = (
                "Rate the quality and stance of the following argument relative to the topic for passage ranking:\n"
                f"Topic: {top_s}\nArgument: {arg_s}"
            )
            asst_r = f"Argument Quality: {qual_band} (WA={wa_f:.3f}" + (f", MACE-P={mace_f:.3f}" if mace_f is not None else "") + f"). Stance toward topic: {stance_lbl}."
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_r},
                ]

    # Clean regulatory / institutional document passage rows with id + contents (e.g., clarin-pl/polichat-rag-evaluation)
    if (
        cat == "rag_frontier"
        and not a
        and isinstance(clean_dict.get("contents"), str)
        and clean_dict.get("id") is not None
        and len(clean_dict) <= 4
    ):
        p_id = _redact_all(str(clean_dict["id"]).strip())[:80]
        p_txt = _redact_all(clean_dict["contents"].strip())[:3200]
        if len(p_txt) >= 40 and not _is_slop_text(p_txt):
            rag_text = f"Source Dataset: {ds_name} (#{row_idx})\nDocument ID: {p_id}\nPassage:\n{p_txt}"[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Clean SQuAD-style extractive QA rows with centered evidence window (e.g., deepset/covid_qa_deepset)
    if (
        cat == "rag_frontier"
        and not a
        and isinstance(clean_dict.get("question"), str)
        and isinstance(clean_dict.get("context"), str)
        and isinstance(clean_dict.get("answers"), dict)
        and not clean_dict.get("is_impossible")
    ):
        ans_texts = clean_dict["answers"].get("text")
        ans_starts = clean_dict["answers"].get("answer_start")
        if isinstance(ans_texts, list) and ans_texts and isinstance(ans_texts[0], str):
            q_txt = _redact_all(clean_dict["question"].strip())[:600]
            ans_txt = _redact_all(ans_texts[0].strip())[:1000]
            full_ctx = clean_dict["context"]
            start_pos = 0
            if isinstance(ans_starts, list) and ans_starts and isinstance(ans_starts[0], int) and ans_starts[0] >= 0:
                start_pos = ans_starts[0]
            win_radius = 1100
            win_lo = max(0, start_pos - win_radius)
            win_hi = min(len(full_ctx), start_pos + len(ans_texts[0]) + win_radius)
            if win_lo > 0:
                sp = full_ctx.find(" ", win_lo)
                if 0 < sp - win_lo < 80:
                    win_lo = sp + 1
            if win_hi < len(full_ctx):
                sp = full_ctx.rfind(" ", win_lo, win_hi)
                if sp > win_lo:
                    win_hi = sp
            ctx_excerpt = _redact_all(full_ctx[win_lo:win_hi].strip())[:2400]
            if (
                len(q_txt) >= 12
                and len(ans_txt) >= 12
                and len(ctx_excerpt) >= 60
                and ans_txt.lower() not in TRIVIAL_SFT_ANSWERS
                and not _is_slop_text(ans_txt)
                and not _is_slop_text(ctx_excerpt)
            ):
                rag_text = (
                    f"Source Dataset: {ds_name} (#{row_idx})\n"
                    f"Question: {q_txt}\nContext:\n{ctx_excerpt}\nAnswer: {ans_txt}"
                )[:3600]
                user_p = (
                    "Answer the following question using strictly the provided scientific context passage:\n\n"
                    f"Question: {q_txt}\n\nContext:\n{ctx_excerpt}"
                )
                if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                    return rag_text, [
                        {"role": "user", "content": user_p},
                        {"role": "assistant", "content": ans_txt},
                    ]

    # Clean EXCEPTIUS European legislative emergency-measure rows (isaacus/mteb-EXCEPTIUS-en)
    if (
        cat == "rag_frontier"
        and not a
        and ds_name.lower() == "isaacus/mteb-exceptius-en"
        and isinstance(clean_dict.get("text"), str)
        and isinstance(clean_dict.get("label"), list)
    ):
        _exceptius_map = {
            0: "state of emergency",
            1: "restrictions of fundamental rights and civil liberties",
            2: "restrictions of daily liberties",
            3: "closures / lockdown",
            4: "suspension of international cooperation and commitments",
            5: "police mobilization",
            6: "army mobilization",
            7: "government oversight",
        }
        leg_txt = _redact_all(clean_dict["text"].strip())[:2400]
        lbl_names = [_exceptius_map[int(i)] for i in clean_dict["label"] if isinstance(i, int) and int(i) in _exceptius_map]
        if len(leg_txt) >= 35 and lbl_names and not _is_slop_text(leg_txt):
            lbl_str = ", ".join(lbl_names)
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Legislative Measure Text: {leg_txt}\nCategories: {lbl_str}"
            )[:3600]
            user_p = (
                "Classify the applicable emergency-legislation measure categories for the following European legislative excerpt "
                "(choose from: state of emergency; restrictions of fundamental rights and civil liberties; restrictions of daily liberties; "
                "closures / lockdown; suspension of international cooperation and commitments; police mobilization; army mobilization; government oversight):\n\n"
                f"{leg_txt}"
            )
            asst_r = f"Applicable emergency-legislation categories: {lbl_str}."
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, [
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": asst_r},
                ]

    # Clean EDR/XDR evasion techniques & detection rules (AYI-NEDJIMI/edr-evasion-en, AYI-NEDJIMI/edr-evasion-fr)
    if cat in ("cyber_blue", "cyber_purple"):
        # 1) Detection rules (EN/FR)
        _det_name = clean_dict.get("detection_name") or clean_dict.get("nom_detection")
        _rule_body = clean_dict.get("rule_content") or clean_dict.get("contenu_regle")
        if isinstance(_det_name, str) and isinstance(_rule_body, str) and _rule_body.strip():
            _r_type = _redact_all(str(clean_dict.get("rule_type") or clean_dict.get("type_regle") or "sigma").strip())[:40]
            _ev_id = _redact_all(str(clean_dict.get("evasion_technique_id") or clean_dict.get("technique_evasion_id") or "").strip())[:60]
            _log_src = _redact_all(str(clean_dict.get("log_source") or clean_dict.get("source_log") or "").strip())[:120]
            _fp_rate = _redact_all(str(clean_dict.get("false_positive_rate") or clean_dict.get("taux_faux_positifs") or "").strip())[:60]
            _desc = _redact_all(str(clean_dict.get("description") or "").strip())[:600]
            _r_txt = _redact_all(_rule_body.strip())[:2200]
            lines = [f"Source Dataset: {ds_name} (#{row_idx})", f"Detection Rule: {_redact_all(_det_name.strip())[:240]} ({_r_type})"]
            if _ev_id:
                lines.append(f"Target Evasion Technique ID: {_ev_id}")
            if _log_src:
                lines.append(f"Log Source: {_log_src}")
            if _fp_rate:
                lines.append(f"False Positive Rate: {_fp_rate}")
            if _desc:
                lines.append(f"Description: {_desc}")
            lines.append(f"Rule Content:\n{_r_txt}")
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 2) Evasion techniques with ATT&CK mapping & defensive countermeasures (EN/FR)
        _ev_name = clean_dict.get("name") or clean_dict.get("nom")
        _ev_detail = clean_dict.get("technique_detail") or clean_dict.get("detail_technique")
        _ev_det = clean_dict.get("detection_method") or clean_dict.get("methode_detection")
        if isinstance(_ev_name, str) and (isinstance(_ev_detail, str) or isinstance(_ev_det, str)):
            _ev_cat = _redact_all(str(clean_dict.get("category") or clean_dict.get("categorie") or "").strip())[:100]
            _mitre = _redact_all(str(clean_dict.get("mitre_attack_id") or "").strip())[:80]
            _desc = _redact_all(str(clean_dict.get("description") or "").strip())[:500]
            _det_txt = _redact_all(str(_ev_detail or "").strip())[:900]
            _dm_txt = _redact_all(str(_ev_det or "").strip())[:800]
            _cm_txt = _redact_all(str(clean_dict.get("defensive_countermeasure") or clean_dict.get("contremesure_defensive") or "").strip())[:800]
            _tools = _redact_all(str(clean_dict.get("tools_used") or clean_dict.get("outils_utilises") or "").strip())[:240]
            lines = [f"Source Dataset: {ds_name} (#{row_idx})", f"EDR Evasion Technique: {_redact_all(_ev_name.strip())[:240]}"]
            if _ev_cat or _mitre:
                lines.append(f"Category: {_ev_cat or 'N/A'} | MITRE ATT&CK: {_mitre or 'N/A'}")
            if _desc:
                lines.append(f"Summary: {_desc}")
            if _det_txt:
                lines.append(f"Mechanism: {_det_txt}")
            if _dm_txt:
                lines.append(f"Detection Method: {_dm_txt}")
            if _cm_txt:
                lines.append(f"Defensive Countermeasure: {_cm_txt}")
            if _tools:
                lines.append(f"Associated Tools: {_tools}")
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 3) EDR product & security tool benchmark profiles (AYI-NEDJIMI/edr-evasion-*, security-tool-benchmarks-en)
        _prod_name = clean_dict.get("product_name") or clean_dict.get("nom_produit") or (clean_dict.get("name") if clean_dict.get("tool_category") else None)
        if isinstance(_prod_name, str) and (clean_dict.get("detection_capabilities") or clean_dict.get("capacites_detection") or clean_dict.get("tool_category")):
            _vend = _redact_all(str(clean_dict.get("vendor") or clean_dict.get("editeur") or "").strip())[:120]
            _tcat = _redact_all(str(clean_dict.get("tool_category") or clean_dict.get("subcategory") or "EDR/XDR").strip())[:120]
            _desc = _redact_all(str(clean_dict.get("description") or "").strip())[:800]
            _caps = _redact_all(str(clean_dict.get("detection_capabilities") or clean_dict.get("capacites_detection") or clean_dict.get("features") or "").strip())[:800]
            _strn = _redact_all(str(clean_dict.get("strengths") or clean_dict.get("points_forts") or "").strip())[:600]
            _weak = _redact_all(str(clean_dict.get("weaknesses") or clean_dict.get("points_faibles") or "").strip())[:600]
            _score = clean_dict.get("evasion_resistance_score") or clean_dict.get("score_resistance_evasion") or clean_dict.get("detection_score")
            lines = [f"Source Dataset: {ds_name} (#{row_idx})", f"Security Tool: {_redact_all(_prod_name.strip())[:200]} ({_tcat})"]
            if _vend:
                lines.append(f"Vendor: {_vend}")
            if _score not in (None, ""):
                lines.append(f"Detection/Evasion-Resistance Score: {_score}")
            if _desc:
                lines.append(f"Overview: {_desc}")
            if _caps:
                lines.append(f"Detection Capabilities: {_caps}")
            if _strn:
                lines.append(f"Strengths: {_strn}")
            if _weak:
                lines.append(f"Weaknesses: {_weak}")
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 4) Correlated SIEM alerts & SOC cases (AriaAICompany/aria-soc-cases)
        if clean_dict.get("rule_id") and clean_dict.get("gold_label") and clean_dict.get("event_id"):
            _title = _redact_all(str(clean_dict.get("title") or "").strip())[:240]
            _msg = _redact_all(str(clean_dict.get("message") or "").strip())[:1000]
            _tech = _redact_all(str(clean_dict.get("technique") or "").strip())[:80]
            _proc = _redact_all(str(clean_dict.get("process") or "").strip())[:200]
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"SOC Alert: {clean_dict.get('event_id')} | Rule: {clean_dict.get('rule_id')} | Severity: {clean_dict.get('severity')} | Source: {clean_dict.get('source')}\n"
                f"Asset: {clean_dict.get('asset_id')} | User: {clean_dict.get('user_id')} | Src IP: {clean_dict.get('src_ip')} -> Dest: {clean_dict.get('dest_host')}\n"
                + (f"Process: {_proc}\n" if _proc else "")
                + (f"MITRE ATT&CK Technique: {_tech}\n" if _tech else "")
                + f"Title: {_title}\nMessage: {_msg}\n"
                + f"Case: {clean_dict.get('case_id')} ({clean_dict.get('incident_id')}) | Importance: {clean_dict.get('importance')} | Triage Verdict: {clean_dict.get('gold_label')}"
            )[:3600]
            if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 5) Structured incident-response runbooks & questions (AriaAICompany/incident-rag-runbooks)
        if clean_dict.get("doc_id") and isinstance(clean_dict.get("body"), str) and clean_dict.get("incident_type"):
            _title = _redact_all(str(clean_dict.get("title") or clean_dict.get("doc_id")).strip())[:240]
            _body = _redact_all(clean_dict["body"].strip())[:2800]
            if len(_body) >= 50 and not _is_slop_text(_body):
                rag_text = (
                    f"Source Dataset: {ds_name} (#{row_idx})\n"
                    f"IR Runbook: {_title} [{clean_dict.get('doc_id')}]\n"
                    f"Incident Type: {clean_dict.get('incident_type')} | NIST Function: {clean_dict.get('nist_function')} | Owner: {clean_dict.get('owner_role')} | Status: {clean_dict.get('status')}\n"
                    f"{_body}"
                )[:3600]
                if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                    return rag_text, None
        if clean_dict.get("question_id") and isinstance(clean_dict.get("text"), str) and clean_dict.get("incident_type"):
            _qtxt = _redact_all(clean_dict["text"].strip())[:600]
            _csum = _redact_all(str(clean_dict.get("case_summary") or "").strip())[:1000]
            _gdocs = clean_dict.get("gold_doc_ids")
            _gnext = clean_dict.get("gold_next_step_contains")
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"SOC Triage Query [{clean_dict.get('question_id')}] ({clean_dict.get('incident_type')} / {clean_dict.get('kind')}): {_qtxt}\n"
                + (f"Case Summary: {_csum}\n" if _csum else "")
                + f"Owner: {clean_dict.get('gold_owner')} | Reference Runbooks: {_gdocs} | Expected Next Steps: {_gnext}"
            )[:3600]
            if len(rag_text) >= 60 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 6) DFIR timeline & Zeek DNS hunting telemetry (AriaAICompany/timeline-lab, AriaAICompany/dns-lab)
        if clean_dict.get("event_id") and clean_dict.get("host_id") and clean_dict.get("action") and clean_dict.get("source"):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"DFIR Timeline Event: {clean_dict.get('event_id')} | Time: {clean_dict.get('timestamp')} ({clean_dict.get('source_tz')})\n"
                f"Source: {clean_dict.get('source')} | Host: {clean_dict.get('host_id')} ({clean_dict.get('site_id')}) | User: {clean_dict.get('user_alias')}\n"
                f"Action: {clean_dict.get('action')} | Process: {clean_dict.get('process_name')} (PID {clean_dict.get('process_id')}) | Path: {clean_dict.get('path_alias') or 'N/A'} | Dest: {clean_dict.get('dest_alias') or 'N/A'}\n"
                f"Label Family: {clean_dict.get('family')} | Lab Event: {clean_dict.get('lab_event_id') or 'background'}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None
        if clean_dict.get("event_id") and clean_dict.get("query_defanged") and clean_dict.get("qtype"):
            rag_text = (
                f"Source Dataset: {ds_name} (#{row_idx})\n"
                f"Zeek DNS Hunting Event: {clean_dict.get('event_id')} | Time: {clean_dict.get('timestamp')}\n"
                f"Host: {clean_dict.get('host_alias')} ({clean_dict.get('network_role')}) | Query: {clean_dict.get('query_defanged')} | Type: {clean_dict.get('qtype')} | RCODE: {clean_dict.get('rcode')}\n"
                f"Registered Domain: {clean_dict.get('registered_domain')} | QName Len: {clean_dict.get('qname_len')} | Family: {clean_dict.get('lab_family')} | Lab Event: {clean_dict.get('lab_event_id') or 'background'}"
            )[:3600]
            if not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

        # 7) Honeypot / Suricata wire security telemetry (pyToshka/cyber-security-events-full)
        if clean_dict.get("honeypot_hostname") and clean_dict.get("primary_label") and clean_dict.get("src_ip"):
            _alert_s = _redact_all(str(clean_dict.get("alert") or "").strip())[:600]
            _cmds_s = _redact_all(str(clean_dict.get("commands") or "").strip())[:600]
            _pay_s = _redact_all(str(clean_dict.get("payload_printable") or "").strip())[:500]
            _meta_s = _redact_all(str(clean_dict.get("metadata") or "").strip())[:300]
            lines = [
                f"Source Dataset: {ds_name} (#{row_idx})",
                f"Honeypot Security Event: {clean_dict.get('primary_label')} | Severity: {clean_dict.get('severity')} | Malicious: {clean_dict.get('is_malicious')} | Confidence: {clean_dict.get('confidence_score')}",
                f"Sensor: {clean_dict.get('honeypot_hostname')} ({clean_dict.get('event_type') or clean_dict.get('type') or 'telemetry'}) | Proto: {clean_dict.get('proto') or clean_dict.get('protocol') or 'N/A'}/{clean_dict.get('app_proto') or 'N/A'}",
                f"Flow: {clean_dict.get('src_ip')}:{clean_dict.get('src_port')} -> {clean_dict.get('dest_ip')}:{clean_dict.get('dest_port')} | Direction: {clean_dict.get('direction') or 'N/A'}",
                f"Attack Vectors: {clean_dict.get('attack_vectors') or 'N/A'} | MITRE Tactic: {clean_dict.get('mitre_tactic') or 'N/A'} | Technique: {clean_dict.get('mitre_technique') or clean_dict.get('mitre_techniques') or 'N/A'}",
            ]
            if _alert_s and _alert_s not in ("{}", "None"):
                lines.append(f"Alert: {_alert_s}")
            if _meta_s and _meta_s not in ("{}", "None"):
                lines.append(f"Metadata: {_meta_s}")
            if _cmds_s and _cmds_s not in ("[]", "None"):
                lines.append(f"Commands: {_cmds_s}")
            if _pay_s and len(_pay_s) >= 8:
                lines.append(f"Printable Payload: {_pay_s}")
            rag_text = "\n".join(lines)[:3600]
            if len(rag_text) >= 80 and not cf.SYNTHETIC_STUB_SLOP_RE.search(rag_text):
                return rag_text, None

    # Generic structured fallback
    ds_lo = ds_name.lower()
    if any(k in ds_lo for k in ("gym-runs", "rcp-ndcg", "economics_reports_v2", "docvqa_test", "infovqa_test", "tatdqa_test")):
        return None, None
    if _is_rl_path_pointer_stub(clean_dict) or _is_blind_vqa_metadata_stub(clean_dict) or _is_bare_rdf_stub(clean_dict) or _is_hash_audit_metadata_stub(clean_dict) or _is_ir_qrels_id_stub(clean_dict) or _is_benchmark_metadata_stub(clean_dict):
        return None, None
    if _is_non_cyber_safety_redteam_row(cat, clean_dict):
        return None, None
    raw_serialized = json.dumps(clean_dict, ensure_ascii=False, default=str)
    if len(cf.C0_CONTROL_RE.findall(raw_serialized)) >= 3 or raw_serialized.count("\ufffd") >= 2:
        return None, None
    serialized = _redact_all(raw_serialized)
    if len(serialized) > 3200 and len(clean_dict) > 25:
        serialized = _redact_all(json.dumps(_compact_fallback_dict(clean_dict), ensure_ascii=False, default=str))
    if len(serialized) < 45 or cf.SYNTHETIC_STUB_SLOP_RE.search(serialized) or _is_slop_text(serialized):
        return None, None
    if ds_lo.startswith("vidore/vidore_v3_") and len(str(clean_dict.get("markdown") or "")) < 150:
        return None, None
    if not _passes_category_lang_gate(cat, clean_dict, serialized):
        return None, None
    return f"Source Dataset: {ds_name} (#{row_idx})\nRecord: {serialized[:3200]}", None


def _extract_readme_audit_text(raw_readme):
    """Preserve markdown body even when HF YAML frontmatter is 30KB+ of configs."""
    text = raw_readme or ""
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            yaml_head, body = parts[1], parts[2]
            # Keep config_name / path / license lines from YAML + up to 24KB of markdown body
            yaml_lines = [
                ln for ln in yaml_head.splitlines()
                if any(k in ln.lower() for k in ("license", "config_name", "path:", "gpt", "claude", "gemini", "llama"))
            ]
            yaml_excerpt = "\n".join(yaml_lines[:200])[:6000]
            return f"{yaml_excerpt}\n---\n{body[:24000]}"
    return text[:24000]


def _verify_hf_dataset_license(ds, declared_lic="", hdrs=None, cache=None, meta=None, readme_text=None):
    """Enforce DF-06 free_commercial license & distillation-taint gate before streaming HF rows.

    Returns (allowed: bool, resolved_license: str, reason: str).
    """
    cid = f"hf-dataset:{ds}"
    cid_lo = cid.lower()
    if cid_lo in cf.SFT_WEIGHT_TRAP_EXCLUSIONS:
        return False, "", "excluded via SFT_WEIGHT_TRAP_EXCLUSIONS"
    for qk, qreason in cf.QUARANTINED_REUPLOADS.items():
        if cid_lo == qk.lower():
            return False, "", f"quarantined: {qreason}"

    if cache is not None and ds in cache and meta is None and readme_text is None:
        entry = cache[ds]
        return bool(entry.get("allowed")), str(entry.get("license") or ""), str(entry.get("reason") or "")

    try:
        if meta is None:
            meta, _ = _http_json_with_headers(
                f"https://huggingface.co/api/datasets/{urllib.parse.quote(ds, safe='/')}",
                headers=hdrs,
                timeout=12,
            )
        tags = meta.get("tags") or []
        lic_tags = [t.split("license:", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")]
        gated = bool(meta.get("gated"))
        if readme_text is None:
            readme_text = ""
            try:
                req = urllib.request.Request(
                    f"https://huggingface.co/datasets/{urllib.parse.quote(ds, safe='/')}/raw/main/README.md",
                    headers={"User-Agent": cf.USER_AGENT, **(hdrs or {})},
                )
                with urllib.request.urlopen(req, timeout=10) as r:
                    readme_text = r.read(160000).decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                if e.code != 404:  # only a missing card may be read as an empty one
                    raise
        audit_text = _extract_readme_audit_text(readme_text)
        if cid_lo not in cf.VERIFIED_ITEM_LICENSES and cf.SFT_UNSAFE_CARD_RE.search(audit_text):
            res = {"allowed": False, "license": "", "reason": "SFT-unsafe / proprietary teacher card detected", "bucket": "to_buy_or_restricted"}
            if cache is not None:
                cache[ds] = res
            return False, "", res["reason"]
        lic_input = lic_tags if lic_tags else ("" if declared_lic == "permissive-verified" else declared_lic)
        bucket, reason = cf.classify_license(lic_input, gated=gated, notes=audit_text, canonical_id=cid)
        if declared_lic and "," in declared_lic:
            merged_lics = []
            for _lp in [p.strip() for p in declared_lic.split(",") if p.strip()] + list(lic_tags):
                if _lp and _lp not in merged_lics:
                    merged_lics.append(_lp)
            resolved = ",".join(merged_lics)
        else:
            resolved = ",".join(lic_tags) if lic_tags else (declared_lic if declared_lic and declared_lic != "permissive-verified" else "")
        allowed = (bucket == "free_commercial") and bool(resolved)
        res = {"allowed": allowed, "license": resolved, "reason": reason, "bucket": bucket}
        if cache is not None:
            cache[ds] = res
        return allowed, resolved, reason
    except Exception as e:
        return False, "", f"live HF license verification failed: {str(e)[:100]}"


def _discover_dynamic_hf_sources(staging):
    discovered = []
    db_file = Path(staging) / "state" / "dedup.sqlite"
    if not db_file.exists():
        return discovered
    known = {ds.lower() for _, ds, _ in VERIFIED_HF_ROW_SOURCES}
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT canonical_id, category, title FROM items "
            "WHERE bucket = 'free_commercial' AND canonical_id LIKE 'hf-dataset:%' AND quality_score >= 88 "
            "ORDER BY quality_score DESC, created_at DESC LIMIT 60"
        ).fetchall()
        conn.close()
        for cid, cat, title in rows:
            cid_lo = cid.lower()
            if cid_lo in cf.SFT_WEIGHT_TRAP_EXCLUSIONS or cid_lo in {k.lower() for k in cf.QUARANTINED_REUPLOADS}:
                continue
            if title.lower() in known:
                continue
            known.add(title.lower())
            discovered.append((cat, title, ""))
    except Exception:
        pass
    return discovered


def _harvest_hf_dataset_rows(staging, row_db, state, rows_per_dataset=600, max_datasets_this_cycle=12, category=None):
    tok = _hf_token()
    hdrs = {"Authorization": f"Bearer {tok}"} if tok else {}

    all_sources = list(VERIFIED_HF_ROW_SOURCES) + _discover_dynamic_hf_sources(staging)
    if category:
        all_sources = [s for s in all_sources if s[0] == category]
    if not all_sources:
        return 0, []
    hf_cursors = state.setdefault("hf_parquet_cursors", {})
    lic_cache = state.setdefault("hf_license_gate_cache", {})
    rot_key = f"hf_source_rotation_{category}" if category else "hf_source_rotation"
    rot = int(state.get(rot_key, 0))
    ordered = all_sources[rot % len(all_sources):] + all_sources[:rot % len(all_sources)]
    unvisited = [s for s in ordered if s[1] not in hf_cursors and (s[1] not in lic_cache or lic_cache[s[1]].get("allowed"))]
    visited = [s for s in ordered if s not in unvisited]
    selected = (unvisited + visited)[:max_datasets_this_cycle]
    state[rot_key] = rot + max_datasets_this_cycle

    total_added = 0
    per_source = []

    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        has_arrow = True
    except ImportError:
        has_arrow = False

    import tempfile as _tempfile
    tmp_cache = Path(_tempfile.mkdtemp(prefix="hf_row_cache_"))

    for cat, ds, lic in selected:
        allowed, verified_lic, gate_reason = _verify_hf_dataset_license(ds, declared_lic=lic, hdrs=hdrs, cache=lic_cache)
        if not allowed:
            per_source.append({"dataset": ds, "category": cat, "added": 0, "skipped_license_gate": gate_reason[:120]})
            continue
        lic = verified_lic

        cur_info = hf_cursors.setdefault(ds, {"file_idx": 0, "row_offset": 0, "files": None})
        if cur_info.get("files") is None or (cur_info.get("files") == [] and not cur_info.get("json_checked")) or (cat == "thai_speech" and not cur_info.get("tsv_checked")):
            try:
                meta, _ = _http_json_with_headers(f"https://huggingface.co/api/datasets/{urllib.parse.quote(ds, safe='/')}", headers=hdrs, timeout=15)
                sibs = [s.get("rfilename", "") for s in (meta.get("siblings") or []) if s.get("rfilename")]
                _skip_shard_re = re.compile(
                    r"(?:^|/)(?:rejected|discarded|failed|invalidated|reported|unvalidated_sentences|clip_durations)(?:[-_.][^/]*)?\.(?:parquet|jsonl|csv|tsv|json)$"
                    r"|(?:^|/|[_-])(?:exclusions?|selection_audit|audit_log|manifest|metadata)\.(?:parquet|jsonl|csv|tsv|json)$"
                    r"|(?:^|/)(?:tests|environment|fixtures?|embeddings?)/"
                    r"|[_-]embeddings?\.(?:parquet|jsonl|csv|tsv|json)$",
                    re.I,
                )
                _tsv_transcripts = [
                    f for f in sibs
                    if cat == "thai_speech"
                    and (
                        (f.endswith(".tsv") and "transcript/" in f.lower())
                        or f.lower().endswith(".trans.txt")
                    )
                    and re.search(r"(?:^|/|_|-)(?:th|tha|thai)(?:/|_|-|\.)", f.lower())
                    and not _skip_shard_re.search(f)
                ]
                if _tsv_transcripts:
                    data_files = _tsv_transcripts
                else:
                    data_files = [f for f in sibs if f.endswith((".parquet", ".jsonl", ".jsonl.gz", ".json.gz")) and not _skip_shard_re.search(f)]
                if not data_files:
                    data_files = [f for f in sibs if f.endswith((".csv", ".tsv")) and not _skip_shard_re.search(f)]
                if not data_files:
                    _skip_meta = ("dataset_infos.json", "dataset_dict.json", "config.json", "build_stats.json", "state.json", "metadata.json", "manifest.json")
                    data_files = [f for f in sibs if f.endswith(".json") and not Path(f).name.lower().endswith(_skip_meta) and not _skip_shard_re.search(f)]
                if cat.startswith("thai_"):
                    _thai_shards = [f for f in data_files if re.search(r"(?:^|/|_|-)(?:th|tha|thai)(?:/|_|-|\.)", f.lower())]
                    if _thai_shards and (len(data_files) - len(_thai_shards)) >= 3:
                        data_files = _thai_shards
                if cat == "rag_frontier" and ds.lower().startswith(("mteb/", "isaacus/", "ibm-research/", "mteb-br/")):
                    _prose_shards = [f for f in data_files if not re.search(r"(?:^|/|-|_)(?:qrels|top_ranked|qid_uid)(?:/|\.|$)|(?:^|/)default\.jsonl$|\.default\.mteb\.jsonl$", f.lower())]
                    if _prose_shards:
                        data_files = _prose_shards
                if ds.lower() == "samliumay/turkish_cyber_security_controls_benchmark":
                    _ann = [f for f in data_files if f.lower() == "data/annotated.jsonl"]
                    if _ann:
                        data_files = _ann
                if ds.lower() == "ariaaicompany/vuln-priority-lab":
                    _vp = [f for f in data_files if f.lower() in ("data/gold.csv", "data/findings.csv")]
                    if _vp:
                        data_files = _vp
                if ds.lower() == "airesearch/cmdf_vistec":
                    # Restrict to official Thai SEC regulatory disclosures/Form 56-1; exclude scraped news/brokerage/forum sites.
                    _sec = [f for f in data_files if "dataset.th_sec/" in f.lower() or "dataset.56-1/" in f.lower()]
                    if _sec:
                        data_files = _sec
                if ds.lower() == "mcgill-nlp/speech-translation-and-summarization":
                    _vx_th = [f for f in data_files if ("/thai_english/" in f.lower() or "/english_thai/" in f.lower()) and f.lower().endswith(".jsonl")]
                    if _vx_th:
                        data_files = _vx_th
                def _shard_sort_key(path_s):
                    lo = path_s.lower()
                    ds_lo = ds.lower()
                    thai_prio = 0 if (cat.startswith("thai_") and re.search(r"(?:^|/|_|-)(?:th|tha|thai)(?:/|_|-|\.)", lo)) else 1
                    if ds_lo == "airesearch/cmdf_vistec":
                        # Prioritize official Thai SEC regulatory JSONL before larger web-finance JSONLs.
                        thai_prio = 0 if "dataset.th_sec" in lo else (1 if "/th/" in lo else 2)
                    if ds_lo == "ariaaicompany/vuln-priority-lab":
                        thai_prio = 0 if lo.endswith("gold.csv") else 1
                    if cat == "rag_frontier" and "vidore3" in ds_lo and "reranking" in ds_lo:
                        # Prioritize lightweight English/multilingual query shards before 300MB+ image-embedded corpus parquets.
                        if "english-queries" in lo:
                            rag_prio = 0
                        elif "queries" in lo:
                            rag_prio = 1
                        elif "corpus" in lo:
                            rag_prio = 3
                        else:
                            rag_prio = 2
                    else:
                        rag_prio = 0 if (cat == "rag_frontier" and any(k in lo for k in ("question-answer", "text-corpus", "corpus", "queries"))) else (2 if (cat == "rag_frontier" and lo.startswith("database/")) else 1)
                    if "clean/train" in lo:
                        train_prio = 0
                    elif "train" in lo:
                        train_prio = 1
                    elif any(k in lo for k in ("validation", "valid", "dev", "test")):
                        train_prio = 2
                    elif "other-" in lo or "/other" in lo:
                        train_prio = 4
                    else:
                        train_prio = 3
                    return (thai_prio, rag_prio, train_prio, path_s)
                train_first = sorted(data_files, key=_shard_sort_key)
                if _tsv_transcripts and not cur_info.get("tsv_checked"):
                    cur_info["file_idx"] = 0
                    cur_info["row_offset"] = 0
                cur_info["files"] = train_first[:30]
                cur_info["csv_checked"] = True
                cur_info["json_checked"] = True
                cur_info["tsv_checked"] = True
            except Exception:
                cur_info["files"] = []

        files = cur_info.get("files") or []
        if not files or not has_arrow:
            continue

        f_idx = int(cur_info.get("file_idx", 0))
        r_off = int(cur_info.get("row_offset", 0))
        if f_idx >= len(files):
            per_source.append({"dataset": ds, "category": cat, "added": 0, "status": "completed_all_shards"})
            continue

        target_file = files[f_idx]
        ds_added = 0
        ds_records, rag_records, sft_records = [], [], []
        try:
            scanned = 0
            if target_file.endswith((".jsonl", ".jsonl.gz", ".json.gz")):
                # Stream JSONL (plain or gzipped) directly over HTTP so multi-GB shards (e.g. 7.6GB train_16k.jsonl)
                # only read the needed slice instead of downloading gigabytes to disk.
                req = urllib.request.Request(
                    _hf_resolve_url(ds, target_file),
                    headers={"User-Agent": "noseknows-harvester/1.0", **(hdrs or {})},
                )
                with urllib.request.urlopen(req, timeout=30) as raw_resp:
                    resp = gzip.GzipFile(fileobj=raw_resp) if target_file.endswith(".gz") else raw_resp
                    cur_row = 0
                    eof = True
                    bytes_read = 0
                    first_line = resp.readline()
                    if first_line and (first_line.lstrip().startswith(b"[") or first_line.strip() == b"{"):
                        # Handle misnamed .jsonl files that contain either a JSON array or pretty-printed concatenated JSON objects
                        raw_buf = first_line + resp.read(MAX_JSONL_STREAM_BYTES)
                        raw_str = raw_buf.decode("utf-8", errors="replace")
                        arr_objs = []
                        if first_line.lstrip().startswith(b"["):
                            try:
                                parsed_arr = json.loads(raw_str, strict=False)
                                if isinstance(parsed_arr, list):
                                    arr_objs = parsed_arr
                            except ValueError:
                                try:
                                    _esc_str = re.sub(
                                        r'\\(.)',
                                        lambda m: m.group(0) if m.group(1) in '"\\/bfnrtu' else '\\\\' + m.group(1),
                                        raw_str,
                                    )
                                    parsed_arr = json.loads(_esc_str, strict=False)
                                    if isinstance(parsed_arr, list):
                                        arr_objs = parsed_arr
                                except ValueError:
                                    arr_objs = []
                        else:
                            _dec = json.JSONDecoder(strict=False)
                            _pos = 0
                            _nlen = len(raw_str)
                            while _pos < _nlen:
                                while _pos < _nlen and raw_str[_pos] in " \t\r\n,":
                                    _pos += 1
                                if _pos >= _nlen:
                                    break
                                try:
                                    _obj, _end = _dec.raw_decode(raw_str, _pos)
                                except ValueError:
                                    break
                                if isinstance(_obj, dict):
                                    arr_objs.append(_obj)
                                _pos = _end
                        if arr_objs:
                            for robj in arr_objs[r_off : r_off + int(rows_per_dataset)]:
                                cur_row += 1
                                scanned += 1
                                abs_row = r_off + cur_row
                                rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, abs_row, robj)
                                if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                                    rid = f"hf-row:{ds}:{f_idx}:{abs_row}"
                                    if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                        ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": abs_row, "license": lic, "text": rag_txt})
                                        rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{abs_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                        if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                            sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                        ds_added += 1
                            eof = (r_off + cur_row) >= len(arr_objs)
                            cur_row = r_off + cur_row
                    else:
                        def _line_iter():
                            if first_line:
                                yield first_line
                            for _rl in resp:
                                yield _rl
                        for raw_line in _line_iter():
                            bytes_read += len(raw_line)
                            if cur_row < r_off:
                                cur_row += 1
                                if bytes_read >= MAX_JSONL_STREAM_BYTES:
                                    eof = True
                                    break
                                continue
                            cur_row += 1
                            scanned += 1
                            try:
                                robj = json.loads(raw_line.decode("utf-8", errors="replace"))
                            except ValueError:
                                if bytes_read >= MAX_JSONL_STREAM_BYTES:
                                    eof = False
                                    break
                                continue
                            rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, cur_row, robj)
                            if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                                rid = f"hf-row:{ds}:{f_idx}:{cur_row}"
                                if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                    ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": cur_row, "license": lic, "text": rag_txt})
                                    rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{cur_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                    if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                        sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                    ds_added += 1
                            if scanned >= int(rows_per_dataset) or bytes_read >= MAX_JSONL_STREAM_BYTES:
                                eof = bytes_read >= MAX_JSONL_STREAM_BYTES and scanned == 0
                                break
                    if eof:
                        cur_info["file_idx"] = f_idx + 1
                        cur_info["row_offset"] = 0
                    else:
                        cur_info["row_offset"] = cur_row
            else:
                shard_bytes = _hf_shard_size_bytes(ds, target_file, hdrs=hdrs)
                if shard_bytes is not None and shard_bytes > MAX_SHARD_DOWNLOAD_BYTES:
                    cur_info["file_idx"] = f_idx + 1
                    cur_info["row_offset"] = 0
                    per_source.append({"dataset": ds, "category": cat, "added": 0, "skipped_oversized_shard": f"{target_file} ({round(shard_bytes / 1e6, 1)}MB)"})
                    continue
                local_f = Path(
                    hf_hub_download(
                        repo_id=ds,
                        filename=target_file,
                        repo_type="dataset",
                        token=tok or None,
                        cache_dir=str(tmp_cache),
                    )
                )
                if target_file.endswith(".parquet"):
                    pf = pq.ParquetFile(local_f)
                    total_in_file = pf.metadata.num_rows
                    cur_row = 0
                    for rg in range(pf.num_row_groups):
                        rg_rows = pf.metadata.row_group(rg).num_rows
                        if cur_row + rg_rows <= r_off:
                            cur_row += rg_rows
                            continue
                        schema_names = pf.schema_arrow.names
                        keep_cols = [c for c in schema_names if c.lower() not in ("image", "audio", "audio_filepath", "bytes", "image_bytes", "private_test_cases", "archive")]
                        tbl = pf.read_row_group(rg, columns=keep_cols or None)
                        for robj in tbl.to_pylist():
                            if cur_row < r_off:
                                cur_row += 1
                                continue
                            rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, cur_row, robj)
                            cur_row += 1
                            scanned += 1
                            if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                                rid = f"hf-row:{ds}:{f_idx}:{cur_row}"
                                if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                    ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": cur_row, "license": lic, "text": rag_txt})
                                    rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{cur_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                    if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                        sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                    ds_added += 1
                            if scanned >= int(rows_per_dataset):
                                break
                        if scanned >= int(rows_per_dataset):
                            break
                    if cur_row >= total_in_file:
                        cur_info["file_idx"] = f_idx + 1
                        cur_info["row_offset"] = 0
                    else:
                        cur_info["row_offset"] = cur_row
                elif target_file.endswith((".csv", ".tsv")):
                    with open(local_f, "r", encoding="utf-8", errors="replace", newline="") as cf_in:
                        reader = csv.DictReader(cf_in, delimiter="\t" if target_file.endswith(".tsv") else ",")
                        cur_row = 0
                        eof = True
                        for robj in reader:
                            if cur_row < r_off:
                                cur_row += 1
                                continue
                            cur_row += 1
                            scanned += 1
                            rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, cur_row, dict(robj))
                            if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                                rid = f"hf-row:{ds}:{f_idx}:{cur_row}"
                                if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                    ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": cur_row, "license": lic, "text": rag_txt})
                                    rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{cur_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                    if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                        sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                    ds_added += 1
                            if scanned >= int(rows_per_dataset):
                                eof = False
                                break
                        if eof:
                            cur_info["file_idx"] = f_idx + 1
                            cur_info["row_offset"] = 0
                        else:
                            cur_info["row_offset"] = cur_row
                elif target_file.lower().endswith(".trans.txt"):
                    with open(local_f, "r", encoding="utf-8", errors="replace") as tf_in:
                        cur_row = 0
                        eof = True
                        for raw_line in tf_in:
                            line_s = raw_line.strip()
                            if not line_s:
                                continue
                            if cur_row < r_off:
                                cur_row += 1
                                continue
                            cur_row += 1
                            scanned += 1
                            parts_tr = line_s.split(None, 1)
                            if len(parts_tr) == 2:
                                robj = {"utt_id": parts_tr[0], "text": parts_tr[1].strip()}
                            else:
                                robj = {"text": line_s}
                            rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, cur_row, robj)
                            if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                                rid = f"hf-row:{ds}:{f_idx}:{cur_row}"
                                if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                    ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": cur_row, "license": lic, "text": rag_txt})
                                    rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{cur_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                    if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                        sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                    ds_added += 1
                            if scanned >= int(rows_per_dataset):
                                eof = False
                                break
                        if eof:
                            cur_info["file_idx"] = f_idx + 1
                            cur_info["row_offset"] = 0
                        else:
                            cur_info["row_offset"] = cur_row
                elif target_file.endswith(".json"):
                    raw_obj = json.loads(Path(local_f).read_text(encoding="utf-8", errors="replace"))
                    rows_list = _extract_json_rows(raw_obj)
                    total_in_file = len(rows_list)
                    cur_row = r_off
                    for robj in rows_list[r_off : r_off + int(rows_per_dataset)]:
                        cur_row += 1
                        scanned += 1
                        rag_txt, sft_msgs = _row_to_rag_and_sft(cat, ds, lic, cur_row, robj)
                        if rag_txt and not cf.DISTILLATION_TAINT_RE.search(rag_txt) and not cf.SFT_UNSAFE_CARD_RE.search(rag_txt) and not cf.CARD_CONTRADICTION_RE.search(rag_txt):
                            rid = f"hf-row:{ds}:{f_idx}:{cur_row}"
                            if not row_db.seen_or_add(rid, rag_txt, cat, ds):
                                ds_records.append({"id": rid, "dataset": ds, "shard": target_file, "row_idx": cur_row, "license": lic, "text": rag_txt})
                                rag_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "title": f"{ds} [{target_file} #{cur_row}]", "url": f"https://huggingface.co/datasets/{ds}", "license": lic, "license_bucket": "free_commercial", "text": rag_txt})
                                if sft_msgs and ds.lower() not in RAG_ONLY_HF_ROW_SOURCES and not ds.lower().startswith(("darkknight25/", "swe-bench-live/")):
                                    sft_records.append({"id": rid, "category": cat, "source": f"hf-rows:{ds}", "license": lic, "messages": sft_msgs})
                                ds_added += 1
                    if cur_row >= total_in_file:
                        cur_info["file_idx"] = f_idx + 1
                        cur_info["row_offset"] = 0
                    else:
                        cur_info["row_offset"] = cur_row
        except Exception as e:
            row_db.conn.rollback()  # these rows were never written, so the next run must see them as new
            per_source.append({"dataset": ds, "category": cat, "added": 0, "error": str(e)[:140]})
            continue

        if ds_records:
            slug = ds.replace("/", "__")
            cf.append_jsonl(staging / "datasets" / cat / f"{slug}.jsonl", ds_records)
            cf.append_jsonl(staging / "rag" / cat / "corpus_chunks.jsonl", rag_records)
            if sft_records:
                cf.append_jsonl(staging / "finetune" / cat / "corpus_sft.jsonl", sft_records)
            row_db.commit()
            total_added += ds_added
        per_source.append({"dataset": ds, "category": cat, "added": ds_added, "shard": target_file, "next_offset": cur_info["row_offset"]})

    shutil.rmtree(tmp_cache, ignore_errors=True)
    return total_added, per_source


def run_bulk_harvest(staging_dir=None, rows_per_dataset=250, max_hf_datasets=12, ghsa_pages=3, category=None):
    staging = Path(staging_dir or os.environ.get("NOSEKNOWS_STAGING") or DEFAULT_STAGING).expanduser()
    staging.mkdir(parents=True, exist_ok=True)
    state_path = staging / "state" / "harvest_state.json"
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    row_db = RowDedupDB(staging / "state" / "harvest_dedup.sqlite")
    kev_added = _harvest_cisa_kev(staging, row_db, state) if (not category or category == "cyber_blue") else 0
    mitre_added = _harvest_mitre_attack_stix(staging, row_db, state) if (not category or category in ("cyber_red", "cyber_blue")) else 0
    atlas_added = _harvest_mitre_atlas(staging, row_db, state) if (not category or category in ("cyber_red", "cyber_blue")) else 0
    d3fend_added = _harvest_mitre_d3fend(staging, row_db, state) if (not category or category in ("cyber_blue", "cyber_purple")) else 0
    ghsa_added = _harvest_github_advisories(staging, row_db, state, max_pages=ghsa_pages) if (not category or category in ("cyber_yellow", "devsecops_coding")) else 0
    hf_added, hf_details = _harvest_hf_dataset_rows(
        staging, row_db, state, rows_per_dataset=rows_per_dataset, max_datasets_this_cycle=max_hf_datasets, category=category
    )

    total_rows = row_db.total_rows()
    by_cat = row_db.counts_by_category()
    row_db.close()

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "new_rows_this_run": kev_added + mitre_added + atlas_added + d3fend_added + ghsa_added + hf_added,
        "breakdown_this_run": {
            "cisa_kev": kev_added,
            "mitre_attack_stix": mitre_added,
            "mitre_atlas": atlas_added,
            "mitre_d3fend": d3fend_added,
            "github_security_advisories": ghsa_added,
            "huggingface_dataset_rows": hf_added,
        },
        "total_unique_harvested_rows": total_rows,
        "rows_by_category": by_cat,
        "hf_sources_sampled": hf_details,
    }
    state["last_summary"] = summary
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def repair_staged_corpus(staging_dir=None):
    """Atomically redact secrets/PII, dedup exact repeats, unpack keyed multiturn chat, and prune structural SFT slop."""
    staging = Path(staging_dir or os.environ.get("NOSEKNOWS_STAGING") or DEFAULT_STAGING).expanduser()
    stats = {
        "files_updated": 0,
        "sft_slop_removed": 0,
        "sft_multiturn_unpacked": 0,
        "exact_dups_removed": 0,
        "records_redacted": 0,
    }
    purge_sft_sources = {
        "hf-rows:hq-bench/coreb-code-reranker-train-test-dataset",
        "hf-rows:wnt3d/ultimate-offensive-red-team",
    }

    # 1. Repair finetune/*/*.jsonl
    for fp in sorted((staging / "finetune").glob("*/*.jsonl")) if (staging / "finetune").exists() else []:
        kept = []
        seen_hashes = set()
        changed = False
        try:
            with open(fp, "r", encoding="utf-8", errors="replace") as rf:
                for ln in rf:
                    s = ln.strip()
                    if not s:
                        changed = True
                        continue
                    try:
                        obj = json.loads(s)
                    except Exception:
                        changed = True
                        continue
                    src_lo = str(obj.get("source") or "").strip().lower()
                    if src_lo in purge_sft_sources:
                        stats["sft_slop_removed"] += 1
                        changed = True
                        continue
                    msgs = obj.get("messages")
                    if isinstance(msgs, list) and msgs:
                        # Unpack raw JSON keyed chat history in first user turn
                        if len(msgs) == 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                            unpacked = _parse_keyed_chat_history(msgs[0].get("content"))
                            if unpacked:
                                asst_c = cf.redact(str(msgs[1].get("content") or "").strip())
                                if asst_c:
                                    unpacked.append({"role": "assistant", "content": asst_c})
                                    obj["messages"] = unpacked
                                    msgs = unpacked
                                    stats["sft_multiturn_unpacked"] += 1
                                    changed = True
                        u_txt = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "user").strip()
                        a_txt = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant").strip()
                        if _is_raw_json_candidate_dump(a_txt) or (
                            SYNTHETIC_TEMPLATE_PROMPT_RE.search(u_txt) and a_txt.lstrip().startswith("{")
                        ):
                            stats["sft_slop_removed"] += 1
                            changed = True
                            continue
                        row_redacted = False
                        for m in msgs:
                            if isinstance(m, dict) and isinstance(m.get("content"), str):
                                red = cf.redact(m["content"])
                                if red != m["content"]:
                                    m["content"] = red
                                    row_redacted = True
                        if row_redacted:
                            stats["records_redacted"] += 1
                            changed = True
                        norm_key = hashlib.md5(
                            re.sub(r"\s+", " ", "\n".join(f"{m.get('role')}:{m.get('content','')}" for m in msgs if isinstance(m, dict)).strip().lower()).encode("utf-8", errors="ignore")
                        ).hexdigest()
                    else:
                        norm_key = hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()
                    if norm_key in seen_hashes:
                        stats["exact_dups_removed"] += 1
                        changed = True
                        continue
                    seen_hashes.add(norm_key)
                    kept.append(obj)
        except Exception:
            continue
        if changed:
            tmp = fp.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as wf:
                for r in kept:
                    wf.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, fp)
            stats["files_updated"] += 1

    # 2. Repair rag/*/*.jsonl and datasets/*/*.jsonl (redaction + intra-file exact dedup)
    for sub in ("rag", "datasets"):
        sub_dir = staging / sub
        if not sub_dir.exists():
            continue
        for fp in sorted(sub_dir.glob("*/*.jsonl")):
            kept = []
            seen_hashes = set()
            changed = False
            try:
                with open(fp, "r", encoding="utf-8", errors="replace") as rf:
                    for ln in rf:
                        s = ln.strip()
                        if not s:
                            changed = True
                            continue
                        try:
                            obj = json.loads(s)
                        except Exception:
                            changed = True
                            continue
                        txt = obj.get("text")
                        if isinstance(txt, str):
                            red = cf.redact(txt)
                            if red != txt:
                                obj["text"] = red
                                txt = red
                                stats["records_redacted"] += 1
                                changed = True
                            payload = re.sub(r"\s+", " ", _dedup_payload(txt).strip().lower())
                            norm_key = hashlib.md5(payload.encode("utf-8", errors="ignore")).hexdigest()
                            if norm_key in seen_hashes:
                                stats["exact_dups_removed"] += 1
                                changed = True
                                continue
                            seen_hashes.add(norm_key)
                        kept.append(obj)
            except Exception:
                continue
            if changed:
                tmp = fp.with_suffix(".jsonl.tmp")
                with open(tmp, "w", encoding="utf-8") as wf:
                    for r in kept:
                        wf.write(json.dumps(r, ensure_ascii=False) + "\n")
                os.replace(tmp, fp)
                stats["files_updated"] += 1

    return stats


def main():
    import argparse

    ap = argparse.ArgumentParser(description="High-volume verified dataset row & threat-intel corpus harvester.")
    ap.add_argument("--staging-dir")
    ap.add_argument("--category")
    ap.add_argument("--rows-per-dataset", type=int, default=250)
    ap.add_argument("--max-hf-datasets", type=int, default=12)
    ap.add_argument("--ghsa-pages", type=int, default=3)
    ap.add_argument("--repair-only", action="store_true", help="Only sanitize/dedup existing staged RAG/SFT/dataset JSONL files.")
    args = ap.parse_args()
    if args.repair_only:
        res = repair_staged_corpus(staging_dir=args.staging_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    res = run_bulk_harvest(
        staging_dir=args.staging_dir,
        rows_per_dataset=args.rows_per_dataset,
        max_hf_datasets=args.max_hf_datasets,
        ghsa_pages=args.ghsa_pages,
        category=args.category,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
