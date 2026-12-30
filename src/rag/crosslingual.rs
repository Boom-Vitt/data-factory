//! Pure-Rust Sub-Millisecond EN↔TH Concept Bridge & Offline-Safe Local Embedding Auto-Discovery.
//!
//! Maps bilingual English and Thai technical/engineering vocabulary into canonical
//! cross-lingual concept tags (`"xl:<concept>"`) without external models, C libraries,
//! or network dependencies, enabling zero-latency Thai↔English BM25, Hybrid RAG,
//! and explicit Second Brain memory retrieval while preserving strict abstention
//! against unrelated queries.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};
use unicode_normalization::UnicodeNormalization;

/// Prefix for canonical cross-lingual concept bridge tokens indexed in BM25 and recall.
pub const CONCEPT_TAG_PREFIX: &str = "xl:";

const MAX_CONCEPT_TAGS: usize = 64;
const MAX_EXPANDED_TERMS: usize = 48;
const MAX_INPUT_CHARS: usize = 32_768;
const MIN_PROBE_TIMEOUT_MS: u64 = 10;
const MAX_PROBE_TIMEOUT_MS: u64 = 2_000;
const IGNORABLE_ZW_CHARS: [char; 4] = ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'];

struct ConceptGroup {
    id: &'static str,
    en_terms: &'static [&'static str],
    th_terms: &'static [&'static str],
    th_excludes: &'static [&'static str],
}

/// Curated bilingual EN↔TH technical, engineering, AI, DevOps, and Second Brain
/// concept bridge lexicon (>= 130 bidirectional concept groups).
///
/// English triggers match whole normalized tokens or adjacent multi-word token
/// sequences (never arbitrary substrings). Thai triggers match substrings over
/// Unicode-NFC text with optional exclusion guards for short ambiguous roots.
const CONCEPT_LEXICON: &[ConceptGroup] = &[
    // --- Core Data, Storage & Memory ---
    ConceptGroup {
        id: "database",
        en_terms: &[
            "database",
            "databases",
            "db",
            "sql",
            "postgres",
            "postgresql",
            "mysql",
            "sqlite",
            "mariadb",
            "mongodb",
            "rdbms",
            "nosql",
        ],
        th_terms: &["ฐานข้อมูล", "ดาต้าเบส", "ระบบฐานข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "memory",
        en_terms: &[
            "memory",
            "memories",
            "ram",
            "heap",
            "second brain",
            "working memory",
            "episodic",
        ],
        th_terms: &["ความจำ", "หน่วยความจำ", "สมองที่สอง", "ความทรงจำ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cache",
        en_terms: &[
            "cache",
            "caches",
            "caching",
            "cached",
            "redis",
            "memcached",
            "kv cache",
            "cdn cache",
        ],
        th_terms: &["แคช", "หน่วยความจำแคช", "การแคช"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "storage",
        en_terms: &[
            "storage",
            "disk",
            "ssd",
            "nvme",
            "volume",
            "persistence",
            "persistent",
            "object storage",
        ],
        th_terms: &["พื้นที่จัดเก็บ", "ที่เก็บข้อมูล", "ดิสก์", "จัดเก็บข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "backup",
        en_terms: &[
            "backup",
            "backups",
            "restore",
            "recovery",
            "disaster recovery",
            "point in time",
        ],
        th_terms: &["สำรองข้อมูล", "แบ็กอัป", "กู้คืนข้อมูล", "การสำรองข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "snapshot",
        en_terms: &["snapshot", "snapshots", "checkpoint", "checkpoints"],
        th_terms: &["สแนปช็อต", "จุดบันทึก", "เช็กพอยต์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "schema",
        en_terms: &["schema", "schemas", "ddl", "table structure", "data model"],
        th_terms: &["สคีมา", "โครงสร้างตาราง", "โครงสร้างข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "migration",
        en_terms: &["migration", "migrations", "migrate", "migrated", "migrating"],
        th_terms: &["ย้ายข้อมูล", "ไมเกรชัน", "ย้ายระบบ", "โอนย้ายข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "index",
        en_terms: &[
            "index",
            "indexes",
            "indices",
            "indexing",
            "reindex",
            "inverted index",
            "btree",
        ],
        th_terms: &["ดัชนี", "ทำดัชนี", "อินเด็กซ์", "สร้างดัชนี"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "transaction",
        en_terms: &[
            "transaction",
            "transactions",
            "acid",
            "commit",
            "atomic",
            "wal",
        ],
        th_terms: &["ธุรกรรม", "ทรานแซกชัน", "การทำธุรกรรม"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "replication",
        en_terms: &["replication", "replica", "replicas", "failover", "read replica"],
        th_terms: &["จำลองข้อมูล", "เรพลิกา", "สำรองสลับระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "sharding",
        en_terms: &["shard", "shards", "sharding", "partition", "partitioning"],
        th_terms: &["ชาร์ดดิ้ง", "แบ่งพาร์ติชัน", "กระจายฐานข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "sync",
        en_terms: &["sync", "synchronize", "synchronization", "synced", "syncing"],
        th_terms: &["ซิงค์", "ซิงโครไนซ์", "ปรับข้อมูลให้ตรงกัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "archive",
        en_terms: &["archive", "archived", "archiving", "cold storage", "retention"],
        th_terms: &["เก็บถาวร", "อาร์ไคฟ์", "จัดเก็บระยะยาว"],
        th_excludes: &[],
    },
    // --- Security, Auth & Privacy ---
    ConceptGroup {
        id: "auth",
        en_terms: &[
            "auth",
            "authentication",
            "authenticate",
            "authorization",
            "authorize",
            "oauth",
            "oidc",
            "sso",
            "login",
            "signin",
            "sign in",
            "rbac",
        ],
        th_terms: &["ยืนยันตัวตน", "ล็อกอิน", "เข้าสู่ระบบ", "การยืนยันตัวตน", "พิสูจน์ตัวตน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "token",
        en_terms: &[
            "token",
            "tokens",
            "jwt",
            "bearer",
            "access token",
            "refresh token",
            "api token",
        ],
        th_terms: &["โทเคน", "โทเค็น", "รหัสโทเคน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "security",
        en_terms: &[
            "security",
            "secure",
            "vulnerability",
            "vulnerabilities",
            "cve",
            "exploit",
            "hardening",
            "zero trust",
        ],
        th_terms: &["ความปลอดภัย", "ช่องโหว่", "รักษาความปลอดภัย", "ซีเคียวริตี้"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "password",
        en_terms: &["password", "passwords", "passphrase", "credential", "credentials"],
        th_terms: &["รหัสผ่าน", "พาสเวิร์ด", "ข้อมูลรับรอง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "key",
        en_terms: &[
            "key",
            "keys",
            "api key",
            "secret key",
            "private key",
            "public key",
            "ssh key",
            "kms",
        ],
        th_terms: &["คีย์", "กุญแจ", "รหัสลับ", "คีย์ลับ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "encrypt",
        en_terms: &[
            "encrypt",
            "encrypted",
            "encryption",
            "decrypt",
            "decryption",
            "cipher",
            "aes",
            "rsa",
            "tls",
            "ssl",
        ],
        th_terms: &["เข้ารหัส", "ถอดรหัส", "การเข้ารหัส"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "hash",
        en_terms: &["hash", "hashing", "hashed", "sha256", "sha", "hmac", "digest"],
        th_terms: &["แฮช", "ค่าแฮช", "การแฮช"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "checksum",
        en_terms: &["checksum", "checksums", "crc", "integrity", "merkle"],
        th_terms: &["เช็กซัม", "ตรวจสอบความถูกต้องของข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "privacy",
        en_terms: &["privacy", "private", "pii", "gdpr", "pdpa", "redact", "redaction"],
        th_terms: &["ความเป็นส่วนตัว", "ข้อมูลส่วนบุคคล", "ปกปิดข้อมูลลับ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "secret",
        en_terms: &["secret", "secrets", "vault", "dotenv", "env secret"],
        th_terms: &["ความลับ", "คลังรหัสลับ", "ข้อมูลลับ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "permission",
        en_terms: &[
            "permission",
            "permissions",
            "acl",
            "access control",
            "privilege",
            "readonly",
            "read only",
        ],
        th_terms: &["สิทธิ์การเข้าถึง", "สิทธิ์ใช้งาน", "กำหนดสิทธิ์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "firewall",
        en_terms: &["firewall", "waf", "iptables", "ssrf", "cors", "csrf"],
        th_terms: &["ไฟร์วอลล์", "กำแพงไฟ", "ป้องกันการโจมตี"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "certificate",
        en_terms: &["certificate", "certificates", "cert", "x509", "https", "mtls"],
        th_terms: &["ใบรับรองความปลอดภัย", "ใบรับรองดิจิทัล", "เซอร์ติฟิเคต"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "audit",
        en_terms: &["audit", "auditing", "compliance", "governance", "audit trail"],
        th_terms: &["ตรวจสอบระบบ", "บันทึกการตรวจสอบ", "ธรรมาภิบาล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "sandbox",
        en_terms: &["sandbox", "sandboxed", "isolation", "isolated", "quarantine"],
        th_terms: &["แซนด์บ็อกซ์", "แยกสภาพแวดล้อม", "กักกัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "guest",
        en_terms: &["guest", "guests", "visitor", "external user", "scoped token"],
        th_terms: &["แขก", "ผู้เยี่ยมชม", "ผู้ใช้ภายนอก"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "scope",
        en_terms: &["scope", "scopes", "scoped", "namespace", "namespaces", "tenant"],
        th_terms: &["ขอบเขต", "เนมสเปซ", "ขอบเขตสิทธิ์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "leak",
        en_terms: &["leak", "leaks", "leaked", "leakage", "memory leak", "data leak"],
        th_terms: &["รั่วไหล", "ข้อมูลรั่ว", "หน่วยความจำรั่ว"],
        th_excludes: &[],
    },
    // --- Performance, Reliability & Debugging ---
    ConceptGroup {
        id: "latency",
        en_terms: &[
            "latency",
            "slow",
            "slowdown",
            "sluggish",
            "lag",
            "delay",
            "p95",
            "p99",
            "response time",
            "ttfb",
        ],
        th_terms: &["ความหน่วง", "หน่วง", "ช้า", "เวลาตอบสนอง", "ดีเลย์", "ล่าช้า"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "performance",
        en_terms: &[
            "performance",
            "fast",
            "faster",
            "speed",
            "speedup",
            "throughput",
            "optimize",
            "optimization",
            "qps",
            "rps",
        ],
        th_terms: &["ประสิทธิภาพ", "ความเร็ว", "เร็ว", "ปรับปรุงประสิทธิภาพ", "เพิ่มความเร็ว"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "bottleneck",
        en_terms: &["bottleneck", "bottlenecks", "congestion", "contention", "hotspot"],
        th_terms: &["คอขวด", "จุดคอขวด", "ติดคอขวด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "bug",
        en_terms: &[
            "bug",
            "bugs",
            "defect",
            "error",
            "errors",
            "fault",
            "glitch",
            "exception",
            "debug",
            "debugging",
        ],
        th_terms: &["บั๊ก", "ข้อผิดพลาด", "ดีบัก", "จุดบกพร่อง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "fix",
        en_terms: &["fix", "fixed", "fixes", "fixing", "hotfix", "patch", "resolve", "resolved"],
        th_terms: &["แก้ไข", "แก้บั๊ก", "แก้ปัญหา", "แก้โค้ด", "แพตช์", "แก้"],
        th_excludes: &["แก้ว"],
    },
    ConceptGroup {
        id: "crash",
        en_terms: &[
            "crash",
            "crashed",
            "crashes",
            "panic",
            "outage",
            "downtime",
            "segfault",
            "oom",
        ],
        th_terms: &["แครช", "ล่ม", "ระบบล่ม", "ค้าง", "หยุดทำงาน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "timeout",
        en_terms: &["timeout", "timeouts", "timed out", "deadline exceeded", "hang"],
        th_terms: &["หมดเวลา", "ไทม์เอาต์", "เกินเวลาเชื่อมต่อ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "retry",
        en_terms: &["retry", "retries", "retrying", "backoff", "exponential backoff", "jitter"],
        th_terms: &["ลองใหม่", "รีไทร", "ทำซ้ำเมื่อผิดพลาด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "stale",
        en_terms: &[
            "stale",
            "staleness",
            "outdated",
            "obsolete",
            "deprecated",
            "expired",
        ],
        th_terms: &["ล้าสมัย", "เก่า", "หมดอายุ", "ไม่เป็นปัจจุบัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "repair",
        en_terms: &["repair", "repaired", "repairing", "heal", "healing", "self heal", "remediate"],
        th_terms: &["ซ่อมแซม", "ซ่อม", "ฟื้นฟูระบบ", "ซ่อมข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "incident",
        en_terms: &["incident", "incidents", "postmortem", "root cause", "rca", "severity"],
        th_terms: &["เหตุขัดข้อง", "สาเหตุรากเหง้า", "สรุปเหตุการณ์ขัดข้อง", "อินซิเดนต์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "health",
        en_terms: &["health", "healthy", "healthcheck", "liveness", "readiness", "uptime", "sla"],
        th_terms: &["สุขภาพระบบ", "สุขภาพ", "ความพร้อมใช้งาน", "ตรวจสถานะระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "deadlock",
        en_terms: &["deadlock", "race condition", "livelock", "starvation", "mutex", "lock contention"],
        th_terms: &["เดดล็อก", "การแย่งทรัพยากร", "ติดล็อก"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "regression",
        en_terms: &["regression", "regressions", "degradation", "degraded"],
        th_terms: &["ถดถอย", "อาการถดถอย", "ประสิทธิภาพตก"],
        th_excludes: &[],
    },
    // --- DevOps, Infrastructure & Networking ---
    ConceptGroup {
        id: "deploy",
        en_terms: &[
            "deploy",
            "deployed",
            "deploying",
            "deployment",
            "deployments",
            "rollout",
            "production",
            "staging",
        ],
        th_terms: &["ดีพลอย", "ขึ้นระบบ", "นำขึ้นใช้งานจริง", "ติดตั้งขึ้นเซิร์ฟเวอร์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "rollback",
        en_terms: &["rollback", "rollbacks", "revert", "reverted", "undo release"],
        th_terms: &["ย้อนกลับ", "โรลแบ็ก", "ถอยเวอร์ชัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "release",
        en_terms: &["release", "releases", "released", "publish", "published", "changelog"],
        th_terms: &["รีลีส", "ปล่อยเวอร์ชัน", "ออกเวอร์ชันใหม่", "เผยแพร่เวอร์ชัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "upgrade",
        en_terms: &["upgrade", "upgraded", "upgrading", "update", "updated", "bump"],
        th_terms: &["อัปเกรด", "อัปเดต", "ปรับรุ่น"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "version",
        en_terms: &["version", "versions", "versioning", "semver", "v0", "v1", "v2"],
        th_terms: &["เวอร์ชัน", "รุ่นซอฟต์แวร์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "branch",
        en_terms: &["branch", "branches", "git branch", "worktree", "checkout"],
        th_terms: &["แบรนช์", "กิ่งโค้ด", "สาขาโค้ด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "merge",
        en_terms: &["merge", "merged", "merging", "rebase", "pull request", "pr"],
        th_terms: &["เมิร์จ", "รวมโค้ด", "รวมแบรนช์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "server",
        en_terms: &["server", "servers", "backend", "daemon", "host", "instance", "serving"],
        th_terms: &["เซิร์ฟเวอร์", "เครื่องแม่ข่าย", "แบ็กเอนด์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "port",
        en_terms: &["port", "ports", "socket", "bind", "listen", "tcp", "udp"],
        th_terms: &["พอร์ต", "หมายเลขพอร์ต", "ซ็อกเก็ต"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "config",
        en_terms: &[
            "config",
            "configs",
            "configuration",
            "configure",
            "settings",
            "toml",
            "yaml",
            "env",
            "flag",
            "flags",
        ],
        th_terms: &["ตั้งค่า", "คอนฟิก", "การตั้งค่า", "ไฟล์ตั้งค่า"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "test",
        en_terms: &[
            "test",
            "tests",
            "testing",
            "unit test",
            "integration test",
            "e2e",
            "qa",
            "assert",
            "coverage",
        ],
        th_terms: &["ทดสอบ", "เทส", "การทดสอบ", "ชุดทดสอบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "build",
        en_terms: &[
            "build",
            "builds",
            "building",
            "compile",
            "compiler",
            "cargo",
            "ci",
            "cd",
            "pipeline",
        ],
        th_terms: &["บิลด์", "คอมไพล์", "สร้างไฟล์ติดตั้ง", "ไปป์ไลน์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "queue",
        en_terms: &["queue", "queues", "broker", "kafka", "rabbitmq", "sqs", "pubsub", "backlog"],
        th_terms: &["คิว", "คิวงาน", "ระบบคิว"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "worker",
        en_terms: &["worker", "workers", "background job", "job runner", "thread pool", "async"],
        th_terms: &["เวิร์กเกอร์", "ตัวประมวลผลงาน", "งานเบื้องหลัง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "proxy",
        en_terms: &["proxy", "proxies", "reverse proxy", "nginx", "envoy", "gateway"],
        th_terms: &["พร็อกซี", "เกตเวย์", "ตัวกลางเชื่อมต่อ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "route",
        en_terms: &["route", "routes", "router", "routing", "endpoint", "endpoints", "api", "rest", "http"],
        th_terms: &["เส้นทาง", "เราน์เตอร์", "เอ็นด์พอยต์", "เอพีไอ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cloud",
        en_terms: &["cloud", "aws", "gcp", "azure", "cloudflare", "serverless", "saas"],
        th_terms: &["คลาวด์", "ระบบคลาวด์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "local",
        en_terms: &["local", "localhost", "offline", "on prem", "on-premise", "edge", "self hosted"],
        th_terms: &["โลคอล", "ในเครื่อง", "ออฟไลน์", "รันในเครื่อง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "network",
        en_terms: &["network", "networking", "dns", "vpc", "subnet", "bandwidth", "ip", "cdn"],
        th_terms: &["เครือข่าย", "เน็ตเวิร์ก", "ระบบเครือข่าย"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "webhook",
        en_terms: &["webhook", "webhooks", "callback", "event hook"],
        th_terms: &["เว็บฮุก", "คอลแบ็ก"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "streaming",
        en_terms: &["stream", "streams", "streaming", "sse", "websocket", "websockets", "realtime"],
        th_terms: &["สตรีมมิง", "สตรีม", "เรียลไทม์", "ถ่ายทอดข้อมูลสด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "container",
        en_terms: &["container", "containers", "docker", "dockerfile", "podman", "image"],
        th_terms: &["คอนเทนเนอร์", "ด็อกเกอร์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "kubernetes",
        en_terms: &["kubernetes", "k8s", "helm", "pod", "pods", "cluster", "clusters"],
        th_terms: &["คูเบอร์เนติส", "คลัสเตอร์", "พอด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "load_balancer",
        en_terms: &["load balancer", "load balancing", "autoscaling", "scale", "scaling", "horizontal scaling"],
        th_terms: &["โหลดบาลานเซอร์", "กระจายโหลด", "ขยายระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "rate_limit",
        en_terms: &["rate limit", "rate limiting", "throttle", "throttling", "quota", "quotas"],
        th_terms: &["จำกัดอัตราเรียกใช้", "เรตลิมิต", "โควตา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cron",
        en_terms: &["cron", "cronjob", "daemon", "periodic", "heartbeat", "timer"],
        th_terms: &["ครอน", "งานตั้งเวลา", "รันอัตโนมัติตามเวลา"],
        th_excludes: &[],
    },
    // --- Observability ---
    ConceptGroup {
        id: "alert",
        en_terms: &["alert", "alerts", "alerting", "alarm", "pager", "notification", "notify"],
        th_terms: &["แจ้งเตือน", "การแจ้งเตือน", "เตือนภัยระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "monitor",
        en_terms: &[
            "monitor",
            "monitors",
            "monitoring",
            "observability",
            "watch",
            "watcher",
            "prometheus",
            "grafana",
        ],
        th_terms: &["มอนิเตอร์", "เฝ้าระวัง", "ติดตามสถานะ", "สังเกตการณ์ระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "log",
        en_terms: &["log", "logs", "logging", "logger", "stderr", "stdout", "syslog", "jsonl"],
        th_terms: &["ล็อก", "ไฟล์ล็อก", "บันทึกเหตุการณ์", "ล็อกระบบ"],
        th_excludes: &["ล็อกอิน", "ล็อกเอาต์", "ปลดล็อก", "เดดล็อก", "ติดล็อก"],
    },
    ConceptGroup {
        id: "metric",
        en_terms: &["metric", "metrics", "telemetry", "kpi", "counter", "histogram", "gauge"],
        th_terms: &["เมทริก", "ตัวชี้วัด", "สถิติระบบ", "ค่าชี้วัด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "trace",
        en_terms: &["trace", "traces", "tracing", "span", "spans", "opentelemetry", "profiler", "profiling"],
        th_terms: &["เทรซ", "แกะรอยการทำงาน", "โปรไฟล์ลิง"],
        th_excludes: &[],
    },
    // --- AI, LLM, RAG & Knowledge Graph ---
    ConceptGroup {
        id: "vector",
        en_terms: &["vector", "vectors", "cosine", "dense", "ann", "hnsw", "faiss", "qdrant"],
        th_terms: &["เวกเตอร์", "ฐานข้อมูลเวกเตอร์", "ค้นหาเวกเตอร์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "embedding",
        en_terms: &["embedding", "embeddings", "embed", "encoder", "bge", "nomic"],
        th_terms: &["เอ็มเบดดิง", "ฝังเวกเตอร์", "แปลงข้อความเป็นเวกเตอร์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "search",
        en_terms: &[
            "search",
            "searching",
            "query",
            "queries",
            "retrieve",
            "retrieval",
            "recall",
            "rag",
            "bm25",
            "lookup",
        ],
        th_terms: &["ค้นหา", "สืบค้น", "ระบบค้นหา", "เรียกคืนข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "graph",
        en_terms: &[
            "graph",
            "graphs",
            "graphrag",
            "knowledge graph",
            "entity",
            "entities",
            "edge",
            "edges",
            "node",
            "nodes",
            "ppr",
        ],
        th_terms: &["กราฟ", "กราฟความรู้", "ความสัมพันธ์ข้อมูล", "โหนด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "model",
        en_terms: &[
            "model",
            "models",
            "llm",
            "ai",
            "neural",
            "transformer",
            "claude",
            "gemini",
            "gpt",
            "ollama",
            "vllm",
            "mlx",
        ],
        th_terms: &["โมเดล", "ปัญญาประดิษฐ์", "เอไอ", "โมเดลภาษา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "prompt",
        en_terms: &["prompt", "prompts", "prompting", "system prompt", "instruction", "instructions"],
        th_terms: &["พรอมต์", "คำสั่งพรอมต์", "ชุดคำสั่งเอไอ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "context",
        en_terms: &["context", "contexts", "context window", "context packing", "context rot"],
        th_terms: &["บริบท", "หน้าต่างบริบท", "ข้อมูลบริบท"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "session",
        en_terms: &["session", "sessions", "conversation", "conversations", "thread"],
        th_terms: &["เซสชัน", "วาระการใช้งาน", "รอบสนทนา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "summary",
        en_terms: &["summary", "summarize", "summarization", "briefing", "digest", "recap"],
        th_terms: &["สรุป", "สรุปผล", "บทสรุป", "ย่อความ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "transcript",
        en_terms: &["transcript", "transcripts", "dialogue", "dialog", "chat log", "asr"],
        th_terms: &["บทสนทนา", "ถอดเสียง", "บันทึกการสนทนา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "agent",
        en_terms: &["agent", "agents", "agentic", "subagent", "copilot", "assistant", "mcp"],
        th_terms: &["เอเจนต์", "ผู้ช่วยเอไอ", "ตัวแทนอัตโนมัติ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "workflow",
        en_terms: &["workflow", "workflows", "automation", "automate", "orchestration", "orchestrator"],
        th_terms: &["เวิร์กโฟลว์", "อัตโนมัติ", "กระบวนการทำงาน", "ขั้นตอนอัตโนมัติ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "dataset",
        en_terms: &["dataset", "datasets", "corpus", "corpora", "jsonl", "training data"],
        th_terms: &["ชุดข้อมูล", "คลังข้อมูล", "ดาต้าเซ็ต"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "training",
        en_terms: &[
            "train",
            "training",
            "finetune",
            "fine tune",
            "finetuning",
            "fine tuning",
            "lora",
            "qlora",
            "rlhf",
            "dpo",
        ],
        th_terms: &["การเทรน", "เทรนโมเดล", "ฝึกสอนโมเดล", "ไฟน์จูน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "inference",
        en_terms: &["inference", "quantize", "quantization", "gguf", "fp16", "int4", "batching"],
        th_terms: &["อินเฟอเรนซ์", "การทำนายผล", "รันโมเดล", "ควอนไทซ์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "gpu",
        en_terms: &["gpu", "gpus", "cuda", "vram", "tpu", "metal", "tensor"],
        th_terms: &["การ์ดจอ", "จีพียู", "หน่วยความจำการ์ดจอ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cpu",
        en_terms: &["cpu", "cpus", "processor", "core", "cores", "simd", "avx"],
        th_terms: &["ซีพียู", "หน่วยประมวลผลกลาง", "แกนประมวลผล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "citation",
        en_terms: &["citation", "citations", "cite", "quote", "quotes", "grounding", "grounded", "verify"],
        th_terms: &["อ้างอิง", "แหล่งอ้างอิง", "หลักฐานอ้างอิง", "ยืนยันแหล่งที่มา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "hallucination",
        en_terms: &["hallucination", "hallucinate", "abstain", "abstention", "fabrication"],
        th_terms: &["อาการหลอน", "ข้อมูลแต่งขึ้น", "งดตอบเมื่อหลักฐานไม่พอ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "rerank",
        en_terms: &["rerank", "reranker", "reranking", "maxsim", "rrf", "mmr", "ranking"],
        th_terms: &["จัดอันดับใหม่", "รีแรงก์", "จัดลำดับผลลัพธ์"],
        th_excludes: &[],
    },
    // --- Research, Algorithms, Validation & Memory Lifecycle ---
    ConceptGroup {
        id: "algorithm",
        en_terms: &["algorithm", "algorithms", "algorithmic", "heuristic", "heuristics", "complexity"],
        th_terms: &["อัลกอริทึม", "ขั้นตอนวิธี"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "benchmark",
        en_terms: &[
            "benchmark",
            "benchmarks",
            "benchmarking",
            "eval",
            "evaluation",
            "evaluate",
            "accuracy",
            "precision",
            "f1",
            "ndcg",
        ],
        th_terms: &["เบนช์มาร์ก", "วัดผล", "ประเมินผล", "ความแม่นยำ", "ผลทดสอบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "hypothesis",
        en_terms: &["hypothesis", "hypotheses", "theory", "conjecture", "experiment", "proposal"],
        th_terms: &["สมมติฐาน", "แนวคิดทดลอง", "การทดลอง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "falsified",
        en_terms: &[
            "falsified",
            "falsify",
            "disproven",
            "refuted",
            "dead end",
            "rejected",
            "invalidated",
        ],
        th_terms: &["ถูกหักล้าง", "พิสูจน์แล้วว่าผิด", "ผิดพลาด", "ทางตัน", "ล้มเหลว"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "proven",
        en_terms: &["proven", "proved", "verified", "validated", "confirmed", "accepted"],
        th_terms: &["พิสูจน์แล้ว", "ยืนยันแล้ว", "ผ่านการพิสูจน์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "duplicate",
        en_terms: &["duplicate", "duplicates", "dedup", "deduplicate", "deduplication", "redundant"],
        th_terms: &["ซ้ำซ้อน", "ข้อมูลซ้ำ", "ซ้ำ", "ตัดข้อมูลซ้ำ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "contradiction",
        en_terms: &[
            "contradiction",
            "contradictions",
            "contradict",
            "conflict",
            "conflicts",
            "inconsistent",
        ],
        th_terms: &["ขัดแย้ง", "ความขัดแย้ง", "ข้อมูลขัดกัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "prune",
        en_terms: &[
            "prune",
            "pruning",
            "forget",
            "delete",
            "deletion",
            "purge",
            "evict",
            "cleanup",
            "gc",
        ],
        th_terms: &["ลบออก", "ตัดทิ้ง", "ล้างข้อมูล", "ลืมความจำ", "เก็บกวาดข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "consolidate",
        en_terms: &["consolidate", "consolidation", "compact", "compaction", "distill", "distillation"],
        th_terms: &["รวมความจำ", "ย่อยความจำ", "บีบอัดความจำ", "กลั่นกรองความรู้"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "lineage",
        en_terms: &["lineage", "provenance", "derived", "ancestor", "supersede", "superseded"],
        th_terms: &["สายวิวัฒนาการ", "ที่มาข้อมูล", "แทนที่ข้อมูลเดิม"],
        th_excludes: &[],
    },
    // --- Architecture, Code, Skills & Governance ---
    ConceptGroup {
        id: "architecture",
        en_terms: &[
            "architecture",
            "architectural",
            "design",
            "system design",
            "microservice",
            "monolith",
            "topology",
        ],
        th_terms: &["สถาปัตยกรรม", "โครงสร้างระบบ", "ออกแบบระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "refactor",
        en_terms: &["refactor", "refactored", "refactoring", "restructure", "cleanup code", "tech debt"],
        th_terms: &["รีแฟกเตอร์", "ปรับโครงสร้างโค้ด", "หนี้ทางเทคนิค"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "skill",
        en_terms: &["skill", "skills", "playbook", "runbook", "sop", "procedure", "procedural"],
        th_terms: &["ทักษะ", "สกิล", "คู่มือปฏิบัติงาน", "ขั้นตอนปฏิบัติ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "rule",
        en_terms: &["rule", "rules", "standing rule", "guardrail", "constraint", "invariant"],
        th_terms: &["กฎ", "กติกา", "ข้อกำหนดหลัก", "กฎเหล็ก"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "policy",
        en_terms: &["policy", "policies", "guideline", "guidelines", "standard", "standards"],
        th_terms: &["นโยบาย", "แนวทางปฏิบัติ", "มาตรฐาน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "decision",
        en_terms: &["decision", "decisions", "adr", "tradeoff", "tradeoffs", "rationale"],
        th_terms: &["ตัดสินใจ", "การตัดสินใจ", "ข้อสรุปเชิงสถาปัตยกรรม"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "strategy",
        en_terms: &["strategy", "strategies", "strategic", "approach", "plan", "planning", "blueprint"],
        th_terms: &["กลยุทธ์", "ยุทธศาสตร์", "แผนงาน", "แนวทาง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "roadmap",
        en_terms: &["roadmap", "milestone", "milestones", "sprint", "backlog", "epic"],
        th_terms: &["โรดแมป", "แผนระยะยาว", "หมุดหมาย", "สปรินต์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "document",
        en_terms: &["document", "documents", "doc", "docs", "documentation", "markdown", "readme", "wiki", "note", "notes"],
        th_terms: &["เอกสาร", "คู่มือ", "บันทึกย่อ", "โน้ต"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "code",
        en_terms: &["code", "codebase", "source code", "function", "module", "struct", "trait", "class"],
        th_terms: &["โค้ด", "ซอร์สโค้ด", "ฟังก์ชัน", "โมดูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "dependency",
        en_terms: &["dependency", "dependencies", "package", "crate", "library", "sdk", "plugin", "plugins"],
        th_terms: &["ไลบรารี", "แพ็กเกจ", "ปลั๊กอิน", "ส่วนเสริม"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cli",
        en_terms: &["cli", "command", "commands", "terminal", "shell", "bash", "script"],
        th_terms: &["คำสั่ง", "เทอร์มินัล", "สคริปต์", "บรรทัดคำสั่ง"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "ui",
        en_terms: &["ui", "ux", "frontend", "dashboard", "interface", "widget", "component", "chart"],
        th_terms: &["หน้าจอ", "แดชบอร์ด", "อินเทอร์เฟซ", "ส่วนติดต่อผู้ใช้", "กราฟแสดงผล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "parser",
        en_terms: &["parser", "parse", "parsing", "lexer", "tokenizer", "serialize", "deserialize", "json"],
        th_terms: &["พาร์เซอร์", "แยกคำ", "แปลงรูปแบบข้อมูล"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "compression",
        en_terms: &["compress", "compression", "gzip", "zstd", "lz4", "brotli", "zip"],
        th_terms: &["บีบอัดข้อมูล", "การบีบอัด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "filter",
        en_terms: &["filter", "filters", "filtering", "sort", "sorting", "pagination", "facet"],
        th_terms: &["ตัวกรอง", "กรองข้อมูล", "เรียงลำดับ", "แบ่งหน้า"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "export",
        en_terms: &["export", "exported", "import", "imported", "bundle", "transfer"],
        th_terms: &["ส่งออกข้อมูล", "นำเข้าข้อมูล", "ถ่ายโอนข้อมูล"],
        th_excludes: &[],
    },
    // --- Time, Finance, Business & Operations ---
    ConceptGroup {
        id: "timeline",
        en_terms: &["timeline", "chronology", "history", "historical", "temporal", "time travel", "as of"],
        th_terms: &["ไทม์ไลน์", "ลำดับเวลา", "ประวัติย้อนหลัง", "ย้อนเวลา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "schedule",
        en_terms: &["schedule", "scheduled", "calendar", "appointment", "meeting", "reminder"],
        th_terms: &["ตารางเวลา", "ปฏิทิน", "นัดหมาย", "การประชุม"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "deadline",
        en_terms: &["deadline", "deadlines", "due date", "eta", "delivery date", "cutoff"],
        th_terms: &["เดดไลน์", "กำหนดส่ง", "เส้นตาย", "วันครบกำหนด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "budget",
        en_terms: &["budget", "budgets", "budgeting", "allocation", "token budget"],
        th_terms: &["งบประมาณ", "จัดสรรงบ", "งบโทเคน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "cost",
        en_terms: &["cost", "costs", "expense", "expenses", "spend", "spending", "billing", "invoice"],
        th_terms: &["ค่าใช้จ่าย", "ต้นทุน", "บิลค่าบริการ", "ใบแจ้งหนี้"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "price",
        en_terms: &["price", "prices", "pricing", "tariff", "fee", "subscription", "tier"],
        th_terms: &["ราคา", "ค่าธรรมเนียม", "ค่าบริการ", "แพ็กเกจราคา"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "payment",
        en_terms: &["payment", "payments", "checkout", "stripe", "refund", "payout", "wallet"],
        th_terms: &["การชำระเงิน", "จ่ายเงิน", "คืนเงิน", "ระบบชำระเงิน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "revenue",
        en_terms: &["revenue", "profit", "margin", "sales", "mrr", "arr", "roi"],
        th_terms: &["รายได้", "กำไร", "ยอดขาย", "ผลตอบแทน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "contract",
        en_terms: &["contract", "contracts", "agreement", "license", "licensing", "legal", "terms"],
        th_terms: &["สัญญา", "ข้อตกลง", "ใบอนุญาต", "ลิขสิทธิ์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "customer",
        en_terms: &["customer", "customers", "client", "clients", "user", "users", "onboarding"],
        th_terms: &["ลูกค้า", "ผู้ใช้งาน", "ผู้ใช้ระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "team",
        en_terms: &["team", "teams", "engineer", "engineers", "developer", "developers", "owner", "oncall"],
        th_terms: &["ทีมงาน", "วิศวกร", "นักพัฒนา", "ผู้รับผิดชอบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "project",
        en_terms: &["project", "projects", "workspace", "repository", "repo", "monorepo"],
        th_terms: &["โปรเจกต์", "โครงการ", "คลังโค้ด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "task",
        en_terms: &["task", "tasks", "todo", "ticket", "issue", "issues", "priority"],
        th_terms: &["งานที่ต้องทำ", "ทาสก์", "ลำดับความสำคัญ", "ตั๋วงาน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "email",
        en_terms: &["email", "emails", "smtp", "inbox", "newsletter", "mail"],
        th_terms: &["อีเมล", "จดหมายอิเล็กทรอนิกส์", "กล่องจดหมาย"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "analytics",
        en_terms: &["analytics", "report", "reports", "reporting", "insight", "insights", "statistics"],
        th_terms: &["วิเคราะห์ข้อมูล", "รายงานผล", "ข้อมูลเชิงลึก", "สถิติ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "knowledge",
        en_terms: &["knowledge", "wisdom", "learning", "ontology", "taxonomy", "concept", "concepts"],
        th_terms: &["ความรู้", "องค์ความรู้", "การเรียนรู้", "แนวคิด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "language",
        en_terms: &["bilingual", "multilingual", "crosslingual", "translation", "translate", "thai", "english"],
        th_terms: &["สองภาษา", "หลายภาษา", "ข้ามภาษา", "แปลภาษา", "ภาษาไทย", "ภาษาอังกฤษ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "hardware",
        en_terms: &["hardware", "server rack", "motherboard", "cooling", "power", "battery", "device"],
        th_terms: &["ฮาร์ดแวร์", "อุปกรณ์", "เครื่องคอมพิวเตอร์", "แบตเตอรี่"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "software",
        en_terms: &["software", "application", "app", "service", "services", "platform", "firmware"],
        th_terms: &["ซอฟต์แวร์", "แอปพลิเคชัน", "แพลตฟอร์ม", "บริการระบบ"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "connection_pool",
        en_terms: &["connection pool", "pgbouncer", "pool size", "keepalive", "idle connection"],
        th_terms: &["พูลการเชื่อมต่อ", "จำนวนการเชื่อมต่อพร้อมกัน"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "diff",
        en_terms: &["diff", "diffs", "compare", "comparison", "changelog"],
        th_terms: &["เปรียบเทียบความต่าง", "ส่วนต่าง", "ดิฟฟ์"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "quality",
        en_terms: &["quality", "lint", "clippy", "format", "review", "code review"],
        th_terms: &["คุณภาพโค้ด", "ตรวจโค้ด", "รีวิวโค้ด"],
        th_excludes: &[],
    },
    ConceptGroup {
        id: "error_handling",
        en_terms: &["fallback", "circuit breaker", "graceful degradation", "fail closed", "resilience"],
        th_terms: &["แผนสำรองระบบ", "ตัดวงจรเมื่อขัดข้อง", "ความทนทานของระบบ"],
        th_excludes: &[],
    },
];

/// Returns the number of curated bidirectional EN↔TH concept groups in the lexicon.
pub fn concept_lexicon_count() -> usize {
    CONCEPT_LEXICON.len()
}

/// Returns `true` when `text` contains at least one Thai script character (`U+0E00..=U+0E7F`).
#[inline]
pub fn has_thai_script(text: &str) -> bool {
    text.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

fn normalize_input(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let bounded: String = trimmed
        .chars()
        .filter(|ch| !IGNORABLE_ZW_CHARS.contains(ch))
        .take(MAX_INPUT_CHARS)
        .collect();
    bounded.nfc().collect::<String>().to_lowercase()
}

fn extract_ascii_tokens(raw_text: &str) -> (HashSet<String>, Vec<String>) {
    let mut set = HashSet::new();
    let mut seq = Vec::new();
    let mut current = String::new();

    for ch in raw_text.chars().take(MAX_INPUT_CHARS) {
        if ch.is_ascii_alphanumeric() {
            current.push(ch);
        } else if !current.is_empty() {
            push_en_token_and_subparts(&current, &mut set, &mut seq);
            current.clear();
        }
    }
    if !current.is_empty() {
        push_en_token_and_subparts(&current, &mut set, &mut seq);
    }

    (set, seq)
}

fn push_en_token_and_subparts(raw_tok: &str, set: &mut HashSet<String>, seq: &mut Vec<String>) {
    let lower = raw_tok.to_ascii_lowercase();
    if lower.is_empty() {
        return;
    }
    set.insert(lower.clone());
    seq.push(lower);

    // Split camelCase / PascalCase into sub-tokens (e.g. `databaseLatency` -> `database`, `latency`)
    let bytes = raw_tok.as_bytes();
    if bytes.len() >= 4
        && bytes.iter().any(u8::is_ascii_uppercase)
        && bytes.iter().any(u8::is_ascii_lowercase)
    {
        let mut start = 0usize;
        for i in 1..bytes.len() {
            let prev = bytes[i - 1];
            let curr = bytes[i];
            let next_is_lower = bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase);
            let boundary = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
                || (prev.is_ascii_uppercase() && curr.is_ascii_uppercase() && next_is_lower);
            if boundary && i > start {
                let part = raw_tok[start..i].to_ascii_lowercase();
                if part.len() >= 2 {
                    set.insert(part);
                }
                start = i;
            }
        }
        if start > 0 && start < bytes.len() {
            let part = raw_tok[start..].to_ascii_lowercase();
            if part.len() >= 2 {
                set.insert(part);
            }
        }
    }
}

fn matches_en_phrase(phrase: &str, token_set: &HashSet<String>, token_seq: &[String]) -> bool {
    if !phrase.contains(' ') {
        return token_set.contains(phrase);
    }
    let parts: Vec<&str> = phrase.split_whitespace().collect();
    if parts.is_empty() || token_seq.len() < parts.len() {
        return false;
    }
    token_seq
        .windows(parts.len())
        .any(|win| win.iter().zip(parts.iter()).all(|(a, b)| a.as_str() == *b))
}

fn contains_thai_trigger_excluding(haystack: &str, needle: &str, excludes: &[&str]) -> bool {
    if excludes.is_empty() {
        return haystack.contains(needle);
    }
    for (byte_idx, _) in haystack.match_indices(needle) {
        let needle_end = byte_idx + needle.len();
        let covered_by_exclude = excludes.iter().any(|ex| {
            haystack.match_indices(ex).any(|(ex_start, _)| {
                let ex_end = ex_start + ex.len();
                ex_start <= byte_idx && needle_end <= ex_end
            })
        });
        if !covered_by_exclude {
            return true;
        }
    }
    false
}

fn matched_concept_groups(text: &str) -> Vec<&'static ConceptGroup> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let norm = normalize_input(text);
    if norm.is_empty() {
        return Vec::new();
    }
    let has_thai = has_thai_script(&norm);
    let (en_set, en_seq) = extract_ascii_tokens(text);
    let has_en = !en_set.is_empty();

    let mut matched = Vec::new();
    for group in CONCEPT_LEXICON {
        let en_hit = has_en
            && group
                .en_terms
                .iter()
                .any(|term| matches_en_phrase(term, &en_set, &en_seq));
        let th_hit = !en_hit
            && has_thai
            && group
                .th_terms
                .iter()
                .any(|term| contains_thai_trigger_excluding(&norm, term, group.th_excludes));

        if en_hit || th_hit {
            matched.push(group);
            if matched.len() >= MAX_CONCEPT_TAGS {
                break;
            }
        }
    }
    matched
}

/// Extracts deterministic, sorted, deduplicated canonical cross-lingual concept IDs
/// (e.g. `"xl:database"`, `"xl:latency"`, `"xl:auth"`) detected in `text` via both
/// English whole-token/phrase matching and Thai substring matching.
///
/// Returns an empty vector when no domain concepts are present (zero noise on
/// unrelated strings).
pub fn extract_crosslingual_concept_tags(text: &str) -> Vec<String> {
    let mut tags: Vec<String> = matched_concept_groups(text)
        .into_iter()
        .map(|g| format!("{CONCEPT_TAG_PREFIX}{}", g.id))
        .collect();
    tags.sort();
    tags.dedup();
    tags
}

/// Returns canonical cross-lingual concept tags plus bounded EN+TH companion terms
/// for query expansion. Deterministic and returns empty for unrelated strings.
pub fn expand_bilingual_query_terms(query: &str) -> Vec<String> {
    let groups = matched_concept_groups(query);
    if groups.is_empty() {
        return Vec::new();
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();

    for group in &groups {
        let tag = format!("{CONCEPT_TAG_PREFIX}{}", group.id);
        if seen.insert(tag.clone()) {
            out.push(tag);
            if out.len() >= MAX_EXPANDED_TERMS {
                return out;
            }
        }
    }

    for group in &groups {
        for &en in group.en_terms.iter().take(2) {
            let term = en.to_string();
            if seen.insert(term.clone()) {
                out.push(term);
                if out.len() >= MAX_EXPANDED_TERMS {
                    return out;
                }
            }
        }
        for &th in group.th_terms.iter().take(2) {
            let term = th.to_string();
            if seen.insert(term.clone()) {
                out.push(term);
                if out.len() >= MAX_EXPANDED_TERMS {
                    return out;
                }
            }
        }
    }

    out
}

/// Computes a bounded cross-lingual concept overlap score in `0.0..=1.0` between
/// `query` and `doc` based strictly on matched canonical concept tags.
///
/// Returns `0.0` when either side has no recognized concepts or when no concepts
/// overlap, preventing false positives on unanswerable queries.
pub fn crosslingual_overlap_score(query: &str, doc: &str) -> f64 {
    let q_tags: HashSet<String> = extract_crosslingual_concept_tags(query)
        .into_iter()
        .collect();
    if q_tags.is_empty() {
        return 0.0;
    }
    let d_tags: HashSet<String> = extract_crosslingual_concept_tags(doc).into_iter().collect();
    if d_tags.is_empty() {
        return 0.0;
    }
    let shared = q_tags.iter().filter(|t| d_tags.contains(*t)).count();
    if shared == 0 {
        return 0.0;
    }
    let query_coverage = shared as f64 / q_tags.len() as f64;
    let union = q_tags.len() + d_tags.len() - shared;
    let jaccard = if union == 0 {
        0.0
    } else {
        shared as f64 / union as f64
    };
    (0.75 * query_coverage + 0.25 * jaccard).clamp(0.0, 1.0)
}

/// Descriptor for an auto-discovered local OpenAI-compatible embedding provider
/// probed strictly on loopback (`127.0.0.1`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LocalEmbeddingProvider {
    pub name: String,
    pub base_url: String,
    pub model_hint: String,
    pub available: bool,
    pub latency_ms: Option<u64>,
}

struct ProviderProbeSpec {
    name: &'static str,
    port: u16,
    base_url: &'static str,
    model_hint: &'static str,
}

const LOCAL_PROVIDER_SPECS: &[ProviderProbeSpec] = &[
    ProviderProbeSpec {
        name: "ollama",
        port: 11434,
        base_url: "http://127.0.0.1:11434/v1",
        model_hint: "bge-m3",
    },
    ProviderProbeSpec {
        name: "lm_studio_mlx",
        port: 1234,
        base_url: "http://127.0.0.1:1234/v1",
        model_hint: "text-embedding-bge-m3",
    },
    ProviderProbeSpec {
        name: "vllm_openai_compat",
        port: 8000,
        base_url: "http://127.0.0.1:8000/v1",
        model_hint: "BAAI/bge-m3",
    },
];

/// Probes standard local embedding runtimes strictly on `127.0.0.1` using pure
/// `std::net::TcpStream::connect_timeout` (zero external crates, offline-safe,
/// no API keys required, zero panics).
pub fn detect_local_embedding_providers(timeout_ms: u64) -> Vec<LocalEmbeddingProvider> {
    let clamped_ms = timeout_ms.clamp(MIN_PROBE_TIMEOUT_MS, MAX_PROBE_TIMEOUT_MS);
    let timeout = Duration::from_millis(clamped_ms);
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);

    LOCAL_PROVIDER_SPECS
        .iter()
        .map(|spec| {
            let addr = SocketAddr::new(loopback, spec.port);
            let started = Instant::now();
            match TcpStream::connect_timeout(&addr, timeout) {
                Ok(stream) => {
                    let elapsed = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    drop(stream);
                    LocalEmbeddingProvider {
                        name: spec.name.to_string(),
                        base_url: spec.base_url.to_string(),
                        model_hint: spec.model_hint.to_string(),
                        available: true,
                        latency_ms: Some(elapsed),
                    }
                }
                Err(_) => LocalEmbeddingProvider {
                    name: spec.name.to_string(),
                    base_url: spec.base_url.to_string(),
                    model_hint: spec.model_hint.to_string(),
                    available: false,
                    latency_ms: None,
                },
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexicon_has_at_least_120_unique_concepts() {
        assert!(
            concept_lexicon_count() >= 120,
            "expected >= 120 concept groups, got {}",
            concept_lexicon_count()
        );
        let mut ids = HashSet::new();
        for group in CONCEPT_LEXICON {
            assert!(
                ids.insert(group.id),
                "duplicate concept id in lexicon: {}",
                group.id
            );
            assert!(
                !group.en_terms.is_empty() && !group.th_terms.is_empty(),
                "concept {} must have both EN and TH triggers",
                group.id
            );
        }
    }

    #[test]
    fn test_bilingual_concept_extraction_and_overlap() {
        let th_tags = extract_crosslingual_concept_tags("ปัญหาความหน่วงฐานข้อมูล");
        let en_tags =
            extract_crosslingual_concept_tags("PostgreSQL database query latency increased to 450ms");
        assert!(th_tags.contains(&"xl:database".to_string()));
        assert!(th_tags.contains(&"xl:latency".to_string()));
        assert!(en_tags.contains(&"xl:database".to_string()));
        assert!(en_tags.contains(&"xl:latency".to_string()));

        let overlap = crosslingual_overlap_score(
            "ความหน่วงฐานข้อมูล",
            "PostgreSQL database query latency increased to 450ms",
        );
        assert!(
            overlap >= 0.80,
            "expected high crosslingual overlap, got {overlap}"
        );
    }

    #[test]
    fn test_zero_false_positives_on_unrelated_and_excluded_roots() {
        assert!(extract_crosslingual_concept_tags("สูตรอาหารญี่ปุ่นราเมน").is_empty());
        assert!(extract_crosslingual_concept_tags("สูตรแกงส้มดาวอังคารอุณหภูมิเตาอบกี่องศา").is_empty());
        assert!(
            extract_crosslingual_concept_tags("Martian basalt lasagna oven temperature recipe")
                .is_empty()
        );
        assert!(extract_crosslingual_concept_tags("alpha beta gamma delta").is_empty());

        // "ล็อกอิน" must match auth and NOT trigger log
        let login_tags = extract_crosslingual_concept_tags("ล็อกอินเข้าระบบ");
        assert!(login_tags.contains(&"xl:auth".to_string()));
        assert!(!login_tags.contains(&"xl:log".to_string()));

        // "แก้วน้ำ" must NOT trigger fix
        assert!(extract_crosslingual_concept_tags("แก้วน้ำเย็น").is_empty());
    }

    #[test]
    fn test_expand_bilingual_query_terms_bounded_and_clean() {
        assert!(expand_bilingual_query_terms("สูตรอาหารญี่ปุ่นราเมน").is_empty());
        let expanded = expand_bilingual_query_terms("cache memory strategy");
        assert!(expanded.contains(&"xl:cache".to_string()));
        assert!(expanded.contains(&"xl:memory".to_string()));
        assert!(expanded.contains(&"xl:strategy".to_string()));
        assert!(expanded.contains(&"แคช".to_string()));
        assert!(expanded.contains(&"กลยุทธ์".to_string()));
        assert!(expanded.len() <= MAX_EXPANDED_TERMS);
    }

    #[test]
    fn test_detect_local_embedding_providers_fast_and_deterministic() {
        let started = Instant::now();
        let providers = detect_local_embedding_providers(50);
        assert!(started.elapsed() < Duration::from_millis(500));
        assert_eq!(providers.len(), 3);
        assert_eq!(providers[0].name, "ollama");
        assert_eq!(providers[1].name, "lm_studio_mlx");
        assert_eq!(providers[2].name, "vllm_openai_compat");
    }
}
