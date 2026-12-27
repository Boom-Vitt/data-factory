//! Per-namespace Multi-Resolution Community Supernode Builder (Phase 44).
//!
//! Groups thematically related [`HippoPassageNode`]s strictly within each normalized
//! tenant namespace using an `O(N·d)` inverted index over non-ubiquitous phrases and
//! salient content tokens, followed by deterministic size-bounded Union-Find clustering.

use std::collections::{BTreeMap, HashMap, HashSet};

use sha2::{Digest, Sha256};

use super::completion_types::{CommunitySupernode, SupernodeConfig, MAX_COMMUNITY_SUPERNODES};
use super::types::{HippoDualGraph, HippoPassageNode, HippoPhraseNode};
use crate::rag::tokenizer::is_stopword;
use crate::redact::redact_secrets;

const DEFAULT_NAMESPACE: &str = "default";
const MAX_POSTING_DF: usize = 64;
const PHRASE_JACCARD_WEIGHT: f64 = 0.65;
const TOKEN_JACCARD_WEIGHT: f64 = 0.35;
const TOP_PHRASE_LIMIT: usize = 6;
const LABEL_PHRASE_LIMIT: usize = 3;
const MAX_LABEL_CHARS: usize = 160;
const MAX_SUMMARY_CHARS: usize = 280;

#[derive(Debug, Clone, Copy)]
struct CandidatePair {
    i: usize,
    j: usize,
    affinity: f64,
}

struct BoundedDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl BoundedDsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    fn union_if_within(&mut self, a: usize, b: usize, max_size: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb || self.size[ra] + self.size[rb] > max_size {
            return false;
        }
        // Always attach the higher index under the lower index for deterministic roots.
        let (root, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[child] = root;
        self.size[root] += self.size[child];
        true
    }
}

/// Builds deterministic per-namespace [`CommunitySupernode`] clusters over a [`HippoDualGraph`].
///
/// Guarantees:
/// - Strict tenant isolation: passages are partitioned by normalized namespace and never
///   compared or merged across namespaces.
/// - Sub-quadratic scaling: candidate pairs are generated solely via inverted indices
///   over non-ubiquitous phrases (`doc_freq <= 64`) and salient tokens (`df <= 64`).
/// - Redacted extractive outputs: `label` and `summary` are scrubbed with `redact_secrets`
///   prior to char-safe truncation.
pub fn build_community_supernodes(
    graph: &HippoDualGraph,
    cfg: &SupernodeConfig,
) -> Vec<CommunitySupernode> {
    if !cfg.enabled || graph.passages.len() < 2 {
        return Vec::new();
    }
    if cfg.max_cluster_size < cfg.min_cluster_size {
        return Vec::new();
    }

    let min_cluster_size = cfg.min_cluster_size.clamp(2, 32);
    let max_cluster_size = cfg.max_cluster_size.clamp(min_cluster_size, 64);
    let min_affinity = if !cfg.min_affinity.is_finite() {
        0.15
    } else {
        cfg.min_affinity.clamp(0.05, 0.95)
    };

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    // Partition passages strictly by normalized namespace.
    let mut by_namespace: BTreeMap<String, Vec<&HippoPassageNode>> = BTreeMap::new();
    for passage in &graph.passages {
        if passage.id.is_empty() {
            continue;
        }
        let ns = normalize_namespace(&passage.namespace);
        by_namespace.entry(ns).or_default().push(passage);
    }

    let mut supernodes: Vec<CommunitySupernode> = Vec::new();

    for (ns, mut passages) in by_namespace {
        passages.sort_by(|a, b| a.id.cmp(&b.id));
        passages.dedup_by(|a, b| a.id == b.id);
        if passages.len() < min_cluster_size {
            continue;
        }

        let ns_nodes = build_namespace_supernodes(
            &ns,
            &passages,
            &phrase_by_id,
            min_cluster_size,
            max_cluster_size,
            min_affinity,
        );
        supernodes.extend(ns_nodes);
    }

    if supernodes.len() > MAX_COMMUNITY_SUPERNODES {
        supernodes.sort_by(|a, b| {
            b.member_passage_ids
                .len()
                .cmp(&a.member_passage_ids.len())
                .then_with(|| b.cohesion_score.total_cmp(&a.cohesion_score))
                .then_with(|| a.id.cmp(&b.id))
        });
        supernodes.truncate(MAX_COMMUNITY_SUPERNODES);
    }

    supernodes.sort_by(|a, b| a.id.cmp(&b.id));
    supernodes
}

fn build_namespace_supernodes(
    ns: &str,
    passages: &[&HippoPassageNode],
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    min_cluster_size: usize,
    max_cluster_size: usize,
    min_affinity: f64,
) -> Vec<CommunitySupernode> {
    let n = passages.len();

    // Step 1: Collect deduplicated candidate phrase IDs and salient tokens.
    let mut raw_phrases: Vec<Vec<&str>> = Vec::with_capacity(n);
    let mut raw_tokens: Vec<Vec<String>> = Vec::with_capacity(n);
    let mut phrase_postings: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut token_postings: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, passage) in passages.iter().enumerate() {
        let mut p_set: Vec<&str> = passage
            .phrase_ids
            .iter()
            .map(String::as_str)
            .filter(|pid| !pid.is_empty())
            .collect();
        p_set.sort_unstable();
        p_set.dedup();
        for &pid in &p_set {
            phrase_postings.entry(pid).or_default().push(idx);
        }
        raw_phrases.push(p_set);

        let mut t_set: Vec<String> = passage
            .tokens
            .iter()
            .map(|t| t.trim().to_lowercase())
            .filter(|t| is_salient_token(t))
            .collect();
        t_set.sort_unstable();
        t_set.dedup();
        for tok in &t_set {
            token_postings.entry(tok.clone()).or_default().push(idx);
        }
        raw_tokens.push(t_set);
    }

    // Keep only non-ubiquitous local posting lists (<= MAX_POSTING_DF) so pairwise work stays O(N·d).
    let phrase_counts: Vec<usize> = raw_phrases
        .iter()
        .map(|list| {
            list.iter()
                .filter(|pid| {
                    phrase_postings
                        .get(*pid)
                        .is_some_and(|postings| postings.len() <= MAX_POSTING_DF)
                })
                .count()
        })
        .collect();

    let token_counts: Vec<usize> = raw_tokens
        .iter()
        .map(|list| {
            list.iter()
                .filter(|tok| {
                    token_postings
                        .get(tok.as_str())
                        .is_some_and(|postings| postings.len() <= MAX_POSTING_DF)
                })
                .count()
        })
        .collect();

    // Step 2: Accumulate shared phrase and token counts via inverted indices.
    let mut pair_overlaps: HashMap<(usize, usize), (usize, usize)> = HashMap::new();

    for postings in phrase_postings.values() {
        if postings.len() < 2 || postings.len() > MAX_POSTING_DF {
            continue;
        }
        for a in 0..postings.len() {
            let i = postings[a];
            for &j in &postings[(a + 1)..] {
                pair_overlaps.entry((i, j)).or_insert((0, 0)).0 += 1;
            }
        }
    }

    for postings in token_postings.values() {
        if postings.len() < 2 || postings.len() > MAX_POSTING_DF {
            continue;
        }
        for a in 0..postings.len() {
            let i = postings[a];
            for &j in &postings[(a + 1)..] {
                pair_overlaps.entry((i, j)).or_insert((0, 0)).1 += 1;
            }
        }
    }

    // Step 3: Score passage pairs and sort candidate edges deterministically.
    let mut all_pair_affinities: HashMap<(usize, usize), f64> =
        HashMap::with_capacity(pair_overlaps.len());
    let mut candidates: Vec<CandidatePair> = Vec::new();

    for ((i, j), (shared_phrases, shared_tokens)) in pair_overlaps {
        let phrase_union = (phrase_counts[i] + phrase_counts[j]).saturating_sub(shared_phrases);
        let phrase_jaccard = if phrase_union > 0 {
            shared_phrases as f64 / phrase_union as f64
        } else {
            0.0
        };

        let token_union = (token_counts[i] + token_counts[j]).saturating_sub(shared_tokens);
        let token_jaccard = if token_union > 0 {
            shared_tokens as f64 / token_union as f64
        } else {
            0.0
        };

        let affinity =
            (PHRASE_JACCARD_WEIGHT * phrase_jaccard + TOKEN_JACCARD_WEIGHT * token_jaccard)
                .clamp(0.0, 1.0);

        if affinity > 0.0 {
            all_pair_affinities.insert((i, j), affinity);
            if affinity >= min_affinity {
                candidates.push(CandidatePair { i, j, affinity });
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.affinity
            .total_cmp(&a.affinity)
            .then_with(|| passages[a.i].id.cmp(&passages[b.i].id))
            .then_with(|| passages[a.j].id.cmp(&passages[b.j].id))
    });

    // Step 4: Deterministic size-bounded Union-Find clustering.
    let mut dsu = BoundedDsu::new(n);
    for cand in &candidates {
        dsu.union_if_within(cand.i, cand.j, max_cluster_size);
    }

    let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for idx in 0..n {
        let root = dsu.find(idx);
        clusters.entry(root).or_default().push(idx);
    }

    // Step 5: Materialize surviving clusters into CommunitySupernode entries.
    let mut out: Vec<CommunitySupernode> = Vec::new();
    for members in clusters.into_values() {
        if members.len() < min_cluster_size {
            continue;
        }
        out.push(materialize_supernode(
            ns,
            &members,
            passages,
            phrase_by_id,
            &raw_tokens,
            &all_pair_affinities,
        ));
    }

    out
}

fn materialize_supernode(
    ns: &str,
    members: &[usize],
    passages: &[&HippoPassageNode],
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    raw_tokens: &[Vec<String>],
    all_pair_affinities: &HashMap<(usize, usize), f64>,
) -> CommunitySupernode {
    let member_passage_ids: Vec<String> = members
        .iter()
        .map(|&idx| passages[idx].id.clone())
        .collect();

    let id_hash = sha256_hex(&member_passage_ids.join("|"));
    let id = format!("supernode:{}:{}", ns, &id_hash[..12]);

    // Rank top 6 salient phrases inside the cluster by (cluster_freq * idf_weight) desc, phrase_id asc.
    let mut phrase_freq: HashMap<&str, usize> = HashMap::new();
    for &idx in members {
        let mut seen: HashSet<&str> = HashSet::new();
        for pid in &passages[idx].phrase_ids {
            if !pid.is_empty() && seen.insert(pid.as_str()) {
                *phrase_freq.entry(pid.as_str()).or_insert(0) += 1;
            }
        }
    }

    let mut ranked_phrases: Vec<(&str, f64)> = phrase_freq
        .into_iter()
        .map(|(pid, freq)| {
            let idf = phrase_by_id
                .get(pid)
                .map(|node| node.idf_weight)
                .filter(|w| w.is_finite() && *w > 0.0)
                .unwrap_or(1.0);
            (pid, freq as f64 * idf)
        })
        .collect();

    ranked_phrases.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked_phrases.truncate(TOP_PHRASE_LIMIT);

    let top_phrase_ids: Vec<String> = ranked_phrases
        .iter()
        .map(|(pid, _)| (*pid).to_string())
        .collect();

    let label = build_cluster_label(ns, &top_phrase_ids, phrase_by_id, members, raw_tokens, passages);
    let summary = build_cluster_summary(members, passages);
    let cohesion_score = compute_cohesion_score(members, all_pair_affinities);

    CommunitySupernode {
        id,
        namespace: ns.to_string(),
        label,
        summary,
        member_passage_ids,
        top_phrase_ids,
        cohesion_score,
    }
}

fn build_cluster_label(
    ns: &str,
    top_phrase_ids: &[String],
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    members: &[usize],
    raw_tokens: &[Vec<String>],
    passages: &[&HippoPassageNode],
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for pid in top_phrase_ids {
        if parts.len() >= LABEL_PHRASE_LIMIT {
            break;
        }
        let raw_surface = phrase_by_id
            .get(pid.as_str())
            .filter(|node| {
                node.namespaces.is_empty()
                    || node
                        .namespaces
                        .iter()
                        .any(|n| normalize_namespace(n) == ns)
            })
            .map(|node| {
                if node.namespaces.len() > 1 {
                    node.canonical.trim()
                } else {
                    let s = node.surface.trim();
                    if !s.is_empty() {
                        s
                    } else {
                        node.canonical.trim()
                    }
                }
            })
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| pid.strip_prefix("phrase:").unwrap_or(pid.as_str()));

        let cleaned = normalize_whitespace(&redact_secrets(raw_surface).0);
        if !cleaned.is_empty() && seen.insert(cleaned.to_lowercase()) {
            parts.push(cleaned);
        }
    }

    // Fallback for token-only clusters with no phrases.
    if parts.is_empty() {
        let mut tok_freq: HashMap<&str, usize> = HashMap::new();
        for &idx in members {
            for tok in &raw_tokens[idx] {
                *tok_freq.entry(tok.as_str()).or_insert(0) += 1;
            }
        }
        let mut ranked_tokens: Vec<(&str, usize)> = tok_freq.into_iter().collect();
        ranked_tokens.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (tok, _) in ranked_tokens.into_iter().take(LABEL_PHRASE_LIMIT) {
            let cleaned = normalize_whitespace(&redact_secrets(tok).0);
            if !cleaned.is_empty() && seen.insert(cleaned.to_lowercase()) {
                parts.push(cleaned);
            }
        }
    }

    if parts.is_empty() {
        for &idx in members {
            let title = normalize_whitespace(&redact_secrets(&passages[idx].doc_title).0);
            if !title.is_empty() {
                parts.push(title);
                break;
            }
        }
    }

    let joined = if parts.is_empty() {
        format!("{ns} community")
    } else {
        parts.join(" · ")
    };

    let redacted = redact_secrets(&joined).0;
    truncate_chars(&redacted, MAX_LABEL_CHARS)
}

fn build_cluster_summary(members: &[usize], passages: &[&HippoPassageNode]) -> String {
    let mut snippets: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for &idx in members {
        let passage = passages[idx];
        // Redact before assembling/truncating so secrets spanning boundaries never leak.
        let title = normalize_whitespace(&redact_secrets(&passage.doc_title).0);
        let preview = normalize_whitespace(&redact_secrets(&passage.preview).0);

        let candidate = match (title.is_empty(), preview.is_empty()) {
            (false, false) => {
                if preview.to_lowercase().starts_with(&title.to_lowercase()) {
                    preview
                } else {
                    format!("{title}: {preview}")
                }
            }
            (true, false) => preview,
            (false, true) => title,
            (true, true) => continue,
        };

        if seen.insert(candidate.to_lowercase()) {
            snippets.push(candidate);
        }
    }

    let joined = snippets.join(" | ");
    let redacted = redact_secrets(&joined).0;
    truncate_chars(&redacted, MAX_SUMMARY_CHARS)
}

fn compute_cohesion_score(
    members: &[usize],
    all_pair_affinities: &HashMap<(usize, usize), f64>,
) -> f64 {
    let k = members.len();
    if k < 2 {
        return 1.0;
    }
    let pair_count = (k * (k - 1)) / 2;
    let mut sum = 0.0;
    for a in 0..k {
        let i = members[a];
        for &j in &members[(a + 1)..] {
            let key = if i < j { (i, j) } else { (j, i) };
            sum += all_pair_affinities.get(&key).copied().unwrap_or(0.0);
        }
    }
    let avg = sum / pair_count as f64;
    let rounded = (avg * 1_000_000.0).round() / 1_000_000.0;
    rounded.clamp(1e-6, 1.0)
}

fn normalize_namespace(ns: &str) -> String {
    let normalized = ns.trim().to_lowercase();
    if normalized.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        normalized
    }
}

fn is_salient_token(token: &str) -> bool {
    token.chars().count() >= 2 && !is_stopword(token)
}

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let mut out: String = text.chars().take(max_chars - 3).collect();
    while out.ends_with(char::is_whitespace) {
        out.pop();
    }
    out.push_str("...");
    out
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_phrase(id: &str, surface: &str, doc_freq: usize, idf_weight: f64) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: surface.to_lowercase(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq,
            idf_weight,
            namespaces: Vec::new(),
            passage_ids: Vec::new(),
            degree: doc_freq,
        }
    }

    fn make_passage(
        id: &str,
        namespace: &str,
        doc_title: &str,
        preview: &str,
        phrase_ids: &[&str],
        tokens: &[&str],
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: id.strip_prefix("passage:").unwrap_or(id).to_string(),
            doc_id: format!("doc-{id}"),
            doc_title: doc_title.to_string(),
            source_path: None,
            namespace: namespace.to_string(),
            preview: preview.to_string(),
            tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
            token_count: tokens.len(),
            timestamp: None,
            phrase_ids: phrase_ids.iter().map(|s| (*s).to_string()).collect(),
            is_superseded: false,
        }
    }

    #[test]
    fn test_strict_per_namespace_isolation() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("phrase:rust", "Rust", 4, 2.5),
                make_phrase("phrase:tokio", "Tokio", 4, 2.2),
            ],
            passages: vec![
                make_passage(
                    "passage:a1",
                    " Alpha ",
                    "Alpha Runtime",
                    "Rust async runtime with Tokio",
                    &["phrase:rust", "phrase:tokio"],
                    &["rust", "tokio", "async"],
                ),
                make_passage(
                    "passage:a2",
                    "alpha",
                    "Alpha Workers",
                    "Tokio tasks in Rust services",
                    &["phrase:rust", "phrase:tokio"],
                    &["rust", "tokio", "workers"],
                ),
                make_passage(
                    "passage:b1",
                    "beta",
                    "Beta Runtime",
                    "Rust async runtime with Tokio",
                    &["phrase:rust", "phrase:tokio"],
                    &["rust", "tokio", "async"],
                ),
                make_passage(
                    "passage:b2",
                    "BETA",
                    "Beta Workers",
                    "Tokio tasks in Rust services",
                    &["phrase:rust", "phrase:tokio"],
                    &["rust", "tokio", "workers"],
                ),
            ],
            ..Default::default()
        };

        let nodes = build_community_supernodes(&graph, &SupernodeConfig::default());
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].namespace, "alpha");
        assert_eq!(nodes[0].member_passage_ids, vec!["passage:a1", "passage:a2"]);
        assert_eq!(nodes[1].namespace, "beta");
        assert_eq!(nodes[1].member_passage_ids, vec!["passage:b1", "passage:b2"]);
    }

    #[test]
    fn test_thematic_passage_clustering_and_salient_phrase_ranking() {
        let graph = HippoDualGraph {
            phrases: vec![
                make_phrase("phrase:pg", "PostgreSQL", 2, 3.0),
                make_phrase("phrase:wal", "WAL Replication", 2, 3.4),
                make_phrase("phrase:gpu", "MLX Metal GPU", 2, 3.2),
                make_phrase("phrase:lora", "LoRA Fine-Tuning", 2, 3.5),
                make_phrase("phrase:ubiquitous", "System", 99, 1.0),
            ],
            passages: vec![
                make_passage(
                    "passage:db1",
                    "work",
                    "Postgres Primary",
                    "PostgreSQL WAL replication durability settings",
                    &["phrase:pg", "phrase:wal", "phrase:ubiquitous"],
                    &["postgresql", "wal", "replication", "durability"],
                ),
                make_passage(
                    "passage:db2",
                    "work",
                    "Postgres Replica",
                    "Streaming WAL replication on PostgreSQL nodes",
                    &["phrase:pg", "phrase:wal", "phrase:ubiquitous"],
                    &["postgresql", "wal", "replication", "streaming"],
                ),
                make_passage(
                    "passage:ml1",
                    "work",
                    "Apple Silicon Training",
                    "LoRA fine-tuning on MLX Metal GPU",
                    &["phrase:gpu", "phrase:lora", "phrase:ubiquitous"],
                    &["mlx", "metal", "gpu", "lora"],
                ),
                make_passage(
                    "passage:ml2",
                    "work",
                    "Adapter Quantization",
                    "Quantized LoRA adapters running on MLX Metal GPU",
                    &["phrase:gpu", "phrase:lora", "phrase:ubiquitous"],
                    &["mlx", "metal", "gpu", "lora", "adapters"],
                ),
            ],
            ..Default::default()
        };

        let nodes = build_community_supernodes(&graph, &SupernodeConfig::default());
        assert_eq!(nodes.len(), 2);

        let db_node = nodes
            .iter()
            .find(|n| n.member_passage_ids.contains(&"passage:db1".to_string()))
            .expect("db cluster");
        assert_eq!(
            db_node.member_passage_ids,
            vec!["passage:db1", "passage:db2"]
        );
        assert_eq!(db_node.top_phrase_ids[0], "phrase:wal");
        assert_eq!(db_node.top_phrase_ids[1], "phrase:pg");
        assert!(db_node.label.contains("WAL Replication"));
        assert!(db_node.cohesion_score > 0.0 && db_node.cohesion_score <= 1.0);

        let ml_node = nodes
            .iter()
            .find(|n| n.member_passage_ids.contains(&"passage:ml1".to_string()))
            .expect("ml cluster");
        assert_eq!(
            ml_node.member_passage_ids,
            vec!["passage:ml1", "passage:ml2"]
        );
        assert_eq!(ml_node.top_phrase_ids[0], "phrase:lora");
        assert!(ml_node.cohesion_score > 0.0 && ml_node.cohesion_score <= 1.0);
    }

    #[test]
    fn test_min_and_max_cluster_size_bounds_and_disabled() {
        let graph = HippoDualGraph {
            phrases: vec![make_phrase("phrase:k8s", "Kubernetes", 4, 2.4)],
            passages: (1..=4)
                .map(|i| {
                    make_passage(
                        &format!("passage:k{i}"),
                        "infra",
                        &format!("Cluster Node {i}"),
                        "Kubernetes pod scheduling controller",
                        &["phrase:k8s"],
                        &["kubernetes", "pod", "scheduling"],
                    )
                })
                .collect(),
            ..Default::default()
        };

        // Disabled config yields empty.
        let disabled = SupernodeConfig {
            enabled: false,
            ..SupernodeConfig::default()
        };
        assert!(build_community_supernodes(&graph, &disabled).is_empty());

        // max_cluster_size = 2 splits the 4-passage clique into two size-2 supernodes.
        let bounded = SupernodeConfig {
            min_cluster_size: 2,
            max_cluster_size: 2,
            ..SupernodeConfig::default()
        };
        let split_nodes = build_community_supernodes(&graph, &bounded);
        assert_eq!(split_nodes.len(), 2);
        assert!(split_nodes.iter().all(|n| n.member_passage_ids.len() == 2));

        // min_cluster_size = 5 filters out the 4-passage cluster.
        let too_small = SupernodeConfig {
            min_cluster_size: 5,
            max_cluster_size: 10,
            ..SupernodeConfig::default()
        };
        assert!(build_community_supernodes(&graph, &too_small).is_empty());
    }

    #[test]
    fn test_secret_redaction_and_utf8_summary_truncation() {
        let fake_stripe = concat!("sk_", "live_", "0123456789abcdef98765432");
        let fake_gh = concat!("ghp_", "abcdefghijklmnopqrstuvwxyz1234567890");
        let thai_repeat = "ระบบหน่วยความจำกราฟความรู้ภาษาไทย ".repeat(15);

        let graph = HippoDualGraph {
            phrases: vec![make_phrase(
                "phrase:key",
                &format!("Gateway {fake_stripe}"),
                2,
                3.0,
            )],
            passages: vec![
                make_passage(
                    "passage:s1",
                    "sec",
                    &format!("Auth {fake_gh}"),
                    &format!("Token {fake_stripe} {thai_repeat}"),
                    &["phrase:key"],
                    &["gateway", "auth", "token"],
                ),
                make_passage(
                    "passage:s2",
                    "sec",
                    "Auth Backup",
                    &format!("Backup {fake_gh} {thai_repeat}"),
                    &["phrase:key"],
                    &["gateway", "auth", "backup"],
                ),
            ],
            ..Default::default()
        };

        let nodes = build_community_supernodes(&graph, &SupernodeConfig::default());
        assert_eq!(nodes.len(), 1);
        let node = &nodes[0];

        assert!(!node.label.contains(fake_stripe));
        assert!(node.label.contains("[REDACTED]"));
        assert!(!node.summary.contains(fake_stripe));
        assert!(!node.summary.contains(fake_gh));
        assert!(node.summary.contains("[REDACTED]"));
        assert!(node.summary.chars().count() <= MAX_SUMMARY_CHARS);
    }

    #[test]
    fn test_deterministic_ids_independent_of_input_order() {
        let p1 = make_passage(
            "passage:01",
            "research",
            "Paper A",
            "GraphRAG community supernodes",
            &["phrase:graphrag"],
            &["graphrag", "supernodes", "community"],
        );
        let p2 = make_passage(
            "passage:02",
            "research",
            "Paper B",
            "Multi-resolution GraphRAG supernodes",
            &["phrase:graphrag"],
            &["graphrag", "supernodes", "resolution"],
        );
        let phrase = make_phrase("phrase:graphrag", "GraphRAG", 2, 2.8);

        let g1 = HippoDualGraph {
            phrases: vec![phrase.clone()],
            passages: vec![p1.clone(), p2.clone()],
            ..Default::default()
        };

        let g2 = HippoDualGraph {
            phrases: vec![phrase],
            passages: vec![p2, p1],
            ..Default::default()
        };

        let cfg = SupernodeConfig::default();
        let n1 = build_community_supernodes(&g1, &cfg);
        let n2 = build_community_supernodes(&g2, &cfg);

        assert_eq!(n1, n2);
        assert_eq!(n1.len(), 1);
        let expected_hex = &sha256_hex("passage:01|passage:02")[..12];
        assert_eq!(n1[0].id, format!("supernode:research:{expected_hex}"));
    }
}
