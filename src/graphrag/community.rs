use crate::brain::types::{
    BrainChunk, GraphClaim, GraphCommunity, GraphEdge, GraphEntity, KnowledgeGraphSnapshot,
};
use crate::rag::tokenizer::tokenize;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

const MIN_LPA_ITERATIONS: usize = 5;
const MAX_LPA_ITERATIONS: usize = 50;
const MIN_LEVEL0_FOR_HIERARCHY: usize = 4;
const MAX_SUPER_CHILD_TITLES: usize = 4;
const TOP_HEALTH_HUBS: usize = 5;
const MAX_GROWING_HUBS: usize = 10;
const MAX_COMMUNITY_KEYWORDS: usize = 50;
const MAX_SCOPED_COMMUNITIES: usize = 100;
const MAX_TOP_ENTITIES: usize = 8;
const MAX_TOP_RELATIONS: usize = 6;
const MAX_KEY_FINDINGS: usize = 6;
const MAX_TITLE_ENTITY_CHARS: usize = 48;
const MAX_FINDING_CHARS: usize = 160;
const MAX_DESC_CHARS: usize = 140;
const SCORE_TIE_EPSILON: f64 = 1e-12;
const MAX_FINITE_WEIGHT: f64 = 1e100;

/// Detect communities via deterministic PageRank-weighted Label Propagation and
/// synthesize bilingual (English + Thai) GraphRAG community reports.
///
/// Updates `community_id` on every entity in `snapshot.entities` with contiguous
/// IDs (`0..communities.len()`), stores the resulting communities in
/// `snapshot.communities`, and returns a clone.
pub fn detect_and_summarize_communities(
    snapshot: &mut KnowledgeGraphSnapshot,
    max_iterations: usize,
) -> Vec<GraphCommunity> {
    if snapshot.entities.is_empty() {
        snapshot.communities.clear();
        return Vec::new();
    }

    let n = snapshot.entities.len();
    let entity_index = build_entity_index(&snapshot.entities);

    let pageranks: Vec<f64> = snapshot
        .entities
        .iter()
        .map(|entity| sanitize_non_negative(entity.pagerank))
        .collect();

    // Build deterministic undirected weighted adjacency list (merging parallel edges).
    let adj = build_undirected_adjacency(n, &snapshot.edges, &entity_index);

    let weighted_degrees: Vec<f64> = adj
        .iter()
        .map(|neighbors| neighbors.values().copied().sum())
        .collect();

    let iterations = max_iterations.clamp(MIN_LPA_ITERATIONS, MAX_LPA_ITERATIONS);
    let labels = weighted_label_propagation(
        &snapshot.entities,
        &adj,
        &pageranks,
        &weighted_degrees,
        iterations,
    );

    // Group entity indices by converged label.
    let mut raw_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, &label) in labels.iter().enumerate() {
        raw_groups.entry(label).or_default().push(idx);
    }

    // Pre-index internal edges and claims per raw label for single-pass aggregation.
    let mut group_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (edge_idx, edge) in snapshot.edges.iter().enumerate() {
        let Some(&src) = entity_index.get(edge.source_id.as_str()) else {
            continue;
        };
        let Some(&dst) = entity_index.get(edge.target_id.as_str()) else {
            continue;
        };
        if src != dst && labels[src] == labels[dst] {
            group_edges.entry(labels[src]).or_default().push(edge_idx);
        }
    }

    let mut group_claims: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (claim_idx, claim) in snapshot.claims.iter().enumerate() {
        if let Some(&subject_idx) = entity_index.get(claim.subject_id.as_str()) {
            group_claims
                .entry(labels[subject_idx])
                .or_default()
                .push(claim_idx);
        }
    }

    struct DraftCommunity {
        sort_primary: f64,
        member_indices: Vec<usize>,
        community: GraphCommunity,
    }

    let mut drafts: Vec<DraftCommunity> = Vec::with_capacity(raw_groups.len());

    for (raw_label, mut member_indices) in raw_groups {
        member_indices.sort_by(|&a, &b| {
            compare_entities_hub_desc(
                &snapshot.entities[a],
                &snapshot.entities[b],
                pageranks[a],
                pageranks[b],
                adj[a].len(),
                adj[b].len(),
            )
        });

        let total_pagerank: f64 = member_indices.iter().map(|&idx| pageranks[idx]).sum();
        let member_count = member_indices.len();

        let edge_indices = group_edges.get(&raw_label).map_or(&[][..], Vec::as_slice);
        let claim_indices = group_claims.get(&raw_label).map_or(&[][..], Vec::as_slice);

        let community = synthesize_community(
            &member_indices,
            edge_indices,
            claim_indices,
            &snapshot.entities,
            &snapshot.edges,
            &snapshot.claims,
            &entity_index,
            &pageranks,
            total_pagerank,
        );

        let sort_primary = sanitize_non_negative(total_pagerank + (member_count as f64));
        drafts.push(DraftCommunity {
            sort_primary,
            member_indices,
            community,
        });
    }

    // Sort communities by (total entity PageRank + size) descending, with deterministic tie-breakers.
    drafts.sort_by(|a, b| {
        b.sort_primary
            .total_cmp(&a.sort_primary)
            .then_with(|| b.community.rank_score.total_cmp(&a.community.rank_score))
            .then_with(|| b.member_indices.len().cmp(&a.member_indices.len()))
            .then_with(|| {
                let a_key = a
                    .member_indices
                    .first()
                    .map_or("", |&idx| snapshot.entities[idx].canonical_key.as_str());
                let b_key = b
                    .member_indices
                    .first()
                    .map_or("", |&idx| snapshot.entities[idx].canonical_key.as_str());
                a_key.cmp(b_key)
            })
            .then_with(|| a.community.entity_ids.cmp(&b.community.entity_ids))
    });

    // Assign contiguous community IDs (0..communities.len()) to communities and every entity.
    let mut communities = Vec::with_capacity(drafts.len());
    for (cid, mut draft) in drafts.into_iter().enumerate() {
        draft.community.id = cid;
        for &entity_idx in &draft.member_indices {
            snapshot.entities[entity_idx].community_id = Some(cid);
        }
        communities.push(draft.community);
    }

    snapshot.communities = communities.clone();
    communities
}

/// Build a two-level hierarchy of GraphRAG communities.
///
/// Runs [`detect_and_summarize_communities`] to generate fine-grained Level-0
/// clusters (`level = 0`, IDs `0..k`). Whenever at least 4 Level-0 communities
/// exist with cross-community edges, constructs a weighted meta-graph between
/// Level-0 communities, groups connected Level-0 clusters into Level-1
/// macro-themes (`level = 1`, contiguous IDs continuing after Level 0),
/// synthesizes bilingual (English + Thai) super-community reports combining top
/// hubs and cross-cluster findings, and appends them to `snapshot.communities`.
///
/// Returns all communities across Level 0 and Level 1.
pub fn build_hierarchical_communities(
    snapshot: &mut KnowledgeGraphSnapshot,
    max_iterations: usize,
) -> Vec<GraphCommunity> {
    let level0 = detect_and_summarize_communities(snapshot, max_iterations);
    if level0.len() < MIN_LEVEL0_FOR_HIERARCHY {
        return level0;
    }

    let m = level0.len();
    let entity_index = build_entity_index(&snapshot.entities);
    let adj = build_undirected_adjacency(snapshot.entities.len(), &snapshot.edges, &entity_index);
    let pageranks: Vec<f64> = snapshot
        .entities
        .iter()
        .map(|entity| sanitize_non_negative(entity.pagerank))
        .collect();

    // Build weighted meta-graph between Level-0 communities from cross-community edges.
    let mut meta_adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); m];
    let mut has_cross_edges = false;

    for edge in &snapshot.edges {
        let Some(&src) = entity_index.get(edge.source_id.as_str()) else {
            continue;
        };
        let Some(&dst) = entity_index.get(edge.target_id.as_str()) else {
            continue;
        };
        if src == dst {
            continue;
        }
        let (Some(c_src), Some(c_dst)) = (
            snapshot.entities[src].community_id,
            snapshot.entities[dst].community_id,
        ) else {
            continue;
        };
        if c_src == c_dst || c_src >= m || c_dst >= m {
            continue;
        }
        let weight = sanitize_edge_weight(edge.weight);
        if weight <= 0.0 {
            continue;
        }
        *meta_adj[c_src].entry(c_dst).or_insert(0.0) += weight;
        *meta_adj[c_dst].entry(c_src).or_insert(0.0) += weight;
        has_cross_edges = true;
    }

    if !has_cross_edges {
        return level0;
    }

    let iterations = max_iterations.clamp(MIN_LPA_ITERATIONS, MAX_LPA_ITERATIONS);
    let meta_labels = weighted_meta_label_propagation(&level0, &meta_adj, iterations);

    let mut meta_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (cid, &meta_label) in meta_labels.iter().enumerate() {
        meta_groups.entry(meta_label).or_default().push(cid);
    }

    let mut level0_members: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (idx, entity) in snapshot.entities.iter().enumerate() {
        if let Some(cid) = entity.community_id.filter(|&cid| cid < m) {
            level0_members[cid].push(idx);
        }
    }

    struct DraftSuperCommunity {
        sort_primary: f64,
        child_cids: Vec<usize>,
        community: GraphCommunity,
    }

    let mut drafts: Vec<DraftSuperCommunity> = Vec::new();

    for mut child_cids in meta_groups.into_values() {
        if child_cids.len() < 2 {
            continue;
        }

        child_cids.sort_by(|&a, &b| {
            sanitize_non_negative(level0[b].rank_score)
                .total_cmp(&sanitize_non_negative(level0[a].rank_score))
                .then_with(|| level0[a].id.cmp(&level0[b].id))
        });

        let child_set: BTreeSet<usize> = child_cids.iter().copied().collect();

        let mut member_indices: Vec<usize> = Vec::new();
        for &cid in &child_cids {
            member_indices.extend_from_slice(&level0_members[cid]);
        }
        member_indices.sort_by(|&a, &b| {
            compare_entities_hub_desc(
                &snapshot.entities[a],
                &snapshot.entities[b],
                pageranks[a],
                pageranks[b],
                adj[a].len(),
                adj[b].len(),
            )
        });

        let mut all_edge_indices: Vec<usize> = Vec::new();
        let mut group_cross_edges: Vec<usize> = Vec::new();
        for (edge_idx, edge) in snapshot.edges.iter().enumerate() {
            let Some(&src) = entity_index.get(edge.source_id.as_str()) else {
                continue;
            };
            let Some(&dst) = entity_index.get(edge.target_id.as_str()) else {
                continue;
            };
            if src == dst {
                continue;
            }
            let (Some(c_src), Some(c_dst)) = (
                snapshot.entities[src].community_id,
                snapshot.entities[dst].community_id,
            ) else {
                continue;
            };
            if child_set.contains(&c_src) && child_set.contains(&c_dst) {
                all_edge_indices.push(edge_idx);
                if c_src != c_dst {
                    group_cross_edges.push(edge_idx);
                }
            }
        }

        let total_pagerank: f64 = member_indices.iter().map(|&idx| pageranks[idx]).sum();
        let community = synthesize_super_community(
            &child_cids,
            &level0,
            &member_indices,
            &all_edge_indices,
            &group_cross_edges,
            snapshot,
            &entity_index,
        );

        let sort_primary = sanitize_non_negative(total_pagerank + (member_indices.len() as f64));
        drafts.push(DraftSuperCommunity {
            sort_primary,
            child_cids,
            community,
        });
    }

    if drafts.is_empty() {
        return level0;
    }

    drafts.sort_by(|a, b| {
        b.sort_primary
            .total_cmp(&a.sort_primary)
            .then_with(|| b.community.rank_score.total_cmp(&a.community.rank_score))
            .then_with(|| {
                b.community
                    .entity_ids
                    .len()
                    .cmp(&a.community.entity_ids.len())
            })
            .then_with(|| a.child_cids.cmp(&b.child_cids))
    });

    let mut all_communities = level0;
    let base_id = all_communities.len();
    for (offset, mut draft) in drafts.into_iter().enumerate() {
        draft.community.id = base_id + offset;
        draft.community.level = 1;
        all_communities.push(draft.community);
    }

    snapshot.communities = all_communities.clone();
    all_communities
}

/// Compute structural health and diagnostic metrics for a knowledge graph snapshot.
///
/// Includes weighted Newman–Girvan modularity estimate, average degree, global
/// density, connected components count, isolated entity count, top 5 bridge/hub
/// entities, and entity-type breakdown for diagnostics and UI cards.
pub fn graph_health_metrics(snapshot: &KnowledgeGraphSnapshot) -> serde_json::Value {
    let n = snapshot.entities.len();
    let entity_index = build_entity_index(&snapshot.entities);
    let adj = build_undirected_adjacency(n, &snapshot.edges, &entity_index);

    let degree_sum: usize = adj.iter().map(BTreeMap::len).sum();
    let unique_edges_count = degree_sum / 2;
    let average_degree = if n == 0 {
        0.0
    } else {
        (degree_sum as f64) / (n as f64)
    };
    let density = if n < 2 {
        0.0
    } else {
        ((degree_sum as f64) / ((n as f64) * ((n - 1) as f64))).clamp(0.0, 1.0)
    };

    let isolated_entities = adj.iter().filter(|neighbors| neighbors.is_empty()).count();

    // Count undirected connected components via BFS.
    let mut visited = vec![false; n];
    let mut connected_components = 0usize;
    let mut queue = VecDeque::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        connected_components += 1;
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            for &v in adj[u].keys() {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }

    // Resolve each entity's Level-0 community ID (preferring entity.community_id,
    // falling back to Level-0 communities in the snapshot, else a unique singleton).
    let mut comm_from_snapshot: Vec<Option<usize>> = vec![None; n];
    for comm in snapshot.communities.iter().filter(|c| c.level == 0) {
        for eid in &comm.entity_ids {
            if let Some(&idx) = entity_index.get(eid.as_str()) {
                comm_from_snapshot[idx] = Some(comm.id);
            }
        }
    }
    let community_of: Vec<(bool, usize)> = snapshot
        .entities
        .iter()
        .enumerate()
        .map(|(idx, entity)| {
            if let Some(cid) = entity.community_id.or(comm_from_snapshot[idx]) {
                (true, cid)
            } else {
                (false, idx)
            }
        })
        .collect();

    // Weighted Newman–Girvan modularity: Q = sum_c [ L_c / m - (D_c / (2m))^2 ].
    let weighted_degrees: Vec<f64> = adj
        .iter()
        .map(|neighbors| neighbors.values().copied().sum())
        .collect();
    let two_m: f64 = weighted_degrees.iter().copied().sum();
    let m = two_m * 0.5;
    let modularity = if two_m > 0.0 && two_m.is_finite() && m > 0.0 && m.is_finite() {
        let mut comm_deg_sum: BTreeMap<(bool, usize), f64> = BTreeMap::new();
        let mut comm_internal_weight: BTreeMap<(bool, usize), f64> = BTreeMap::new();

        for (u, neighbors) in adj.iter().enumerate() {
            let cu = community_of[u];
            *comm_deg_sum.entry(cu).or_insert(0.0) += weighted_degrees[u];
            for (&v, &w) in neighbors {
                if u < v && community_of[v] == cu {
                    *comm_internal_weight.entry(cu).or_insert(0.0) += w;
                }
            }
        }

        let q: f64 = comm_deg_sum
            .iter()
            .map(|(&cid, &dc)| {
                let lc = comm_internal_weight.get(&cid).copied().unwrap_or(0.0);
                let expected = dc / two_m;
                (lc / m) - (expected * expected)
            })
            .sum();

        if q.is_finite() {
            q.clamp(-1.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut entity_type_breakdown: BTreeMap<&'static str, usize> = BTreeMap::new();
    for entity in &snapshot.entities {
        *entity_type_breakdown
            .entry(entity.entity_type.as_str())
            .or_insert(0) += 1;
    }

    // Identify top 5 bridge/hub entities by PageRank, degree, and cross-community reach.
    let pageranks: Vec<f64> = snapshot
        .entities
        .iter()
        .map(|entity| sanitize_non_negative(entity.pagerank))
        .collect();
    let max_pr = pageranks.iter().copied().fold(0.0_f64, f64::max);
    let max_deg = adj.iter().map(BTreeMap::len).max().unwrap_or(0);

    struct HubCandidate {
        idx: usize,
        degree: usize,
        pagerank: f64,
        cross_community_edges: usize,
        external_communities: usize,
        bridge_score: f64,
        combined_score: f64,
    }

    let mut candidates: Vec<HubCandidate> = Vec::with_capacity(n);
    let mut max_bridge = 0.0_f64;

    for (u, neighbors) in adj.iter().enumerate() {
        let cu = community_of[u];
        let mut cross_edges = 0usize;
        let mut ext_comms: BTreeSet<(bool, usize)> = BTreeSet::new();
        for &v in neighbors.keys() {
            let cv = community_of[v];
            if cv != cu {
                cross_edges += 1;
                ext_comms.insert(cv);
            }
        }
        let bridge_score = (cross_edges as f64) + 1.5 * (ext_comms.len() as f64);
        max_bridge = max_bridge.max(bridge_score);
        candidates.push(HubCandidate {
            idx: u,
            degree: neighbors.len(),
            pagerank: pageranks[u],
            cross_community_edges: cross_edges,
            external_communities: ext_comms.len(),
            bridge_score,
            combined_score: 0.0,
        });
    }

    for candidate in &mut candidates {
        let pr_norm = if max_pr > 0.0 && max_pr.is_finite() {
            candidate.pagerank / max_pr
        } else {
            0.0
        };
        let deg_norm = if max_deg > 0 {
            (candidate.degree as f64) / (max_deg as f64)
        } else {
            0.0
        };
        let bridge_norm = if max_bridge > 0.0 && max_bridge.is_finite() {
            candidate.bridge_score / max_bridge
        } else {
            0.0
        };
        let combined = (0.45 * pr_norm) + (0.30 * deg_norm) + (0.25 * bridge_norm);
        candidate.combined_score = if combined.is_finite() {
            combined.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    candidates.sort_by(|a, b| {
        b.combined_score
            .total_cmp(&a.combined_score)
            .then_with(|| b.pagerank.total_cmp(&a.pagerank))
            .then_with(|| b.degree.cmp(&a.degree))
            .then_with(|| {
                snapshot.entities[a.idx]
                    .canonical_key
                    .cmp(&snapshot.entities[b.idx].canonical_key)
            })
            .then_with(|| snapshot.entities[a.idx].id.cmp(&snapshot.entities[b.idx].id))
    });

    let top_bridges_and_hubs: Vec<serde_json::Value> = candidates
        .into_iter()
        .take(TOP_HEALTH_HUBS)
        .map(|c| {
            let entity = &snapshot.entities[c.idx];
            let pr_norm = if max_pr > 0.0 && max_pr.is_finite() {
                c.pagerank / max_pr
            } else {
                0.0
            };
            let role = if c.external_communities > 0 && pr_norm >= 0.5 {
                "bridge_hub"
            } else if c.external_communities > 0 {
                "bridge"
            } else {
                "hub"
            };
            serde_json::json!({
                "id": entity.id,
                "name": entity_display_name(entity),
                "entity_type": entity.entity_type.as_str(),
                "degree": c.degree,
                "pagerank": c.pagerank,
                "community_id": entity.community_id,
                "cross_community_edges": c.cross_community_edges,
                "external_communities": c.external_communities,
                "bridge_score": c.bridge_score,
                "score": c.combined_score,
                "role": role,
            })
        })
        .collect();

    let level0_communities_count = snapshot
        .communities
        .iter()
        .filter(|c| c.level == 0)
        .count();
    let level1_communities_count = snapshot
        .communities
        .iter()
        .filter(|c| c.level == 1)
        .count();

    serde_json::json!({
        "entities_count": n,
        "edges_count": snapshot.edges.len(),
        "unique_edges_count": unique_edges_count,
        "claims_count": snapshot.claims.len(),
        "communities_count": snapshot.communities.len(),
        "level0_communities_count": level0_communities_count,
        "level1_communities_count": level1_communities_count,
        "modularity": modularity,
        "average_degree": average_degree,
        "density": density,
        "connected_components": connected_components,
        "isolated_entities": isolated_entities,
        "top_bridges_and_hubs": top_bridges_and_hubs,
        "entity_type_breakdown": entity_type_breakdown,
    })
}

/// Rank communities for a natural-language query by weighted token overlap
/// across `title`, `top_entities`, `key_findings`, `summary_en`, and
/// `summary_th`, combined with each community's structural `rank_score`.
///
/// Always returns up to `top_k.max(1)` communities (or empty if `communities`
/// is empty).
pub fn rank_communities_for_query(
    communities: &[GraphCommunity],
    query: &str,
    top_k: usize,
) -> Vec<GraphCommunity> {
    if communities.is_empty() {
        return Vec::new();
    }

    const MAX_COMM_QUERY_CHARS: usize = 2_048;
    const MAX_COMM_QUERY_TOKENS: usize = 64;
    let bounded_query = match query.char_indices().nth(MAX_COMM_QUERY_CHARS) {
        Some((idx, _)) => &query[..idx],
        None => query,
    };

    let limit = top_k.max(1).min(communities.len());
    let query_norm = collapse_whitespace(bounded_query).to_lowercase();
    let mut query_tokens: BTreeSet<String> = normalized_token_set(bounded_query)
        .into_iter()
        .take(MAX_COMM_QUERY_TOKENS)
        .collect();
    if query_tokens.is_empty() && !query_norm.is_empty() {
        query_tokens = query_norm
            .split_whitespace()
            .filter(|t| !t.is_empty())
            .take(MAX_COMM_QUERY_TOKENS)
            .map(str::to_string)
            .collect();
    }

    let mut scored: Vec<(usize, f64)> = communities
        .iter()
        .enumerate()
        .map(|(idx, community)| {
            let prior = sanitize_non_negative(community.rank_score);
            if query_tokens.is_empty() {
                return (idx, prior);
            }

            let title_score = field_overlap_score(&community.title, &query_tokens, &query_norm);
            let entities_text = community.top_entities.join(" ");
            let entities_score = field_overlap_score(&entities_text, &query_tokens, &query_norm);
            let findings_text = community.key_findings.join(" ");
            let findings_score = field_overlap_score(&findings_text, &query_tokens, &query_norm);
            let summary_en_score =
                field_overlap_score(&community.summary_en, &query_tokens, &query_norm);
            let summary_th_score =
                field_overlap_score(&community.summary_th, &query_tokens, &query_norm);

            let lexical_score = (title_score * 3.0)
                + (entities_score * 2.5)
                + (findings_score * 2.0)
                + (summary_en_score * 1.2)
                + (summary_th_score * 1.2);

            let prior_boost = prior.ln_1p();
            let final_score = if lexical_score > 0.0 {
                lexical_score * (1.0 + 0.15 * prior_boost) + 0.05 * prior_boost
            } else {
                0.01 * prior_boost
            };

            (idx, final_score)
        })
        .collect();

    scored.sort_by(|&(idx_a, score_a), &(idx_b, score_b)| {
        score_b
            .total_cmp(&score_a)
            .then_with(|| {
                sanitize_non_negative(communities[idx_b].rank_score)
                    .total_cmp(&sanitize_non_negative(communities[idx_a].rank_score))
            })
            .then_with(|| communities[idx_a].id.cmp(&communities[idx_b].id))
    });

    scored
        .into_iter()
        .take(limit)
        .map(|(idx, _)| communities[idx].clone())
        .collect()
}

fn finite_rank_score(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        f64::NEG_INFINITY
    }
}

/// Summarize and rank communities strictly within `allowed_scopes` (fail-closed).
///
/// Returns an empty vector if `allowed_scopes` is empty or `top_k == 0`.
/// Narrows `snapshot` via [`crate::graphrag::search::filter_snapshot_by_scopes`]
/// so unauthorized entities, edges, claims, and cross-scope community summaries
/// cannot leak. When `query` is non-empty, ranks the narrowed communities via
/// [`rank_communities_for_query`]; otherwise sorts deterministically by finite
/// `rank_score` descending then `id` ascending and truncates to `top_k.min(100)`.
pub fn summarize_scoped_communities(
    snapshot: &KnowledgeGraphSnapshot,
    chunks: &[BrainChunk],
    allowed_scopes: &[String],
    query: Option<&str>,
    top_k: usize,
) -> Vec<GraphCommunity> {
    if allowed_scopes.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let limit = top_k.min(MAX_SCOPED_COMMUNITIES);
    let scoped =
        crate::graphrag::search::filter_snapshot_by_scopes(snapshot, chunks, allowed_scopes);
    if scoped.communities.is_empty() {
        return Vec::new();
    }

    if let Some(q) = query.map(str::trim).filter(|q| !q.is_empty()) {
        return rank_communities_for_query(&scoped.communities, q, limit);
    }

    let mut communities = scoped.communities;
    communities.sort_by(|a, b| {
        finite_rank_score(b.rank_score)
            .total_cmp(&finite_rank_score(a.rank_score))
            .then_with(|| a.id.cmp(&b.id))
    });
    communities.truncate(limit);
    communities
}

/// Structural and topical evolution diff between two knowledge graph snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CommunityDiffReport {
    pub old_entities: usize,
    pub new_entities: usize,
    pub added_entities: Vec<String>,
    pub removed_entities: Vec<String>,
    pub emerging_communities: Vec<String>,
    pub growing_hubs: Vec<(String, usize, usize)>,
}

/// Compare two knowledge graph snapshots to detect entity churn, mention-count
/// growth among shared hubs (sorted by delta descending, top 10), and newly
/// emerging communities whose entities had `< 50%` overlap with any single
/// community in `old`.
pub fn compare_snapshots(
    old: &KnowledgeGraphSnapshot,
    new: &KnowledgeGraphSnapshot,
) -> CommunityDiffReport {
    let old_index = index_snapshot_entities(old);
    let new_index = index_snapshot_entities(new);

    let added_entities: Vec<String> = new_index
        .by_key
        .iter()
        .filter(|(key, _)| !old_index.by_key.contains_key(key.as_str()))
        .map(|(_, (name, _))| name.clone())
        .collect();

    let removed_entities: Vec<String> = old_index
        .by_key
        .iter()
        .filter(|(key, _)| !new_index.by_key.contains_key(key.as_str()))
        .map(|(_, (name, _))| name.clone())
        .collect();

    let mut growing_hubs: Vec<(String, usize, usize)> = new_index
        .by_key
        .iter()
        .filter_map(|(key, (new_name, new_mentions))| {
            let (_, old_mentions) = old_index.by_key.get(key)?;
            if new_mentions > old_mentions {
                Some((new_name.clone(), *old_mentions, *new_mentions))
            } else {
                None
            }
        })
        .collect();

    growing_hubs.sort_by(|a, b| {
        let delta_a = a.2.saturating_sub(a.1);
        let delta_b = b.2.saturating_sub(b.1);
        delta_b
            .cmp(&delta_a)
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    growing_hubs.truncate(MAX_GROWING_HUBS);

    let mut emerging_communities: Vec<String> = Vec::new();
    if !new.communities.is_empty() {
        // Inverted index: entity key -> old community indices containing that entity.
        // Avoids O(C_old * C_new) quadratic scans on large diffs.
        let mut old_key_to_comms: HashMap<String, Vec<usize>> = HashMap::new();
        for (old_idx, comm) in old.communities.iter().enumerate() {
            for key in community_entity_keys(comm, &old_index.id_to_key) {
                old_key_to_comms.entry(key).or_default().push(old_idx);
            }
        }

        let mut overlap_counts: HashMap<usize, usize> = HashMap::new();
        for comm in &new.communities {
            let new_set = community_entity_keys(comm, &new_index.id_to_key);
            if new_set.is_empty() {
                continue;
            }
            let mut has_majority_match = false;
            if !old_key_to_comms.is_empty() {
                overlap_counts.clear();
                'overlap: for key in &new_set {
                    if let Some(old_comms) = old_key_to_comms.get(key) {
                        for &old_idx in old_comms {
                            let count = overlap_counts.entry(old_idx).or_insert(0);
                            *count += 1;
                            if count.saturating_mul(2) >= new_set.len() {
                                has_majority_match = true;
                                break 'overlap;
                            }
                        }
                    }
                }
            }
            if !has_majority_match {
                let title = comm.title.trim();
                if title.is_empty() {
                    emerging_communities.push(format!("Community #{}", comm.id));
                } else {
                    emerging_communities.push(title.to_string());
                }
            }
        }
    }

    CommunityDiffReport {
        old_entities: old.entities.len(),
        new_entities: new.entities.len(),
        added_entities,
        removed_entities,
        emerging_communities,
        growing_hubs,
    }
}

/// Extract a frequency-ranked keyword cloud for a community in `snapshot`.
///
/// Aggregates distinctive tokens (via [`tokenize`]) across all entities belonging
/// to `community_id` (names, aliases, and descriptions) together with internal
/// edge relations and claims whose subject belongs to the community. Results are
/// sorted by frequency descending with ascending lexicographical tie-breaking,
/// and capped at `limit.clamp(1, 50)`.
///
/// Returns an empty vector if `community_id` does not match any community or
/// entity in `snapshot`.
pub fn extract_community_keywords(
    snapshot: &KnowledgeGraphSnapshot,
    community_id: usize,
    limit: usize,
) -> Vec<(String, usize)> {
    let mut member_ids: BTreeSet<&str> = BTreeSet::new();
    if let Some(community) = snapshot.communities.iter().find(|c| c.id == community_id) {
        for entity_id in &community.entity_ids {
            member_ids.insert(entity_id.as_str());
        }
    }
    for entity in &snapshot.entities {
        if entity.community_id == Some(community_id) {
            member_ids.insert(entity.id.as_str());
        }
    }

    if member_ids.is_empty() {
        return Vec::new();
    }

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_entity_ids: HashSet<&str> = HashSet::with_capacity(member_ids.len());

    for entity in &snapshot.entities {
        let eid = entity.id.as_str();
        if !member_ids.contains(eid) || !seen_entity_ids.insert(eid) {
            continue;
        }
        collect_community_tokens(&entity.name, &mut counts);
        for alias in &entity.aliases {
            collect_community_tokens(alias, &mut counts);
        }
        collect_community_tokens(&entity.description, &mut counts);
    }

    let mut seen_edge_ids: HashSet<&str> = HashSet::new();
    for edge in &snapshot.edges {
        if !edge.id.is_empty() && !seen_edge_ids.insert(edge.id.as_str()) {
            continue;
        }
        if member_ids.contains(edge.source_id.as_str())
            && member_ids.contains(edge.target_id.as_str())
        {
            collect_community_tokens(&edge.relation, &mut counts);
        }
    }

    let mut seen_claim_ids: HashSet<&str> = HashSet::new();
    for claim in &snapshot.claims {
        if !claim.id.is_empty() && !seen_claim_ids.insert(claim.id.as_str()) {
            continue;
        }
        if member_ids.contains(claim.subject_id.as_str()) {
            collect_community_tokens(&claim.predicate, &mut counts);
            collect_community_tokens(&claim.object_text, &mut counts);
        }
    }

    let cap = limit.clamp(1, MAX_COMMUNITY_KEYWORDS);
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(cap);
    ranked
}

fn collect_community_tokens(text: &str, counts: &mut BTreeMap<String, usize>) {
    if text.trim().is_empty() {
        return;
    }
    for token in tokenize(text) {
        let normalized = token.trim().to_lowercase();
        if normalized.chars().count() < 2
            || normalized
                .chars()
                .all(|ch| ch.is_ascii_digit() || ('\u{0E50}'..='\u{0E59}').contains(&ch))
        {
            continue;
        }
        *counts.entry(normalized).or_insert(0) += 1;
    }
}

struct SnapshotEntityIndex<'a> {
    by_key: BTreeMap<String, (String, usize)>,
    id_to_key: HashMap<&'a str, String>,
}

fn index_snapshot_entities(snapshot: &KnowledgeGraphSnapshot) -> SnapshotEntityIndex<'_> {
    let mut by_key: BTreeMap<String, (String, usize)> = BTreeMap::new();
    let mut id_to_key: HashMap<&str, String> = HashMap::with_capacity(snapshot.entities.len());

    for entity in &snapshot.entities {
        let key = normalized_entity_key(entity);
        id_to_key.insert(entity.id.as_str(), key.clone());
        if key.is_empty() {
            continue;
        }
        let display = entity_display_name(entity).to_string();
        by_key
            .entry(key)
            .and_modify(|(_, count)| *count = count.saturating_add(entity.mention_count))
            .or_insert((display, entity.mention_count));
    }

    SnapshotEntityIndex { by_key, id_to_key }
}

fn normalized_entity_key(entity: &GraphEntity) -> String {
    let key = collapse_whitespace(&entity.canonical_key).to_lowercase();
    if !key.is_empty() {
        return key;
    }
    let name = collapse_whitespace(&entity.name).to_lowercase();
    if !name.is_empty() {
        return name;
    }
    collapse_whitespace(&entity.id).to_lowercase()
}

fn community_entity_keys(
    community: &GraphCommunity,
    id_to_key: &HashMap<&str, String>,
) -> HashSet<String> {
    if community.entity_ids.is_empty() {
        community
            .top_entities
            .iter()
            .map(|name| collapse_whitespace(name).to_lowercase())
            .filter(|name| !name.is_empty())
            .collect()
    } else {
        community
            .entity_ids
            .iter()
            .filter_map(|eid| {
                let key = id_to_key
                    .get(eid.as_str())
                    .cloned()
                    .unwrap_or_else(|| collapse_whitespace(eid).to_lowercase());
                (!key.is_empty()).then_some(key)
            })
            .collect()
    }
}

fn build_entity_index(entities: &[GraphEntity]) -> HashMap<&str, usize> {
    entities
        .iter()
        .enumerate()
        .map(|(idx, entity)| (entity.id.as_str(), idx))
        .collect()
}

fn build_undirected_adjacency(
    entity_count: usize,
    edges: &[GraphEdge],
    entity_index: &HashMap<&str, usize>,
) -> Vec<BTreeMap<usize, f64>> {
    let mut adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); entity_count];
    for edge in edges {
        let Some(&src) = entity_index.get(edge.source_id.as_str()) else {
            continue;
        };
        let Some(&dst) = entity_index.get(edge.target_id.as_str()) else {
            continue;
        };
        if src == dst {
            continue;
        }
        let weight = sanitize_edge_weight(edge.weight);
        *adj[src].entry(dst).or_insert(0.0) += weight;
        *adj[dst].entry(src).or_insert(0.0) += weight;
    }
    adj
}

fn weighted_meta_label_propagation(
    communities: &[GraphCommunity],
    meta_adj: &[BTreeMap<usize, f64>],
    max_iterations: usize,
) -> Vec<usize> {
    let m = communities.len();
    let scores: Vec<f64> = communities
        .iter()
        .map(|c| sanitize_non_negative(c.rank_score))
        .collect();
    let max_score = scores.iter().copied().fold(0.0_f64, f64::max);
    let score_norm: Vec<f64> = scores
        .iter()
        .map(|&s| {
            if max_score > 0.0 && max_score.is_finite() {
                s / max_score
            } else {
                0.0
            }
        })
        .collect();
    let weighted_degrees: Vec<f64> = meta_adj
        .iter()
        .map(|neighbors| neighbors.values().copied().sum())
        .collect();

    let mut labels: Vec<usize> = (0..m).collect();

    let mut visit_order: Vec<usize> = (0..m).collect();
    visit_order.sort_by(|&a, &b| {
        scores[a]
            .total_cmp(&scores[b])
            .then_with(|| weighted_degrees[a].total_cmp(&weighted_degrees[b]))
            .then_with(|| meta_adj[a].len().cmp(&meta_adj[b].len()))
            .then_with(|| communities[b].id.cmp(&communities[a].id))
    });

    let mut label_scores: BTreeMap<usize, f64> = BTreeMap::new();
    let mut seen_states: HashSet<Vec<usize>> = HashSet::with_capacity(max_iterations.min(64));
    seen_states.insert(labels.clone());

    for _ in 0..max_iterations {
        let mut changed = 0usize;

        for &u in &visit_order {
            if meta_adj[u].is_empty() {
                continue;
            }

            label_scores.clear();
            for (&v, &edge_w) in &meta_adj[u] {
                if !edge_w.is_finite() || edge_w <= 0.0 {
                    continue;
                }
                let vote = edge_w * (1.0 + 0.5 * score_norm[v]);
                if vote.is_finite() && vote > 0.0 {
                    *label_scores.entry(labels[v]).or_insert(0.0) += vote;
                }
            }
            if label_scores.is_empty() {
                continue;
            }

            let best_score = label_scores
                .values()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if !best_score.is_finite() || best_score <= 0.0 {
                continue;
            }

            let current_label = labels[u];
            if label_scores
                .get(&current_label)
                .is_some_and(|&current_score| current_score >= best_score - SCORE_TIE_EPSILON)
            {
                continue;
            }

            let mut best_label = current_label;
            let mut found = false;
            for (&candidate_label, &score) in &label_scores {
                if score < best_score - SCORE_TIE_EPSILON {
                    continue;
                }
                let is_better = !found
                    || scores[candidate_label]
                        .total_cmp(&scores[best_label])
                        .then_with(|| {
                            weighted_degrees[candidate_label]
                                .total_cmp(&weighted_degrees[best_label])
                        })
                        .then_with(|| {
                            meta_adj[candidate_label]
                                .len()
                                .cmp(&meta_adj[best_label].len())
                        })
                        .then_with(|| {
                            communities[best_label]
                                .id
                                .cmp(&communities[candidate_label].id)
                        })
                        == Ordering::Greater;
                if is_better {
                    best_label = candidate_label;
                    found = true;
                }
            }

            if found && best_label != current_label {
                labels[u] = best_label;
                changed += 1;
            }
        }

        if changed == 0 || !seen_states.insert(labels.clone()) {
            break;
        }
    }

    labels
}

fn synthesize_super_community(
    child_cids: &[usize],
    level0: &[GraphCommunity],
    member_indices: &[usize],
    all_edge_indices: &[usize],
    cross_edge_indices: &[usize],
    snapshot: &KnowledgeGraphSnapshot,
    entity_index: &HashMap<&str, usize>,
) -> GraphCommunity {
    let entity_ids: Vec<String> = member_indices
        .iter()
        .map(|&idx| snapshot.entities[idx].id.clone())
        .collect();

    let mut top_entities: Vec<String> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    for &cid in child_cids {
        if top_entities.len() >= MAX_TOP_ENTITIES {
            break;
        }
        if let Some(hub) = level0[cid].top_entities.first() {
            let name = collapse_whitespace(hub);
            let key = name.to_lowercase();
            if !name.is_empty() && seen_names.insert(key) {
                top_entities.push(name);
            }
        }
    }
    for &idx in member_indices {
        if top_entities.len() >= MAX_TOP_ENTITIES {
            break;
        }
        let name = collapse_whitespace(entity_display_name(&snapshot.entities[idx]));
        let key = name.to_lowercase();
        if !name.is_empty() && seen_names.insert(key) {
            top_entities.push(name);
        }
    }

    let mut unique_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut relation_stats: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut internal_edge_weight = 0.0;

    for &edge_idx in all_edge_indices {
        let edge = &snapshot.edges[edge_idx];
        let (Some(&src), Some(&dst)) = (
            entity_index.get(edge.source_id.as_str()),
            entity_index.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        let pair = if src < dst { (src, dst) } else { (dst, src) };
        unique_pairs.insert(pair);

        let weight = sanitize_edge_weight(edge.weight);
        internal_edge_weight += weight;

        let rel = collapse_whitespace(&edge.relation);
        if !rel.is_empty() {
            let entry = relation_stats.entry(rel).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += weight;
        }
    }

    let mut relation_entries: Vec<(String, usize, f64)> = relation_stats
        .into_iter()
        .map(|(rel, (count, weight))| (rel, count, weight))
        .collect();
    relation_entries.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let top_relations: Vec<String> = relation_entries
        .into_iter()
        .take(MAX_TOP_RELATIONS)
        .map(|(rel, _, _)| rel)
        .collect();

    let n = member_indices.len();
    let density = if n < 2 {
        0.0
    } else {
        let possible_edges = (n as f64) * ((n - 1) as f64);
        ((2.0 * (unique_pairs.len() as f64)) / possible_edges).clamp(0.0, 1.0)
    };

    let mut cross_edge_weight = 0.0;
    let mut sorted_cross: Vec<usize> = cross_edge_indices.to_vec();
    for &edge_idx in &sorted_cross {
        cross_edge_weight += sanitize_edge_weight(snapshot.edges[edge_idx].weight);
    }
    sorted_cross.sort_by(|&a, &b| {
        let ea = &snapshot.edges[a];
        let eb = &snapshot.edges[b];
        let wa = sanitize_edge_weight(ea.weight);
        let wb = sanitize_edge_weight(eb.weight);
        let pr_a = entity_index
            .get(ea.source_id.as_str())
            .map_or(0.0, |&i| sanitize_non_negative(snapshot.entities[i].pagerank))
            + entity_index
                .get(ea.target_id.as_str())
                .map_or(0.0, |&i| sanitize_non_negative(snapshot.entities[i].pagerank));
        let pr_b = entity_index
            .get(eb.source_id.as_str())
            .map_or(0.0, |&i| sanitize_non_negative(snapshot.entities[i].pagerank))
            + entity_index
                .get(eb.target_id.as_str())
                .map_or(0.0, |&i| sanitize_non_negative(snapshot.entities[i].pagerank));
        wb.total_cmp(&wa)
            .then_with(|| pr_b.total_cmp(&pr_a))
            .then_with(|| ea.relation.cmp(&eb.relation))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    let cross_findings: Vec<String> = sorted_cross
        .into_iter()
        .filter_map(|edge_idx| {
            let edge = &snapshot.edges[edge_idx];
            let (&src, &dst) = (
                entity_index.get(edge.source_id.as_str())?,
                entity_index.get(edge.target_id.as_str())?,
            );
            let src_name = entity_display_name(&snapshot.entities[src]);
            let dst_name = entity_display_name(&snapshot.entities[dst]);
            let rel = collapse_whitespace(&edge.relation);
            let rel_display = if rel.is_empty() {
                "related_to"
            } else {
                rel.as_str()
            };
            let raw = format!("{src_name} —[{rel_display}]→ {dst_name}");
            Some(truncate_chars(&raw, MAX_FINDING_CHARS))
        })
        .collect();

    let mut child_findings: Vec<String> = Vec::new();
    let max_child_len = child_cids
        .iter()
        .map(|&cid| level0[cid].key_findings.len())
        .max()
        .unwrap_or(0);
    for round in 0..max_child_len {
        for &cid in child_cids {
            if let Some(finding) = level0[cid].key_findings.get(round) {
                child_findings.push(finding.clone());
            }
        }
    }

    let key_findings = merge_key_findings(&cross_findings, &child_findings);

    let total_pagerank: f64 = member_indices
        .iter()
        .map(|&idx| sanitize_non_negative(snapshot.entities[idx].pagerank))
        .sum();
    let rank_score = sanitize_non_negative(
        ((n as f64).ln_1p() * 1.5)
            + (total_pagerank * 4.0)
            + (internal_edge_weight.ln_1p() * 1.2)
            + (cross_edge_weight.ln_1p() * 1.0)
            + ((child_cids.len() as f64).ln_1p() * 0.8),
    );

    let title = build_community_title(&top_entities);
    let child_titles: Vec<String> = child_cids
        .iter()
        .take(MAX_SUPER_CHILD_TITLES)
        .map(|&cid| level0[cid].title.clone())
        .collect();

    let summary_en = build_super_summary_en(
        child_cids.len(),
        n,
        &top_entities,
        &child_titles,
        &top_relations,
        &key_findings,
        density,
    );
    let summary_th = build_super_summary_th(
        child_cids.len(),
        n,
        &top_entities,
        &child_titles,
        &top_relations,
        &key_findings,
        density,
    );

    GraphCommunity {
        id: 0,
        level: 1,
        title,
        summary_en,
        summary_th,
        entity_ids,
        top_entities,
        top_relations,
        key_findings,
        density,
        rank_score,
    }
}

fn build_super_summary_en(
    child_count: usize,
    entity_count: usize,
    top_entities: &[String],
    child_titles: &[String],
    top_relations: &[String],
    key_findings: &[String],
    density: f64,
) -> String {
    let hubs = top_entities
        .iter()
        .take(4)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    let mut parts = vec![format!(
        "Super-community (Level 1) unifying {child_count} clusters ({entity_count} entities) anchored by {hubs} (density {density:.2})."
    )];

    if !child_titles.is_empty() {
        let themes = child_titles.join("; ");
        parts.push(format!("Child themes: {themes}."));
    }

    if !top_relations.is_empty() {
        let rels = top_relations
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("Cross-cluster & dominant relations: {rels}."));
    }

    if !key_findings.is_empty() {
        let findings = key_findings
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        parts.push(format!("Cross-cluster findings: {findings}."));
    }

    parts.join(" ")
}

fn build_super_summary_th(
    child_count: usize,
    entity_count: usize,
    top_entities: &[String],
    child_titles: &[String],
    top_relations: &[String],
    key_findings: &[String],
    density: f64,
) -> String {
    let hubs = top_entities
        .iter()
        .take(4)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    let mut parts = vec![format!(
        "กลุ่มความรู้ระดับมหภาค (Level 1) รวม {child_count} กลุ่มย่อย ({entity_count} เอนทิตี) โดยมีศูนย์กลางที่ {hubs} (ความหนาแน่น {density:.2})"
    )];

    if !child_titles.is_empty() {
        let themes = child_titles.join("; ");
        parts.push(format!("หัวข้อย่อยที่เชื่อมโยง: {themes}"));
    }

    if !top_relations.is_empty() {
        let rels = top_relations
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("ความสัมพันธ์หลักและข้ามกลุ่ม: {rels}"));
    }

    if !key_findings.is_empty() {
        let findings = key_findings
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        parts.push(format!("ข้อค้นพบสำคัญข้ามกลุ่ม: {findings}"));
    }

    parts.join(" · ")
}

/// Deterministic asynchronous Weighted Label Propagation with PageRank-weighted
/// neighbor influence and hub-preserving tie-breaking.
fn weighted_label_propagation(
    entities: &[GraphEntity],
    adj: &[BTreeMap<usize, f64>],
    pageranks: &[f64],
    weighted_degrees: &[f64],
    max_iterations: usize,
) -> Vec<usize> {
    let n = entities.len();
    let max_pr = pageranks.iter().copied().fold(0.0_f64, f64::max);
    let pr_norm: Vec<f64> = pageranks
        .iter()
        .map(|&pr| {
            if max_pr > 0.0 && max_pr.is_finite() {
                pr / max_pr
            } else {
                0.0
            }
        })
        .collect();

    let mut labels: Vec<usize> = (0..n).collect();

    // Process peripheral (low PageRank / low degree) nodes before high-centrality
    // hubs so spokes flow into stable hub labels and avoid two-cycle oscillation.
    let mut visit_order: Vec<usize> = (0..n).collect();
    visit_order.sort_by(|&a, &b| {
        pageranks[a]
            .total_cmp(&pageranks[b])
            .then_with(|| weighted_degrees[a].total_cmp(&weighted_degrees[b]))
            .then_with(|| adj[a].len().cmp(&adj[b].len()))
            .then_with(|| entities[a].canonical_key.cmp(&entities[b].canonical_key))
            .then_with(|| entities[a].id.cmp(&entities[b].id))
    });

    let mut label_scores: BTreeMap<usize, f64> = BTreeMap::new();
    let mut seen_states: HashSet<Vec<usize>> = HashSet::with_capacity(max_iterations.min(64));
    seen_states.insert(labels.clone());

    for _ in 0..max_iterations {
        let mut changed = 0usize;

        for &u in &visit_order {
            if adj[u].is_empty() {
                continue;
            }

            label_scores.clear();
            for (&v, &edge_w) in &adj[u] {
                if !edge_w.is_finite() || edge_w <= 0.0 {
                    continue;
                }
                let vote = edge_w * (1.0 + 0.5 * pr_norm[v]);
                if vote.is_finite() && vote > 0.0 {
                    *label_scores.entry(labels[v]).or_insert(0.0) += vote;
                }
            }
            if label_scores.is_empty() {
                continue;
            }

            let best_score = label_scores
                .values()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if !best_score.is_finite() || best_score <= 0.0 {
                continue;
            }

            let current_label = labels[u];
            // Retaining the current label when it is tied for the top score stops oscillation.
            if label_scores
                .get(&current_label)
                .is_some_and(|&current_score| current_score >= best_score - SCORE_TIE_EPSILON)
            {
                continue;
            }

            let mut best_label = current_label;
            let mut found = false;
            for (&candidate_label, &score) in &label_scores {
                if score < best_score - SCORE_TIE_EPSILON {
                    continue;
                }
                if !found
                    || is_better_label_anchor(
                        candidate_label,
                        best_label,
                        entities,
                        pageranks,
                        weighted_degrees,
                        adj,
                    )
                {
                    best_label = candidate_label;
                    found = true;
                }
            }

            if found && best_label != current_label {
                labels[u] = best_label;
                changed += 1;
            }
        }

        if changed == 0 || !seen_states.insert(labels.clone()) {
            break;
        }
    }

    labels
}

fn is_better_label_anchor(
    candidate: usize,
    incumbent: usize,
    entities: &[GraphEntity],
    pageranks: &[f64],
    weighted_degrees: &[f64],
    adj: &[BTreeMap<usize, f64>],
) -> bool {
    let ord = pageranks[candidate]
        .total_cmp(&pageranks[incumbent])
        .then_with(|| weighted_degrees[candidate].total_cmp(&weighted_degrees[incumbent]))
        .then_with(|| adj[candidate].len().cmp(&adj[incumbent].len()))
        .then_with(|| entities[incumbent].canonical_key.cmp(&entities[candidate].canonical_key))
        .then_with(|| entities[incumbent].id.cmp(&entities[candidate].id));
    ord == Ordering::Greater
}

#[allow(clippy::too_many_arguments)]
fn synthesize_community(
    member_indices: &[usize],
    edge_indices: &[usize],
    claim_indices: &[usize],
    entities: &[GraphEntity],
    edges: &[GraphEdge],
    claims: &[GraphClaim],
    entity_index: &HashMap<&str, usize>,
    pageranks: &[f64],
    total_pagerank: f64,
) -> GraphCommunity {
    let entity_ids: Vec<String> = member_indices
        .iter()
        .map(|&idx| entities[idx].id.clone())
        .collect();

    let mut top_entities: Vec<String> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();
    for &idx in member_indices {
        if top_entities.len() >= MAX_TOP_ENTITIES {
            break;
        }
        let name = collapse_whitespace(entity_display_name(&entities[idx]));
        let key = name.to_lowercase();
        if !name.is_empty() && seen_names.insert(key) {
            top_entities.push(name);
        }
    }

    // Aggregate internal edge stats: density, total weight, relation frequency.
    let mut unique_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut relation_stats: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut internal_edge_weight = 0.0;

    for &edge_idx in edge_indices {
        let edge = &edges[edge_idx];
        let (Some(&src), Some(&dst)) = (
            entity_index.get(edge.source_id.as_str()),
            entity_index.get(edge.target_id.as_str()),
        ) else {
            continue;
        };
        let pair = if src < dst { (src, dst) } else { (dst, src) };
        unique_pairs.insert(pair);

        let weight = sanitize_edge_weight(edge.weight);
        internal_edge_weight += weight;

        let rel = collapse_whitespace(&edge.relation);
        if !rel.is_empty() {
            let entry = relation_stats.entry(rel).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += weight;
        }
    }

    let mut relation_entries: Vec<(String, usize, f64)> = relation_stats
        .into_iter()
        .map(|(rel, (count, weight))| (rel, count, weight))
        .collect();
    relation_entries.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let top_relations: Vec<String> = relation_entries
        .into_iter()
        .take(MAX_TOP_RELATIONS)
        .map(|(rel, _, _)| rel)
        .collect();

    let n = member_indices.len();
    let density = if n < 2 {
        0.0
    } else {
        let possible_edges = (n as f64) * ((n - 1) as f64);
        ((2.0 * (unique_pairs.len() as f64)) / possible_edges).clamp(0.0, 1.0)
    };

    // Build top claim findings.
    let mut sorted_claims: Vec<usize> = claim_indices.to_vec();
    sorted_claims.sort_by(|&a, &b| {
        let ca = &claims[a];
        let cb = &claims[b];
        let conf_a = sanitize_non_negative(ca.confidence);
        let conf_b = sanitize_non_negative(cb.confidence);
        let pr_a = entity_index
            .get(ca.subject_id.as_str())
            .map_or(0.0, |&idx| pageranks[idx]);
        let pr_b = entity_index
            .get(cb.subject_id.as_str())
            .map_or(0.0, |&idx| pageranks[idx]);
        conf_b
            .total_cmp(&conf_a)
            .then_with(|| pr_b.total_cmp(&pr_a))
            .then_with(|| ca.id.cmp(&cb.id))
    });

    let claim_findings: Vec<String> = sorted_claims
        .into_iter()
        .filter_map(|claim_idx| {
            let claim = &claims[claim_idx];
            let subject_name = entity_index
                .get(claim.subject_id.as_str())
                .map_or(claim.subject_id.as_str(), |&idx| {
                    entity_display_name(&entities[idx])
                });
            let predicate = collapse_whitespace(&claim.predicate);
            let object = collapse_whitespace(&claim.object_text);
            if subject_name.is_empty() && predicate.is_empty() && object.is_empty() {
                return None;
            }
            let raw = [subject_name, predicate.as_str(), object.as_str()]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            Some(truncate_chars(&raw, MAX_FINDING_CHARS))
        })
        .collect();

    // Build highest-weight internal edge triple findings.
    let mut sorted_edges: Vec<usize> = edge_indices.to_vec();
    sorted_edges.sort_by(|&a, &b| {
        let ea = &edges[a];
        let eb = &edges[b];
        let wa = sanitize_edge_weight(ea.weight);
        let wb = sanitize_edge_weight(eb.weight);
        let pr_a = entity_index
            .get(ea.source_id.as_str())
            .map_or(0.0, |&idx| pageranks[idx])
            + entity_index
                .get(ea.target_id.as_str())
                .map_or(0.0, |&idx| pageranks[idx]);
        let pr_b = entity_index
            .get(eb.source_id.as_str())
            .map_or(0.0, |&idx| pageranks[idx])
            + entity_index
                .get(eb.target_id.as_str())
                .map_or(0.0, |&idx| pageranks[idx]);
        wb.total_cmp(&wa)
            .then_with(|| pr_b.total_cmp(&pr_a))
            .then_with(|| ea.relation.cmp(&eb.relation))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    let edge_findings: Vec<String> = sorted_edges
        .into_iter()
        .filter_map(|edge_idx| {
            let edge = &edges[edge_idx];
            let (&src, &dst) = (
                entity_index.get(edge.source_id.as_str())?,
                entity_index.get(edge.target_id.as_str())?,
            );
            let src_name = entity_display_name(&entities[src]);
            let dst_name = entity_display_name(&entities[dst]);
            let rel = collapse_whitespace(&edge.relation);
            let rel_display = if rel.is_empty() {
                "related_to"
            } else {
                rel.as_str()
            };
            let raw = format!("{src_name} —[{rel_display}]→ {dst_name}");
            Some(truncate_chars(&raw, MAX_FINDING_CHARS))
        })
        .collect();

    let key_findings = merge_key_findings(&claim_findings, &edge_findings);

    let rank_score = sanitize_non_negative(
        ((n as f64).ln_1p() * 1.5)
            + (total_pagerank * 4.0)
            + (internal_edge_weight.ln_1p() * 1.2)
            + ((claim_indices.len() as f64).ln_1p() * 0.8),
    );

    let title = build_community_title(&top_entities);
    let fallback_desc = member_indices.first().map_or_else(String::new, |&idx| {
        truncate_chars(&entities[idx].description, MAX_DESC_CHARS)
    });

    let summary_en = build_summary_en(
        n,
        &top_entities,
        &top_relations,
        &key_findings,
        density,
        &fallback_desc,
    );
    let summary_th = build_summary_th(
        n,
        &top_entities,
        &top_relations,
        &key_findings,
        density,
        &fallback_desc,
    );

    GraphCommunity {
        id: 0,
        level: 0,
        title,
        summary_en,
        summary_th,
        entity_ids,
        top_entities,
        top_relations,
        key_findings,
        density,
        rank_score,
    }
}

fn merge_key_findings(claim_findings: &[String], edge_findings: &[String]) -> Vec<String> {
    let mut merged: Vec<String> = Vec::with_capacity(MAX_KEY_FINDINGS);
    let mut seen: BTreeSet<String> = BTreeSet::new();

    // Reserve room for at least 2 edge triples when both claims and edges exist.
    let claim_quota = if edge_findings.is_empty() {
        MAX_KEY_FINDINGS
    } else {
        4usize.max(MAX_KEY_FINDINGS.saturating_sub(edge_findings.len()))
    };

    for finding in claim_findings {
        if merged.len() >= claim_quota {
            break;
        }
        if seen.insert(finding.to_lowercase()) {
            merged.push(finding.clone());
        }
    }

    for finding in edge_findings {
        if merged.len() >= MAX_KEY_FINDINGS {
            break;
        }
        if seen.insert(finding.to_lowercase()) {
            merged.push(finding.clone());
        }
    }

    // Backfill with remaining claims if deduplicated edges left unused slots.
    for finding in claim_findings {
        if merged.len() >= MAX_KEY_FINDINGS {
            break;
        }
        if seen.insert(finding.to_lowercase()) {
            merged.push(finding.clone());
        }
    }

    merged
}

fn build_community_title(top_entities: &[String]) -> String {
    let hubs: Vec<String> = top_entities
        .iter()
        .take(3)
        .map(|name| truncate_chars(name, MAX_TITLE_ENTITY_CHARS))
        .collect();

    match hubs.as_slice() {
        [] => "Untitled Community".to_string(),
        [a] => a.clone(),
        [a, b] => format!("{a} & {b}"),
        [a, b, c, ..] => format!("{a}, {b} & {c}"),
    }
}

fn build_summary_en(
    entity_count: usize,
    top_entities: &[String],
    top_relations: &[String],
    key_findings: &[String],
    density: f64,
    fallback_desc: &str,
) -> String {
    let hubs = top_entities
        .iter()
        .take(4)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
    let unit = if entity_count == 1 {
        "entity"
    } else {
        "entities"
    };

    let mut parts = vec![format!(
        "Community of {entity_count} {unit} anchored by {hubs} (density {density:.2})."
    )];

    if !top_relations.is_empty() {
        let rels = top_relations
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("Dominant relations: {rels}."));
    }

    if !key_findings.is_empty() {
        let findings = key_findings
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        parts.push(format!("Key findings: {findings}."));
    } else if !fallback_desc.is_empty() {
        parts.push(format!("Focus: {fallback_desc}."));
    } else {
        parts.push("Standalone node with no internal links recorded yet.".to_string());
    }

    parts.join(" ")
}

fn build_summary_th(
    entity_count: usize,
    top_entities: &[String],
    top_relations: &[String],
    key_findings: &[String],
    density: f64,
    fallback_desc: &str,
) -> String {
    let hubs = top_entities
        .iter()
        .take(4)
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");

    let mut parts = vec![format!(
        "กลุ่มความรู้จำนวน {entity_count} เอนทิตี โดยมีศูนย์กลางที่ {hubs} (ความหนาแน่น {density:.2})"
    )];

    if !top_relations.is_empty() {
        let rels = top_relations
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("ความสัมพันธ์หลัก: {rels}"));
    }

    if !key_findings.is_empty() {
        let findings = key_findings
            .iter()
            .take(3)
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        parts.push(format!("ข้อค้นพบสำคัญ: {findings}"));
    } else if !fallback_desc.is_empty() {
        parts.push(format!("รายละเอียดหลัก: {fallback_desc}"));
    } else {
        parts.push("เอนทิตีเดี่ยวที่ยังไม่มีความเชื่อมโยงภายในกลุ่ม".to_string());
    }

    parts.join(" · ")
}

fn compare_entities_hub_desc(
    a: &GraphEntity,
    b: &GraphEntity,
    pr_a: f64,
    pr_b: f64,
    adj_deg_a: usize,
    adj_deg_b: usize,
) -> Ordering {
    let deg_a = a.degree.max(adj_deg_a);
    let deg_b = b.degree.max(adj_deg_b);
    pr_b.total_cmp(&pr_a)
        .then_with(|| deg_b.cmp(&deg_a))
        .then_with(|| b.mention_count.cmp(&a.mention_count))
        .then_with(|| a.canonical_key.cmp(&b.canonical_key))
        .then_with(|| a.id.cmp(&b.id))
}

fn entity_display_name(entity: &GraphEntity) -> &str {
    let trimmed = entity.name.trim();
    if trimmed.is_empty() {
        entity.id.trim()
    } else {
        trimmed
    }
}

fn sanitize_non_negative(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value.min(MAX_FINITE_WEIGHT)
    } else {
        0.0
    }
}

fn sanitize_edge_weight(weight: f64) -> f64 {
    sanitize_non_negative(weight)
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let cleaned = collapse_whitespace(text);
    if max_chars == 0 {
        return String::new();
    }
    let count = cleaned.chars().count();
    if count <= max_chars {
        return cleaned;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = cleaned.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn normalized_token_set(text: &str) -> BTreeSet<String> {
    tokenize(text)
        .into_iter()
        .map(|token| token.trim().to_lowercase())
        .filter(|token| !token.is_empty())
        .collect()
}

fn field_overlap_score(
    field_text: &str,
    query_tokens: &BTreeSet<String>,
    query_norm: &str,
) -> f64 {
    if field_text.trim().is_empty() || query_tokens.is_empty() {
        return 0.0;
    }

    let field_lower = field_text.to_lowercase();
    let field_tokens = normalized_token_set(field_text);

    let mut matched = 0.0;
    for q_tok in query_tokens {
        if field_tokens.contains(q_tok) {
            matched += 1.0;
        } else if q_tok.chars().count() >= 3
            && (field_lower.contains(q_tok.as_str())
                || field_tokens.iter().any(|ft| {
                    ft.contains(q_tok.as_str())
                        || (ft.chars().count() >= 3 && q_tok.contains(ft.as_str()))
                }))
        {
            matched += 0.5;
        }
    }

    let coverage = matched / (query_tokens.len() as f64);
    let phrase_bonus = if !query_norm.is_empty()
        && query_norm.chars().count() >= 3
        && field_lower.contains(query_norm)
    {
        0.5
    } else {
        0.0
    };

    coverage + phrase_bonus
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainDocKind, EntityType};

    fn make_entity(id: &str, name: &str, pagerank: f64, degree: usize) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: name.to_lowercase(),
            entity_type: EntityType::Concept,
            aliases: Vec::new(),
            description: format!("Description for {name}"),
            namespaces: vec!["default".to_string()],
            source_doc_ids: vec!["doc-1".to_string()],
            source_chunk_ids: vec!["chunk-1".to_string()],
            mention_count: degree.max(1),
            degree,
            pagerank,
            community_id: None,
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    fn make_edge(id: &str, src: &str, dst: &str, relation: &str, weight: f64) -> GraphEdge {
        GraphEdge {
            id: id.to_string(),
            source_id: src.to_string(),
            target_id: dst.to_string(),
            relation: relation.to_string(),
            weight,
            evidence: Vec::new(),
            source_chunk_ids: vec!["chunk-1".to_string()],
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    fn make_claim(id: &str, subject_id: &str, predicate: &str, object: &str, conf: f64) -> GraphClaim {
        GraphClaim {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            predicate: predicate.to_string(),
            object_text: object.to_string(),
            confidence: conf,
            source_chunk_id: "chunk-1".to_string(),
            timestamp: "2026-01-01T00:00:00Z".to_string(),
        }
    }

    fn build_two_cluster_snapshot() -> KnowledgeGraphSnapshot {
        // Cluster A: Rust backend stack (higher total PageRank)
        // Cluster B: ML fine-tuning stack (slightly lower total PageRank)
        // Connected by one weak bridge edge.
        KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-rust", "Rust", 0.30, 3),
                make_entity("e-tokio", "Tokio", 0.14, 3),
                make_entity("e-axum", "Axum", 0.12, 4),
                make_entity("e-serde", "Serde", 0.10, 3),
                make_entity("e-pytorch", "PyTorch", 0.22, 3),
                make_entity("e-lora", "LoRA", 0.11, 3),
                make_entity("e-qwen", "Qwen", 0.10, 4),
                make_entity("e-unsloth", "Unsloth", 0.08, 3),
            ],
            edges: vec![
                // Cluster A dense clique (weight 3.0)
                make_edge("ed-1", "e-rust", "e-tokio", "powers", 3.0),
                make_edge("ed-2", "e-rust", "e-axum", "powers", 3.0),
                make_edge("ed-3", "e-rust", "e-serde", "uses", 2.5),
                make_edge("ed-4", "e-tokio", "e-axum", "runs", 2.5),
                make_edge("ed-5", "e-tokio", "e-serde", "uses", 2.0),
                make_edge("ed-6", "e-axum", "e-serde", "uses", 2.5),
                // Cluster B dense clique (weight 3.0)
                make_edge("ed-7", "e-pytorch", "e-lora", "trains_with", 3.0),
                make_edge("ed-8", "e-pytorch", "e-qwen", "trains", 3.0),
                make_edge("ed-9", "e-pytorch", "e-unsloth", "accelerates", 2.5),
                make_edge("ed-10", "e-lora", "e-qwen", "adapts", 2.5),
                make_edge("ed-11", "e-lora", "e-unsloth", "optimized_by", 2.0),
                make_edge("ed-12", "e-qwen", "e-unsloth", "optimized_by", 2.5),
                // Weak inter-cluster bridge
                make_edge("ed-bridge", "e-axum", "e-qwen", "serves", 0.3),
            ],
            claims: vec![
                make_claim(
                    "c-1",
                    "e-rust",
                    "guarantees",
                    "memory-safe async HTTP serving via Axum and Tokio",
                    0.95,
                ),
                make_claim(
                    "c-2",
                    "e-pytorch",
                    "enables",
                    "low-rank fine-tuning of Qwen models with LoRA",
                    0.92,
                ),
            ],
            communities: Vec::new(),
        }
    }

    #[test]
    fn separates_two_cluster_graph_cleanly_and_deterministically() {
        let mut snap_a = build_two_cluster_snapshot();
        let mut snap_b = build_two_cluster_snapshot();

        let communities_a = detect_and_summarize_communities(&mut snap_a, 20);
        let communities_b = detect_and_summarize_communities(&mut snap_b, 20);

        assert_eq!(communities_a.len(), 2);
        assert_eq!(snap_a.communities.len(), 2);

        // Verify deterministic output across repeated runs.
        assert_eq!(communities_a[0].id, communities_b[0].id);
        assert_eq!(communities_a[0].title, communities_b[0].title);
        assert_eq!(communities_a[0].entity_ids, communities_b[0].entity_ids);
        assert_eq!(communities_a[1].entity_ids, communities_b[1].entity_ids);
        assert_eq!(communities_a[0].summary_en, communities_b[0].summary_en);
        assert_eq!(communities_a[0].summary_th, communities_b[0].summary_th);

        // Contiguous IDs 0 and 1 assigned to every entity.
        assert_eq!(communities_a[0].id, 0);
        assert_eq!(communities_a[1].id, 1);
        for entity in &snap_a.entities {
            assert!(matches!(entity.community_id, Some(0 | 1)));
        }

        // Cluster A (higher total PageRank) should be community 0, Cluster B community 1.
        let rust_set: BTreeSet<&str> = ["e-rust", "e-tokio", "e-axum", "e-serde"]
            .into_iter()
            .collect();
        let ml_set: BTreeSet<&str> = ["e-pytorch", "e-lora", "e-qwen", "e-unsloth"]
            .into_iter()
            .collect();

        let c0_set: BTreeSet<&str> = communities_a[0]
            .entity_ids
            .iter()
            .map(String::as_str)
            .collect();
        let c1_set: BTreeSet<&str> = communities_a[1]
            .entity_ids
            .iter()
            .map(String::as_str)
            .collect();

        assert_eq!(c0_set, rust_set);
        assert_eq!(c1_set, ml_set);

        // Both cliques have 6 internal edges across 4 nodes -> density = 1.0.
        assert!((communities_a[0].density - 1.0).abs() < 1e-9);
        assert!((communities_a[1].density - 1.0).abs() < 1e-9);

        // Hub entities sorted by PageRank descending.
        assert_eq!(communities_a[0].top_entities[0], "Rust");
        assert_eq!(communities_a[1].top_entities[0], "PyTorch");
        assert!(communities_a[0].title.contains("Rust"));
        assert!(communities_a[1].title.contains("PyTorch"));

        // Dominant relations & key findings populated (both claims and edge triples).
        assert!(!communities_a[0].top_relations.is_empty());
        assert_eq!(communities_a[0].top_relations[0], "uses");
        assert!(communities_a[0].key_findings.len() <= MAX_KEY_FINDINGS);
        assert!(communities_a[0]
            .key_findings
            .iter()
            .any(|f| f.contains("memory-safe")));
        assert!(communities_a[0]
            .key_findings
            .iter()
            .any(|f| f.contains("—[")));
    }

    #[test]
    fn synthesizes_bilingual_reports_and_handles_thai_utf8() {
        let mut snap = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-th-1", "ระบบฝึกสอนโมเดลภาษาไทย", 0.4, 1),
                make_entity("e-th-2", "ชุดข้อมูลคำถามคำตอบภาษาไทย", 0.2, 1),
            ],
            edges: vec![make_edge(
                "ed-th-1",
                "e-th-1",
                "e-th-2",
                "ใช้ชุดข้อมูล",
                2.0,
            )],
            claims: vec![make_claim(
                "c-th-1",
                "e-th-1",
                "รองรับ",
                "การประมวลผลข้อความภาษาไทยแบบปลอดภัยต่อ UTF-8",
                0.9,
            )],
            communities: Vec::new(),
        };

        let communities = detect_and_summarize_communities(&mut snap, 0);
        assert_eq!(communities.len(), 1);
        let c = &communities[0];

        assert!(c.summary_en.contains("Community of 2 entities"));
        assert!(c.summary_en.contains("ระบบฝึกสอนโมเดลภาษาไทย"));
        assert!(c.summary_en.contains("Dominant relations"));
        assert!(c.summary_en.contains("Key findings"));

        assert!(c.summary_th.contains("กลุ่มความรู้จำนวน 2 เอนทิตี"));
        assert!(c.summary_th.contains("ระบบฝึกสอนโมเดลภาษาไทย"));
        assert!(c.summary_th.contains("ความสัมพันธ์หลัก"));
        assert!(c.summary_th.contains("ข้อค้นพบสำคัญ"));

        // Verify UTF-8 safe truncation on Thai strings.
        let truncated = truncate_chars("ทดสอบการตัดข้อความภาษาไทยให้ไม่พังกลางอักขระ", 10);
        assert_eq!(truncated.chars().count(), 10);
        assert!(truncated.ends_with('…'));
    }

    #[test]
    fn ranks_communities_for_english_thai_and_empty_queries() {
        let mut snap = build_two_cluster_snapshot();
        let communities = detect_and_summarize_communities(&mut snap, 25);

        let ml_ranked = rank_communities_for_query(&communities, "LoRA fine-tuning Qwen PyTorch", 1);
        assert_eq!(ml_ranked.len(), 1);
        assert!(ml_ranked[0].title.contains("PyTorch"));

        let rust_ranked = rank_communities_for_query(&communities, "Axum Tokio async HTTP", 2);
        assert_eq!(rust_ranked.len(), 2);
        assert!(rust_ranked[0].title.contains("Rust"));

        // top_k = 0 clamps to 1 and blank query falls back to rank_score order.
        let fallback = rank_communities_for_query(&communities, "   ", 0);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].id, 0);

        // Empty communities slice returns empty vector.
        assert!(rank_communities_for_query(&[], "Rust", 5).is_empty());

        // Thai query matches community with Thai entities and summaries.
        let mut bilingual = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-en", "Docker", 0.3, 0),
                make_entity("e-th", "ระบบค้นคืนความรู้ภาษาไทย", 0.2, 0),
            ],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        let bi_communities = detect_and_summarize_communities(&mut bilingual, 10);
        let th_ranked = rank_communities_for_query(&bi_communities, "ความรู้ภาษาไทย", 1);
        assert_eq!(th_ranked.len(), 1);
        assert!(th_ranked[0].title.contains("ระบบค้นคืนความรู้ภาษาไทย"));
    }

    #[test]
    fn handles_empty_and_isolated_snapshots_safely() {
        let mut empty = KnowledgeGraphSnapshot::default();
        assert!(detect_and_summarize_communities(&mut empty, 100).is_empty());
        assert!(empty.communities.is_empty());

        let mut isolated = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-1", "Alpha", 0.5, 0),
                make_entity("e-2", "Beta", 0.1, 0),
            ],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };

        let communities = detect_and_summarize_communities(&mut isolated, 10);
        assert_eq!(communities.len(), 2);
        assert_eq!(communities[0].density, 0.0);
        assert_eq!(communities[1].density, 0.0);
        assert_eq!(isolated.entities[0].community_id, Some(0));
        assert_eq!(isolated.entities[1].community_id, Some(1));
        assert!(communities[0].summary_en.contains("1 entity"));
        assert!(communities[0].summary_th.contains("1 เอนทิตี"));
    }

    fn make_typed_entity(
        id: &str,
        name: &str,
        entity_type: EntityType,
        pagerank: f64,
        degree: usize,
    ) -> GraphEntity {
        let mut entity = make_entity(id, name, pagerank, degree);
        entity.entity_type = entity_type;
        entity
    }

    fn build_four_cluster_snapshot() -> KnowledgeGraphSnapshot {
        KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                // Cluster 0: Rust backend
                make_typed_entity("e-rust", "Rust", EntityType::Tool, 0.20, 2),
                make_typed_entity("e-axum", "Axum", EntityType::Tool, 0.12, 3),
                make_typed_entity("e-tokio", "Tokio", EntityType::Tool, 0.10, 2),
                // Cluster 1: Deployment infra
                make_typed_entity("e-docker", "Docker", EntityType::Tool, 0.16, 3),
                make_typed_entity("e-k8s", "Kubernetes", EntityType::Project, 0.11, 3),
                make_typed_entity("e-nginx", "Nginx", EntityType::Tool, 0.09, 2),
                // Cluster 2: ML fine-tuning
                make_typed_entity("e-pytorch", "PyTorch", EntityType::Tool, 0.15, 2),
                make_typed_entity("e-qwen", "Qwen", EntityType::Model, 0.10, 4),
                make_typed_entity("e-lora", "LoRA", EntityType::Concept, 0.08, 2),
                // Cluster 3: Data pipeline
                make_typed_entity("e-datasets", "Datasets", EntityType::Project, 0.13, 3),
                make_typed_entity("e-parquet", "Parquet", EntityType::Concept, 0.07, 2),
                make_typed_entity("e-tokenizer", "Tokenizer", EntityType::Concept, 0.06, 2),
            ],
            edges: vec![
                // Cluster 0 clique
                make_edge("ed-c0-1", "e-rust", "e-axum", "powers", 4.0),
                make_edge("ed-c0-2", "e-rust", "e-tokio", "powers", 4.0),
                make_edge("ed-c0-3", "e-axum", "e-tokio", "runs_on", 4.0),
                // Cluster 1 clique
                make_edge("ed-c1-1", "e-docker", "e-k8s", "orchestrated_by", 4.0),
                make_edge("ed-c1-2", "e-docker", "e-nginx", "proxies", 4.0),
                make_edge("ed-c1-3", "e-k8s", "e-nginx", "routes_to", 4.0),
                // Cluster 2 clique
                make_edge("ed-c2-1", "e-pytorch", "e-qwen", "trains", 4.0),
                make_edge("ed-c2-2", "e-pytorch", "e-lora", "uses", 4.0),
                make_edge("ed-c2-3", "e-qwen", "e-lora", "adapted_by", 4.0),
                // Cluster 3 clique
                make_edge("ed-c3-1", "e-datasets", "e-parquet", "stores_as", 4.0),
                make_edge("ed-c3-2", "e-datasets", "e-tokenizer", "feeds", 4.0),
                make_edge("ed-c3-3", "e-parquet", "e-tokenizer", "tokenized_by", 4.0),
                // Cross-cluster bridges forming two Level-1 macro-themes
                make_edge("ed-b-1", "e-axum", "e-docker", "deploys_on", 0.9),
                make_edge("ed-b-2", "e-qwen", "e-datasets", "trained_on", 0.9),
                make_edge("ed-b-3", "e-k8s", "e-qwen", "hosts_model", 0.2),
            ],
            claims: vec![
                make_claim(
                    "c-rust",
                    "e-rust",
                    "serves",
                    "low-latency APIs via Axum and Tokio",
                    0.95,
                ),
                make_claim(
                    "c-qwen",
                    "e-pytorch",
                    "fine_tunes",
                    "Qwen weights with LoRA adapters",
                    0.92,
                ),
            ],
            communities: Vec::new(),
        }
    }

    #[test]
    fn builds_hierarchical_level0_and_level1_communities_on_four_clusters() {
        let mut snap_a = build_four_cluster_snapshot();
        let mut snap_b = build_four_cluster_snapshot();

        let all_a = build_hierarchical_communities(&mut snap_a, 25);
        let all_b = build_hierarchical_communities(&mut snap_b, 25);

        assert_eq!(all_a.len(), snap_a.communities.len());
        assert_eq!(all_a.len(), all_b.len());

        let level0: Vec<&GraphCommunity> = all_a.iter().filter(|c| c.level == 0).collect();
        let level1: Vec<&GraphCommunity> = all_a.iter().filter(|c| c.level == 1).collect();

        assert_eq!(level0.len(), 4);
        assert_eq!(level1.len(), 2);

        // Contiguous IDs across Level 0 (0..4) and Level 1 (4..6).
        for (expected_id, comm) in all_a.iter().enumerate() {
            assert_eq!(comm.id, expected_id);
            assert_eq!(comm.id, all_b[expected_id].id);
            assert_eq!(comm.entity_ids, all_b[expected_id].entity_ids);
        }

        // Entities keep their fine-grained Level-0 community IDs.
        for entity in &snap_a.entities {
            assert!(matches!(entity.community_id, Some(0..=3)));
        }

        // Each Level-1 super-community merges two 3-node clusters (6 entities total),
        // with bilingual EN & TH summaries and cross-cluster bridge findings.
        for super_comm in &level1 {
            assert_eq!(super_comm.entity_ids.len(), 6);
            assert!(super_comm.density.is_finite() && super_comm.density > 0.0);
            assert!(super_comm.rank_score.is_finite() && super_comm.rank_score > 0.0);
            assert!(super_comm.summary_en.contains("Super-community (Level 1)"));
            assert!(super_comm
                .summary_th
                .contains("กลุ่มความรู้ระดับมหภาค (Level 1)"));
            assert!(!super_comm.top_entities.is_empty());
            assert!(!super_comm.key_findings.is_empty());
        }

        assert!(level1
            .iter()
            .any(|c| c.key_findings.iter().any(|f| f.contains("deploys_on"))));
        assert!(level1
            .iter()
            .any(|c| c.key_findings.iter().any(|f| f.contains("trained_on"))));

        // Fewer than 4 Level-0 clusters produces only Level-0 communities.
        let mut two_cluster = build_two_cluster_snapshot();
        let two_all = build_hierarchical_communities(&mut two_cluster, 20);
        assert_eq!(two_all.len(), 2);
        assert!(two_all.iter().all(|c| c.level == 0));
    }

    #[test]
    fn computes_finite_graph_health_metrics_for_clustered_and_empty_graphs() {
        let mut snap = build_four_cluster_snapshot();
        snap.entities.push(make_typed_entity(
            "e-orphan",
            "OrphanNote",
            EntityType::Person,
            0.01,
            0,
        ));
        build_hierarchical_communities(&mut snap, 25);

        let metrics = graph_health_metrics(&snap);
        assert_eq!(metrics["entities_count"], 13);
        assert_eq!(metrics["edges_count"], 15);
        assert_eq!(metrics["unique_edges_count"], 15);
        assert_eq!(metrics["connected_components"], 2);
        assert_eq!(metrics["isolated_entities"], 1);
        assert_eq!(metrics["level0_communities_count"], 5);
        assert_eq!(metrics["level1_communities_count"], 2);

        let modularity = metrics["modularity"].as_f64().unwrap();
        let avg_degree = metrics["average_degree"].as_f64().unwrap();
        let density = metrics["density"].as_f64().unwrap();
        assert!(modularity.is_finite() && modularity > 0.5 && modularity <= 1.0);
        assert!(avg_degree.is_finite() && avg_degree > 2.0);
        assert!(density.is_finite() && density > 0.0 && density < 1.0);

        let top_hubs = metrics["top_bridges_and_hubs"].as_array().unwrap();
        assert_eq!(top_hubs.len(), 5);
        assert!(top_hubs
            .iter()
            .any(|h| h["cross_community_edges"].as_u64().unwrap_or(0) > 0));

        let breakdown = metrics["entity_type_breakdown"].as_object().unwrap();
        assert_eq!(breakdown["tool"], 6);
        assert_eq!(breakdown["concept"], 3);
        assert_eq!(breakdown["project"], 2);
        assert_eq!(breakdown["model"], 1);
        assert_eq!(breakdown["person"], 1);

        // Empty snapshot yields finite zeroes and empty collections.
        let empty_metrics = graph_health_metrics(&KnowledgeGraphSnapshot::default());
        assert_eq!(empty_metrics["entities_count"], 0);
        assert_eq!(empty_metrics["connected_components"], 0);
        assert_eq!(empty_metrics["isolated_entities"], 0);
        let empty_mod = empty_metrics["modularity"].as_f64().unwrap();
        let empty_deg = empty_metrics["average_degree"].as_f64().unwrap();
        assert!(empty_mod.is_finite() && empty_mod.abs() < 1e-12);
        assert!(empty_deg.is_finite() && empty_deg.abs() < 1e-12);
        assert!(empty_metrics["top_bridges_and_hubs"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(empty_metrics["entity_type_breakdown"]
            .as_object()
            .unwrap()
            .is_empty());
    }

    fn make_entity_with_mentions(
        id: &str,
        name: &str,
        pagerank: f64,
        degree: usize,
        mention_count: usize,
    ) -> GraphEntity {
        let mut entity = make_entity(id, name, pagerank, degree);
        entity.mention_count = mention_count;
        entity
    }

    fn make_community(id: usize, title: &str, entity_ids: &[&str]) -> GraphCommunity {
        GraphCommunity {
            id,
            level: 0,
            title: title.to_string(),
            summary_en: String::new(),
            summary_th: String::new(),
            entity_ids: entity_ids.iter().map(|s| (*s).to_string()).collect(),
            top_entities: Vec::new(),
            top_relations: Vec::new(),
            key_findings: Vec::new(),
            density: 0.0,
            rank_score: 0.0,
        }
    }

    #[test]
    fn compare_snapshots_detects_churn_growing_hubs_and_emerging_communities() {
        let mut old = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity_with_mentions("e-rust", "Rust", 0.30, 3, 3),
                make_entity_with_mentions("e-tokio", "Tokio", 0.14, 3, 2),
                make_entity_with_mentions("e-axum", "Axum", 0.12, 3, 4),
                make_entity_with_mentions("e-serde", "Serde", 0.10, 3, 2),
                make_entity_with_mentions("e-pytorch", "PyTorch", 0.22, 3, 4),
                make_entity_with_mentions("e-lora", "LoRA", 0.11, 3, 2),
                make_entity_with_mentions("e-qwen", "Qwen", 0.10, 3, 3),
                make_entity_with_mentions("e-legacy", "LegacyTool", 0.08, 3, 1),
            ],
            edges: vec![
                make_edge("ed-1", "e-rust", "e-tokio", "powers", 3.0),
                make_edge("ed-2", "e-rust", "e-axum", "powers", 3.0),
                make_edge("ed-3", "e-rust", "e-serde", "uses", 3.0),
                make_edge("ed-4", "e-tokio", "e-axum", "runs", 3.0),
                make_edge("ed-5", "e-tokio", "e-serde", "uses", 3.0),
                make_edge("ed-6", "e-axum", "e-serde", "uses", 3.0),
                make_edge("ed-7", "e-pytorch", "e-lora", "trains_with", 3.0),
                make_edge("ed-8", "e-pytorch", "e-qwen", "trains", 3.0),
                make_edge("ed-9", "e-pytorch", "e-legacy", "uses", 3.0),
                make_edge("ed-10", "e-lora", "e-qwen", "adapts", 3.0),
                make_edge("ed-11", "e-lora", "e-legacy", "uses", 3.0),
                make_edge("ed-12", "e-qwen", "e-legacy", "uses", 3.0),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        detect_and_summarize_communities(&mut old, 20);

        let mut new = KnowledgeGraphSnapshot {
            version: 2,
            built_at: "2026-02-01T00:00:00Z".to_string(),
            entities: vec![
                // Rust ID changes across rebuild, but canonical_key stays "rust".
                make_entity_with_mentions("e-rust-v2", "Rust", 0.35, 3, 15),
                make_entity_with_mentions("e-tokio", "Tokio", 0.14, 3, 2),
                make_entity_with_mentions("e-axum", "Axum", 0.12, 3, 2),
                make_entity_with_mentions("e-serde", "Serde", 0.10, 3, 2),
                make_entity_with_mentions("e-pytorch", "PyTorch", 0.22, 3, 6),
                make_entity_with_mentions("e-lora", "LoRA", 0.11, 3, 2),
                make_entity_with_mentions("e-qwen", "Qwen", 0.15, 3, 10),
                make_entity_with_mentions("e-unsloth", "Unsloth", 0.09, 3, 5),
                // Brand-new third cluster.
                make_entity_with_mentions("e-kafka", "Kafka", 0.25, 2, 8),
                make_entity_with_mentions("e-redis", "Redis", 0.18, 2, 6),
                make_entity_with_mentions("e-clickhouse", "ClickHouse", 0.16, 2, 4),
            ],
            edges: vec![
                make_edge("ed-1", "e-rust-v2", "e-tokio", "powers", 3.0),
                make_edge("ed-2", "e-rust-v2", "e-axum", "powers", 3.0),
                make_edge("ed-3", "e-rust-v2", "e-serde", "uses", 3.0),
                make_edge("ed-4", "e-tokio", "e-axum", "runs", 3.0),
                make_edge("ed-5", "e-tokio", "e-serde", "uses", 3.0),
                make_edge("ed-6", "e-axum", "e-serde", "uses", 3.0),
                make_edge("ed-7", "e-pytorch", "e-lora", "trains_with", 3.0),
                make_edge("ed-8", "e-pytorch", "e-qwen", "trains", 3.0),
                make_edge("ed-9", "e-pytorch", "e-unsloth", "accelerates", 3.0),
                make_edge("ed-10", "e-lora", "e-qwen", "adapts", 3.0),
                make_edge("ed-11", "e-lora", "e-unsloth", "optimized_by", 3.0),
                make_edge("ed-12", "e-qwen", "e-unsloth", "optimized_by", 3.0),
                make_edge("ed-13", "e-kafka", "e-redis", "streams_to", 3.0),
                make_edge("ed-14", "e-kafka", "e-clickhouse", "ingests_into", 3.0),
                make_edge("ed-15", "e-redis", "e-clickhouse", "caches_for", 3.0),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        detect_and_summarize_communities(&mut new, 20);

        let report = compare_snapshots(&old, &new);

        assert_eq!(report.old_entities, 8);
        assert_eq!(report.new_entities, 11);
        assert_eq!(
            report.added_entities,
            ["ClickHouse", "Kafka", "Redis", "Unsloth"]
        );
        assert_eq!(report.removed_entities, ["LegacyTool"]);
        assert_eq!(
            report.growing_hubs,
            [
                ("Rust".to_string(), 3, 15),
                ("Qwen".to_string(), 3, 10),
                ("PyTorch".to_string(), 4, 6),
            ]
        );
        assert_eq!(report.emerging_communities.len(), 1);
        assert!(report.emerging_communities[0].contains("Kafka"));

        let serialized = serde_json::to_string(&report).unwrap();
        let deserialized: CommunityDiffReport = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized.old_entities, report.old_entities);
        assert_eq!(deserialized.new_entities, report.new_entities);
        assert_eq!(deserialized.added_entities, report.added_entities);
        assert_eq!(deserialized.removed_entities, report.removed_entities);
        assert_eq!(deserialized.emerging_communities, report.emerging_communities);
        assert_eq!(deserialized.growing_hubs, report.growing_hubs);
    }

    #[test]
    fn compare_snapshots_caps_growing_hubs_and_checks_overlap_threshold() {
        let mut old_entities = Vec::new();
        let mut new_entities = Vec::new();
        for i in 1..=12usize {
            let id = format!("h-{i:02}");
            let name = format!("Hub{i:02}");
            old_entities.push(make_entity_with_mentions(&id, &name, 0.1, 1, 1));
            new_entities.push(make_entity_with_mentions(&id, &name, 0.1, 1, 1 + i));
        }

        let old = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: old_entities,
            edges: Vec::new(),
            claims: Vec::new(),
            communities: vec![make_community(
                0,
                "Core Alpha",
                &["h-01", "h-02", "h-03", "h-04"],
            )],
        };

        let new = KnowledgeGraphSnapshot {
            version: 2,
            built_at: "2026-02-01T00:00:00Z".to_string(),
            entities: new_entities,
            edges: Vec::new(),
            claims: Vec::new(),
            communities: vec![
                // Exact 50% overlap (2 of 4) -> not emerging.
                make_community(0, "Continued Alpha", &["h-01", "h-02", "h-05", "h-06"]),
                // 25% overlap (1 of 4) -> emerging (< 50%).
                make_community(1, "Emerging Beta", &["h-01", "h-07", "h-08", "h-09"]),
            ],
        };

        let report = compare_snapshots(&old, &new);
        assert_eq!(report.old_entities, 12);
        assert_eq!(report.new_entities, 12);
        assert!(report.added_entities.is_empty());
        assert!(report.removed_entities.is_empty());
        assert_eq!(report.growing_hubs.len(), MAX_GROWING_HUBS);
        assert_eq!(report.growing_hubs[0], ("Hub12".to_string(), 1, 13));
        assert_eq!(report.growing_hubs[9], ("Hub03".to_string(), 1, 4));
        assert_eq!(report.emerging_communities, ["Emerging Beta"]);

        let empty_report = compare_snapshots(
            &KnowledgeGraphSnapshot::default(),
            &KnowledgeGraphSnapshot::default(),
        );
        assert_eq!(empty_report.old_entities, 0);
        assert_eq!(empty_report.new_entities, 0);
        assert!(empty_report.added_entities.is_empty());
        assert!(empty_report.removed_entities.is_empty());
        assert!(empty_report.emerging_communities.is_empty());
        assert!(empty_report.growing_hubs.is_empty());
    }

    #[test]
    fn extract_community_keywords_ranks_bilingual_thai_english_and_excludes_external() {
        let mut graphrag = make_entity("e-graphrag", "GraphRAG", 0.35, 2);
        graphrag.aliases = vec!["กราฟความรู้".to_string(), "Knowledge Graph".to_string()];
        graphrag.description =
            "GraphRAG knowledge engine for ระบบค้นหา ภาษาไทย and English".to_string();
        graphrag.community_id = Some(0);

        let mut search = make_entity("e-search", "ระบบค้นหา", 0.25, 2);
        search.aliases = vec!["Hybrid Search".to_string()];
        search.description =
            "ระบบค้นหา กราฟความรู้ ภาษาไทย with GraphRAG semantic retrieval".to_string();
        search.community_id = Some(0);

        let mut docker = make_entity("e-docker", "Docker", 0.20, 2);
        docker.aliases = vec!["Moby".to_string()];
        docker.description = "Docker container engine".to_string();
        docker.community_id = Some(1);

        let mut k8s = make_entity("e-k8s", "Kubernetes", 0.15, 1);
        k8s.aliases = vec!["K8s".to_string()];
        k8s.description = "Cluster scheduler for Docker".to_string();
        k8s.community_id = Some(1);

        let mut super_comm = make_community(
            2,
            "GraphRAG & Docker",
            &["e-graphrag", "e-search", "e-docker", "e-k8s"],
        );
        super_comm.level = 1;

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![graphrag, search, docker, k8s],
            edges: vec![
                make_edge("ed-int-0", "e-graphrag", "e-search", "powers_retrieval", 3.0),
                make_edge("ed-int-1", "e-docker", "e-k8s", "orchestrates", 3.0),
                make_edge("ed-bridge", "e-graphrag", "e-docker", "bridge_excluded", 1.0),
            ],
            claims: vec![
                make_claim(
                    "c-0",
                    "e-graphrag",
                    "enhances",
                    "GraphRAG retrieval for ภาษาไทย knowledge",
                    0.95,
                ),
                make_claim("c-1", "e-docker", "deploys", "stateless workloads", 0.90),
            ],
            communities: vec![
                make_community(0, "GraphRAG & ระบบค้นหา", &["e-graphrag", "e-search"]),
                make_community(1, "Docker & Kubernetes", &["e-docker", "e-k8s"]),
                super_comm,
            ],
        };

        let kw0 = extract_community_keywords(&snapshot, 0, 50);
        assert!(!kw0.is_empty());
        assert!(kw0.len() <= 50);

        for pair in kw0.windows(2) {
            assert!(
                pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 < pair[1].0),
                "expected frequency desc then lexicographical asc: {pair:?}"
            );
        }

        let kw0_map: HashMap<&str, usize> = kw0.iter().map(|(k, c)| (k.as_str(), *c)).collect();
        assert_eq!(kw0_map.get("graphrag").copied(), Some(4));
        assert_eq!(kw0_map.get("ระบบค้นหา").copied(), Some(3));
        assert_eq!(kw0_map.get("กราฟความรู้").copied(), Some(2));
        assert_eq!(kw0_map.get("ภาษาไทย").copied(), Some(3));
        assert_eq!(kw0_map.get("retrieval").copied(), Some(3));
        assert!(!kw0_map.contains_key("bridge_excluded"));
        assert!(!kw0_map.contains_key("docker"));

        // Community 1 verifies names, aliases, descriptions, internal edge relation,
        // and claims while excluding cross-community bridge edges and other clusters.
        let kw1 = extract_community_keywords(&snapshot, 1, 50);
        let kw1_map: HashMap<&str, usize> = kw1.iter().map(|(k, c)| (k.as_str(), *c)).collect();
        assert_eq!(kw1_map.get("docker").copied(), Some(3));
        assert_eq!(kw1_map.get("moby").copied(), Some(1));
        assert_eq!(kw1_map.get("kubernetes").copied(), Some(1));
        assert_eq!(kw1_map.get("k8s").copied(), Some(1));
        assert_eq!(kw1_map.get("scheduler").copied(), Some(1));
        assert_eq!(kw1_map.get("orchestrates").copied(), Some(1));
        assert_eq!(kw1_map.get("deploys").copied(), Some(1));
        assert_eq!(kw1_map.get("workloads").copied(), Some(1));
        assert!(!kw1_map.contains_key("bridge_excluded"));
        assert!(!kw1_map.contains_key("graphrag"));

        // Level-1 super-community resolves members from snapshot.communities.
        let kw2 = extract_community_keywords(&snapshot, 2, 50);
        let kw2_map: HashMap<&str, usize> = kw2.iter().map(|(k, c)| (k.as_str(), *c)).collect();
        assert_eq!(kw2_map.get("graphrag").copied(), Some(4));
        assert_eq!(kw2_map.get("docker").copied(), Some(3));
    }

    #[test]
    fn extract_community_keywords_handles_unknown_ids_and_limit_clamping() {
        let empty = KnowledgeGraphSnapshot::default();
        assert!(extract_community_keywords(&empty, 0, 10).is_empty());

        let mut entity = make_entity("e-many", "kw01", 0.5, 0);
        entity.description = (2..=60usize)
            .map(|i| format!("kw{i:02}"))
            .collect::<Vec<_>>()
            .join(" ");
        entity.community_id = Some(0);

        let snap = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![entity],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };

        // Unknown community IDs return empty.
        assert!(extract_community_keywords(&snap, 999, 10).is_empty());
        assert!(extract_community_keywords(&snap, usize::MAX, 0).is_empty());

        // limit = 0 clamps to 1; tie-breaking picks lexicographically first token.
        let single = extract_community_keywords(&snap, 0, 0);
        assert_eq!(single, [("kw01".to_string(), 1)]);

        // limit > 50 clamps to 50 with deterministic lexicographical ordering.
        let capped = extract_community_keywords(&snap, 0, 100);
        assert_eq!(capped.len(), MAX_COMMUNITY_KEYWORDS);
        assert_eq!(capped[0], ("kw01".to_string(), 1));
        assert_eq!(capped[49], ("kw50".to_string(), 1));
    }

    #[test]
    fn bipartite_oscillation_converges_deterministically_across_iteration_budgets() {
        // Complete bipartite K_{3,3} with asymmetric PageRank between partitions,
        // which can oscillate in synchronous or unguarded LPA.
        let make_bipartite = || {
            let mut entities = Vec::new();
            for i in 0..3usize {
                entities.push(make_entity(&format!("l-{i}"), &format!("Left{i}"), 0.10, 3));
                entities.push(make_entity(&format!("r-{i}"), &format!("Right{i}"), 0.40, 3));
            }
            let mut edges = Vec::new();
            let mut eid = 0usize;
            for l in 0..3usize {
                for r in 0..3usize {
                    edges.push(make_edge(
                        &format!("bip-{eid}"),
                        &format!("l-{l}"),
                        &format!("r-{r}"),
                        "connects",
                        2.0,
                    ));
                    eid += 1;
                }
            }
            KnowledgeGraphSnapshot {
                version: 1,
                built_at: "2026-01-01T00:00:00Z".to_string(),
                entities,
                edges,
                claims: Vec::new(),
                communities: Vec::new(),
            }
        };

        let mut baseline_snap = make_bipartite();
        let baseline = detect_and_summarize_communities(&mut baseline_snap, 5);
        assert!(!baseline.is_empty());
        for comm in &baseline {
            assert!(comm.density.is_finite() && (0.0..=1.0).contains(&comm.density));
            assert!(comm.rank_score.is_finite() && comm.rank_score >= 0.0);
        }
        for entity in &baseline_snap.entities {
            assert!(entity.community_id.is_some_and(|cid| cid < baseline.len()));
        }

        // Odd and even iteration budgets must converge to identical communities.
        for iters in [6usize, 20, 21, 50] {
            let mut snap = make_bipartite();
            let comms = detect_and_summarize_communities(&mut snap, iters);
            assert_eq!(comms.len(), baseline.len());
            for (c, b) in comms.iter().zip(baseline.iter()) {
                assert_eq!(c.id, b.id);
                assert_eq!(c.title, b.title);
                assert_eq!(c.entity_ids, b.entity_ids);
            }
        }

        // Bipartite 4-cluster meta-graph for 2-level hierarchy determinism.
        let make_bipartite_hierarchy = || {
            let mut snap = build_four_cluster_snapshot();
            snap.edges.retain(|e| !e.id.starts_with("ed-b-"));
            // Connect {c0, c2} <-> {c1, c3} with equal bridge weights (K_{2,2} meta-graph).
            snap.edges.extend([
                make_edge("ed-mb-1", "e-axum", "e-docker", "links", 0.6),
                make_edge("ed-mb-2", "e-axum", "e-datasets", "links", 0.6),
                make_edge("ed-mb-3", "e-qwen", "e-docker", "links", 0.6),
                make_edge("ed-mb-4", "e-qwen", "e-datasets", "links", 0.6),
            ]);
            snap
        };

        let mut h_base_snap = make_bipartite_hierarchy();
        let h_base = build_hierarchical_communities(&mut h_base_snap, 5);
        for iters in [6usize, 19, 20, 50] {
            let mut snap = make_bipartite_hierarchy();
            let h_comms = build_hierarchical_communities(&mut snap, iters);
            assert_eq!(h_comms.len(), h_base.len());
            for (c, b) in h_comms.iter().zip(h_base.iter()) {
                assert_eq!(c.id, b.id);
                assert_eq!(c.level, b.level);
                assert_eq!(c.entity_ids, b.entity_ids);
                assert!(c.density.is_finite() && (0.0..=1.0).contains(&c.density));
                assert!(c.rank_score.is_finite() && c.rank_score >= 0.0);
            }
        }
    }

    #[test]
    fn graph_health_metrics_returns_finite_values_for_zero_one_node_and_self_loop_graphs() {
        let assert_all_finite = |metrics: &serde_json::Value| {
            let modularity = metrics["modularity"].as_f64().expect("finite modularity");
            let avg_degree = metrics["average_degree"]
                .as_f64()
                .expect("finite average_degree");
            let density = metrics["density"].as_f64().expect("finite density");
            assert!(modularity.is_finite() && (-1.0..=1.0).contains(&modularity));
            assert!(avg_degree.is_finite() && avg_degree >= 0.0);
            assert!(density.is_finite() && (0.0..=1.0).contains(&density));

            for hub in metrics["top_bridges_and_hubs"].as_array().unwrap() {
                let pr = hub["pagerank"].as_f64().expect("finite hub pagerank");
                let bridge = hub["bridge_score"]
                    .as_f64()
                    .expect("finite hub bridge_score");
                let score = hub["score"].as_f64().expect("finite hub score");
                assert!(pr.is_finite() && pr >= 0.0);
                assert!(bridge.is_finite() && bridge >= 0.0);
                assert!(score.is_finite() && (0.0..=1.0).contains(&score));
            }
        };

        // 0-node graph.
        let empty = KnowledgeGraphSnapshot::default();
        let m0 = graph_health_metrics(&empty);
        assert_all_finite(&m0);
        assert_eq!(m0["entities_count"], 0);
        assert_eq!(m0["connected_components"], 0);
        assert_eq!(m0["isolated_entities"], 0);
        assert!(m0["density"].as_f64().unwrap().abs() < 1e-12);
        assert!(m0["average_degree"].as_f64().unwrap().abs() < 1e-12);
        assert!(m0["modularity"].as_f64().unwrap().abs() < 1e-12);

        // 1-node isolated graph with NaN pagerank.
        let single_node = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![make_entity("e-solo", "Solo", f64::NAN, 0)],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        let m1 = graph_health_metrics(&single_node);
        assert_all_finite(&m1);
        assert_eq!(m1["entities_count"], 1);
        assert_eq!(m1["connected_components"], 1);
        assert_eq!(m1["isolated_entities"], 1);
        assert_eq!(m1["unique_edges_count"], 0);
        assert!(m1["density"].as_f64().unwrap().abs() < 1e-12);
        assert!(m1["average_degree"].as_f64().unwrap().abs() < 1e-12);
        assert!(m1["modularity"].as_f64().unwrap().abs() < 1e-12);

        // 1-node graph with multiple self-loops (positive, NaN, negative, Inf).
        let self_loop_only = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![make_entity("e-loop", "SelfLoop", f64::INFINITY, 4)],
            edges: vec![
                make_edge("sl-1", "e-loop", "e-loop", "self_pos", 3.0),
                make_edge("sl-2", "e-loop", "e-loop", "self_nan", f64::NAN),
                make_edge("sl-3", "e-loop", "e-loop", "self_neg", -5.0),
                make_edge("sl-4", "e-loop", "e-loop", "self_inf", f64::INFINITY),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        let m_loop = graph_health_metrics(&self_loop_only);
        assert_all_finite(&m_loop);
        assert_eq!(m_loop["entities_count"], 1);
        assert_eq!(m_loop["edges_count"], 4);
        assert_eq!(m_loop["unique_edges_count"], 0);
        assert_eq!(m_loop["connected_components"], 1);
        assert_eq!(m_loop["isolated_entities"], 1);
        assert!(m_loop["density"].as_f64().unwrap().abs() < 1e-12);
        assert!(m_loop["modularity"].as_f64().unwrap().abs() < 1e-12);

        // 2-node graph with self-loops and subnormal weight (tests m = two_m * 0.5 underflow).
        let mut subnormal = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-a", "NodeA", 0.5, 1),
                make_entity("e-b", "NodeB", 0.5, 1),
            ],
            edges: vec![
                make_edge("ed-sl", "e-a", "e-a", "loop", 2.0),
                make_edge("ed-tiny", "e-a", "e-b", "tiny", f64::MIN_POSITIVE * 0.5),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        subnormal.entities[0].community_id = Some(usize::MAX);
        let m_sub = graph_health_metrics(&subnormal);
        assert_all_finite(&m_sub);
        assert_eq!(m_sub["unique_edges_count"], 1);
        assert_eq!(m_sub["connected_components"], 1);
    }

    #[test]
    fn nan_negative_zero_and_infinite_edge_weights_are_clamped_safely() {
        let mut snap = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                make_entity("e-a", "Alpha", f64::NAN, 2),
                make_entity("e-b", "Beta", -3.0, 2),
                make_entity("e-c", "Gamma", f64::INFINITY, 2),
                make_entity("e-d", "Delta", 0.4, 1),
                make_entity("e-e", "Epsilon", 0.3, 1),
            ],
            edges: vec![
                // Non-positive / non-finite edges must clamp to 0.0 and not force merges.
                make_edge("ed-nan", "e-a", "e-b", "broken_nan", f64::NAN),
                make_edge("ed-neg", "e-a", "e-b", "broken_neg", -10.0),
                make_edge("ed-zero", "e-b", "e-c", "zero_w", 0.0),
                make_edge("ed-nzero", "e-b", "e-c", "neg_zero_w", -0.0),
                make_edge("ed-inf", "e-a", "e-c", "pos_inf", f64::INFINITY),
                make_edge("ed-ninf", "e-a", "e-c", "neg_inf", f64::NEG_INFINITY),
                make_edge("ed-self", "e-d", "e-d", "self_loop", f64::NAN),
                // Valid positive finite edge (including huge f64::MAX clamped safely).
                make_edge("ed-valid", "e-d", "e-e", "valid_link", f64::MAX),
            ],
            claims: vec![make_claim("c-nan", "e-d", "links", "Epsilon", f64::NAN)],
            communities: Vec::new(),
        };

        let communities = detect_and_summarize_communities(&mut snap, 25);

        // Alpha, Beta, Gamma stay separate singletons (3); Delta & Epsilon merge (1) -> 4 total.
        assert_eq!(communities.len(), 4);
        for comm in &communities {
            assert!(comm.density.is_finite() && (0.0..=1.0).contains(&comm.density));
            assert!(comm.rank_score.is_finite() && comm.rank_score >= 0.0);
        }
        let de_comm = communities
            .iter()
            .find(|c| c.entity_ids.contains(&"e-d".to_string()))
            .expect("Delta community");
        assert!(de_comm.entity_ids.contains(&"e-e".to_string()));
        assert_eq!(de_comm.entity_ids.len(), 2);

        let health = graph_health_metrics(&snap);
        assert!(health["modularity"].as_f64().unwrap().is_finite());
        assert!(health["density"].as_f64().unwrap().is_finite());
        assert!(health["average_degree"].as_f64().unwrap().is_finite());

        // 4 clusters whose cross-cluster edges are all NaN/negative/zero must NOT merge into Level 1.
        let mut h_snap = build_four_cluster_snapshot();
        for edge in &mut h_snap.edges {
            match edge.id.as_str() {
                "ed-b-1" => edge.weight = f64::NAN,
                "ed-b-2" => edge.weight = -2.5,
                "ed-b-3" => edge.weight = 0.0,
                _ => {}
            }
        }
        let h_comms = build_hierarchical_communities(&mut h_snap, 25);
        assert_eq!(h_comms.len(), 4);
        assert!(h_comms.iter().all(|c| c.level == 0));
    }

    #[test]
    fn compare_snapshots_handles_identical_empty_reverse_and_large_diffs() {
        let mut snap_a = build_two_cluster_snapshot();
        detect_and_summarize_communities(&mut snap_a, 20);

        // 1. Identical snapshots produce empty diffs.
        let identical = compare_snapshots(&snap_a, &snap_a);
        assert_eq!(identical.old_entities, snap_a.entities.len());
        assert_eq!(identical.new_entities, snap_a.entities.len());
        assert!(identical.added_entities.is_empty());
        assert!(identical.removed_entities.is_empty());
        assert!(identical.growing_hubs.is_empty());
        assert!(identical.emerging_communities.is_empty());

        // 2. Empty -> populated diff.
        let empty = KnowledgeGraphSnapshot::default();
        let empty_to_pop = compare_snapshots(&empty, &snap_a);
        assert_eq!(empty_to_pop.old_entities, 0);
        assert_eq!(empty_to_pop.new_entities, snap_a.entities.len());
        assert_eq!(empty_to_pop.added_entities.len(), snap_a.entities.len());
        assert!(empty_to_pop.removed_entities.is_empty());
        assert!(empty_to_pop.growing_hubs.is_empty());
        assert_eq!(
            empty_to_pop.emerging_communities.len(),
            snap_a.communities.len()
        );

        // 3. Populated -> empty (reverse) diff.
        let pop_to_empty = compare_snapshots(&snap_a, &empty);
        assert_eq!(pop_to_empty.old_entities, snap_a.entities.len());
        assert_eq!(pop_to_empty.new_entities, 0);
        assert!(pop_to_empty.added_entities.is_empty());
        assert_eq!(pop_to_empty.removed_entities, empty_to_pop.added_entities);
        assert!(pop_to_empty.growing_hubs.is_empty());
        assert!(pop_to_empty.emerging_communities.is_empty());

        // 4. Non-empty reverse symmetry between two distinct snapshots.
        let mut snap_b = snap_a.clone();
        snap_b.entities.retain(|e| e.id != "e-serde");
        snap_b
            .entities
            .push(make_entity_with_mentions("e-kafka", "Kafka", 0.2, 1, 5));
        detect_and_summarize_communities(&mut snap_b, 20);

        let ab = compare_snapshots(&snap_a, &snap_b);
        let ba = compare_snapshots(&snap_b, &snap_a);
        assert_eq!(ab.added_entities, ba.removed_entities);
        assert_eq!(ab.removed_entities, ba.added_entities);
        assert_eq!(ab.added_entities, ["Kafka"]);
        assert_eq!(ab.removed_entities, ["Serde"]);

        // 5. Large diff (600 entities, 300 communities) verifies O(N) inverted-index scaling.
        let mut large_old = KnowledgeGraphSnapshot::default();
        let mut large_new = KnowledgeGraphSnapshot::default();
        for c in 0..300usize {
            let e1 = format!("old-e-{c}-a");
            let e2 = format!("old-e-{c}-b");
            let n1 = format!("OldEnt{c:03}A");
            let n2 = format!("OldEnt{c:03}B");
            large_old
                .entities
                .push(make_entity_with_mentions(&e1, &n1, 0.01, 1, 1));
            large_old
                .entities
                .push(make_entity_with_mentions(&e2, &n2, 0.01, 1, 1));
            large_old.communities.push(make_community(
                c,
                &format!("OldComm-{c:03}"),
                &[e1.as_str(), e2.as_str()],
            ));

            if c < 250 {
                // Preserved community in new snapshot.
                large_new
                    .entities
                    .push(make_entity_with_mentions(&e1, &n1, 0.01, 1, 2));
                large_new
                    .entities
                    .push(make_entity_with_mentions(&e2, &n2, 0.01, 1, 1));
                large_new.communities.push(make_community(
                    c,
                    &format!("OldComm-{c:03}"),
                    &[e1.as_str(), e2.as_str()],
                ));
            } else {
                // Brand-new emerging community in new snapshot.
                let ne1 = format!("new-e-{c}-a");
                let ne2 = format!("new-e-{c}-b");
                let nn1 = format!("NewEnt{c:03}A");
                let nn2 = format!("NewEnt{c:03}B");
                large_new
                    .entities
                    .push(make_entity_with_mentions(&ne1, &nn1, 0.01, 1, 3));
                large_new
                    .entities
                    .push(make_entity_with_mentions(&ne2, &nn2, 0.01, 1, 3));
                large_new.communities.push(make_community(
                    c,
                    &format!("NewComm-{c:03}"),
                    &[ne1.as_str(), ne2.as_str()],
                ));
            }
        }

        let large_diff = compare_snapshots(&large_old, &large_new);
        assert_eq!(large_diff.old_entities, 600);
        assert_eq!(large_diff.new_entities, 600);
        assert_eq!(large_diff.added_entities.len(), 100);
        assert_eq!(large_diff.removed_entities.len(), 100);
        assert_eq!(large_diff.emerging_communities.len(), 50);
        assert_eq!(large_diff.growing_hubs.len(), MAX_GROWING_HUBS);
    }

    #[test]
    fn extract_community_keywords_handles_thai_empty_descriptions_duplicates_and_zero_limit() {
        let mut th_main = make_entity("e-th-1", "กราฟความรู้", 0.4, 2);
        th_main.aliases = vec!["ภาษาไทย".to_string(), "๑๒๓".to_string()];
        th_main.description = "   ".to_string();
        th_main.community_id = Some(0);

        let mut th_search = make_entity("e-th-2", "ค้นหา", 0.3, 1);
        th_search.description = "ค้นหา ภาษาไทย กราฟความรู้ 2026 ๑๒๓๔".to_string();
        th_search.community_id = Some(0);

        // Duplicate entity record with the same ID must not double-count tokens.
        let th_main_dup = th_main.clone();

        let edge = make_edge("ed-th-1", "e-th-1", "e-th-2", "เชื่อมต่อ", 2.0);
        let edge_dup = edge.clone();

        let claim = make_claim("cl-th-1", "e-th-1", "เชื่อมต่อ", "ภาษาไทย", 0.9);
        let claim_dup = claim.clone();

        // Community 1 has only empty/whitespace text across all fields.
        let mut blank_ent = make_entity("e-blank", "   ", 0.1, 0);
        blank_ent.description = String::new();
        blank_ent.aliases = vec![String::new(), "   ".to_string()];
        blank_ent.community_id = Some(1);

        let snap = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![th_main, th_main_dup, th_search, blank_ent],
            edges: vec![edge, edge_dup],
            claims: vec![claim, claim_dup],
            communities: vec![
                make_community(0, "กราฟความรู้", &["e-th-1", "e-th-1", "e-th-2"]),
                make_community(1, "", &["e-blank"]),
            ],
        };

        let kw = extract_community_keywords(&snap, 0, 50);
        assert!(!kw.is_empty());
        let kw_map: HashMap<&str, usize> = kw.iter().map(|(k, c)| (k.as_str(), *c)).collect();

        // Exact counts prove duplicate entity/edge/claim records were deduplicated.
        assert_eq!(kw_map.get("ภาษาไทย").copied(), Some(3));
        assert_eq!(kw_map.get("กราฟความรู้").copied(), Some(2));
        assert_eq!(kw_map.get("ค้นหา").copied(), Some(2));
        assert_eq!(kw_map.get("เชื่อมต่อ").copied(), Some(2));
        assert!(!kw_map.contains_key("2026"));
        assert!(!kw_map.contains_key("๑๒๓"));
        assert!(!kw_map.contains_key("๑๒๓๔"));

        // limit == 0 safely clamps to 1 on non-empty Thai community.
        let top_one = extract_community_keywords(&snap, 0, 0);
        assert_eq!(top_one.len(), 1);
        assert_eq!(top_one[0], kw[0]);

        // Community with only empty descriptions/names returns empty safely even for limit == 0.
        assert!(extract_community_keywords(&snap, 1, 0).is_empty());
        assert!(extract_community_keywords(&snap, 1, 10).is_empty());
    }

    fn make_scoped_chunk(id: &str, doc_id: &str, namespace: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: format!("Doc {doc_id}"),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: format!("{namespace}/{doc_id}.md"),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 16,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: String::new(),
        }
    }

    fn make_scoped_entity(
        id: &str,
        name: &str,
        namespace: &str,
        doc_id: &str,
        chunk_id: &str,
        pagerank: f64,
    ) -> GraphEntity {
        let mut entity = make_entity(id, name, pagerank, 2);
        entity.namespaces = vec![namespace.to_string()];
        entity.source_doc_ids = vec![doc_id.to_string()];
        entity.source_chunk_ids = vec![chunk_id.to_string()];
        entity
    }

    fn build_scoped_alpha_beta_fixture() -> (KnowledgeGraphSnapshot, Vec<BrainChunk>) {
        let chunks = vec![
            make_scoped_chunk(
                "chunk-alpha-1",
                "doc-alpha-1",
                "alpha",
                "AlphaRouter routes traffic to AlphaCache.",
            ),
            make_scoped_chunk(
                "chunk-alpha-2",
                "doc-alpha-2",
                "alpha",
                "AlphaCache speeds up alpha analytics.",
            ),
            make_scoped_chunk(
                "chunk-beta-1",
                "doc-beta-1",
                "beta",
                "BetaVault stores SecretLedger keys privately.",
            ),
        ];

        let e_alpha_1 = make_scoped_entity(
            "e-alpha-1",
            "AlphaRouter",
            "alpha",
            "doc-alpha-1",
            "chunk-alpha-1",
            0.35,
        );
        let e_alpha_2 = make_scoped_entity(
            "e-alpha-2",
            "AlphaCache",
            "alpha",
            "doc-alpha-2",
            "chunk-alpha-2",
            0.25,
        );
        let mut e_beta = make_scoped_entity(
            "e-beta-secret",
            "BetaVault",
            "beta",
            "doc-beta-1",
            "chunk-beta-1",
            0.40,
        );
        e_beta.aliases = vec!["SecretLedger".to_string()];

        let mut ed_alpha = make_edge("ed-alpha", "e-alpha-1", "e-alpha-2", "routes_to", 2.0);
        ed_alpha.source_chunk_ids = vec!["chunk-alpha-1".to_string()];

        let mut ed_cross = make_edge("ed-cross", "e-alpha-1", "e-beta-secret", "leaks_to", 2.0);
        ed_cross.source_chunk_ids = vec!["chunk-beta-1".to_string()];

        let mixed_comm = GraphCommunity {
            id: 0,
            level: 0,
            title: "AlphaRouter & BetaVault".to_string(),
            summary_en: "AlphaRouter connects to BetaVault in beta.".to_string(),
            summary_th: "AlphaRouter เชื่อมต่อกับ BetaVault ใน beta".to_string(),
            entity_ids: vec!["e-alpha-1".to_string(), "e-beta-secret".to_string()],
            top_entities: vec!["AlphaRouter".to_string(), "BetaVault".to_string()],
            top_relations: vec!["routes_to".to_string(), "leaks_to".to_string()],
            key_findings: vec![
                "AlphaRouter caches requests".to_string(),
                "BetaVault stores SecretLedger keys".to_string(),
            ],
            density: 0.7,
            rank_score: 0.70,
        };

        let beta_only_comm = GraphCommunity {
            id: 1,
            level: 0,
            title: "BetaVault SecretLedger".to_string(),
            summary_en: "Private BetaVault ledger.".to_string(),
            summary_th: "คลังลับ BetaVault".to_string(),
            entity_ids: vec!["e-beta-secret".to_string()],
            top_entities: vec!["BetaVault".to_string()],
            top_relations: vec!["protects".to_string()],
            key_findings: vec!["SecretLedger belongs only to beta".to_string()],
            density: 0.9,
            rank_score: 0.99,
        };

        let alpha_only_comm = GraphCommunity {
            id: 2,
            level: 0,
            title: "AlphaRouter & AlphaCache".to_string(),
            summary_en: "AlphaRouter coordinates AlphaCache.".to_string(),
            summary_th: "AlphaRouter ทำงานร่วมกับ AlphaCache".to_string(),
            entity_ids: vec!["e-alpha-1".to_string(), "e-alpha-2".to_string()],
            top_entities: vec!["AlphaRouter".to_string(), "AlphaCache".to_string()],
            top_relations: vec!["routes_to".to_string()],
            key_findings: vec!["AlphaRouter reduces latency via AlphaCache".to_string()],
            density: 0.8,
            rank_score: 0.85,
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![e_alpha_1, e_alpha_2, e_beta],
            edges: vec![ed_alpha, ed_cross],
            claims: Vec::new(),
            communities: vec![mixed_comm, beta_only_comm, alpha_only_comm],
        };

        (snapshot, chunks)
    }

    #[test]
    fn summarize_scoped_communities_blocks_cross_scope_entity_and_summary_leakage() {
        let (snapshot, chunks) = build_scoped_alpha_beta_fixture();
        let scopes = ["ALPHA".to_string()];

        let unscoped_query = summarize_scoped_communities(&snapshot, &chunks, &scopes, None, 10);
        let ids: Vec<usize> = unscoped_query.iter().map(|c| c.id).collect();
        assert_eq!(ids, [2, 0]);

        let secret_query = summarize_scoped_communities(
            &snapshot,
            &chunks,
            &scopes,
            Some("BetaVault SecretLedger"),
            10,
        );
        assert_eq!(secret_query.len(), 2);

        for list in [&unscoped_query, &secret_query] {
            for comm in list {
                assert_ne!(comm.id, 1, "beta-only community must never be returned");
                assert!(comm.entity_ids.iter().all(|id| id != "e-beta-secret"));
                assert!(comm.top_entities.iter().all(|name| name != "BetaVault"));
                assert!(comm.top_relations.iter().all(|rel| rel != "leaks_to"));
                for text in [&comm.title, &comm.summary_en, &comm.summary_th] {
                    let lower = text.to_lowercase();
                    assert!(!lower.contains("betavault"));
                    assert!(!lower.contains("secretledger"));
                    assert!(!lower.contains("beta"));
                }
                for finding in &comm.key_findings {
                    let lower = finding.to_lowercase();
                    assert!(!lower.contains("betavault"));
                    assert!(!lower.contains("secretledger"));
                }
            }
        }
    }

    #[test]
    fn summarize_scoped_communities_sorts_deterministically_and_caps_top_k() {
        let chunks = [make_scoped_chunk(
            "chunk-alpha-1",
            "doc-alpha-1",
            "alpha",
            "Alpha community benchmark.",
        )];
        let entity = make_scoped_entity(
            "e-alpha-1",
            "AlphaNode",
            "alpha",
            "doc-alpha-1",
            "chunk-alpha-1",
            0.5,
        );

        let make_scored = |id: usize, rank_score: f64| -> GraphCommunity {
            let mut comm = make_community(id, &format!("Alpha-{id}"), &["e-alpha-1"]);
            comm.rank_score = rank_score;
            comm
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![entity.clone()],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: vec![
                make_scored(5, f64::NAN),
                make_scored(4, f64::INFINITY),
                make_scored(3, 0.8),
                make_scored(1, 0.8),
                make_scored(2, 0.95),
                make_scored(6, 0.0),
            ],
        };

        let scopes = ["alpha".to_string()];
        let ordered = summarize_scoped_communities(&snapshot, &chunks, &scopes, None, 10);
        let ordered_ids: Vec<usize> = ordered.iter().map(|c| c.id).collect();
        assert_eq!(ordered_ids, [2, 1, 3, 6, 4, 5]);

        let blank_query =
            summarize_scoped_communities(&snapshot, &chunks, &scopes, Some("   "), 10);
        let blank_ids: Vec<usize> = blank_query.iter().map(|c| c.id).collect();
        assert_eq!(blank_ids, ordered_ids);

        let truncated = summarize_scoped_communities(&snapshot, &chunks, &scopes, None, 3);
        let truncated_ids: Vec<usize> = truncated.iter().map(|c| c.id).collect();
        assert_eq!(truncated_ids, [2, 1, 3]);

        // Verify top_k > 100 is capped at 100.
        let many_communities: Vec<GraphCommunity> = (0..105_usize)
            .map(|i| make_scored(i, (i as f64) / 100.0))
            .collect();
        let large_snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![entity],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: many_communities,
        };
        let capped = summarize_scoped_communities(&large_snapshot, &chunks, &scopes, None, 150);
        assert_eq!(capped.len(), 100);
        assert_eq!(capped[0].id, 104);
        assert_eq!(capped[99].id, 5);
    }

    #[test]
    fn summarize_scoped_communities_fails_closed_on_empty_scopes_and_zero_top_k() {
        let (snapshot, chunks) = build_scoped_alpha_beta_fixture();
        let alpha_scopes = ["alpha".to_string()];
        let blank_scopes = [String::new(), "   ".to_string()];
        let unknown_scopes = ["gamma".to_string()];

        assert!(summarize_scoped_communities(&snapshot, &chunks, &[], None, 5).is_empty());
        assert!(
            summarize_scoped_communities(&snapshot, &chunks, &[], Some("AlphaRouter"), 5)
                .is_empty()
        );
        assert!(summarize_scoped_communities(&snapshot, &chunks, &blank_scopes, None, 5).is_empty());
        assert!(
            summarize_scoped_communities(&snapshot, &chunks, &unknown_scopes, None, 5).is_empty()
        );
        assert!(summarize_scoped_communities(&snapshot, &chunks, &alpha_scopes, None, 0).is_empty());
        assert!(summarize_scoped_communities(
            &snapshot,
            &chunks,
            &alpha_scopes,
            Some("AlphaRouter"),
            0,
        )
        .is_empty());
        assert!(summarize_scoped_communities(&snapshot, &[], &alpha_scopes, None, 5).is_empty());
    }

    #[test]
    fn summarize_scoped_communities_ranks_thai_query_within_narrowed_scope() {
        let chunks = [
            make_scoped_chunk(
                "chunk-th-alpha-1",
                "doc-th-alpha-1",
                "alpha",
                "ระบบเซิร์ฟเวอร์ Rust Axum ประสิทธิภาพสูง",
            ),
            make_scoped_chunk(
                "chunk-th-alpha-2",
                "doc-th-alpha-2",
                "alpha",
                "กราฟความรู้และการค้นหาภาษาไทยสำหรับเอกสาร",
            ),
            make_scoped_chunk(
                "chunk-th-beta-1",
                "doc-th-beta-1",
                "beta",
                "ความลับเบต้า กราฟความรู้ภาษาไทยเฉพาะภายใน",
            ),
        ];

        let e_srv = make_scoped_entity(
            "e-th-srv",
            "RustAxum",
            "alpha",
            "doc-th-alpha-1",
            "chunk-th-alpha-1",
            0.40,
        );
        let e_kg = make_scoped_entity(
            "e-th-kg",
            "กราฟความรู้",
            "alpha",
            "doc-th-alpha-2",
            "chunk-th-alpha-2",
            0.20,
        );
        let e_beta_th = make_scoped_entity(
            "e-th-beta",
            "ความลับเบต้า",
            "beta",
            "doc-th-beta-1",
            "chunk-th-beta-1",
            0.50,
        );

        let comm_srv = GraphCommunity {
            id: 0,
            level: 0,
            title: "RustAxum Server".to_string(),
            summary_en: "High-throughput Rust Axum HTTP server.".to_string(),
            summary_th: "ระบบเซิร์ฟเวอร์ Rust Axum ประสิทธิภาพสูง".to_string(),
            entity_ids: vec!["e-th-srv".to_string()],
            top_entities: vec!["RustAxum".to_string()],
            top_relations: Vec::new(),
            key_findings: vec!["RustAxum handles concurrent API requests".to_string()],
            density: 0.8,
            rank_score: 0.90,
        };

        let comm_thai_kg = GraphCommunity {
            id: 1,
            level: 0,
            title: "กราฟความรู้ภาษาไทย".to_string(),
            summary_en: "Thai knowledge graph and bilingual retrieval.".to_string(),
            summary_th: "ระบบกราฟความรู้และการค้นหาภาษาไทยในขอบเขต alpha".to_string(),
            entity_ids: vec!["e-th-kg".to_string()],
            top_entities: vec!["กราฟความรู้".to_string()],
            top_relations: Vec::new(),
            key_findings: vec!["กราฟความรู้ช่วยค้นหาเอกสารภาษาไทยได้แม่นยำ".to_string()],
            density: 0.7,
            rank_score: 0.40,
        };

        let comm_beta_secret = GraphCommunity {
            id: 2,
            level: 0,
            title: "กราฟความรู้ภาษาไทย ความลับเบต้า".to_string(),
            summary_en: "Private beta Thai knowledge graph.".to_string(),
            summary_th: "ข้อมูลความลับเบต้าของกราฟความรู้ภาษาไทย".to_string(),
            entity_ids: vec!["e-th-beta".to_string()],
            top_entities: vec!["ความลับเบต้า".to_string()],
            top_relations: Vec::new(),
            key_findings: vec!["ความลับเบต้าห้ามรั่วไหลข้ามขอบเขต".to_string()],
            density: 0.95,
            rank_score: 0.99,
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![e_srv, e_kg, e_beta_th],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: vec![comm_srv, comm_thai_kg, comm_beta_secret],
        };

        let scopes = ["alpha".to_string()];
        let ranked = summarize_scoped_communities(
            &snapshot,
            &chunks,
            &scopes,
            Some("กราฟความรู้ ภาษาไทย"),
            2,
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].id, 1);
        assert_eq!(ranked[1].id, 0);
        for comm in &ranked {
            assert_ne!(comm.id, 2);
            assert!(!comm.title.contains("ความลับเบต้า"));
            assert!(!comm.summary_th.contains("ความลับเบต้า"));
        }

        let top_one = summarize_scoped_communities(
            &snapshot,
            &chunks,
            &scopes,
            Some("กราฟความรู้ ภาษาไทย"),
            1,
        );
        assert_eq!(top_one.len(), 1);
        assert_eq!(top_one[0].id, 1);
    }
}
