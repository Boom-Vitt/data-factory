---
name: panyaforge-memory
description: Use PanyaForge v0.5 Second Brain MCP tools for KV-cache-stable context packing, MemShift stale-derived detection & repair, FlexA-Mem timeline compression + verbatim expansion, calibrated abstention, and correlation-aware forgetting.
---

# PanyaForge v0.5 Second Brain Workflow

When PanyaForge MCP tools are connected in Antigravity:

1. **Start of Session:** Call `panyaforge_brain_start` (scoped to the project namespace) to surface standing rules, recent bug fixes, and any **MemShift** `stale_derived_warnings` (zero disk writes).
2. **Multi-Turn Context Packing (KV-Cache-Stable + Anti-Rot):**
   - Call `panyaforge_budget_pack` with `kv_cache_stable: true`, a stable `session_id`, and `include_timeline: true` to keep Stratum 0/1 prefix bytes stable while compressing long history into a 1-line chronological timeline.
   - Pass `expand_ids: ["mem-..."]` only when you need exact verbatim text for specific memories in Stratum 2.
   - Respect `calibration.abstention_recommended == true` (`[ABSTAIN_GUARD]`): if evidence is insufficient, state clearly that memory does not contain the answer rather than guessing.
   - Respect `dead_end_warnings`: never re-propose a `falsified` algorithm without addressing its `falsified_reason`.
3. **Writing & Repairing Memories:**
   - Use `panyaforge_brain_remember` with `surprise_gate: true` to avoid near-duplicate bloat while elevating novel breakthroughs and contradictions.
   - When an upstream fact changes and `stale_derived_warnings` appear, repair the affected derived memory explicitly with `panyaforge_brain_update(id, content, repair: true, source_agent: "antigravity")`.
4. **Correlation-Aware Forgetting:**
   - When asked to delete sensitive or obsolete information completely, call `panyaforge_brain_forget(id, cascade_quarantine: true)` so correlated derived notes and consolidated summaries in the same scope are removed atomically with 0% residual leakage.
