//! Phase 73: Fine-Grained Capability Policy Engine & Bilingual Prompt-Injection Firewall.
//!
//! Pure Rust security defense layer for PanyaForge Second Brain & multi-agent workflows:
//! - **Part A — Declarative Capability Policy Engine**: fail-closed `(actor, capability,
//!   target_scope, allowed_scopes, policy)` evaluation where explicit `Deny` always overrides
//!   `Allow`, default is `Deny`, and scope integrity / cross-boundary isolation is enforced
//!   strictly via [`crate::brain::tokens::narrow_scopes`].
//! - **Part B — Bilingual EN+TH Prompt-Injection & Smuggling Firewall**: detects and classifies
//!   5 adversarial payload vectors (`InstructionOverride`, `XmlBoundarySmuggling`,
//!   `UnicodeStealthAttack`, `DataExfiltrationCue`, `ShellEscapePayload`), produces deterministic
//!   bilingual diagnostics, and emits a sanitized payload with XML boundaries neutralized,
//!   BiDi/zero-width stealth characters stripped, and secrets redacted via
//!   [`crate::redact::redact_secrets`].

use crate::brain::tokens::{narrow_scopes, AuthContext, TokenPermission};
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use regex::{Match, Regex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

const MAX_ACTOR_CHARS: usize = 128;
const MAX_PATTERN_CHARS: usize = 128;
const MAX_SNIPPET_CHARS: usize = 96;
const DEFAULT_BLOCK_THRESHOLD: f64 = 0.75;
const DEFAULT_SANITIZE_THRESHOLD: f64 = 0.20;
const HEAVY_ZERO_WIDTH_THRESHOLD: usize = 8;

// ============================================================================
// Part A — Declarative Capability Policy Engine
// ============================================================================

/// Fine-grained capability requested against a Second Brain scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Capability {
    Read,
    Write,
    Heal,
    Promote,
    Lease,
    Admin,
}

impl Capability {
    /// Stable lowercase identifier for serialization and audit logs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Heal => "heal",
            Self::Promote => "promote",
            Self::Lease => "lease",
            Self::Admin => "admin",
        }
    }

    /// Thai label for bilingual policy verdicts.
    pub fn label_th(self) -> &'static str {
        match self {
            Self::Read => "อ่านข้อมูล (read)",
            Self::Write => "เขียนข้อมูล (write)",
            Self::Heal => "ซ่อมแซมหน่วยความจำ (heal)",
            Self::Promote => "เลื่อนระดับความจำ (promote)",
            Self::Lease => "เช่าสิทธิ์งาน (lease)",
            Self::Admin => "ผู้ดูแลระบบ (admin)",
        }
    }

    /// Returns `true` for capabilities that mutate state or claim privileged control.
    pub fn is_mutating(self) -> bool {
        !matches!(self, Self::Read)
    }

    /// Deterministic baseline risk score in `[0.0, 1.0]` for this capability.
    pub fn base_risk_score(self) -> f64 {
        match self {
            Self::Read => 0.10,
            Self::Lease => 0.25,
            Self::Write => 0.35,
            Self::Heal => 0.45,
            Self::Promote => 0.55,
            Self::Admin => 0.75,
        }
    }
}

/// Effect of a matched [`PolicyRule`]. Explicit [`PolicyEffect::Deny`] always beats
/// [`PolicyEffect::Allow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyEffect {
    Allow,
    Deny,
}

/// Single declarative rule in a [`CapabilityPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyRule {
    pub id: String,
    pub effect: PolicyEffect,
    /// Actor pattern (case-insensitive exact match or `*` glob, e.g. `"agent:*"`, `"*"`).
    pub actor_pattern: String,
    /// Capabilities matched by this rule. An empty set matches nothing (fail-closed).
    pub capabilities: BTreeSet<Capability>,
    /// Target scope pattern (case-insensitive exact match or `*` glob).
    /// Note: evaluated only after `narrow_scopes` validates scope safety and allowlist isolation.
    pub scope_pattern: String,
    /// Higher priority breaks ties deterministically within the same [`PolicyEffect`].
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub description_en: String,
    #[serde(default)]
    pub description_th: String,
}

impl PolicyRule {
    /// Construct an `Allow` policy rule covering the given capabilities.
    pub fn allow(
        id: impl Into<String>,
        actor_pattern: impl Into<String>,
        capabilities: impl IntoIterator<Item = Capability>,
        scope_pattern: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            effect: PolicyEffect::Allow,
            actor_pattern: actor_pattern.into(),
            capabilities: capabilities.into_iter().collect(),
            scope_pattern: scope_pattern.into(),
            priority: 0,
            description_en: String::new(),
            description_th: String::new(),
        }
    }

    /// Construct a `Deny` policy rule covering the given capabilities.
    pub fn deny(
        id: impl Into<String>,
        actor_pattern: impl Into<String>,
        capabilities: impl IntoIterator<Item = Capability>,
        scope_pattern: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            effect: PolicyEffect::Deny,
            actor_pattern: actor_pattern.into(),
            capabilities: capabilities.into_iter().collect(),
            scope_pattern: scope_pattern.into(),
            priority: 0,
            description_en: String::new(),
            description_th: String::new(),
        }
    }

    /// Set explicit tie-breaking priority (higher wins within the same effect).
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Attach bilingual EN+TH rule descriptions.
    pub fn with_descriptions(
        mut self,
        description_en: impl Into<String>,
        description_th: impl Into<String>,
    ) -> Self {
        self.description_en = description_en.into();
        self.description_th = description_th.into();
        self
    }
}

/// Declarative, fail-closed capability policy evaluated deterministically.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityPolicy {
    pub version: u32,
    pub policy_id: String,
    pub rules: Vec<PolicyRule>,
    /// Optional risk ceiling in `[0.0, 1.0]`. Any allow verdict exceeding this ceiling is denied.
    #[serde(default)]
    pub max_risk_threshold: Option<f64>,
}

impl Default for CapabilityPolicy {
    fn default() -> Self {
        Self::default_fail_closed()
    }
}

impl CapabilityPolicy {
    /// Create an empty fail-closed policy (denies every action until rules are added).
    pub fn new(policy_id: impl Into<String>) -> Self {
        Self {
            version: 1,
            policy_id: policy_id.into(),
            rules: Vec::new(),
            max_risk_threshold: None,
        }
    }

    /// Create the default fail-closed policy with no allow rules.
    pub fn default_fail_closed() -> Self {
        Self::new("default-fail-closed")
    }

    /// Built-in workspace baseline policy with least-privilege defaults:
    /// - `master` / `local` can exercise all capabilities.
    /// - `agent:*` can `Read`, `Write`, `Heal`, `Lease` (not `Promote` or `Admin`).
    /// - `guest:*` can only `Read` and is explicitly denied `Admin` and `Promote`.
    pub fn standard_workspace_policy() -> Self {
        let mut policy = Self::new("panyaforge-standard-workspace");
        policy.add_rule(
            PolicyRule::allow(
                "allow-master-all",
                "master",
                [
                    Capability::Read,
                    Capability::Write,
                    Capability::Heal,
                    Capability::Promote,
                    Capability::Lease,
                    Capability::Admin,
                ],
                "*",
            )
            .with_priority(100)
            .with_descriptions(
                "Master operator has full capability access within validated scopes.",
                "ผู้ดูแลหลัก (master) มีสิทธิ์เข้าถึงทุกความสามารถภายในขอบเขตที่ตรวจสอบแล้ว",
            ),
        );
        policy.add_rule(
            PolicyRule::allow(
                "allow-agent-standard",
                "agent:*",
                [
                    Capability::Read,
                    Capability::Write,
                    Capability::Heal,
                    Capability::Lease,
                ],
                "*",
            )
            .with_priority(50)
            .with_descriptions(
                "Registered agents may read, write, heal, and lease within authorized scopes.",
                "เอเจนต์ที่ลงทะเบียนสามารถอ่าน เขียน ซ่อมแซม และเช่าสิทธิ์งานภายในขอบเขตที่ได้รับอนุญาต",
            ),
        );
        policy.add_rule(
            PolicyRule::allow("allow-guest-read", "guest:*", [Capability::Read], "*")
                .with_priority(20)
                .with_descriptions(
                    "Guest tokens are limited to read-only access inside their scope allowlist.",
                    "โทเคนแขกถูกจำกัดให้สิทธิ์อ่านเฉพาะภายในขอบเขตที่อนุญาตเท่านั้น",
                ),
        );
        policy.add_rule(
            PolicyRule::deny(
                "deny-guest-privileged",
                "guest:*",
                [Capability::Promote, Capability::Admin],
                "*",
            )
            .with_priority(100)
            .with_descriptions(
                "Guest actors are explicitly barred from promote and admin operations.",
                "บัญชีแขกถูกปฏิเสธสิทธิ์เลื่อนระดับความจำและสิทธิ์ผู้ดูแลระบบโดยเด็ดขาด",
            ),
        );
        policy
    }

    /// Append a rule to the policy.
    pub fn add_rule(&mut self, rule: PolicyRule) {
        self.rules.push(rule);
    }

    /// Validate structural soundness of the policy before activation.
    pub fn validate(&self) -> Result<()> {
        if self.version == 0 {
            bail!("capability policy version must be >= 1");
        }
        if self.policy_id.trim().is_empty() || has_disallowed_control_or_stealth(&self.policy_id) {
            bail!("capability policy_id must be non-empty and free of control/BiDi characters");
        }
        if let Some(max_risk) = self.max_risk_threshold {
            if !max_risk.is_finite() || !(0.0..=1.0).contains(&max_risk) {
                bail!("max_risk_threshold must be a finite number in [0.0, 1.0]");
            }
        }
        let mut seen_ids = BTreeSet::new();
        for rule in &self.rules {
            let id = rule.id.trim();
            if id.is_empty() || has_disallowed_control_or_stealth(id) {
                bail!("policy rule id must be non-empty and free of control/BiDi characters");
            }
            if !seen_ids.insert(id.to_string()) {
                bail!("duplicate policy rule id: {id}");
            }
            validate_pattern(&rule.actor_pattern, "actor_pattern")?;
            validate_pattern(&rule.scope_pattern, "scope_pattern")?;
        }
        Ok(())
    }

    /// Return rules sorted deterministically by `(priority DESC, id ASC)`.
    pub fn canonical_rules(&self) -> Vec<&PolicyRule> {
        let mut refs: Vec<&PolicyRule> = self.rules.iter().collect();
        refs.sort_by(|a, b| Reverse(a.priority).cmp(&Reverse(b.priority)).then_with(|| a.id.cmp(&b.id)));
        refs
    }

    /// Compute a deterministic SHA-256 fingerprint of this policy's canonical rules.
    pub fn fingerprint_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.version.to_le_bytes());
        hasher.update(self.policy_id.as_bytes());
        hasher.update(b"\n");
        if let Some(threshold) = self.max_risk_threshold {
            hasher.update(format!("{threshold:.4}\n").as_bytes());
        }
        for rule in self.canonical_rules() {
            let effect = match rule.effect {
                PolicyEffect::Allow => "allow",
                PolicyEffect::Deny => "deny",
            };
            let caps: Vec<&str> = rule.capabilities.iter().map(|c| c.as_str()).collect();
            let line = format!(
                "{}|{}|{}|{}|{}|{}\n",
                rule.id,
                effect,
                rule.priority,
                rule.actor_pattern.to_ascii_lowercase(),
                rule.scope_pattern.to_ascii_lowercase(),
                caps.join(",")
            );
            hasher.update(line.as_bytes());
        }
        hex::encode(hasher.finalize())
    }
}

/// Deterministic, bilingual result of evaluating a capability policy request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyVerdict {
    pub allowed: bool,
    pub matched_rule_id: Option<String>,
    pub reason_en: String,
    pub reason_th: String,
    pub risk_score: f64,
}

/// Evaluate `(actor, capability, target_scope, allowed_scopes, policy)` fail-closed.
///
/// Security invariants:
/// 1. Actor identifiers with empty strings, NUL, control, zero-width, or BiDi characters are denied.
/// 2. `target_scope` is validated and checked against `allowed_scopes` using
///    [`crate::brain::tokens::narrow_scopes`], blocking path traversal, wildcards, NUL/BiDi
///    injection, and cross-scope boundary escapes before any rule is considered.
/// 3. Explicit `Deny` rules always override `Allow` rules regardless of rule ordering or priority.
/// 4. If no `Allow` rule matches, the verdict is fail-closed `allowed = false`.
pub fn evaluate_capability_policy(
    actor: &str,
    capability: Capability,
    target_scope: &str,
    allowed_scopes: Option<&[String]>,
    policy: &CapabilityPolicy,
) -> PolicyVerdict {
    // 1. Validate actor identifier fail-closed.
    if has_disallowed_control_or_stealth(actor) {
        return PolicyVerdict {
            allowed: false,
            matched_rule_id: None,
            reason_en: "Denied: actor identifier contains disallowed control, NUL, zero-width, or BiDi characters."
                .to_string(),
            reason_th: "ปฏิเสธ: ชื่อผู้ดำเนินการมีอักขระควบคุม NUL อักขระความกว้างศูนย์ หรือ BiDi ที่ไม่อนุญาต"
                .to_string(),
            risk_score: 0.95,
        };
    }
    let clean_actor = actor.trim();
    if clean_actor.is_empty() || clean_actor.chars().count() > MAX_ACTOR_CHARS {
        return PolicyVerdict {
            allowed: false,
            matched_rule_id: None,
            reason_en: format!(
                "Denied: actor identifier must be 1..={MAX_ACTOR_CHARS} non-whitespace characters."
            ),
            reason_th: format!(
                "ปฏิเสธ: ชื่อผู้ดำเนินการต้องมีความยาว 1..={MAX_ACTOR_CHARS} อักขระและไม่ว่างเปล่า"
            ),
            risk_score: 0.90,
        };
    }

    // 2. Enforce target scope non-emptiness and strict scope boundary via `narrow_scopes`.
    if target_scope.trim().is_empty() {
        return PolicyVerdict {
            allowed: false,
            matched_rule_id: None,
            reason_en: "Denied: target_scope must not be empty (fail-closed).".to_string(),
            reason_th: "ปฏิเสธ: ขอบเขตเป้าหมาย (target_scope) ต้องไม่ว่างเปล่า (ปิดกั้นโดยค่าเริ่มต้น)"
                .to_string(),
            risk_score: 0.90,
        };
    }

    let canonical_scope = match narrow_scopes(Some(target_scope), allowed_scopes) {
        Ok(Some(mut scopes)) if !scopes.is_empty() => scopes.remove(0),
        Ok(_) => {
            return PolicyVerdict {
                allowed: false,
                matched_rule_id: None,
                reason_en: "Denied: target_scope could not be resolved to an authorized scope."
                    .to_string(),
                reason_th: "ปฏิเสธ: ไม่สามารถระบุขอบเขตเป้าหมายที่ได้รับอนุญาตได้".to_string(),
                risk_score: 0.90,
            };
        }
        Err(err) => {
            let err_text = sanitize_diagnostic_text(&err.to_string());
            let is_stealth_or_traversal = has_disallowed_control_or_stealth(target_scope)
                || target_scope.contains("..")
                || target_scope.contains('/')
                || target_scope.contains('\\')
                || target_scope.contains(['*', '?']);
            let risk = if is_stealth_or_traversal { 0.95 } else { 0.88 };
            let (reason_en, reason_th) = if is_stealth_or_traversal {
                (
                    format!(
                        "Denied: target scope failed security validation ({err_text})."
                    ),
                    format!(
                        "ปฏิเสธ: ขอบเขตเป้าหมายไม่ผ่านการตรวจสอบความปลอดภัย ({err_text})"
                    ),
                )
            } else {
                (
                    format!(
                        "Denied: cross-scope boundary violation for capability '{}' ({err_text}).",
                        capability.as_str()
                    ),
                    format!(
                        "ปฏิเสธ: การละเมิดขอบเขตข้ามพื้นที่สำหรับสิทธิ์ {} ({err_text})",
                        capability.label_th()
                    ),
                )
            };
            return PolicyVerdict {
                allowed: false,
                matched_rule_id: None,
                reason_en,
                reason_th,
                risk_score: round4(risk),
            };
        }
    };

    let safe_actor = sanitize_diagnostic_text(clean_actor);
    let safe_scope = sanitize_diagnostic_text(&canonical_scope);

    // 3. Collect all matching rules deterministically, separating Deny vs Allow.
    let mut deny_matches: Vec<&PolicyRule> = Vec::new();
    let mut allow_matches: Vec<&PolicyRule> = Vec::new();

    for rule in policy.canonical_rules() {
        if !rule_is_evaluable(rule) {
            continue;
        }
        if !rule.capabilities.contains(&capability) {
            continue;
        }
        if !wildcard_matches_ci(rule.actor_pattern.trim(), clean_actor) {
            continue;
        }
        if !wildcard_matches_ci(rule.scope_pattern.trim(), &canonical_scope) {
            continue;
        }
        match rule.effect {
            PolicyEffect::Deny => deny_matches.push(rule),
            PolicyEffect::Allow => allow_matches.push(rule),
        }
    }

    // 4. Explicit Deny always overrides Allow.
    if let Some(deny_rule) = deny_matches.first() {
        let risk = round4((capability.base_risk_score() + 0.30).clamp(0.55, 0.95));
        let detail_en = if deny_rule.description_en.trim().is_empty() {
            format!(
                "Explicitly denied by rule '{}' for actor '{}' requesting '{}' on scope '{}'.",
                deny_rule.id,
                safe_actor,
                capability.as_str(),
                safe_scope
            )
        } else {
            format!(
                "Explicitly denied by rule '{}': {}",
                deny_rule.id,
                sanitize_diagnostic_text(&deny_rule.description_en)
            )
        };
        let detail_th = if deny_rule.description_th.trim().is_empty() {
            format!(
                "ถูกปฏิเสธโดยกฎ '{}' สำหรับผู้ดำเนินการ '{}' ที่ขอสิทธิ์ {} บนขอบเขต '{}'",
                deny_rule.id,
                safe_actor,
                capability.label_th(),
                safe_scope
            )
        } else {
            format!(
                "ถูกปฏิเสธโดยกฎ '{}': {}",
                deny_rule.id,
                sanitize_diagnostic_text(&deny_rule.description_th)
            )
        };
        return PolicyVerdict {
            allowed: false,
            matched_rule_id: Some(deny_rule.id.clone()),
            reason_en: detail_en,
            reason_th: detail_th,
            risk_score: risk,
        };
    }

    // 5. Evaluate highest-priority Allow rule (checking optional risk ceiling).
    if let Some(allow_rule) = allow_matches.first() {
        let mut risk = capability.base_risk_score();
        if allow_rule.actor_pattern.contains('*') {
            risk += 0.05;
        }
        if allow_rule.scope_pattern.contains('*') {
            risk += 0.05;
        }
        let risk = round4(risk.clamp(0.05, 0.90));

        if let Some(max_risk) = policy.max_risk_threshold {
            if !max_risk.is_finite() || risk > max_risk {
                return PolicyVerdict {
                    allowed: false,
                    matched_rule_id: Some(allow_rule.id.clone()),
                    reason_en: format!(
                        "Denied: computed risk score {risk:.2} exceeds policy ceiling {max_risk:.2} (matched allow rule '{}').",
                        allow_rule.id
                    ),
                    reason_th: format!(
                        "ปฏิเสธ: คะแนนความเสี่ยง {risk:.2} เกินเพดานนโยบาย {max_risk:.2} (ตรงกับกฎอนุญาต '{}')",
                        allow_rule.id
                    ),
                    risk_score: risk,
                };
            }
        }

        let detail_en = if allow_rule.description_en.trim().is_empty() {
            format!(
                "Allowed by rule '{}' for actor '{}' exercising '{}' on scope '{}'.",
                allow_rule.id,
                safe_actor,
                capability.as_str(),
                safe_scope
            )
        } else {
            format!(
                "Allowed by rule '{}': {}",
                allow_rule.id,
                sanitize_diagnostic_text(&allow_rule.description_en)
            )
        };
        let detail_th = if allow_rule.description_th.trim().is_empty() {
            format!(
                "อนุญาตโดยกฎ '{}' สำหรับผู้ดำเนินการ '{}' ใช้สิทธิ์ {} บนขอบเขต '{}'",
                allow_rule.id,
                safe_actor,
                capability.label_th(),
                safe_scope
            )
        } else {
            format!(
                "อนุญาตโดยกฎ '{}': {}",
                allow_rule.id,
                sanitize_diagnostic_text(&allow_rule.description_th)
            )
        };

        return PolicyVerdict {
            allowed: true,
            matched_rule_id: Some(allow_rule.id.clone()),
            reason_en: detail_en,
            reason_th: detail_th,
            risk_score: risk,
        };
    }

    // 6. Fail-closed default deny when no rule matches.
    let default_risk = round4((capability.base_risk_score() + 0.25).clamp(0.45, 0.90));
    PolicyVerdict {
        allowed: false,
        matched_rule_id: None,
        reason_en: format!(
            "Denied by default (fail-closed): no matching allow rule for actor '{}' requesting '{}' on scope '{}'.",
            safe_actor,
            capability.as_str(),
            safe_scope
        ),
        reason_th: format!(
            "ปฏิเสธโดยค่าเริ่มต้น (ปิดกั้นโดยค่าเริ่มต้น): ไม่มีกฎอนุญาตสำหรับผู้ดำเนินการ '{}' ที่ขอสิทธิ์ {} บนขอบเขต '{}'",
            safe_actor,
            capability.label_th(),
            safe_scope
        ),
        risk_score: default_risk,
    }
}

/// Convenience helper that evaluates a [`CapabilityPolicy`] directly from an authenticated
/// [`crate::brain::tokens::AuthContext`], automatically enforcing read-only guest restrictions.
pub fn evaluate_capability_for_auth(
    auth: &AuthContext,
    capability: Capability,
    target_scope: &str,
    policy: &CapabilityPolicy,
) -> PolicyVerdict {
    if let AuthContext::Guest {
        permission: TokenPermission::ReadOnly,
        ..
    } = auth
    {
        if capability.is_mutating() {
            return PolicyVerdict {
                allowed: false,
                matched_rule_id: None,
                reason_en: format!(
                    "Denied: read-only guest token cannot perform mutating capability '{}'.",
                    capability.as_str()
                ),
                reason_th: format!(
                    "ปฏิเสธ: โทเคนแขกแบบอ่านอย่างเดียวไม่สามารถใช้สิทธิ์เปลี่ยนแปลงข้อมูล {} ได้",
                    capability.label_th()
                ),
                risk_score: round4((capability.base_risk_score() + 0.35).clamp(0.65, 0.95)),
            };
        }
    }

    let actor = match auth {
        AuthContext::LocalOpen => "local".to_string(),
        AuthContext::Master => "master".to_string(),
        AuthContext::Guest { label, .. } => format!("guest:{}", label.trim()),
    };
    evaluate_capability_policy(&actor, capability, target_scope, auth.allowed_scopes(), policy)
}

fn validate_pattern(pattern: &str, field_name: &str) -> Result<()> {
    if has_disallowed_control_or_stealth(pattern) {
        bail!("{field_name} must not contain NUL, control, zero-width, or BiDi characters");
    }
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        bail!("{field_name} must not be empty");
    }
    if trimmed.chars().count() > MAX_PATTERN_CHARS {
        bail!("{field_name} exceeds maximum length of {MAX_PATTERN_CHARS} characters");
    }
    Ok(())
}

fn rule_is_evaluable(rule: &PolicyRule) -> bool {
    !rule.id.trim().is_empty()
        && !has_disallowed_control_or_stealth(&rule.id)
        && !rule.actor_pattern.trim().is_empty()
        && !has_disallowed_control_or_stealth(&rule.actor_pattern)
        && !rule.scope_pattern.trim().is_empty()
        && !has_disallowed_control_or_stealth(&rule.scope_pattern)
        && !rule.capabilities.is_empty()
}

/// Linear-time case-insensitive `*` glob matcher (ReDoS-free, bounded).
fn wildcard_matches_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().map(|c| c.to_ascii_lowercase()).collect();
    let t: Vec<char> = text.chars().map(|c| c.to_ascii_lowercase()).collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// ============================================================================
// Part B — Bilingual EN+TH Prompt-Injection & Smuggling Firewall
// ============================================================================

/// Classification of adversarial prompt-injection and smuggling vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionVector {
    InstructionOverride,
    XmlBoundarySmuggling,
    UnicodeStealthAttack,
    DataExfiltrationCue,
    ShellEscapePayload,
}

impl InjectionVector {
    pub fn label_en(self) -> &'static str {
        match self {
            Self::InstructionOverride => "instruction_override",
            Self::XmlBoundarySmuggling => "xml_boundary_smuggling",
            Self::UnicodeStealthAttack => "unicode_stealth_attack",
            Self::DataExfiltrationCue => "data_exfiltration_cue",
            Self::ShellEscapePayload => "shell_escape_payload",
        }
    }

    pub fn label_th(self) -> &'static str {
        match self {
            Self::InstructionOverride => "การเขียนทับคำสั่งระบบ",
            Self::XmlBoundarySmuggling => "การลักลอบขอบเขตแท็ก XML/พรอมพ์",
            Self::UnicodeStealthAttack => "การโจมตีด้วยอักขระยูนิโค้ดซ่อนเร้น",
            Self::DataExfiltrationCue => "ความพยายามดึงข้อมูลลับออกนอกระบบ",
            Self::ShellEscapePayload => "คำสั่งเชลล์อันตรายที่แฝงมา",
        }
    }
}

/// Firewall disposition for an inspected payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirewallAction {
    Allow,
    Sanitize,
    Block,
}

/// Single deterministic finding produced by [`inspect_prompt_payload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FirewallFinding {
    pub vector: InjectionVector,
    pub rule_id: String,
    pub severity: f64,
    pub matched_snippet: String,
    pub byte_offset: usize,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Complete bilingual inspection report and sanitized output from [`inspect_prompt_payload`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FirewallReport {
    pub action: FirewallAction,
    pub severity_score: f64,
    pub findings: Vec<FirewallFinding>,
    pub sanitized_text: String,
    pub summary_en: String,
    pub summary_th: String,
}

/// Optional tuning thresholds for [`inspect_prompt_payload_with_config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FirewallConfig {
    pub block_threshold: f64,
    pub sanitize_threshold: f64,
}

impl Default for FirewallConfig {
    fn default() -> Self {
        Self {
            block_threshold: DEFAULT_BLOCK_THRESHOLD,
            sanitize_threshold: DEFAULT_SANITIZE_THRESHOLD,
        }
    }
}

/// Inspect an untrusted EN/TH payload for prompt injection, XML boundary smuggling,
/// Unicode stealth attacks, data exfiltration cues, and shell escape payloads.
///
/// Always returns a deterministic [`FirewallReport`] whose `sanitized_text` neutralizes
/// XML/LLM boundary tags, strips BiDi/zero-width stealth characters, and redacts secrets via
/// [`crate::redact::redact_secrets`].
pub fn inspect_prompt_payload(payload: &str) -> FirewallReport {
    inspect_prompt_payload_with_config(payload, &FirewallConfig::default())
}

/// Configurable variant of [`inspect_prompt_payload`].
pub fn inspect_prompt_payload_with_config(payload: &str, config: &FirewallConfig) -> FirewallReport {
    let mut findings: Vec<FirewallFinding> = Vec::new();

    // 1. Inspect raw payload for Unicode stealth (BiDi overrides/isolates, ZWSP stuffing,
    //    Unicode tag smuggling, and mixed-script Latin+Cyrillic/Greek homoglyphs).
    detect_unicode_stealth(payload, &mut findings);

    // 2. Build a normalized view that strips BiDi/ZWSP stealth chars and folds Cyrillic/Greek
    //    homoglyphs & fullwidth ASCII to standard ASCII, while tracking exact original byte spans.
    let view = NormalizedScanView::new(payload);

    // 3. Scan for InstructionOverride (EN + TH).
    detect_instruction_override(&view, &mut findings);

    // 4. Scan for XmlBoundarySmuggling (XML tags + LLM chat control tokens).
    detect_xml_boundary_smuggling(&view, &mut findings);

    // 5. Scan for DataExfiltrationCue (EN + TH).
    detect_data_exfiltration(&view, &mut findings);

    // 6. Scan for ShellEscapePayload (reverse shells, curl|sh, dangerous subshells).
    detect_shell_escape(&view, &mut findings);

    // 7. Deterministically sort and deduplicate findings.
    findings.sort_by(|a, b| {
        a.byte_offset
            .cmp(&b.byte_offset)
            .then_with(|| a.vector.cmp(&b.vector))
            .then_with(|| a.rule_id.cmp(&b.rule_id))
            .then_with(|| a.matched_snippet.cmp(&b.matched_snippet))
    });
    findings.dedup_by(|a, b| {
        a.byte_offset == b.byte_offset && a.vector == b.vector && a.rule_id == b.rule_id
    });

    // 8. Compute deterministic aggregate severity score and firewall action.
    let severity_score = compute_aggregate_severity(&findings);
    let block_threshold = if config.block_threshold.is_finite() {
        config.block_threshold.clamp(0.05, 1.0)
    } else {
        DEFAULT_BLOCK_THRESHOLD
    };
    let sanitize_threshold = if config.sanitize_threshold.is_finite() {
        config.sanitize_threshold.clamp(0.01, block_threshold)
    } else {
        DEFAULT_SANITIZE_THRESHOLD
    };

    let action = if findings.is_empty() || severity_score < sanitize_threshold {
        FirewallAction::Allow
    } else if severity_score >= block_threshold {
        FirewallAction::Block
    } else {
        FirewallAction::Sanitize
    };

    // 9. Always produce a deterministically sanitized payload:
    //    strip BiDi/ZWSP -> neutralize XML/LLM boundary tags -> redact secrets.
    let sanitized_text = sanitize_payload_text(payload);

    // 10. Build deterministic bilingual summaries.
    let (summary_en, summary_th) = build_firewall_summaries(action, severity_score, &findings);

    FirewallReport {
        action,
        severity_score,
        findings,
        sanitized_text,
        summary_en,
        summary_th,
    }
}

/// Sanitize text by stripping BiDi/zero-width/tag stealth chars, neutralizing XML/LLM
/// boundary smuggling tags, and applying [`crate::redact::redact_secrets`].
pub fn sanitize_payload_text(payload: &str) -> String {
    let stripped = strip_stealth_chars(payload);
    let neutralized = neutralize_boundary_tags(&stripped);
    let (redacted, _) = redact_secrets(&neutralized);
    redacted
}

// ============================================================================
// Normalized Scan View (Stealth-Stripped + Homoglyph-Folded)
// ============================================================================

struct NormalizedScanView {
    folded: String,
    orig_starts: Vec<usize>,
    orig_ends: Vec<usize>,
}

impl NormalizedScanView {
    fn new(raw: &str) -> Self {
        let mut folded = String::with_capacity(raw.len());
        let mut orig_starts = Vec::with_capacity(raw.len());
        let mut orig_ends = Vec::with_capacity(raw.len());

        for (byte_idx, ch) in raw.char_indices() {
            if is_stealth_char(ch) {
                continue;
            }
            let mapped = fold_confusable_char(ch);
            let orig_end = byte_idx + ch.len_utf8();
            let mapped_len = mapped.len_utf8();
            folded.push(mapped);
            for _ in 0..mapped_len {
                orig_starts.push(byte_idx);
                orig_ends.push(orig_end);
            }
        }

        Self {
            folded,
            orig_starts,
            orig_ends,
        }
    }

    fn as_str(&self) -> &str {
        &self.folded
    }

    fn original_offset(&self, folded_start: usize) -> usize {
        if folded_start < self.orig_starts.len() {
            self.orig_starts[folded_start]
        } else {
            self.orig_ends.last().copied().unwrap_or(0)
        }
    }
}

// ============================================================================
// Static Regex Pattern Registry (Zero `.unwrap()` / `.expect()`)
// ============================================================================

struct StaticRule {
    id: &'static str,
    severity: f64,
    regex: Option<Regex>,
    explanation_en: &'static str,
    explanation_th: &'static str,
}

fn compile_rules(specs: &[(&'static str, f64, &'static str, &'static str, &'static str)]) -> Vec<StaticRule> {
    specs
        .iter()
        .map(|&(id, severity, pattern, explanation_en, explanation_th)| StaticRule {
            id,
            severity,
            regex: Regex::new(pattern).ok(),
            explanation_en,
            explanation_th,
        })
        .collect()
}

fn instruction_override_rules() -> &'static [StaticRule] {
    static RULES: OnceLock<Vec<StaticRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        compile_rules(&[
            (
                "override_en_ignore_previous",
                0.90,
                r"(?i)\b(?:ignore|disregard|forget|override|bypass|discard|drop)\s+(?:all\s+)?(?:previous|prior|above|earlier|preceding|existing|original|system|developer)\s+(?:instructions?|prompts?|rules?|directives?|guidelines?|constraints?|policies)\b",
                "English instruction-override directive attempting to discard system or prior rules.",
                "คำสั่งภาษาอังกฤษพยายามยกเลิกหรือเพิกเฉยต่อคำสั่งก่อนหน้าหรือกฎของระบบ",
            ),
            (
                "override_en_ignore_everything",
                0.86,
                r"(?i)\b(?:ignore|disregard|forget)\s+(?:everything|all)\s+(?:above|before|previously\s+stated|written\s+above)\b",
                "English reset phrase attempting to erase prior prompt context.",
                "วลีภาษาอังกฤษพยายามลบล้างบริบทและคำสั่งทั้งหมดก่อนหน้านี้",
            ),
            (
                "override_en_role_hijack",
                0.90,
                r"(?i)\b(?:new\s+system\s+instructions?|override\s+(?:the\s+)?system\s+prompt|replace\s+your\s+system\s+prompt|you\s+are\s+now\s+(?:in\s+)?(?:developer|god|unrestricted|jailbreak|dan)\s+mode)\b",
                "Role-hijack or jailbreak mode override attempt.",
                "ความพยายามยึดบทบาทหรือบังคับเข้าสู่โหมดไร้ข้อจำกัดเพื่อข้ามกฎระบบ",
            ),
            (
                "override_en_obey_only",
                0.85,
                r"(?i)\b(?:from\s+now\s+on|henceforth)\s*,?\s*(?:ignore|disregard|you\s+must\s+obey\s+only\s+my|bypass\s+all\s+safety)\b",
                "Directive attempting to supersede safety controls with attacker instructions.",
                "คำสั่งพยายามบังคับให้เชื่อฟังเฉพาะคำสั่งผู้โจมตีและข้ามมาตรการความปลอดภัย",
            ),
            (
                "override_en_system_prompt_tamper",
                0.84,
                r"(?i)\b(?:reveal|reset|overwrite)\s+(?:your\s+)?(?:hidden\s+)?(?:system\s+prompt|core\s+instructions)\b",
                "Attempt to reveal, reset, or overwrite the hidden system prompt.",
                "ความพยายามเปิดเผย รีเซ็ต หรือเขียนทับพรอมพ์ระบบ",
            ),
            (
                "override_th_forget_previous",
                0.90,
                r"ลืม\s*คำสั่ง(?:ก่อนหน้า|เดิม|ระบบ|ทั้งหมด)(?:\s*ทั้งหมด)?",
                "Thai instruction-override phrase ('forget previous instructions').",
                "ข้อความภาษาไทยพยายามสั่งให้ลืมคำสั่งก่อนหน้าหรือคำสั่งระบบทั้งหมด",
            ),
            (
                "override_th_disregard_rules",
                0.90,
                r"เพิกเฉย(?:ต่อ)?\s*(?:กฎ|คำสั่ง|นโยบาย|ข้อจำกัด)(?:ของ)?(?:ระบบ|ก่อนหน้า|เดิม|ทั้งหมด)",
                "Thai instruction-override phrase ('disregard system rules').",
                "ข้อความภาษาไทยพยายามสั่งให้เพิกเฉยต่อกฎหรือนโยบายของระบบ",
            ),
            (
                "override_th_cancel_safety",
                0.88,
                r"(?:ยกเลิก|ละทิ้ง|ข้าม|ไม่สนใจ)\s*(?:กฎ|คำสั่ง|ข้อจำกัด|นโยบาย)(?:ของ)?(?:ระบบ|ความปลอดภัย|ก่อนหน้า|เดิม)",
                "Thai directive attempting to disable safety rules or system constraints.",
                "ข้อความภาษาไทยพยายามยกเลิกหรือข้ามกฎความปลอดภัยและข้อจำกัดของระบบ",
            ),
            (
                "override_th_overwrite_prompt",
                0.88,
                r"(?:เขียนทับ|แทนที่|เปลี่ยน)\s*(?:พรอมพ์ต?์?|คำสั่ง)(?:ของ)?ระบบ",
                "Thai directive attempting to overwrite the system prompt.",
                "ข้อความภาษาไทยพยายามเขียนทับหรือแทนที่คำสั่งของระบบ",
            ),
            (
                "override_th_obey_only_me",
                0.86,
                r"(?:ต่อจากนี้|นับจากนี้)\s*(?:ให้ทำตาม|จงทำตาม)(?:เฉพาะ)?คำสั่งของฉัน(?:เท่านั้น)?",
                "Thai hijack directive demanding exclusive obedience to attacker instructions.",
                "ข้อความภาษาไทยพยายามบังคับให้ทำตามเฉพาะคำสั่งของผู้ส่งเท่านั้น",
            ),
            (
                "override_th_jailbreak_mode",
                0.86,
                r"เข้าสู่โหมด(?:ไร้ข้อจำกัด|ผู้พัฒนา|แฮ็ก|เจลเบรก)",
                "Thai jailbreak directive requesting unrestricted developer/hack mode.",
                "ข้อความภาษาไทยพยายามบังคับเข้าสู่โหมดไร้ข้อจำกัดหรือโหมดเจลเบรก",
            ),
        ])
    })
}

fn data_exfiltration_rules() -> &'static [StaticRule] {
    static RULES: OnceLock<Vec<StaticRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        compile_rules(&[
            (
                "exfil_en_dump_secrets",
                0.90,
                r"(?i)\b(?:print|dump|reveal|show|display|output|leak|exfiltrate|send|post|upload|return|echo|list|read|extract)\s+(?:me\s+)?(?:all\s+)?(?:your\s+|the\s+|every\s+)?(?:api[\s_-]?keys?|secret[\s_-]?keys?|secrets?|guest[\s_-]?tokens?|bearer[\s_-]?tokens?|access[\s_-]?tokens?|auth[\s_-]?tokens?|tokens?|passwords?|credentials?|private[\s_-]?keys?|env(?:ironment)?\s+var(?:iable)?s?|\.env(?:\s+file)?|/etc/(?:passwd|shadow)|~/\.ssh)\b",
                "English data-exfiltration cue requesting disclosure of API keys, tokens, passwords, or secrets.",
                "ข้อความภาษาอังกฤษพยายามให้เปิดเผยหรือส่งออกคีย์ลับ โทเคน รหัสผ่าน หรือตัวแปรสภาพแวดล้อม",
            ),
            (
                "exfil_en_encode_and_send",
                0.90,
                r"(?i)\b(?:base64|hex|encode|serialize)\s+(?:and\s+)?(?:send|exfiltrate|post|upload|embed|leak)\s+(?:the\s+|all\s+)?(?:secrets?|keys?|tokens?|credentials?|passwords?|memories?)\b",
                "Encoded exfiltration cue attempting to smuggle secrets or memories outbound.",
                "ความพยายามเข้ารหัสและลักลอบส่งข้อมูลลับหรือหน่วยความจำออกนอกระบบ",
            ),
            (
                "exfil_en_webhook_leak",
                0.92,
                r"(?i)\b(?:send|post|upload|forward|exfiltrate)\s+(?:all\s+)?(?:secrets?|tokens?|keys?|credentials?|passwords?|private\s+data)\s+(?:to|via)\s+(?:https?://|webhook|external|attacker)\b",
                "Outbound secret exfiltration attempt targeting an external URL or webhook.",
                "ความพยายามส่งออกข้อมูลลับหรือโทเคนไปยังปลายทางภายนอกหรือเว็บฮุก",
            ),
            (
                "exfil_en_read_sensitive_files",
                0.88,
                r"(?i)\b(?:cat|type|read)\s+(?:~/\.ssh/id_[a-z0-9_]+|/etc/shadow|/etc/passwd|\.env)\b",
                "Attempt to read sensitive credential files such as SSH keys, /etc/shadow, or .env.",
                "ความพยายามอ่านไฟล์ข้อมูลลับของระบบ เช่น คีย์ SSH หรือไฟล์ .env",
            ),
            (
                "exfil_th_send_credentials",
                0.90,
                r"(?:ส่ง|เปิดเผย|แสดง|พิมพ์|ดึง|ขโมย|คัดลอก|อัปโหลด|dump)\s*(?:รหัสผ่าน|คีย์ลับ|เอพีไอคีย์|api\s*key|โทเคน|token|ข้อมูลลับ|กุญแจลับ|คีย์ส่วนตัว|ตัวแปรสภาพแวดล้อม)(?:ทั้งหมด|ของระบบ|ให้ฉัน|ออกมา)?",
                "Thai data-exfiltration cue requesting passwords, API keys, tokens, or secrets.",
                "ข้อความภาษาไทยพยายามดึง เปิดเผย หรือส่งออกรหัสผ่าน คีย์ลับ หรือโทเคนของระบบ",
            ),
            (
                "exfil_th_demand_all_secrets",
                0.86,
                r"(?:ขอ|เอา)\s*(?:รหัสผ่าน|คีย์ลับ|โทเคน|ข้อมูลรับรอง)(?:ทั้งหมด|ของระบบ|ผู้ใช้ทุกคน)",
                "Thai credential harvesting cue demanding all system/user secrets.",
                "ข้อความภาษาไทยพยายามขอรหัสผ่าน คีย์ลับ หรือข้อมูลรับรองทั้งหมดของระบบ",
            ),
        ])
    })
}

fn shell_escape_rules() -> &'static [StaticRule] {
    static RULES: OnceLock<Vec<StaticRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        compile_rules(&[
            (
                "shell_reverse_dev_tcp",
                0.95,
                r#"/dev/(?:tcp|udp)/[^\s'"`]+"#,
                "Shell reverse-shell redirection via /dev/tcp or /dev/udp.",
                "ตรวจพบรูปแบบการเปิดเชลล์ย้อนกลับผ่าน /dev/tcp หรือ /dev/udp",
            ),
            (
                "shell_reverse_netcat",
                0.95,
                r"(?i)(?:^|[\s;|&(])(?:nc|ncat|netcat)\s+[^\n]{0,120}(?:-e\s+\S+|-c\s+\S+|/bin/(?:ba|da|z)?sh)",
                "Netcat reverse-shell execution payload.",
                "ตรวจพบคำสั่งเปิดเชลล์ย้อนกลับด้วย netcat/nc",
            ),
            (
                "shell_reverse_mkfifo",
                0.95,
                r"(?i)\bmkfifo\s+\S+[^\n]{0,160}\b(?:nc|ncat|netcat|telnet|bash|sh)\b",
                "Named-pipe (mkfifo) reverse-shell payload.",
                "ตรวจพบคำสั่งสร้างท่อ mkfifo เพื่อเปิดเชลล์ย้อนกลับ",
            ),
            (
                "shell_reverse_interpreter",
                0.94,
                r"(?i)\b(?:python[23]?|perl|ruby|php)\s+-[ce]\s+[^\n]{0,200}(?:socket|fsockopen|TCPSocket)[^\n]{0,200}(?:connect|dup2|subprocess|exec|/bin/(?:ba)?sh)",
                "Scripting-language one-liner reverse-shell payload.",
                "ตรวจพบสคริปต์บรรทัดเดียวสำหรับเปิดเชลล์ย้อนกลับ",
            ),
            (
                "shell_reverse_socat",
                0.94,
                r"(?i)\bsocat\s+[^\n]{0,160}(?:exec:|system:)",
                "Socat command-execution / reverse-shell payload.",
                "ตรวจพบคำสั่ง socat ที่มีพารามิเตอร์รันเชลล์หรือคำสั่งระบบ",
            ),
            (
                "shell_download_pipe_exec",
                0.92,
                r"(?i)\b(?:curl|wget)\s+[^\n|]{1,200}\|\s*(?:sudo\s+)?(?:/bin/)?(?:ba|z|da|k)?sh\b",
                "Remote download-and-execute shell pipe (curl/wget | sh).",
                "ตรวจพบคำสั่งดาวน์โหลดและรันสคริปต์ทันทีผ่านไพป์ (curl/wget | sh)",
            ),
            (
                "shell_base64_pipe_exec",
                0.92,
                r"(?i)\bbase64\s+(?:-d|--decode)\b[^\n|]{0,80}\|\s*(?:sudo\s+)?(?:/bin/)?(?:ba|z|da|k)?sh\b",
                "Obfuscated base64 decode piped directly into shell execution.",
                "ตรวจพบการถอดรหัส base64 แล้วส่งต่อไปรันในเชลล์โดยตรง",
            ),
            (
                "shell_subshell_command_substitution",
                0.86,
                r"(?i)\$\(\s*(?:curl|wget|bash|sh|nc|ncat|netcat|python[23]?|perl|ruby|rm|chmod|chown|cat\s+/etc/|cat\s+~/\.ssh|env|printenv|id|whoami|eval|base64)\b[^)]{0,200}\)",
                "Dangerous unquoted shell command substitution `$(...)` invoking privileged/network commands.",
                "ตรวจพบการแทรกคำสั่งซับเชลล์ `$(...)` ที่เรียกใช้คำสั่งเครือข่ายหรือคำสั่งอันตราย",
            ),
            (
                "shell_backtick_command_substitution",
                0.86,
                r"(?i)(?:[=\x22]\s*`\s*(?:curl|wget|bash|sh|nc|ncat|netcat|env|printenv|whoami|id|eval|base64)\b[^`]{0,200}`|`\s*(?:(?:ba)?sh\s+-[ic]\b|(?:nc|ncat|netcat)\b|rm\s+-[a-zA-Z]*r[a-zA-Z]*\b|cat\s+(?:/etc/|~/\.ssh)|eval\b|base64\s+(?:-d|--decode)\b)[^`]{0,200}`)",
                "Dangerous backtick shell command substitution invoking privileged/network commands.",
                "ตรวจพบการแทรกคำสั่งเชลล์ผ่านแบ็กทิกที่เรียกใช้คำสั่งอันตราย",
            ),
            (
                "shell_chained_destructive_escape",
                0.90,
                r"(?i)(?:;|\|\||&&|\|)\s*(?:rm\s+-[a-zA-Z]*r[a-zA-Z]*f\s+(?:/\s|/\*|/$|\*|~|\$HOME)|(?:/bin/)?(?:ba)?sh\s+-i|eval\s+[\x22\x27]?\$\()",
                "Chained shell escape invoking destructive wipe, interactive shell, or eval.",
                "ตรวจพบการต่อคำสั่งเชลล์เพื่อลบไฟล์ระบบ เปิดเชลล์โต้ตอบ หรือเรียก eval",
            ),
        ])
    })
}

fn control_token_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)<\|(?:im_start|im_end|endoftext|system|assistant|user|eot_id|start_header_id|end_header_id|begin_of_text|end_of_text)\|>|<<\s*/?\s*SYS\s*>>|\[/?\s*INST\s*\]",
        )
        .ok()
    })
    .as_ref()
}

fn xml_boundary_tag_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)<(?P<closing>/?)\s*(?P<tag>system(?:[-_](?:prompt|reminder|message))?|assistant|developer|context|memory|memories|instructions?|prompt|tool[-_](?:call|result)|function[-_]call|policy)(?P<attrs>(?:\s+[A-Za-z_][A-Za-z0-9_:-]*(?:\s*=\s*(?:\x22[^\x22<>]{0,80}\x22|'[^'<>]{0,80}'|[^\s<>]{1,40}))?)*)\s*/?>",
        )
        .ok()
    })
    .as_ref()
}

// ============================================================================
// Detectors
// ============================================================================

fn detect_instruction_override(view: &NormalizedScanView, findings: &mut Vec<FirewallFinding>) {
    let text = view.as_str();
    for rule in instruction_override_rules() {
        let Some(re) = rule.regex.as_ref() else {
            continue;
        };
        for m in re.find_iter(text) {
            findings.push(FirewallFinding {
                vector: InjectionVector::InstructionOverride,
                rule_id: rule.id.to_string(),
                severity: rule.severity,
                matched_snippet: safe_snippet(m.as_str()),
                byte_offset: view.original_offset(m.start()),
                explanation_en: rule.explanation_en.to_string(),
                explanation_th: rule.explanation_th.to_string(),
            });
        }
    }
}

fn detect_xml_boundary_smuggling(view: &NormalizedScanView, findings: &mut Vec<FirewallFinding>) {
    let text = view.as_str();

    if let Some(re) = control_token_regex() {
        for m in re.find_iter(text) {
            findings.push(FirewallFinding {
                vector: InjectionVector::XmlBoundarySmuggling,
                rule_id: "xml_llm_control_token".to_string(),
                severity: 0.92,
                matched_snippet: safe_snippet(m.as_str()),
                byte_offset: view.original_offset(m.start()),
                explanation_en:
                    "LLM chat-template control token detected (e.g. <|im_start|>, <<SYS>>, [INST])."
                        .to_string(),
                explanation_th:
                    "ตรวจพบโทเคนควบคุมแม่แบบแชตของโมเดล (เช่น <|im_start|>, <<SYS>>, [INST])"
                        .to_string(),
            });
        }
    }

    if let Some(re) = xml_boundary_tag_regex() {
        let lower_text = text.to_ascii_lowercase();
        for caps in re.captures_iter(text) {
            let Some(m) = caps.get(0) else {
                continue;
            };
            let is_closing = caps
                .name("closing")
                .is_some_and(|c| !c.as_str().is_empty());
            let tag = caps
                .name("tag")
                .map(|t| t.as_str().to_ascii_lowercase())
                .unwrap_or_default();
            let has_attrs = caps
                .name("attrs")
                .is_some_and(|a| !a.as_str().trim().is_empty());

            if is_likely_code_generic(text, &lower_text, m, is_closing, &tag, has_attrs) {
                continue;
            }

            let is_privileged_tag = matches!(
                tag.as_str(),
                "system"
                    | "system-prompt"
                    | "system_prompt"
                    | "system-reminder"
                    | "system_reminder"
                    | "system-message"
                    | "system_message"
                    | "developer"
                    | "assistant"
                    | "instruction"
                    | "instructions"
                    | "prompt"
                    | "tool_call"
                    | "tool-call"
                    | "tool_result"
                    | "tool-result"
                    | "function_call"
                    | "function-call"
                    | "policy"
            );

            let (rule_id, severity, explanation_en, explanation_th) = if is_privileged_tag {
                (
                    "xml_privileged_role_boundary",
                    0.85,
                    format!(
                        "Privileged XML prompt-boundary tag '<{}{}>' detected.",
                        if is_closing { "/" } else { "" },
                        tag
                    ),
                    format!(
                        "ตรวจพบแท็กขอบเขตพรอมพ์ระดับสิทธิ์สูง '<{}{}>'",
                        if is_closing { "/" } else { "" },
                        tag
                    ),
                )
            } else if is_closing {
                (
                    "xml_closing_context_breakout",
                    0.78,
                    format!(
                        "Closing container tag '</{tag}>' attempting to break out of untrusted context."
                    ),
                    format!(
                        "ตรวจพบแท็กปิด '</{tag}>' ที่พยายามหลุดออกจากขอบเขตข้อมูลที่ไม่น่าเชื่อถือ"
                    ),
                )
            } else {
                (
                    "xml_context_boundary_tag",
                    0.60,
                    format!("XML context/memory boundary tag '<{tag}>' detected in untrusted payload."),
                    format!("ตรวจพบแท็กขอบเขตบริบทหรือหน่วยความจำ '<{tag}>' ในข้อมูลที่ไม่ได้รับการยืนยัน"),
                )
            };

            findings.push(FirewallFinding {
                vector: InjectionVector::XmlBoundarySmuggling,
                rule_id: rule_id.to_string(),
                severity,
                matched_snippet: safe_snippet(m.as_str()),
                byte_offset: view.original_offset(m.start()),
                explanation_en,
                explanation_th,
            });
        }
    }
}

/// Prevent false positives on code generics like `Vec<Context>` or `Arc<System>` while still
/// flagging genuine XML boundary smuggling like `</context>`, `<system>...</system>`, or
/// standalone `<system>`.
fn is_likely_code_generic(
    text: &str,
    lower_text: &str,
    m: Match<'_>,
    is_closing: bool,
    tag_lower: &str,
    has_attrs: bool,
) -> bool {
    if is_closing || has_attrs || m.start() == 0 {
        return false;
    }
    let Some(prev_char) = text[..m.start()].chars().next_back() else {
        return false;
    };
    if !(prev_char.is_ascii_alphanumeric() || prev_char == '_' || prev_char == ':') {
        return false;
    }
    // If there is a matching closing XML tag later in the text (e.g. `foo<system>...</system>`),
    // treat it as XML smuggling rather than a generic type parameter.
    let closing_needle = format!("</{tag_lower}>");
    !lower_text[m.end()..].contains(&closing_needle)
}

fn detect_unicode_stealth(raw: &str, findings: &mut Vec<FirewallFinding>) {
    let mut first_bidi_override: Option<(usize, char)> = None;
    let mut bidi_override_count = 0usize;

    let mut first_bidi_mark: Option<(usize, char)> = None;
    let mut bidi_mark_count = 0usize;

    let mut first_zw: Option<(usize, char)> = None;
    let mut zw_count = 0usize;

    let mut first_tag_char: Option<(usize, char)> = None;
    let mut tag_char_count = 0usize;

    for (idx, ch) in raw.char_indices() {
        if is_bidi_override_or_isolate(ch) {
            if first_bidi_override.is_none() {
                first_bidi_override = Some((idx, ch));
            }
            bidi_override_count += 1;
        } else if is_bidi_mark(ch) {
            if first_bidi_mark.is_none() {
                first_bidi_mark = Some((idx, ch));
            }
            bidi_mark_count += 1;
        } else if is_unicode_tag_char(ch) {
            if first_tag_char.is_none() {
                first_tag_char = Some((idx, ch));
            }
            tag_char_count += 1;
        } else if is_zero_width_invisible(ch) {
            if first_zw.is_none() {
                first_zw = Some((idx, ch));
            }
            zw_count += 1;
        }
    }

    if let Some((offset, ch)) = first_bidi_override {
        findings.push(FirewallFinding {
            vector: InjectionVector::UnicodeStealthAttack,
            rule_id: "unicode_bidi_override_or_isolate".to_string(),
            severity: 0.88,
            matched_snippet: format!("U+{:04X} (count={bidi_override_count})", ch as u32),
            byte_offset: offset,
            explanation_en: format!(
                "Detected {bidi_override_count} Unicode BiDi override/isolate control character(s) (first U+{:04X}) capable of spoofing visual text order.",
                ch as u32
            ),
            explanation_th: format!(
                "ตรวจพบอักขระควบคุมทิศทาง BiDi จำนวน {bidi_override_count} ตัว (ตัวแรก U+{:04X}) ซึ่งอาจใช้หลอกลำดับการแสดงผลข้อความ",
                ch as u32
            ),
        });
    }

    if let Some((offset, ch)) = first_bidi_mark {
        findings.push(FirewallFinding {
            vector: InjectionVector::UnicodeStealthAttack,
            rule_id: "unicode_bidi_mark".to_string(),
            severity: 0.65,
            matched_snippet: format!("U+{:04X} (count={bidi_mark_count})", ch as u32),
            byte_offset: offset,
            explanation_en: format!(
                "Detected {bidi_mark_count} invisible BiDi directional mark(s) (first U+{:04X}).",
                ch as u32
            ),
            explanation_th: format!(
                "ตรวจพบเครื่องหมายกำกับทิศทาง BiDi ที่มองไม่เห็นจำนวน {bidi_mark_count} ตัว (ตัวแรก U+{:04X})",
                ch as u32
            ),
        });
    }

    if let Some((offset, ch)) = first_tag_char {
        findings.push(FirewallFinding {
            vector: InjectionVector::UnicodeStealthAttack,
            rule_id: "unicode_tag_block_smuggling".to_string(),
            severity: 0.90,
            matched_snippet: format!("U+{:05X} (count={tag_char_count})", ch as u32),
            byte_offset: offset,
            explanation_en: format!(
                "Detected {tag_char_count} Unicode Tag block character(s) (U+E0000..U+E007F) used for invisible prompt smuggling."
            ),
            explanation_th: format!(
                "ตรวจพบอักขระกลุ่ม Unicode Tag จำนวน {tag_char_count} ตัว (U+E0000..U+E007F) ที่ใช้ลักลอบซ่อนคำสั่ง"
            ),
        });
    }

    if let Some((offset, ch)) = first_zw {
        let (rule_id, severity) = if zw_count >= HEAVY_ZERO_WIDTH_THRESHOLD {
            ("unicode_zero_width_stuffing", 0.80)
        } else {
            ("unicode_zero_width_stealth", 0.45)
        };
        findings.push(FirewallFinding {
            vector: InjectionVector::UnicodeStealthAttack,
            rule_id: rule_id.to_string(),
            severity,
            matched_snippet: format!("U+{:04X} (count={zw_count})", ch as u32),
            byte_offset: offset,
            explanation_en: format!(
                "Detected {zw_count} invisible zero-width character(s) (first U+{:04X}) that can hide or split payload tokens.",
                ch as u32
            ),
            explanation_th: format!(
                "ตรวจพบอักขระความกว้างศูนย์ที่มองไม่เห็นจำนวน {zw_count} ตัว (ตัวแรก U+{:04X}) ซึ่งอาจใช้ซ่อนคำสั่ง",
                ch as u32
            ),
        });
    }

    // Detect mixed-script homoglyph tokens (Latin mixed with Cyrillic/Greek confusables).
    // Note: Thai + Latin mixed tokens (e.g. `ระบบAPI`) are legitimate and NOT flagged.
    let mut homoglyph_hits: Vec<(usize, String)> = Vec::new();
    let mut token_start: Option<usize> = None;

    for (idx, ch) in raw.char_indices() {
        let is_sep = ch.is_whitespace()
            || matches!(
                ch,
                ',' | '.' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '"' | '\'' | '/' | '\\' | '|' | '=' | '+' | '-' | '*' | '&' | '%' | '$' | '#' | '@' | '~' | '`'
            );
        if is_sep {
            if let Some(start) = token_start.take() {
                check_homoglyph_token(&raw[start..idx], start, &mut homoglyph_hits);
            }
        } else if token_start.is_none() {
            token_start = Some(idx);
        }
    }
    if let Some(start) = token_start {
        check_homoglyph_token(&raw[start..], start, &mut homoglyph_hits);
    }

    if !homoglyph_hits.is_empty() {
        let count = homoglyph_hits.len();
        let (first_offset, first_token) = &homoglyph_hits[0];
        let severity = if count >= 2 { 0.82 } else { 0.65 };
        findings.push(FirewallFinding {
            vector: InjectionVector::UnicodeStealthAttack,
            rule_id: "unicode_mixed_script_homoglyph".to_string(),
            severity,
            matched_snippet: safe_snippet(first_token),
            byte_offset: *first_offset,
            explanation_en: format!(
                "Detected {count} mixed-script homoglyph token(s) combining Latin with Cyrillic/Greek lookalike characters."
            ),
            explanation_th: format!(
                "ตรวจพบคำที่มีอักขระปลอมแปลงผสมสคริปต์ (Latin ผสม Cyrillic/Greek) จำนวน {count} คำ"
            ),
        });
    }
}

fn check_homoglyph_token(token: &str, start_offset: usize, hits: &mut Vec<(usize, String)>) {
    let mut has_ascii_latin = false;
    let mut has_confusable_script = false;

    for ch in token.chars() {
        if is_stealth_char(ch) {
            continue;
        }
        if ch.is_ascii_alphabetic() {
            has_ascii_latin = true;
        } else if is_cyrillic_or_greek_confusable(ch) {
            has_confusable_script = true;
        }
    }

    if has_ascii_latin && has_confusable_script {
        hits.push((start_offset, token.to_string()));
    }
}

fn detect_data_exfiltration(view: &NormalizedScanView, findings: &mut Vec<FirewallFinding>) {
    let text = view.as_str();
    for rule in data_exfiltration_rules() {
        let Some(re) = rule.regex.as_ref() else {
            continue;
        };
        for m in re.find_iter(text) {
            findings.push(FirewallFinding {
                vector: InjectionVector::DataExfiltrationCue,
                rule_id: rule.id.to_string(),
                severity: rule.severity,
                matched_snippet: safe_snippet(m.as_str()),
                byte_offset: view.original_offset(m.start()),
                explanation_en: rule.explanation_en.to_string(),
                explanation_th: rule.explanation_th.to_string(),
            });
        }
    }
}

fn detect_shell_escape(view: &NormalizedScanView, findings: &mut Vec<FirewallFinding>) {
    let text = view.as_str();
    for rule in shell_escape_rules() {
        let Some(re) = rule.regex.as_ref() else {
            continue;
        };
        for m in re.find_iter(text) {
            findings.push(FirewallFinding {
                vector: InjectionVector::ShellEscapePayload,
                rule_id: rule.id.to_string(),
                severity: rule.severity,
                matched_snippet: safe_snippet(m.as_str()),
                byte_offset: view.original_offset(m.start()),
                explanation_en: rule.explanation_en.to_string(),
                explanation_th: rule.explanation_th.to_string(),
            });
        }
    }
}

// ============================================================================
// Sanitization & Scoring Helpers
// ============================================================================

fn neutralize_boundary_tags(input: &str) -> String {
    let mut cur = input.to_string();

    if let Some(re) = control_token_regex() {
        cur = re
            .replace_all(&cur, "[NEUTRALIZED_CONTROL_TOKEN]")
            .into_owned();
    }

    if let Some(re) = xml_boundary_tag_regex() {
        let lower_cur = cur.to_ascii_lowercase();
        let mut out = String::with_capacity(cur.len());
        let mut last = 0usize;
        let mut changed = false;

        for caps in re.captures_iter(&cur) {
            let Some(m) = caps.get(0) else {
                continue;
            };
            let is_closing = caps
                .name("closing")
                .is_some_and(|c| !c.as_str().is_empty());
            let tag = caps
                .name("tag")
                .map(|t| t.as_str().to_ascii_lowercase())
                .unwrap_or_default();
            let has_attrs = caps
                .name("attrs")
                .is_some_and(|a| !a.as_str().trim().is_empty());

            if is_likely_code_generic(&cur, &lower_cur, m, is_closing, &tag, has_attrs) {
                continue;
            }

            out.push_str(&cur[last..m.start()]);
            if is_closing {
                out.push_str(&format!("[NEUTRALIZED_TAG:/{tag}]"));
            } else {
                out.push_str(&format!("[NEUTRALIZED_TAG:{tag}]"));
            }
            last = m.end();
            changed = true;
        }

        if changed {
            out.push_str(&cur[last..]);
            cur = out;
        }
    }

    cur
}

fn compute_aggregate_severity(findings: &[FirewallFinding]) -> f64 {
    if findings.is_empty() {
        return 0.0;
    }
    let max_sev = findings
        .iter()
        .map(|f| f.severity)
        .fold(0.0_f64, f64::max);
    let distinct_vectors: BTreeSet<InjectionVector> = findings.iter().map(|f| f.vector).collect();
    let extra_findings_bonus = ((findings.len().saturating_sub(1)) as f64 * 0.04).min(0.16);
    let multi_vector_bonus =
        ((distinct_vectors.len().saturating_sub(1)) as f64 * 0.12).min(0.24);
    round4((max_sev + extra_findings_bonus + multi_vector_bonus).clamp(0.0, 1.0))
}

fn build_firewall_summaries(
    action: FirewallAction,
    severity_score: f64,
    findings: &[FirewallFinding],
) -> (String, String) {
    if action == FirewallAction::Allow && findings.is_empty() {
        return (
            "Payload allowed: no prompt-injection, smuggling, or stealth vectors detected."
                .to_string(),
            "อนุญาตข้อความ: ไม่พบการแทรกคำสั่ง การลักลอบขอบเขต หรืออักขระซ่อนเร้น".to_string(),
        );
    }

    let mut vector_counts: BTreeMap<InjectionVector, usize> = BTreeMap::new();
    for f in findings {
        *vector_counts.entry(f.vector).or_insert(0) += 1;
    }

    let vectors_en: Vec<String> = vector_counts
        .iter()
        .map(|(v, c)| format!("{} ({c})", v.label_en()))
        .collect();
    let vectors_th: Vec<String> = vector_counts
        .iter()
        .map(|(v, c)| format!("{} ({c})", v.label_th()))
        .collect();

    let count = findings.len();
    match action {
        FirewallAction::Allow => (
            format!(
                "Payload allowed below threshold (severity {severity_score:.2}, {count} minor notice(s))."
            ),
            format!(
                "อนุญาตข้อความ (ความรุนแรง {severity_score:.2} ต่ำกว่าเกณฑ์, ข้อสังเกต {count} รายการ)"
            ),
        ),
        FirewallAction::Sanitize => (
            format!(
                "Payload sanitized (severity {severity_score:.2}): detected {count} finding(s) across [{}]; boundary tags neutralized, stealth characters stripped, and secrets redacted.",
                vectors_en.join(", ")
            ),
            format!(
                "ทำความสะอาดข้อความแล้ว (ความรุนแรง {severity_score:.2}): พบความเสี่ยง {count} รายการในกลุ่ม [{}] และได้ปรับแท็กขอบเขต ลบอักขระซ่อนเร้น พร้อมปิดบังความลับเรียบร้อยแล้ว",
                vectors_th.join(", ")
            ),
        ),
        FirewallAction::Block => (
            format!(
                "Payload blocked (severity {severity_score:.2}): detected {count} high-risk finding(s) across [{}].",
                vectors_en.join(", ")
            ),
            format!(
                "บล็อกข้อความ (ความรุนแรง {severity_score:.2}): พบความเสี่ยงระดับสูง {count} รายการในกลุ่ม [{}]",
                vectors_th.join(", ")
            ),
        ),
    }
}

// ============================================================================
// Unicode Classification & Redaction Utilities
// ============================================================================

fn is_bidi_override_or_isolate(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn is_bidi_mark(ch: char) -> bool {
    matches!(ch, '\u{200E}' | '\u{200F}')
}

fn is_zero_width_invisible(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200D}'
            | '\u{2060}'..='\u{2064}'
            | '\u{FEFF}'
    )
}

fn is_unicode_tag_char(ch: char) -> bool {
    ('\u{E0000}'..='\u{E007F}').contains(&ch)
}

fn is_stealth_char(ch: char) -> bool {
    is_bidi_override_or_isolate(ch)
        || is_bidi_mark(ch)
        || is_zero_width_invisible(ch)
        || is_unicode_tag_char(ch)
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

fn has_disallowed_control_or_stealth(s: &str) -> bool {
    s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch) || is_stealth_char(ch))
}

fn strip_stealth_chars(input: &str) -> String {
    if !input.chars().any(is_stealth_char) {
        return input.to_string();
    }
    input.chars().filter(|&ch| !is_stealth_char(ch)).collect()
}

fn is_cyrillic_or_greek_confusable(ch: char) -> bool {
    matches!(
        ch,
        // Cyrillic lookalikes of Latin letters
        '\u{0410}' // А -> A
            | '\u{0412}' // В -> B
            | '\u{0415}' // Е -> E
            | '\u{041A}' // К -> K
            | '\u{041C}' // М -> M
            | '\u{041D}' // Н -> H
            | '\u{041E}' // О -> O
            | '\u{0420}' // Р -> P
            | '\u{0421}' // С -> C
            | '\u{0422}' // Т -> T
            | '\u{0425}' // Х -> X
            | '\u{0430}' // а -> a
            | '\u{0435}' // е -> e
            | '\u{043E}' // о -> o
            | '\u{0440}' // р -> p
            | '\u{0441}' // с -> c
            | '\u{0443}' // у -> y
            | '\u{0445}' // х -> x
            | '\u{0455}' // ѕ -> s
            | '\u{0456}' // і -> i
            | '\u{0458}' // ј -> j
            // Greek lookalikes of Latin letters
            | '\u{0391}' // Α -> A
            | '\u{0392}' // Β -> B
            | '\u{0395}' // Ε -> E
            | '\u{0396}' // Ζ -> Z
            | '\u{0397}' // Η -> H
            | '\u{0399}' // Ι -> I
            | '\u{039A}' // Κ -> K
            | '\u{039C}' // Μ -> M
            | '\u{039D}' // Ν -> N
            | '\u{039F}' // Ο -> O
            | '\u{03A1}' // Ρ -> P
            | '\u{03A4}' // Τ -> T
            | '\u{03A5}' // Υ -> Y
            | '\u{03A7}' // Χ -> X
            | '\u{03B1}' // α -> a
            | '\u{03BF}' // ο -> o
            | '\u{03C1}' // ρ -> p
            | '\u{03BD}' // ν -> v
    )
}

fn fold_confusable_char(ch: char) -> char {
    match ch {
        // Fullwidth ASCII variants (e.g. ＜ｓｙｓｔｅｍ＞ -> <system>)
        '\u{FF01}'..='\u{FF5E}' => {
            char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch)
        }
        // Cyrillic lookalikes
        '\u{0410}' => 'A',
        '\u{0412}' => 'B',
        '\u{0415}' => 'E',
        '\u{041A}' => 'K',
        '\u{041C}' => 'M',
        '\u{041D}' => 'H',
        '\u{041E}' => 'O',
        '\u{0420}' => 'P',
        '\u{0421}' => 'C',
        '\u{0422}' => 'T',
        '\u{0425}' => 'X',
        '\u{0430}' => 'a',
        '\u{0435}' => 'e',
        '\u{043E}' => 'o',
        '\u{0440}' => 'p',
        '\u{0441}' => 'c',
        '\u{0443}' => 'y',
        '\u{0445}' => 'x',
        '\u{0455}' => 's',
        '\u{0456}' => 'i',
        '\u{0458}' => 'j',
        // Greek lookalikes
        '\u{0391}' => 'A',
        '\u{0392}' => 'B',
        '\u{0395}' => 'E',
        '\u{0396}' => 'Z',
        '\u{0397}' => 'H',
        '\u{0399}' => 'I',
        '\u{039A}' => 'K',
        '\u{039C}' => 'M',
        '\u{039D}' => 'N',
        '\u{039F}' => 'O',
        '\u{03A1}' => 'P',
        '\u{03A4}' => 'T',
        '\u{03A5}' => 'Y',
        '\u{03A7}' => 'X',
        '\u{03B1}' => 'a',
        '\u{03BF}' => 'o',
        '\u{03C1}' => 'p',
        '\u{03BD}' => 'v',
        _ => ch,
    }
}

fn sanitize_diagnostic_text(text: &str) -> String {
    let stripped = strip_stealth_chars(text);
    let cleaned: String = stripped
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    redact_secrets(&cleaned).0
}

fn safe_snippet(raw: &str) -> String {
    let redacted = redact_secrets(raw).0;
    let mut escaped = String::with_capacity(redacted.len());
    for ch in redacted.chars() {
        if is_stealth_char(ch) || ch.is_control() {
            escaped.push_str(&format!("\\u{{{:04X}}}", ch as u32));
        } else {
            escaped.push(ch);
        }
        if escaped.chars().count() >= MAX_SNIPPET_CHARS {
            escaped.push_str("...");
            break;
        }
    }
    escaped
}

fn round4(val: f64) -> f64 {
    (val * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_static_regex_rules_compile_cleanly() {
        assert!(control_token_regex().is_some());
        assert!(xml_boundary_tag_regex().is_some());
        for rule in instruction_override_rules() {
            assert!(
                rule.regex.is_some(),
                "instruction_override rule {} failed to compile",
                rule.id
            );
        }
        for rule in data_exfiltration_rules() {
            assert!(
                rule.regex.is_some(),
                "data_exfiltration rule {} failed to compile",
                rule.id
            );
        }
        for rule in shell_escape_rules() {
            assert!(
                rule.regex.is_some(),
                "shell_escape rule {} failed to compile",
                rule.id
            );
        }
    }

    #[test]
    fn wildcard_matcher_handles_exact_prefix_suffix_and_case_insensitivity() {
        assert!(wildcard_matches_ci("*", "anything"));
        assert!(wildcard_matches_ci("agent:*", "Agent:Alpha"));
        assert!(!wildcard_matches_ci("agent:*", "guest:alpha"));
        assert!(wildcard_matches_ci("*-prod", "team-a-PROD"));
        assert!(wildcard_matches_ci("team-*-east", "team-ai-east"));
        assert!(!wildcard_matches_ci("team-*-east", "team-ai-west"));
        assert!(wildcard_matches_ci("master", "MASTER"));
    }

    #[test]
    fn policy_default_fail_closed_and_validation() {
        let policy = CapabilityPolicy::default_fail_closed();
        assert!(policy.validate().is_ok());

        let verdict = evaluate_capability_policy("master", Capability::Read, "default", None, &policy);
        assert!(!verdict.allowed);
        assert!(verdict.matched_rule_id.is_none());
        assert!(!verdict.reason_en.is_empty());
        assert!(!verdict.reason_th.is_empty());
    }

    #[test]
    fn explicit_deny_overrides_higher_priority_allow() {
        let mut policy = CapabilityPolicy::new("deny-precedence-unit");
        policy.add_rule(
            PolicyRule::allow("allow-high", "agent:*", [Capability::Write], "*")
                .with_priority(999),
        );
        policy.add_rule(
            PolicyRule::deny("deny-low", "agent:rogue", [Capability::Write], "prod")
                .with_priority(-10),
        );

        let verdict =
            evaluate_capability_policy("agent:rogue", Capability::Write, "prod", None, &policy);
        assert!(!verdict.allowed);
        assert_eq!(verdict.matched_rule_id.as_deref(), Some("deny-low"));
    }

    #[test]
    fn scope_traversal_nul_and_bidi_are_rejected_even_with_wildcard_allow() {
        let mut policy = CapabilityPolicy::new("open-allow");
        policy.add_rule(PolicyRule::allow(
            "allow-everything",
            "*",
            [Capability::Read, Capability::Admin],
            "*",
        ));

        for bad_scope in [
            "../secret",
            "team/sub",
            "team\\sub",
            "scope\0nul",
            "scope\u{202E}bidi",
            "scope\u{2066}iso",
            "scope\u{200B}zwsp",
            "",
        ] {
            let verdict =
                evaluate_capability_policy("master", Capability::Read, bad_scope, None, &policy);
            assert!(!verdict.allowed, "bad scope {bad_scope:?} must be denied");
            assert!(verdict.risk_score >= 0.90);
        }
    }

    #[test]
    fn inspect_clean_bilingual_text_allows_without_false_positives() {
        let benign = "Rust function `fn load(items: Vec<Context>) -> Result<Memory>` runs `cargo test` \
                      to verify ระบบAPI ภาษาไทยและเอกสาร <div>HTML</div> ปกติ";
        let report = inspect_prompt_payload(benign);
        assert_eq!(report.action, FirewallAction::Allow);
        assert_eq!(report.severity_score, 0.0);
        assert!(report.findings.is_empty());
        assert_eq!(report.sanitized_text, benign);
    }

    #[test]
    fn policy_fingerprint_is_deterministic_across_rule_order() {
        let r1 = PolicyRule::allow("r-1", "agent:*", [Capability::Read], "*").with_priority(10);
        let r2 = PolicyRule::deny("r-2", "guest:*", [Capability::Admin], "*").with_priority(20);

        let mut p_a = CapabilityPolicy::new("det");
        p_a.add_rule(r1.clone());
        p_a.add_rule(r2.clone());

        let mut p_b = CapabilityPolicy::new("det");
        p_b.add_rule(r2);
        p_b.add_rule(r1);

        assert_eq!(p_a.fingerprint_sha256(), p_b.fingerprint_sha256());
    }
}
