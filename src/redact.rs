use regex::{Match, Regex};
use std::borrow::Cow;
use std::sync::OnceLock;

// shortcut: regex-based redaction catches common secret and PII shapes; run a dedicated scanner
// (e.g. gitleaks/trufflehog) before publishing any dataset externally.
fn secret_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r#"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----[^"'{}]*?-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----"#,
            r#"|(?-u:\b)(?P<db_prefix>(?i:postgres(?:ql)?|mysql|mariadb|mssql|mongodb|redis|rediss|amqps?)(?:\+[A-Za-z0-9._-]+)?://[^:\s/@"'`<>]*:)[^@\s/"'`<>]+@"#,
            r"|(?-u:\b)(?P<bearer>(?i:bearer)[ \t]+)[A-Za-z0-9._~+/-]{20,}=*",
            r"|(?-u:\b)(?P<basic>(?i:authorization:\s*basic\s+))[A-Za-z0-9+/=]{8,}",
            r#"|(?-u:\b)(?P<aws_secret>(?i:AWS_SECRET_ACCESS_KEY)["']?\s*[:=]\s*["']?)[A-Za-z0-9/+=]{20,}"#,
            r"|(?-u:\b)sk-[A-Za-z0-9_-]{20,}",
            r"|(?-u:\b)(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}",
            r"|(?-u:\b)whsec_[A-Za-z0-9]{24,}",
            r"|(?-u:\b)gh[pousr]_[A-Za-z0-9]{30,}",
            r"|(?-u:\b)github_pat_[A-Za-z0-9_]{30,}",
            r"|(?-u:\b)glpat-[A-Za-z0-9_-]{20,}",
            r"|(?-u:\b)(?:AKIA|ASIA)[0-9A-Z]{16}(?-u:\b)",
            r"|(?-u:\b)xox[baprs]-[A-Za-z0-9-]{10,}",
            r"|(?-u:\b)xapp-[0-9]-[A-Za-z0-9-]{20,}",
            r"|(?-u:\b)AIza[A-Za-z0-9_-]{35}",
            r"|(?-u:\b)hf_[A-Za-z0-9]{20,}",
            r"|(?-u:\b)gsk_[A-Za-z0-9]{40,}",
            r"|(?-u:\b)xai-[A-Za-z0-9_-]{40,}",
            r"|(?-u:\b)pplx-[A-Za-z0-9]{32,}",
            r"|(?-u:\b)SG\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}",
            r"|(?-u:\b)npm_[A-Za-z0-9]{30,}",
            r"|(?-u:\b)pypi-[A-Za-z0-9_-]{30,}",
            r"|(?-u:\b)[0-9]{8,11}:AA[A-Za-z0-9_-]{33}(?-u:\b)",
            r"|(?-u:\b)eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
        ))
        .expect("valid secret regex")
    })
}

fn email_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").expect("valid email regex")
    })
}

fn thai_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?-u:\b)[0-9](?:-[0-9]|[0-9]){12,}(?-u:\b)|(?-u:\b)[0-9] [0-9]{4} [0-9]{5} [0-9]{2} [0-9](?-u:\b)",
        )
        .expect("valid thai id regex")
    })
}

fn card_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?-u:\b)(?:[0-9]{13,}|[0-9]{4}(?:-[0-9]{3,6}){2,3}(?:-[0-9]{1,4})?|[0-9]{4}(?: [0-9]{3,6}){2,3}(?: [0-9]{1,4})?)(?-u:\b)",
        )
        .expect("valid card regex")
    })
}

fn thai_phone_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Use ASCII word boundaries so Thai letters directly adjacent to digits still match.
        Regex::new(
            r"(?-u:\b)0[689][0-9][- ]?[0-9]{3}[- ]?[0-9]{4}(?-u:\b)|\+66[- ]?[689][0-9][- ]?[0-9]{3}[- ]?[0-9]{4}(?-u:\b)",
        )
        .expect("valid thai phone regex")
    })
}

fn ipv4_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?-u:\b)[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?-u:\b)")
            .expect("valid ipv4 regex")
    })
}

fn harness_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*<[a-z]+[-_][a-z_-]+>").expect("valid harness regex"))
}

fn is_stealth_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

struct StealthView<'a> {
    stripped: Cow<'a, str>,
    orig_starts: Vec<usize>,
    orig_ends: Vec<usize>,
}

impl<'a> StealthView<'a> {
    fn new(text: &'a str) -> Self {
        if !text.chars().any(is_stealth_char) {
            return Self {
                stripped: Cow::Borrowed(text),
                orig_starts: Vec::new(),
                orig_ends: Vec::new(),
            };
        }
        let mut stripped = String::with_capacity(text.len());
        let mut orig_starts = Vec::with_capacity(text.len());
        let mut orig_ends = Vec::with_capacity(text.len());
        for (idx, ch) in text.char_indices() {
            if is_stealth_char(ch) {
                continue;
            }
            let len = ch.len_utf8();
            stripped.push(ch);
            for offset in 0..len {
                orig_starts.push(idx + offset);
                orig_ends.push(idx + offset + 1);
            }
        }
        Self {
            stripped: Cow::Owned(stripped),
            orig_starts,
            orig_ends,
        }
    }

    fn as_str(&self) -> &str {
        self.stripped.as_ref()
    }

    fn map_span(&self, start: usize, end: usize) -> (usize, usize) {
        if matches!(self.stripped, Cow::Borrowed(_)) {
            return (start, end);
        }
        if start == end {
            let pos = if start < self.orig_starts.len() {
                self.orig_starts[start]
            } else {
                self.orig_ends.last().copied().unwrap_or(0)
            };
            return (pos, pos);
        }
        (self.orig_starts[start], self.orig_ends[end - 1])
    }
}

/// Replace known API keys, tokens, JWTs, bearer/basic credentials, embedded database/broker URL
/// passwords, and PEM private keys with `[REDACTED]`.
/// Preserves the `Bearer ` / `Authorization: Basic ` / `AWS_SECRET_ACCESS_KEY` prefix and the
/// scheme, username, and host on database/broker URLs; returns `(redacted_text, replacement_count)`.
pub fn redact_secrets(text: &str) -> (String, usize) {
    let view = StealthView::new(text);
    let src = view.as_str();
    let mut out: Option<String> = None;
    let mut last = 0usize;
    let mut count = 0usize;

    for caps in secret_regex().captures_iter(src) {
        let Some(m) = caps.get(0) else {
            continue;
        };
        let (orig_start, orig_end) = view.map_span(m.start(), m.end());
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[last..orig_start]);
        if let Some(prefix) = caps.name("bearer") {
            buf.push_str(prefix.as_str());
            buf.push_str("[REDACTED]");
        } else if let Some(prefix) = caps.name("basic") {
            buf.push_str(prefix.as_str());
            buf.push_str("[REDACTED]");
        } else if let Some(prefix) = caps.name("aws_secret") {
            buf.push_str(prefix.as_str());
            buf.push_str("[REDACTED]");
        } else if let Some(prefix) = caps.name("db_prefix") {
            buf.push_str(prefix.as_str());
            buf.push_str("[REDACTED]@");
        } else {
            buf.push_str("[REDACTED]");
        }
        last = orig_end;
        count += 1;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&text[last..]);
            (buf, count)
        }
        None => (text.to_string(), 0),
    }
}

/// Convenience wrapper returning only the redacted string from [`redact_secrets`].
pub fn redact(text: &str) -> String {
    redact_secrets(text).0
}

/// Validate an exact 13-digit Thai National ID using Thailand's official Mod-11 checksum.
pub fn is_valid_thai_national_id(digits: &str) -> bool {
    let bytes = digits.as_bytes();
    if bytes.len() != 13 || !bytes.iter().all(u8::is_ascii_digit) {
        return false;
    }
    let sum: u32 = bytes[..12]
        .iter()
        .enumerate()
        .map(|(i, &b)| u32::from(b - b'0') * (13 - i as u32))
        .sum();
    let check = (11 - (sum % 11)) % 10;
    check == u32::from(bytes[12] - b'0')
}

/// Validate a 13..=19 digit credit card number with the Luhn checksum algorithm.
pub fn is_valid_luhn(digits: &str) -> bool {
    let bytes = digits.as_bytes();
    if !(13..=19).contains(&bytes.len()) || !bytes.iter().all(u8::is_ascii_digit) {
        return false;
    }
    if bytes.iter().all(|&b| b == b'0') {
        return false;
    }
    let sum: u32 = bytes
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &b)| {
            let d = u32::from(b - b'0');
            if i % 2 == 1 {
                let doubled = d * 2;
                if doubled > 9 {
                    doubled - 9
                } else {
                    doubled
                }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn is_known_card_iin(digits: &str) -> bool {
    if digits.starts_with('4') {
        return true;
    }
    if let Some(p2) = digits.get(..2).and_then(|s| s.parse::<u16>().ok()) {
        if (51..=55).contains(&p2) || p2 == 34 || p2 == 37 || p2 == 65 || p2 == 35 {
            return true;
        }
    }
    if let Some(p4) = digits.get(..4).and_then(|s| s.parse::<u16>().ok()) {
        if (2221..=2720).contains(&p4) || p4 == 6011 {
            return true;
        }
    }
    false
}

fn is_bare_json_number(src: &str, m: Match<'_>) -> bool {
    if !m.as_str().bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let before = src[..m.start()].trim_end_matches([' ', '\t', '\r', '\n']);
    if !before.ends_with(':') {
        return false;
    }
    matches!(
        src.as_bytes().get(m.end()),
        Some(b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
    )
}

fn replace_filtered<F>(
    text: &str,
    re: &Regex,
    replacement: &str,
    mut accept: F,
) -> Option<(String, usize)>
where
    F: FnMut(&str, Match<'_>) -> bool,
{
    let view = StealthView::new(text);
    let src = view.as_str();
    let mut out: Option<String> = None;
    let mut last = 0;
    let mut count = 0;
    for m in re.find_iter(src) {
        if accept(src, m) {
            let (orig_start, orig_end) = view.map_span(m.start(), m.end());
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..orig_start]);
            buf.push_str(replacement);
            last = orig_end;
            count += 1;
        }
    }
    out.map(|mut buf| {
        buf.push_str(&text[last..]);
        (buf, count)
    })
}

/// Scrub common PII (emails, checksum-valid Thai National IDs, Luhn-valid credit cards,
/// Thai mobile numbers, and non-localhost IPv4 addresses) and return `(scrubbed_text, count)`.
pub fn scrub_pii(text: &str) -> (String, usize) {
    let mut total = 0usize;
    let mut cur: Cow<'_, str> = Cow::Borrowed(text);

    if let Some((next, n)) = replace_filtered(&cur, email_regex(), "[EMAIL]", |_, _| true) {
        cur = Cow::Owned(next);
        total += n;
    }

    if let Some((next, n)) = replace_filtered(&cur, thai_id_regex(), "[THAI_ID]", |src, m| {
        if is_bare_json_number(src, m) {
            return false;
        }
        let digits: String = m.as_str().chars().filter(char::is_ascii_digit).collect();
        is_valid_thai_national_id(&digits)
    }) {
        cur = Cow::Owned(next);
        total += n;
    }

    if let Some((next, n)) = replace_filtered(&cur, card_regex(), "[CARD]", |src, m| {
        if is_bare_json_number(src, m) {
            return false;
        }
        let bytes = src.as_bytes();
        if m.start() > 0 && bytes[m.start() - 1].is_ascii_digit() {
            return false;
        }
        if m.end() < bytes.len() && bytes[m.end()].is_ascii_digit() {
            return false;
        }
        if m.start() >= 2 && bytes[m.start() - 1] == b'-' && bytes[m.start() - 2].is_ascii_digit() {
            return false;
        }
        if m.end() + 1 < bytes.len()
            && bytes[m.end()] == b'-'
            && bytes[m.end() + 1].is_ascii_digit()
        {
            return false;
        }
        let digits: String = m.as_str().chars().filter(char::is_ascii_digit).collect();
        is_known_card_iin(&digits) && is_valid_luhn(&digits)
    }) {
        cur = Cow::Owned(next);
        total += n;
    }

    if let Some((next, n)) = replace_filtered(&cur, thai_phone_regex(), "[PHONE]", |_, _| true) {
        cur = Cow::Owned(next);
        total += n;
    }

    if let Some((next, n)) = replace_filtered(&cur, ipv4_regex(), "[IP]", |src, m| {
        let bytes = src.as_bytes();
        // Reject interior segments of longer dot-separated numeric sequences (e.g. OIDs).
        if m.start() >= 2 && bytes[m.start() - 1] == b'.' && bytes[m.start() - 2].is_ascii_digit() {
            return false;
        }
        if m.end() + 1 < bytes.len()
            && bytes[m.end()] == b'.'
            && bytes[m.end() + 1].is_ascii_digit()
        {
            return false;
        }
        let ip = m.as_str();
        ip != "127.0.0.1"
            && ip != "0.0.0.0"
            && ip.split('.').all(|octet| octet.parse::<u8>().is_ok())
    }) {
        cur = Cow::Owned(next);
        total += n;
    }

    (cur.into_owned(), total)
}

/// Detect agent harness wrapper tags (e.g. `<system-reminder>`, `<task-notification>`,
/// `<environment_context>`) while preserving ordinary HTML tags like `<div>` or `<script>`.
pub fn is_harness_chatter(text: &str) -> bool {
    harness_regex().is_match(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_all_secret_patterns_with_counts() {
        let openai = concat!("OPENAI_API_KEY=sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let (out, n) = redact_secrets(openai);
        assert_eq!(out, "OPENAI_API_KEY=[REDACTED]");
        assert_eq!(n, 1);

        let anthropic = concat!("key: sk-", "ant-api03-abcdefghijklmnopqrstuvwx");
        assert_eq!(redact(anthropic), "key: [REDACTED]");

        let gh_classic = concat!("token=ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        assert_eq!(redact_secrets(gh_classic), ("token=[REDACTED]".into(), 1));

        let gh_pat = concat!("token=github_", "pat_11ABCDEFG_0123456789abcdefghijklmnopqrstuvwxyz");
        assert_eq!(redact_secrets(gh_pat), ("token=[REDACTED]".into(), 1));

        let aws = concat!("aws_access_key_id = AK", "IAIOSFODNN7EXAMPLE");
        assert_eq!(
            redact_secrets(aws),
            ("aws_access_key_id = [REDACTED]".into(), 1)
        );

        let slack = concat!("SLACK=xoxb", "-1234567890-abcdef123456");
        assert_eq!(redact_secrets(slack), ("SLACK=[REDACTED]".into(), 1));

        let google = concat!("GOOGLE_KEY=AI", "zaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe");
        assert_eq!(redact_secrets(google), ("GOOGLE_KEY=[REDACTED]".into(), 1));

        let hf = concat!("HF_TOKEN=hf", "_abcdefghijklmnopqrstuvwxyz1234");
        assert_eq!(redact_secrets(hf), ("HF_TOKEN=[REDACTED]".into(), 1));

        let jwt = concat!("jwt=eyJ", "hbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U");
        assert_eq!(redact_secrets(jwt), ("jwt=[REDACTED]".into(), 1));

        let bearer_upper = concat!("Authorization: Bearer ", "abcdefghij0123456789._~+/-");
        assert_eq!(
            redact_secrets(bearer_upper),
            ("Authorization: Bearer [REDACTED]".into(), 1)
        );

        let bearer_lower = concat!("Authorization: bearer ", "abcdefghij0123456789xyz");
        assert_eq!(
            redact_secrets(bearer_lower),
            ("Authorization: bearer [REDACTED]".into(), 1)
        );

        let pem = concat!("before\n-----BE", "GIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\nline2\n-----END RSA PRIVATE KEY-----\nafter");
        assert_eq!(
            redact_secrets(pem),
            ("before\n[REDACTED]\nafter".into(), 1)
        );

        let multi = concat!("sk-", "12345678901234567890 and AK", "IAIOSFODNN7EXAMPLE and hf", "_12345678901234567890");
        assert_eq!(
            redact_secrets(multi),
            ("[REDACTED] and [REDACTED] and [REDACTED]".into(), 3)
        );

        let clean = "normal text with sk-short and Bearer tiny";
        assert_eq!(redact_secrets(clean), (clean.to_string(), 0));
    }

    #[test]
    fn validates_thai_national_id_checksum() {
        assert!(is_valid_thai_national_id("1100700123455"));
        assert!(is_valid_thai_national_id("1234567890121"));

        // Wrong check digit
        assert!(!is_valid_thai_national_id("1100700123456"));
        assert!(!is_valid_thai_national_id("1234567890120"));
        // Wrong length or non-ASCII digits
        assert!(!is_valid_thai_national_id("110070012345"));
        assert!(!is_valid_thai_national_id("11007001234550"));
        assert!(!is_valid_thai_national_id("1-1007-00123-45-5"));
        assert!(!is_valid_thai_national_id("๑๑๐๐๗๐๐๑๒๓๔๕๕"));
    }

    #[test]
    fn validates_luhn_credit_cards() {
        assert!(is_valid_luhn("4532015112830366"));
        assert!(is_valid_luhn("4111111111111111"));
        assert!(is_valid_luhn("378282246310005")); // 15-digit Amex
        assert!(is_valid_luhn("4222222222222")); // 13-digit Visa

        // Invalid checksum
        assert!(!is_valid_luhn("4532015112830367"));
        assert!(!is_valid_luhn("4111111111111112"));
        // Out of length range (13..=19)
        assert!(!is_valid_luhn("123456789012"));
        assert!(!is_valid_luhn("45320151128303660000"));
        // All zeros or non-digits
        assert!(!is_valid_luhn("0000000000000000"));
        assert!(!is_valid_luhn("4532-0151-1283-0366"));
    }

    #[test]
    fn scrubs_pii_and_preserves_utf8_thai_text() {
        let input = "สวัสดีครับ อีเมล somchai.test@example.co.th บัตรประชาชน 1-1007-00123-45-5 \
                     (ไม่ใช่บัตร 1-1007-00123-45-6) บัตรเครดิต 4532-0151-1283-0366 และ 3782 822463 10005 \
                     (เลขปลอม 4532-0151-1283-0367) โทร 081-234-5678 หรือ +66912345678 \
                     เซิร์ฟเวอร์ 192.168.1.42 (local 127.0.0.1 และ 0.0.0.0)";
        let (out, count) = scrub_pii(input);
        assert_eq!(count, 7);
        assert!(out.contains("สวัสดีครับ อีเมล [EMAIL]"));
        assert!(out.contains("บัตรประชาชน [THAI_ID]"));
        assert!(out.contains("(ไม่ใช่บัตร 1-1007-00123-45-6)"));
        assert!(out.contains("บัตรเครดิต [CARD] และ [CARD]"));
        assert!(out.contains("(เลขปลอม 4532-0151-1283-0367)"));
        assert!(out.contains("โทร [PHONE] หรือ [PHONE]"));
        assert!(out.contains("เซิร์ฟเวอร์ [IP]"));
        assert!(out.contains("127.0.0.1"));
        assert!(out.contains("0.0.0.0"));
    }

    #[test]
    fn scrubs_thai_phones_and_ips_edge_cases() {
        let (out, n) = scrub_pii("ติดต่อ 0612345678, 089 111 2222, +6681-234-5678, 02-123-4567");
        assert_eq!(n, 3);
        assert_eq!(out, "ติดต่อ [PHONE], [PHONE], [PHONE], 02-123-4567");

        let (out, n) = scrub_pii("IPs: 10.0.0.1, 256.1.1.1, 127.0.0.1, 0.0.0.0, 1.2.3.4.5, 8.8.8.8.");
        assert_eq!(n, 2);
        assert_eq!(
            out,
            "IPs: [IP], 256.1.1.1, 127.0.0.1, 0.0.0.0, 1.2.3.4.5, [IP]."
        );

        // Thai text directly adjacent to a valid Thai ID with no spaces
        let (out, n) = scrub_pii("เลขบัตร1-1007-00123-45-5ครับ");
        assert_eq!(n, 1);
        assert_eq!(out, "เลขบัตร[THAI_ID]ครับ");
    }

    #[test]
    fn redacts_secrets_in_json_quotes_and_multiline_pems() {
        let json = concat!(r#"{"api_key":"sk-"#, r#"proj-abcdefghijklmnopqrstuvwxyz123456","auth":"Bearer "#, r#"abcdefghij0123456789._~+/-==","note":"คีย์ลับ"}"#);
        let (out, n) = redact_secrets(json);
        assert_eq!(n, 2);
        assert_eq!(
            out,
            r#"{"api_key":"[REDACTED]","auth":"Bearer [REDACTED]","note":"คีย์ลับ"}"#
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&out).expect("redacted JSON remains valid");
        assert_eq!(parsed["api_key"], "[REDACTED]");
        assert_eq!(parsed["auth"], "Bearer [REDACTED]");
        assert_eq!(parsed["note"], "คีย์ลับ");

        let pems = concat!(
            "หัวเรื่อง\n",
            "-----BE", "GIN PRIVATE KEY-----\n",
            "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n",
            "-----END PRIVATE KEY-----\n",
            "ข้อความระหว่างคีย์ภาษาไทย\n",
            "-----BE", "GIN ED25519 PRIVATE KEY-----\r\n",
            "MC4CAQAwBQYDK2VwBCIEINTuctv5E1hK1bbY\r\n",
            "-----END ED25519 PRIVATE KEY-----\r\n",
            "ท้ายเรื่อง"
        );
        assert_eq!(
            redact_secrets(pems),
            (
                "หัวเรื่อง\n[REDACTED]\nข้อความระหว่างคีย์ภาษาไทย\n[REDACTED]\r\nท้ายเรื่อง"
                    .into(),
                2
            )
        );

        let json_pem = concat!(r#"{"pem":"-----BE"#, r#"GIN EC PRIVATE KEY-----\nMHcCAQEEIA==\n-----END EC PRIVATE KEY-----"}"#);
        assert_eq!(
            redact_secrets(json_pem),
            (r#"{"pem":"[REDACTED]"}"#.into(), 1)
        );
    }

    #[test]
    fn scrubs_thai_text_adjacent_to_phones_and_other_pii() {
        assert_eq!(scrub_pii("โทร081-234-5678"), ("โทร[PHONE]".into(), 1));
        assert_eq!(
            scrub_pii("โทร081-234-5678ครับ"),
            ("โทร[PHONE]ครับ".into(), 1)
        );
        assert_eq!(
            scrub_pii("ติดต่อ+6681-234-5678ด่วน"),
            ("ติดต่อ[PHONE]ด่วน".into(), 1)
        );
        assert_eq!(
            scrub_pii("โทร0812345678และ089-999-8888ครับ"),
            ("โทร[PHONE]และ[PHONE]ครับ".into(), 2)
        );

        let non_phones = "1081-234-5678 081-234-56789 id0812345678 โทร02-123-4567";
        assert_eq!(scrub_pii(non_phones), (non_phones.to_string(), 0));

        assert_eq!(
            scrub_pii("เลขบัตร1 1007 00123 45 5ครับ"),
            ("เลขบัตร[THAI_ID]ครับ".into(), 1)
        );
        assert_eq!(
            scrub_pii("บัตร3782 822463 10005ครับ"),
            ("บัตร[CARD]ครับ".into(), 1)
        );
        assert_eq!(
            scrub_pii("ไอพี192.168.1.42ครับ"),
            ("ไอพี[IP]ครับ".into(), 1)
        );
        assert_eq!(
            scrub_pii("อีเมลsomchai@example.co.thครับ"),
            ("อีเมล[EMAIL]ครับ".into(), 1)
        );
    }

    #[test]
    fn redacts_db_urls_stripe_npm_pypi_telegram_and_preserves_thai_prose() {
        // Database and broker URLs: preserve scheme, username, and host while hiding password.
        let url_cases = [
            (
                concat!("postgres", "://admin:s3cr3tPass@db.internal:5432/app"),
                "postgres://admin:[REDACTED]@db.internal:5432/app",
            ),
            (
                concat!("postgresql", "://app_user:p:ass!123@pg.example.com:5432/prod?sslmode=require"),
                "postgresql://app_user:[REDACTED]@pg.example.com:5432/prod?sslmode=require",
            ),
            (
                concat!("mysql", "://root:mySqlPass99@127.0.0.1:3306/shop"),
                "mysql://root:[REDACTED]@127.0.0.1:3306/shop",
            ),
            (
                concat!("mariadb", "://svc:maria_pw@db.local:3306/crm"),
                "mariadb://svc:[REDACTED]@db.local:3306/crm",
            ),
            (
                concat!("mongodb", "://mongo_u:m0ng0Pass@mongo.local:27017/logs"),
                "mongodb://mongo_u:[REDACTED]@mongo.local:27017/logs",
            ),
            (
                concat!("mongodb+srv", "://atlas_user:clusterSecret42@cluster0.example.mongodb.net/main"),
                "mongodb+srv://atlas_user:[REDACTED]@cluster0.example.mongodb.net/main",
            ),
            (
                concat!("redis", "://default:r3d1sSecret@cache.internal:6379/0"),
                "redis://default:[REDACTED]@cache.internal:6379/0",
            ),
            (
                concat!("rediss", "://default:tlsSecret99@upstash.example.com:6379"),
                "rediss://default:[REDACTED]@upstash.example.com:6379",
            ),
            (
                concat!("amqp", "://worker:rabbitPw88@mq.internal:5672/%2f"),
                "amqp://worker:[REDACTED]@mq.internal:5672/%2f",
            ),
            (
                concat!("amqps", "://worker:rabbitTlsPw@mq.example.com:5671/vhost"),
                "amqps://worker:[REDACTED]@mq.example.com:5671/vhost",
            ),
        ];
        for (input, expected) in url_cases {
            assert_eq!(redact_secrets(input), (expected.to_string(), 1));
        }

        // URLs without embedded passwords remain untouched.
        for clean_url in [
            "postgres://admin@db.internal:5432/app",
            "redis://cache.internal:6379/0",
            "https://user:pass@example.com/path",
        ] {
            assert_eq!(redact_secrets(clean_url), (clean_url.to_string(), 0));
        }

        // Stripe live/test secret and restricted keys.
        assert_eq!(
            redact_secrets(concat!("STRIPE_KEY=sk_", "live_AbCdEfGh12345678")),
            ("STRIPE_KEY=[REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("STRIPE_TEST=sk_", "test_51N2xYzAbCdEfGhIjKlMnOpQr")),
            ("STRIPE_TEST=[REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("STRIPE_RK=rk_", "live_9876543210abcdefABCDEF")),
            ("STRIPE_RK=[REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("STRIPE_RK_TEST=rk_", "test_0123456789abcdef")),
            ("STRIPE_RK_TEST=[REDACTED]".into(), 1)
        );
        let non_stripe = "pk_live_AbCdEfGh1234567890 and sk_live_short123456789";
        assert_eq!(redact_secrets(non_stripe), (non_stripe.to_string(), 0));

        // NPM and PyPI tokens.
        assert_eq!(
            redact_secrets(concat!("NPM_TOKEN=npm", "_0123456789abcdefghijABCDEFGHIJ")),
            ("NPM_TOKEN=[REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("PYPI_TOKEN=pypi", "-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4LTkwYWIt")),
            ("PYPI_TOKEN=[REDACTED]".into(), 1)
        );
        let short_pkg_tokens = concat!("npm", "_0123456789abcdefghij123456789 pypi", "-short_token_12345");
        assert_eq!(
            redact_secrets(short_pkg_tokens),
            (short_pkg_tokens.to_string(), 0)
        );

        // Telegram bot tokens (8..=11 digits + ":AA" + 33 chars).
        assert_eq!(
            redact_secrets(concat!("BOT=12345678", ":AA0123456789abcdefghijABCDEFGHIJ_-x")),
            ("BOT=[REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("BOT=12345678901", ":AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawZ")),
            ("BOT=[REDACTED]".into(), 1)
        );
        let non_telegram = concat!(
            "1234567", ":AA0123456789abcdefghijABCDEFGHIJ_-x ",
            "123456789012", ":AA0123456789abcdefghijABCDEFGHIJ_-x ",
            "123456789", ":AA0123456789abcdefghijABCDEFGHIJ_-xy ",
            "123456789:BB0123456789abcdefghijABCDEFGHIJ_-x"
        );
        assert_eq!(redact_secrets(non_telegram), (non_telegram.to_string(), 0));

        // Realistic Thai developer transcript mixing all new secret types, including adjacent Thai text.
        let transcript = concat!(
            "ช่วยตรวจสอบ config ระบบหน่อยครับ:\n",
            "- ฐานข้อมูลหลัก postgres", "://app_admin:SuperSecret99!@db.bangkok.internal:5432/panya\n",
            "- คิวงาน amqp", "://worker:MqPass456@mq.local:5672/jobs และแคช redis", "://default:RedisPw789@cache.local:6379/0\n",
            "- คีย์ชำระเงินStripeคือsk_", "live_AbCdEfGh1234567890 และคีย์จำกัดสิทธิ์ rk_", "test_0123456789abcdef\n",
            "- เผยแพร่แพ็กเกจด้วยnpm", "_0123456789abcdefghijABCDEFGHIJ123456กับpypi", "-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4LTkwYWItครับ\n",
            "- แจ้งเตือนบอทเทเลแกรม123456789", ":AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsawZด่วนเลยครับ\n",
            "- ลิงก์ที่ไม่มีรหัสผ่าน postgres://readonly@db.bangkok.internal:5432/panya ยังอยู่ครบ",
        );
        let expected = concat!(
            "ช่วยตรวจสอบ config ระบบหน่อยครับ:\n",
            "- ฐานข้อมูลหลัก postgres://app_admin:[REDACTED]@db.bangkok.internal:5432/panya\n",
            "- คิวงาน amqp://worker:[REDACTED]@mq.local:5672/jobs และแคช redis://default:[REDACTED]@cache.local:6379/0\n",
            "- คีย์ชำระเงินStripeคือ[REDACTED] และคีย์จำกัดสิทธิ์ [REDACTED]\n",
            "- เผยแพร่แพ็กเกจด้วย[REDACTED]กับ[REDACTED]ครับ\n",
            "- แจ้งเตือนบอทเทเลแกรม[REDACTED]ด่วนเลยครับ\n",
            "- ลิงก์ที่ไม่มีรหัสผ่าน postgres://readonly@db.bangkok.internal:5432/panya ยังอยู่ครบ",
        );
        let (out, count) = redact_secrets(transcript);
        assert_eq!(count, 8);
        assert_eq!(out, expected);
    }

    #[test]
    fn detects_harness_chatter_without_flagging_html() {
        assert!(is_harness_chatter("<system-reminder>keep secret</system-reminder>"));
        assert!(is_harness_chatter("  \n\t <task-notification>done</task-notification>"));
        assert!(is_harness_chatter("<environment_context>cwd=/tmp</environment_context>"));

        assert!(!is_harness_chatter("<div>hello</div>"));
        assert!(!is_harness_chatter("<script>console.log(1)</script>"));
        assert!(!is_harness_chatter("  <p class=\"foo-bar\">text</p>"));
        assert!(!is_harness_chatter("Here is <system-reminder> inline"));
        assert!(!is_harness_chatter("สวัสดีครับ <span>ทดสอบ</span>"));
    }

    #[test]
    fn test_phase38_redact_modern_ai_cloud_and_dsn_secrets_without_false_positives() {
        let cases = [
            // OpenAI & Anthropic
            (
                concat!("OPENAI=sk-", "1234567890abcdefghij1234567890"),
                "OPENAI=[REDACTED]",
            ),
            (
                concat!("OPENAI_PROJ=sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
                "OPENAI_PROJ=[REDACTED]",
            ),
            (
                concat!("OPENAI_LIVE=sk-", "live-abcdefghijklmnopqrstuvwxyz123456"),
                "OPENAI_LIVE=[REDACTED]",
            ),
            (
                concat!("ANTHROPIC=sk-", "ant-api03-abcdefghijklmnopqrstuvwxyz123456"),
                "ANTHROPIC=[REDACTED]",
            ),
            // GitHub & HuggingFace
            (
                concat!("GH_PAT=ghp", "_1234567890abcdefghijklmnopqrstuvwxyz"),
                "GH_PAT=[REDACTED]",
            ),
            (
                concat!("GH_OAUTH=gho", "_abcdefghijklmnopqrstuvwxyz0123456789"),
                "GH_OAUTH=[REDACTED]",
            ),
            (
                concat!("GH_FINE=github_", "pat_11ABCDEFG_0123456789abcdefghijklmnopqrstuvwxyz"),
                "GH_FINE=[REDACTED]",
            ),
            (
                concat!("HF=hf", "_abcdefghijklmnopqrstuvwxyz123456"),
                "HF=[REDACTED]",
            ),
            // AWS, Google API, Slack
            (concat!("AWS=AK", "IAIOSFODNN7EXAMPLE"), "AWS=[REDACTED]"),
            (concat!("AWS_STS=AS", "IAIOSFODNN7EXAMPLE"), "AWS_STS=[REDACTED]"),
            (
                concat!("GOOGLE=AI", "zaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"),
                "GOOGLE=[REDACTED]",
            ),
            (
                concat!("SLACK_BOT=xoxb", "-1234567890-abcdef123456"),
                "SLACK_BOT=[REDACTED]",
            ),
            (
                concat!("SLACK_USER=xoxp", "-1234567890-9876543210-abcdef123456"),
                "SLACK_USER=[REDACTED]",
            ),
            (
                concat!("SLACK_APP=xapp", "-1-A0123456789-1234567890123-abcdef0123456789"),
                "SLACK_APP=[REDACTED]",
            ),
            // Bearer tokens
            (
                concat!("Authorization: Bearer ", "eyJ", "hbGciOiJIUzI1NiJ9.payload123456.sig123456"),
                "Authorization: Bearer [REDACTED]",
            ),
            (
                concat!("Authorization: bearer sk-", "proj-abcdefghijklmnopqrstuvwxyz123456"),
                "Authorization: bearer [REDACTED]",
            ),
            // DB connection URIs (including driver-qualified & empty-username Redis)
            (
                concat!("postgres", "://user:s3cr3t@db.internal:5432/app"),
                "postgres://user:[REDACTED]@db.internal:5432/app",
            ),
            (
                concat!("postgresql+asyncpg", "://svc:pw1234@pg.local:5432/prod"),
                "postgresql+asyncpg://svc:[REDACTED]@pg.local:5432/prod",
            ),
            (
                concat!("mysql", "://root:pass99@db.local:3306/shop"),
                "mysql://root:[REDACTED]@db.local:3306/shop",
            ),
            (
                concat!("mysql+pymysql", "://root:pass99@db.local:3306/shop"),
                "mysql+pymysql://root:[REDACTED]@db.local:3306/shop",
            ),
            (
                concat!("mongodb+srv", "://atlas:clusterPw42@cluster0.mongodb.net/main"),
                "mongodb+srv://atlas:[REDACTED]@cluster0.mongodb.net/main",
            ),
            (
                concat!("redis", "://:r3d1sOnlyPass@cache.internal:6379/0"),
                "redis://:[REDACTED]@cache.internal:6379/0",
            ),
            // PEM Private Key blocks
            (
                concat!("-----BE", "GIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----"),
                "[REDACTED]",
            ),
            (
                concat!("-----BE", "GIN PGP PRIVATE KEY BLOCK-----\nlQOYBGTestKeyData\n-----END PGP PRIVATE KEY BLOCK-----"),
                "[REDACTED]",
            ),
        ];

        for (input, expected) in cases {
            assert_eq!(
                redact_secrets(input),
                (expected.to_string(), 1),
                "unexpected redaction for input: {input}"
            );
        }

        // Zero false positives on realistic Rust, Python, JSON, and Thai code/prose.
        let rust_code = concat!(
            "fn load_config() {\n",
            "    let dsn = \"postgres://readonly@db.internal:5432/app\";\n",
            "    let json = r#\"{\"db\":\"postgres://db.internal:5432\",\"owner\":\"ops@example.com\"}\"#;\n",
            "    let header = \"-----BE", "GIN PRIVATE KEY-----\";\n",
            "    let pubkey = \"-----BEGIN PUBLIC KEY-----\\nMIIBIjANBgkqhkiG9w0B\\n-----END PUBLIC KEY-----\";\n",
            "    let hf_model_config_loader = \"meta-llama/Llama-3.1-8B\";\n",
            "    let ghp_client_builder_options = \"AK", "IAIOSFODNN7EXAMPLEEXTRA\";\n",
            "    let auth_hint = \"Bearer <token>\";\n",
            "}\n",
        );
        assert_eq!(redact_secrets(rust_code), (rust_code.to_string(), 0));

        let python_code = concat!(
            "DSN = \"postgresql+asyncpg://reader@localhost:5432/app\"\n",
            "PAIR = ('redis://cache.local:6379', 'admin@example.com')\n",
            "def run(hf_cache_directory_override: str, sk_learn_pipeline_config: dict):\n",
            "    return f\"Bearer {os.environ.get('API_TOKEN', 'short')}\"\n",
        );
        assert_eq!(redact_secrets(python_code), (python_code.to_string(), 0));

        let thai_prose = concat!(
            "ช่วยตรวจคอนฟิกฐานข้อมูล postgres://readonly@db.bangkok.local:5432/panya\n",
            "และตัวอย่างเฮดเดอร์ Authorization: Bearer <ใส่โทเคนตรงนี้>\n",
            "ใบรับรองสาธารณะ:\n",
            "-----BEGIN CERTIFICATE-----\n",
            "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8A\n",
            "-----END CERTIFICATE-----\n",
            "ห้ามใช้ค่าสั้นอย่าง sk-short, hf_demo, gho_short, xoxb-short หรือ AIzaShort ครับ\n",
        );
        assert_eq!(redact_secrets(thai_prose), (thai_prose.to_string(), 0));
    }

    #[test]
    fn test_phase40_stealth_evasion_pem_json_basic_aws_and_card_iin() {
        // 1. Stealth-char evasion in secrets while preserving ordinary text.
        let stealth_openai = "สวัสดี\u{200B}ครับ key=sk-\u{200B}proj-abcdefghijklmnopqrstuvwxyz123456";
        assert_eq!(
            redact_secrets(stealth_openai),
            ("สวัสดี\u{200B}ครับ key=[REDACTED]".into(), 1)
        );
        let stealth_gh = "tok=ghp_\u{202E}1234567890abcdefghijklmnopqrstuvwxyz";
        assert_eq!(redact_secrets(stealth_gh), ("tok=[REDACTED]".into(), 1));
        let clean_stealth = "ข้อความ\u{200B}ปกติไม่มีความลับ";
        assert_eq!(redact_secrets(clean_stealth), (clean_stealth.to_string(), 0));

        // Stealth-char evasion in PII.
        let stealth_pii = "som\u{200B}chai@example.co.th 1-1007-\u{00AD}00123-45-5 4532-\u{202E}0151-1283-0366 081-\u{2060}234-5678 192.\u{FEFF}168.1.42";
        assert_eq!(
            scrub_pii(stealth_pii),
            ("[EMAIL] [THAI_ID] [CARD] [PHONE] [IP]".into(), 5)
        );

        // 2. Unclosed PEM inside JSONL must never span across quotes/braces.
        let jsonl = concat!("{\"a\":\"-----BE", "GIN PRIVATE KEY-----\",\"b\":\"safe\"}\n{\"c\":\"-----END PRIVATE KEY-----\"}");
        assert_eq!(redact_secrets(jsonl), (jsonl.to_string(), 0));

        // 3. Authorization: Basic and AWS_SECRET_ACCESS_KEY.
        assert_eq!(
            redact_secrets(concat!("Authorization: Basic ", "dXNlcjpwYXNzMTIz")),
            ("Authorization: Basic [REDACTED]".into(), 1)
        );
        assert_eq!(
            redact_secrets(concat!("AWS_SECRET_ACCESS_KEY=", "wJalr", "XUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")),
            ("AWS_SECRET_ACCESS_KEY=[REDACTED]".into(), 1)
        );
        let aws_json = concat!(r#"{"AWS_SECRET_ACCESS_KEY": ""#, "wJalr", r#"XUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"}"#);
        let (aws_out, aws_n) = redact_secrets(aws_json);
        assert_eq!(aws_n, 1);
        assert_eq!(aws_out, r#"{"AWS_SECRET_ACCESS_KEY": "[REDACTED]"}"#);
        let _: serde_json::Value = serde_json::from_str(&aws_out).expect("valid JSON");

        // 4. Card IIN prefixes, ASCII word boundaries, and bare JSON numbers.
        let valid_iins = "5105105105105100 2221000000000009 6011111111111117 3528000000000007";
        assert_eq!(scrub_pii(valid_iins), ("[CARD] [CARD] [CARD] [CARD]".into(), 4));

        // Non-IIN Luhn-valid number & alphanumeric-adjacent IDs/cards stay untouched.
        let non_pii = "1700000000000001 id1100700123455 card4532015112830366";
        assert_eq!(scrub_pii(non_pii), (non_pii.to_string(), 0));

        // Bare unquoted JSON numeric values remain valid JSON; quoted PII values are scrubbed.
        let json_nums = r#"{"ts": 1100700123455, "num": 4532015112830366, "tid": "1100700123455", "cc": "4532015112830366"}"#;
        let (pii_out, pii_n) = scrub_pii(json_nums);
        assert_eq!(pii_n, 2);
        let parsed: serde_json::Value = serde_json::from_str(&pii_out).expect("valid JSON");
        assert_eq!(parsed["ts"], 1100700123455i64);
        assert_eq!(parsed["num"], 4532015112830366i64);
        assert_eq!(parsed["tid"], "[THAI_ID]");
        assert_eq!(parsed["cc"], "[CARD]");
    }
}
