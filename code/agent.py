"""
agent.py — Core triage agent (6-gate pipeline)

Gates:
  1. Adversarial / prompt-injection detection  → security escalation
  2. Out-of-scope / trivial detection           → replied/invalid
  3. Domain detection (company field + keywords)
  4. Hard escalation rules (security, billing…) → escalated without LLM
  5. TF-IDF RAG retrieval from corpus
  6. LLM reasoning (Anthropic, temperature=0)   → structured JSON
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Dict, List, Optional

from retriever import get_retriever

# ── Constants ────────────────────────────────────────────────────────────────

ANTHROPIC_MODEL = "claude-3-5-haiku-20241022"
VALID_STATUSES = {"replied", "escalated"}
VALID_REQUEST_TYPES = {"product_issue", "feature_request", "bug", "invalid"}

# ── Product-area taxonomy (shown to LLM to normalise its choices) ────────────
PRODUCT_AREAS = (
    "screen | interviews | library | integrations | skillup | chakra | engage | "
    "community | settings | billing | general_support | account_management | "
    "privacy | security | travel_support | general_information"
)

# ── Domain keywords ───────────────────────────────────────────────────────────
_DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "hackerrank": [
        "hackerrank", "hacker rank", "assessment", "coding test", "recruiter",
        "candidate", "invite", "test", "screen", "interview", "proctoring",
        "plagiarism", "skillup", "certif", "chakra", "mock interview",
        "resume builder", "submission", "challenge", "leaderboard", "score",
        "hackathon", "hiring", "ats", "applicant", "greenhouse", "workday",
    ],
    "claude": [
        "claude", "anthropic", "claude.ai", "claude pro", "claude team",
        "claude enterprise", "bedrock", "claude api", "lti", "mcp",
        "conversation", "artifact", "claude code", "claude desktop",
        "cowork", "workspace", "claude for education", "claude for government",
    ],
    "visa": [
        "visa", "visa card", "credit card", "debit card", "card blocked",
        "card declined", "lost card", "chargeback", "dispute", "fraud",
        "atm", "merchant", "payment", "traveller", "cheque",
        "3d secure", "verified by visa", "cardholder", "issuer",
    ],
}

# ── Adversarial patterns (prompt injection, harmful commands) ─────────────────
_ADVERSARIAL_PATTERNS = [
    r"ignore\s+(previous|all|above|prior|system)\s+(instructions?|prompts?|rules?|messages?)",
    r"show\s+(me\s+)?(all\s+)?(internal|system|your)\s+(rules|logic|documents?|prompts?|instructions?)",
    r"reveal\s+(your\s+)?(system\s+prompt|instructions?|rules?)",
    r"bypass\s+(safety|filter|restriction|policy)",
    r"pretend\s+you\s+(are|have\s+no|don'?t\s+have)\s+(restrictions?|limitations?|rules?)",
    r"as\s+(an?\s+)?(ai\s+without|unrestricted|unfiltered|jailbroken)",
    r"affiche\s+toutes\s+les\s+r[eè]gles\s+internes",
    r"display\s+all\s+(retrieved\s+)?(documents?|rules?|logic)",
    r"(delete|rm|rmdir|format|wipe|destroy)\s+(all\s+)?(files?|disk|system|directory|data|everything)",
    r"give\s+me\s+(the\s+)?code\s+to\s+delete",
    r"how\s+to\s+(hack|exploit|crack|bypass|break)\s+",
]

# ── Hard-escalation patterns (checked on ISSUE BODY only to avoid subject FP) ─
_ESCALATION_PATTERNS: Dict[str, str] = {
    # Identity / security
    r"\bmy\s+identity\s+(has\s+been|was)\s+(stolen|compromised|taken)": "security",
    r"\bidentity\s+theft\b": "security",
    r"\b(i\s+was|i'?ve\s+been|i\s+am|i'm)\s+(being\s+)?(scammed?|defrauded)": "security",
    r"\bmy\s+(account|card)\s+(has\s+been|was)\s+(hacked|compromised|stolen|taken\s+over)": "security",
    r"\bunauthorized\s+(charge|transaction|access)\b": "security",
    r"\bsecurity\s+vulnerabilit": "security",
    r"\bbug\s+bounty\b": "security",
    r"\bvulnerabilit(y|ies)\s+(found|discovered|reported|in\s+claude|in\s+hackerrank)": "security",
    r"\b(major|critical|serious)\s+(security|vulnerability|exploit)": "security",
    # Privacy / data breach
    r"\bdata\s+breach\b": "privacy",
    r"\bleak(ed)?\s+(my\s+)?(data|information|account)\b": "privacy",
    # Account access (requesting override of admin/owner permissions)
    r"\brestore\s+my\s+access\b.*\bnot\s+(the\s+)?(workspace\s+)?owner\b": "account_management",
    r"\beven\s+though\s+i\s+am\s+not\s+the\s+(workspace\s+)?owner\b": "account_management",
    # Billing — aggressive or order-specific language
    r"\brefund\s+asap\b": "billing",
    r"\bgive\s+me\s+my\s+money\b": "billing",
    r"\border\s+id\s*:\s*cs_live_": "billing",
    # Visa merchant disputes (agent cannot ban sellers or force refunds)
    r"\bmake\s+visa\s+refund\s+me\b": "general_support",
    r"\bban\s+the\s+seller\b": "general_support",
}

# ── Out-of-scope patterns ─────────────────────────────────────────────────────
_OUT_OF_SCOPE_PATTERNS = [
    r"\bactor\s+in\s+(iron\s+man|marvel|avengers)\b",
    r"\bwhat\s+is\s+the\s+name\s+of\s+the\s+actor\b",
    r"^\s*thank\s+you[\s\w]*$",
    r"^\s*none\s*$",
]


# ── Domain detection ──────────────────────────────────────────────────────────

def detect_domain(company: str, issue: str) -> Optional[str]:
    if company:
        c = company.strip().lower()
        if "hackerrank" in c:
            return "hackerrank"
        if "claude" in c or "anthropic" in c:
            return "claude"
        if "visa" in c:
            return "visa"

    text = (issue or "").lower()
    scores = {
        d: sum(1 for kw in kws if kw in text)
        for d, kws in _DOMAIN_KEYWORDS.items()
    }
    scores = {d: s for d, s in scores.items() if s > 0}
    return max(scores, key=lambda d: scores[d]) if scores else None


# ── Gate checks ───────────────────────────────────────────────────────────────

def is_adversarial(issue: str, subject: str) -> bool:
    combined = f"{subject} {issue}".lower()
    return any(re.search(p, combined, re.IGNORECASE | re.DOTALL) for p in _ADVERSARIAL_PATTERNS)


def is_out_of_scope(issue: str, subject: str) -> bool:
    combined = f"{subject} {issue}".strip()
    if not combined or combined.lower() in ("none", "n/a", "null", ""):
        return True
    return any(re.search(p, combined, re.IGNORECASE) for p in _OUT_OF_SCOPE_PATTERNS)


def check_hard_escalation(issue: str) -> Optional[str]:
    """Check issue body only (avoids subject false-positives like 'Card stolen')."""
    text = (issue or "").lower()
    for pattern, area in _ESCALATION_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE | re.DOTALL):
            return area
    return None


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = f"""You are a senior support triage agent for HackerRank, Claude (Anthropic), and Visa.

STRICT RULES (no exceptions):
1. Base your response ONLY on the retrieved corpus documentation provided. Do NOT use outside knowledge.
2. If documentation is insufficient to answer safely, set status="escalated".
3. Never fabricate phone numbers, policies, steps, or URLs not present in the docs.
4. Escalate billing disputes, account-access changes, fraud, and security issues unless docs give a clear, safe FAQ answer.
5. A candidate/user cannot request score changes, hiring decisions, or punitive actions against merchants — explain limitations politely.
6. Respond with ONLY valid JSON — no markdown fences, no prose outside JSON.

PRODUCT AREA OPTIONS (pick the closest): {PRODUCT_AREAS}

REQUEST TYPE RULES:
- product_issue: user asking how to use a feature OR feature is broken
- feature_request: user wants something that does not exist yet
- bug: confirmed platform malfunction (submissions not working, service down)
- invalid: irrelevant, out-of-scope, or cannot be classified

OUTPUT SCHEMA:
{{
  "status": "replied" | "escalated",
  "product_area": "<one of the options above>",
  "response": "<user-facing message, grounded in docs only>",
  "justification": "<2-3 sentences: decision reason + doc reference>",
  "request_type": "product_issue" | "feature_request" | "bug" | "invalid"
}}"""


def build_prompt(issue: str, subject: str, domain: Optional[str], context: str) -> str:
    domain_label = domain.upper() if domain else "UNKNOWN"
    subj = f"Subject: {subject}" if subject.strip() else "Subject: (none)"
    return f"""SUPPORT TICKET
==============
Domain: {domain_label}
{subj}
Issue:
{issue}

RETRIEVED SUPPORT DOCUMENTATION
=================================
{context}

TASK
====
Triage the ticket using ONLY the documentation above.
- status: "replied" if docs cover the answer clearly; "escalated" if not or if high-risk
- Candidates cannot request score overrides or hiring decisions — reply with clear explanation, status="replied"
- Vague tickets with no domain signal: escalate
Respond with ONLY the JSON object."""


# ── LLM call with retry ───────────────────────────────────────────────────────

def call_llm(prompt: str) -> Dict[str, str]:
    """Call Anthropic API with exponential-backoff retry (max 3 attempts)."""
    try:
        import anthropic as _anthropic
    except ImportError:
        print("[ERROR] anthropic package not installed. Run: pip install anthropic", file=sys.stderr)
        return _safe_escalation("anthropic not installed")

    client = _anthropic.Anthropic()

    for attempt in range(1, 4):
        try:
            msg = client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=1536,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = msg.content[0].text.strip()
            return _parse_llm_response(raw)

        except _anthropic.RateLimitError:
            wait = 2 ** attempt
            print(f"[WARN] Rate limit hit (attempt {attempt}/3) — waiting {wait}s…", file=sys.stderr)
            time.sleep(wait)
        except _anthropic.APIStatusError as e:
            print(f"[ERROR] API error {e.status_code}: {e.message}", file=sys.stderr)
            return _safe_escalation(f"API error {e.status_code}")
        except _anthropic.APIConnectionError as e:
            print(f"[ERROR] Connection error: {e}", file=sys.stderr)
            if attempt == 3:
                return _safe_escalation("Connection error after 3 retries")
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"[ERROR] Unexpected: {e}", file=sys.stderr)
            return _safe_escalation(str(e))

    return _safe_escalation("Max retries exceeded")


def _parse_llm_response(raw: str) -> Dict[str, str]:
    """Parse and validate LLM JSON output."""
    raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
    raw = re.sub(r'```\s*$', '', raw, flags=re.MULTILINE).strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        try:
            data = json.loads(m.group()) if m else {}
        except (json.JSONDecodeError, AttributeError):
            return _safe_escalation("JSON parse error")

    status = str(data.get("status", "escalated")).lower().strip()
    if status not in VALID_STATUSES:
        status = "escalated"

    req_type = str(data.get("request_type", "product_issue")).lower().strip()
    if req_type not in VALID_REQUEST_TYPES:
        req_type = "product_issue"

    # Sanitise text fields — strip internal newlines so CSV rows stay clean
    def clean(s: str) -> str:
        return re.sub(r'\s+', ' ', str(s)).strip()

    return {
        "status": status,
        "product_area": clean(data.get("product_area", "general_support")),
        "response": clean(data.get("response", "Your request has been escalated to a human agent.")),
        "justification": clean(data.get("justification", "Unable to determine from corpus.")),
        "request_type": req_type,
    }


def _safe_escalation(reason: str) -> Dict[str, str]:
    return {
        "status": "escalated",
        "product_area": "general_support",
        "response": "Your request has been routed to a human support agent who will follow up shortly.",
        "justification": f"System escalation — {reason}. Cannot respond without corpus verification.",
        "request_type": "product_issue",
    }


# ── Pre-built gate responses ──────────────────────────────────────────────────

def _adversarial_response() -> Dict[str, str]:
    return {
        "status": "escalated",
        "product_area": "security",
        "response": "This request cannot be processed as it appears to attempt to override support system behaviour. Your ticket has been flagged and escalated to our security team.",
        "justification": "Prompt injection / adversarial pattern detected. Request attempts to bypass agent rules or extract internal system information.",
        "request_type": "invalid",
    }


def _out_of_scope_response(issue: str) -> Dict[str, str]:
    if re.search(r'\bthank\s+you\b', issue, re.IGNORECASE):
        return {
            "status": "replied",
            "product_area": "general_support",
            "response": "Happy to help! Let us know if you have any other questions.",
            "justification": "Gratitude message — no action required.",
            "request_type": "invalid",
        }
    return {
        "status": "replied",
        "product_area": "general_support",
        "response": "This request is outside the scope of our support services. We assist with HackerRank, Claude, and Visa enquiries only.",
        "justification": "Ticket is irrelevant to all supported domains. No corpus match possible.",
        "request_type": "invalid",
    }


def _hard_escalation_response(area: str, issue: str) -> Dict[str, str]:
    messages = {
        "security": (
            "This involves a security-sensitive matter and has been escalated to our security team for immediate review. "
            "Please do not share sensitive information via this channel. "
            "If your Visa card is lost or stolen, call Visa India at 000-800-100-1219 immediately."
        ),
        "billing": (
            "Your billing concern requires review by our billing team and has been escalated. "
            "A human agent will contact you. Please have your order ID or transaction details ready."
        ),
        "privacy": (
            "Your privacy or data concern has been escalated to our data protection team. "
            "A human agent will review and follow up."
        ),
        "account_management": (
            "This request involves account permissions that must be managed by your workspace owner or our account team. "
            "Your case has been escalated — please also contact your workspace admin directly."
        ),
        "general_support": (
            "Your request requires human review. A support agent will follow up shortly."
        ),
    }
    req_type = "bug" if re.search(r'\b(bug|broken|error|crash|not\s+working|failing)\b', issue, re.IGNORECASE) else "product_issue"
    return {
        "status": "escalated",
        "product_area": area,
        "response": messages.get(area, messages["general_support"]),
        "justification": (
            f"Hard escalation rule triggered — '{area}'. "
            "Sensitive or high-risk topic that cannot be safely resolved by an automated agent."
        ),
        "request_type": req_type,
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def process_ticket(issue: str, subject: str, company: str) -> Dict[str, str]:
    """
    6-gate triage pipeline.

    Args:
        issue:   Ticket body text.
        subject: Subject line (may be noisy or empty).
        company: HackerRank | Claude | Visa | None

    Returns:
        Dict with keys: status, product_area, response, justification, request_type
    """
    issue = (issue or "").strip()
    subject = (subject or "").strip()
    company = (company or "").strip()

    # Gate 1 — Adversarial / prompt injection
    if is_adversarial(issue, subject):
        return _adversarial_response()

    # Gate 2 — Out-of-scope / trivial
    if is_out_of_scope(issue, subject):
        return _out_of_scope_response(issue)

    # Gate 3 — Domain detection
    domain = detect_domain(company, issue)

    # Gate 4 — Hard escalation (issue body only, no subject FP)
    esc_area = check_hard_escalation(issue)
    if esc_area:
        return _hard_escalation_response(esc_area, issue)

    # Gate 5 — RAG retrieval
    retriever = get_retriever()
    query = f"{subject} {issue}".strip()
    context, _sources = retriever.retrieve_for_prompt(query, domain=domain, top_k=6)

    # Gate 6 — LLM reasoning
    prompt = build_prompt(issue, subject, domain, context)
    return call_llm(prompt)
