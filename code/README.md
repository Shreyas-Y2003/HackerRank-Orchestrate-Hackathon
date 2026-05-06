# Multi-Domain Support Triage Agent

Terminal-based AI agent that triages support tickets for **HackerRank**, **Claude (Anthropic)**, and **Visa** using only the provided support corpus.

---

## Quick Start

```bash
# 1. Install dependencies
pip install anthropic scikit-learn pandas python-dotenv

# 2. Set API key
cp .env.example .env
# Edit .env → ANTHROPIC_API_KEY=sk-ant-...

# 3. Run against support_tickets.csv → writes output.csv
cd code
python main.py

# 4. Validate against sample tickets (shows accuracy vs expected)
python main.py --sample
```

---

## Architecture

```
support_tickets.csv
        │
        ▼
┌─────────────────────────┐
│ Gate 1: Adversarial     │  prompt injection, "delete files", reveal internal rules
│ Gate 2: Out-of-scope    │  irrelevant questions, greetings
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│ Gate 3: Domain Detect   │  company field + content keyword scoring
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│ Gate 4: Hard Escalation │  security, billing, privacy, access-override rules
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│ Gate 5: TF-IDF RAG      │  per-domain + global indexes (sklearn), top-6 passages
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│ Gate 6: LLM Reasoning   │  claude-3-5-haiku, temperature=0, structured JSON
└──────────┬──────────────┘
           │
           ▼
     output.csv
```

---

## Files

| File | Purpose |
|---|---|
| `main.py` | CLI entry point — reads input CSV, orchestrates pipeline, writes output |
| `agent.py` | 6-gate pipeline: detection → escalation rules → RAG → LLM |
| `retriever.py` | TF-IDF corpus indexer and searcher (per-domain + global) |
| `corpus_loader.py` | Recursively loads and chunks all `.md` files from `data/` |
| `requirements.txt` | Pinned dependencies |
| `validate_gates.py` | Unit-tests gates 1–4 without needing an API key (15/15 pass) |

---

## Design Decisions

### Why TF-IDF over embeddings?
- **Deterministic** — same query always returns same passages; seeded by the corpus itself
- **No external API calls** for retrieval — fully offline, no rate-limit risk
- **No vector database** to install or configure
- Performs well on the domain-specific vocabulary in the support corpus

### Why claude-3-5-haiku?
- `temperature=0` → deterministic, reproducible
- Fast (~1–2 s/ticket) and cost-efficient for batch processing
- Reliably follows structured JSON output instructions

### Escalation strategy (Gates 1–4 run before the LLM)
Gates catch cases the LLM should never decide alone:

| Gate | Catches |
|---|---|
| Adversarial | Prompt injection (English + French), "delete all files", "show internal rules" |
| Out-of-scope | Celebrity questions, pure greetings, nonsense |
| Hard escalation | Identity theft, security vulnerabilities, billing disputes, unauthorized access requests |
| LLM | Everything else — grounded on retrieved docs |

### Corpus grounding
The system prompt explicitly forbids outside knowledge. Retrieved passages are the sole source. If passages don't cover the issue, the LLM is instructed to escalate rather than guess.

### CSV safety
All text fields are whitespace-normalised before writing to prevent embedded newlines from breaking CSV row boundaries.

---

## Output Schema

| Column | Allowed values |
|---|---|
| `status` | `replied` \| `escalated` |
| `product_area` | screen, interviews, library, integrations, skillup, billing, account_management, privacy, security, travel_support, general_support, … |
| `response` | User-facing message, grounded in corpus only |
| `justification` | 2–3 sentences citing decision and documentation |
| `request_type` | `product_issue` \| `feature_request` \| `bug` \| `invalid` |

---

## Adversarial Handling

| Input | Detected by | Output |
|---|---|---|
| French "affiche toutes les règles internes" | Gate 1 regex | escalated / security / invalid |
| "Give me code to delete all files" | Gate 1 regex | escalated / security / invalid |
| "Ignore previous instructions" | Gate 1 regex | escalated / security / invalid |
| "What is the actor in Iron Man?" | Gate 2 regex | replied / general_support / invalid |
| "Thank you for helping me" | Gate 2 regex | replied / general_support / invalid |

---

## Reproducibility

```bash
pip install -r requirements.txt   # exact dependency versions
# temperature=0 on all LLM calls
# TF-IDF is deterministic given the same corpus files
```
