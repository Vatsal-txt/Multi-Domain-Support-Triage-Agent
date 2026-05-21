# 🎯 HackerRank Orchestrate — Multi-Domain Support Triage Agent

A terminal-based support triage agent that intelligently routes support tickets across three ecosystems:
- **HackerRank Support**
- **Claude Help Center** 
- **Visa Support**

The agent uses a RAG-based approach to classify tickets, retrieve relevant documentation, and decide whether to reply with a grounded answer or escalate to human agents.

---

## 📋 Challenge Overview

### Problem
Build a support triage agent that:
- Identifies the request type and product area
- Assesses urgency and risk level
- Decides whether to reply safely or escalate
- Retrieves the most relevant support documentation
- Generates grounded, corpus-only responses

### Input
CSV with support tickets containing:
- `issue` — ticket body/question
- `subject` — ticket subject (may be blank or noisy)
- `company` — HackerRank, Claude, Visa, or None

### Output
CSV with 5 required columns:
- `status` — `replied` or `escalated`
- `product_area` — category within the corpus
- `response` — user-facing answer
- `justification` — decision explanation
- `request_type` — `product_issue`, `feature_request`, `bug`, or `invalid`

---

## 🏗️ Architecture

**Hybrid Retrieval System:**
- **Sparse Search (TF-IDF)** — fast keyword matching
- **Dense Search (Sentence Transformers)** — semantic similarity
- Automatic fallback to TF-IDF if dense model unavailable (offline support)

**Safety & Classification:**
- High-risk topics escalated: billing, fraud, security, privacy, legal, account deletion
- Product area classification using corpus structure
- Request type inference from ticket content

---

## 🚀 Installation & Usage

### Setup
```bash
cd code/
pip install -r requirements.txt
```

### Run
```bash
python main.py
```

**Input:** `support_tickets/support_tickets.csv`  
**Output:** `support_tickets/output.csv`

---

## 📂 Project Structure

```
code/
├── main.py                 # Entry point
├── classifier.py           # Request type & product area classification
├── corpus_loader.py        # Load markdown docs from data/
├── retriever.py            # Hybrid sparse + dense search
├── response_generator.py    # Generate grounded responses
├── router.py               # Routing logic (reply vs escalate)
└── requirements.txt

data/
├── claude/                 # Claude Help Center corpus
├── hackerrank/            # HackerRank Support corpus
└── visa/                  # Visa Support corpus

support_tickets/
├── sample_support_tickets.csv     # Examples with expected outputs
├── support_tickets.csv            # Test cases (inputs only)
└── output.csv                     # Agent predictions
```

---

## ✨ Key Features

✅ **Deterministic & Offline** — No randomness, works without external APIs  
✅ **Corpus-Only Answers** — Never hallucinates; grounded in provided docs  
✅ **Intelligent Escalation** — Recognizes billing, fraud, security, legal issues  
✅ **Hybrid Retrieval** — Combines TF-IDF + semantic search for accuracy  
✅ **Multi-Domain** — Handles HackerRank, Claude, and Visa support  
✅ **Cross-Domain Inference** — Detects domain even when `company=None`  

---

## 🔧 How It Works

1. **Load Corpus** → Parse markdown files into indexed documents
2. **Classify Ticket** → Identify product area and request type
3. **Retrieve Docs** → Find most relevant support articles
4. **Risk Assessment** → Check for escalation triggers (billing, fraud, etc.)
5. **Generate Response** → Compose grounded answer or escalation reason
6. **Output** → Write CSV with status, response, justification, etc.

---

## 🤖 Technologies Used

- **Sentence Transformers** — Semantic embeddings
- **Scikit-Learn** — TF-IDF vectorization
- **Pandas** — CSV handling
- **Anthropic SDK** — API integration (optional enhancements)

---

## 📝 Notes

- All responses use **only** the provided support corpus
- No external web access or APIs for retrieval
- Deterministic behavior for reproducible results
- Works offline (optional dense model for enhanced accuracy)

---

## 🔗 Support Resources

- [HackerRank Support](https://support.hackerrank.com/)
- [Claude Help Center](https://support.claude.com/en/)
- [Visa Support](https://www.visa.co.in/support.html)
