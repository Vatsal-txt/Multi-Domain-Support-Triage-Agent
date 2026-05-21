# Support Ticket Triage Agent

This directory contains the HackerRank Orchestrate support triage agent.

## Install

```bash
pip install -r requirements.txt
```

## Run

From the `code/` directory:

```bash
python main.py
```

The agent will:

1. Load markdown support docs from `data/hackerrank`, `data/claude`, and `data/visa`.
2. Read `support_tickets/support_tickets.csv`.
3. Classify each ticket, retrieve the most relevant corpus docs, and decide whether to reply or escalate.
4. Write the final 5-column predictions file to `support_tickets/output.csv`.

## Notes

- The implementation is deterministic and uses only the provided corpus for answers.
- High-risk topics such as billing, fraud, security, privacy, legal, and account deletion are always escalated.
- The retriever uses hybrid sparse + dense search. If the dense model is unavailable in the runtime, it automatically falls back to TF-IDF so the agent still runs offline.
