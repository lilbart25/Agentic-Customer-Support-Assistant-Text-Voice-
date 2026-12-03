# Modules

One short entry per module: what it does, inputs/outputs, and what breaks it.

## data/seed.py
- Rebuilds `data/orders.sqlite` from scratch with 9 mock orders (DH-1001..DH-1009), each one built to exercise one policy case.
- Input: today's date (overridable for tests). Output: the SQLite file; the schema uses CHECK constraints so an ETA date without a courier confirmation, or a refund amount without an issued refund, cannot be stored.
- Dates are relative to the seed day, so the 3-day / 12-day return cases stay valid on re-run.
- Breaks if the DB goes stale: seed on Monday, demo on Saturday, and DH-1001 (3 days) has drifted out of the 7-day window. Re-seed before every demo or eval run.

## kb/ (14 markdown docs)
- The knowledge base for the RAG agent: product, troubleshooting, shipping, COD, returns, refunds, warranty, cancellations, tracking, privacy. Each doc is `# Title` plus `## Section`s; sections are the natural chunk boundary (70 in total).
- Written only from the policy table. The only numbers are 7 (return days), 2–4 / 4–7 (delivery estimate days), 1 (warranty year) and ₹4,999 (price, doc 1 only).
- `tests/test_kb.py` checks: 14 docs, 150–300 words each, no number outside that allowlist, price only in doc 1.
- Breaks if someone edits a policy value in one place only (e.g. return window changed in the table but not in docs 9, 11, 12). The number allowlist test catches new numbers but not a changed meaning of an existing one.
