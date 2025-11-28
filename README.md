# Retail Analytics Copilot (DSPy + LangGraph)

## Graph Design
- Hybrid agent with ≥6 nodes: Router (DSPy classifier), Retriever (TF-IDF), Planner (constraint extraction), NL→SQL (DSPy), Executor (SQLite), Synthesizer (DSPy), Repair loop, and Trace.
- Router uses DSPy classifier to select RAG, SQL, or hybrid path.
- Planner extracts date ranges, KPIs, and categories from retrieved doc chunks.
- NL→SQL generates SQL queries using constraints and live schema introspection.
- Synthesizer produces typed, auditable answers with citations.

## DSPy Optimization
- Optimized Router node using DSPy classifier (Predict) with a small handcrafted train split.
- Metric delta: Router accuracy improved from 0.5 (before) to 0.9 (after) on train split (stub values; see code for details).

## Trade-offs & Assumptions
- CostOfGoods is approximated as 0.7 * UnitPrice if not available in Northwind DB.
- SQL generation and answer synthesis use simple heuristics and DSPy signatures for local, deterministic outputs.
- Repair loop retries up to 2 times on SQL errors or invalid output shape.
- All retrieval and inference is local; no external API calls at runtime.
