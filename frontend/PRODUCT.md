# Product

<!-- impeccable:product-schema 1 -->

Facts below are inferred from the project README files and source code supplied by the user (no separate interview round). Marked open where undecided.

## Platform

web

## Users

Publishers, game studios and market analysts researching Steam launches; also hiring managers and reviewers evaluating the project as a data engineering / ML portfolio piece. They work at a desk, comparing scenarios and reading metrics.

## Product Purpose

Steam Launch Radar is a retrospective research prototype: explore past launches, find similar games via semantic search, estimate the probability that an upcoming game meets an early hit definition (≥500 reviews and ≥80% positive in the first 90 days), a Wilson-rating estimate, predicted genres and signed SHAP factors, and inspect measured model quality. It does not predict sales or revenue.

## Positioning

A reproducible, bounded-disk pipeline (129.8M review rows scanned) feeding honest, calibrated models whose every number on screen is a real published measurement; missing data is shown as missing, never faked.

## Operating Context

React 18 + TypeScript + Vite + ECharts 5.6 SPA, hash routing, served by FastAPI on a private network port. No CDN dependencies at runtime. Russian UI; Steam metadata values stay in English. Light and dark themes persisted in localStorage (`radar-theme`).

## Capabilities and Constraints

- Routes: `#/` overview, `#/search`, `#/predict`, `#/ml?tab=...` (hit, rating, genre, retrieval, clustering, market, data). Legacy `#/market`, `#/pipeline` redirect.
- API contract is fixed: /health, /search, /lookup, /similar, /predict, /dashboard/overview|market|metrics|shap/{task}.
- Prediction auto-recalculates after 700 ms debounce; no run button.
- Planned experiments appear as "Нет отчёта" and never get fabricated values.
- Must not add new npm dependencies or external fonts loaded from CDNs.

## Brand Commitments

Name "Steam Launch Radar". No logo assets exist. Russian copy.

## Evidence on Hand

Live API data only. Published v1 metrics live in /dashboard/metrics. No testimonials, customers or screenshots; do not invent them.

## Product Principles

1. Every number is measured or absent — never illustrative.
2. Published version is distinct from the in-progress candidate.
3. Research tool first: clarity and scanability over spectacle.
4. Honest caveats travel with the number they qualify.
