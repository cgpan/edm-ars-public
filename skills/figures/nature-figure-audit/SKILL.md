---
name: nature-figure-audit
layer: methodology
description: Adapted nature-figure PDF text-size and collision audits for APA 7 figures; run on figure PDFs before assembly and report the findings.
trigger_keywords:
  - figure audit
  - pdf audit
  - collision
  - font size
  - apa figure
  - figure quality
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - Writer
  - Analyst
  - Verifier
priority: 1
references_skills: []
resources:
  - skills/figures/nature-figure-audit/audit_pdf_text_apa.py
  - skills/figures/nature-figure-audit/audit_figure_collisions_apa.py
version: "1.0"
---

# Nature-figure audits, adapted to APA 7

Two PDF-geometry audits vendored from Yuan1z0825/nature-skills (Apache-2.0,
pinned commit in NOTICE), adapted for the Phase 1e APA figure sizes:

* **`audit_pdf_text_apa.py`** checks the *effective* rendered font size of every
  glyph run (Tf x Tm x cm), catching reduced superscripts that a matplotlib
  fontsize cannot. Default floor: **8.0 pt** at final size.
* **`audit_figure_collisions_apa.py`** checks text-text, text-stroke, text-fill
  and page-clipping collisions from the final PDF geometry. Use `--apa` for the
  APA preset; `--strict` makes WARN findings blocking.

## When to use

Before assembly, on the figure PDFs that `src/plot_helpers.py` wrote (one PDF
per display id). Do not run them on the assembled paper: the paper also
contains body text, running heads and tables.

## Commands

    .venv/bin/python skills/figures/nature-figure-audit/audit_pdf_text_apa.py output/<run>/<id>.pdf --json
    .venv/bin/python skills/figures/nature-figure-audit/audit_figure_collisions_apa.py --apa output/<run>/<id>.pdf

## Not a gate

The audits are QA evidence for the display track. The fail-closed `3.5 checks
are in `src/figure_checks.py`; nothing here changes the release decision.
Never use the upstream OpenRouter or image-generation routes.