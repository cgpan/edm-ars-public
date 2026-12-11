# Third-party notices

EDM-ARS is MIT-licensed (see LICENSE). Phase 1e vendors or adapts the
following third-party works. Each entry records the source, the pinned commit,
the license, the local path, and what was changed.

## blader/humanizer

- Source: https://github.com/blader/humanizer
- Pinned: tag v3.1.0, commit 225a6f39ac85f76ee48dbad772ea4abe4ed6c9d8
- License: MIT (LICENSE retained at skills/writing/humanizer/vendor/blader-humanizer/LICENSE)
- Local: skills/writing/humanizer/vendor/blader-humanizer/ (upstream skill kept as
  SKILL.upstream.md so the recursive skill loader does not register it twice)
- Changes: none to the vendored upstream files. EDM-ARS adapts the pattern
  catalog in skills/writing/humanizer/SKILL.md and records the four
  empirical-paper overrides there (keep "associated with" for non-causal
  results; keep Methods passive; keep inferential hedges; keep "we").

## AIScientists-Dev/academic-humanizer

- Source: https://github.com/AIScientists-Dev/academic-humanizer
- Pinned: commit 94b88b23703bed7df507acae7d6d5876209a0cdf (v0.3.3)
- License: MIT (LICENSE retained at skills/writing/humanizer/vendor/academic-humanizer/LICENSE)
- Local: skills/writing/humanizer/vendor/academic-humanizer/ (upstream skill kept
  as SKILL.upstream.md)
- Changes: none to the vendored upstream files; the academic rules are merged
  into the adapted skill named above.

## Yuan1z0825/nature-skills (figure audits only)

- Source: https://github.com/Yuan1z0825/nature-skills
- Pinned: commit 69817e4dad8bfc52fa4e59a9d8355e4264a4d3a7
- License: Apache License 2.0 (LICENSE-APACHE-2.0 at
  skills/figures/nature-figure-audit/LICENSE-APACHE-2.0; NOTICE retained)
- Local: skills/figures/nature-figure-audit/ (upstream/ unmodified copies of
  skills/nature-figure/scripts/audit_pdf_text.py and
  audit_figure_collisions.py)
- Changes: audit_pdf_text_apa.py defaults the minimum effective rendered font
  size to 8.0 pt (upstream 5.0) for APA 7 final-size figures;
  audit_figure_collisions_apa.py adds an --apa preset (8 pt text clearance,
  0.05 overlap ratio, 0.5 pt clipping tolerance). The upstream OpenRouter and
  image-generation routes are NOT vendored or used.
