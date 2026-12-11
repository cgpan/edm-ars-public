# Third-party humanizer skills — provenance and attribution

Vendored for Phase 1e §4.1 (PHASE1E_INSTRUCTIONS: `blader/humanizer` and
`AIScientists-Dev/academic-humanizer`, each pinned, with its license; do not
install whole collections). The Lead records the same sources in
`THIRD_PARTY_NOTICES.md`.

Retrieved: **2026-11-02 09:10 EST** (time from `date` at copy time).

## 1. blader/humanizer

| field | value |
|---|---|
| source | https://github.com/blader/humanizer |
| pin | tag **v3.1.0**, commit `225a6f39ac85f76ee48dbad772ea4abe4ed6c9d8` (2026-09-27) |
| license | MIT — `vendor/blader-humanizer/LICENSE` (Copyright (c) 2025 Siqi Chen) |
| upstream file | `vendor/blader-humanizer/SKILL.upstream.md` (397 lines) |
| upstream sha256 | `0612f1dfb1672b0ea9b97e139bf1f06cabe98d8b27424fe8ff01e1fb4cc99cad` |
| copied also | README.upstream.md, CHANGELOG.upstream.md, LICENSE |

The pin is the `v3.1.0` tag, which is the version the owner's instructions name
("v3.1.0 at the time of writing"). The repository's HEAD at retrieval,
`0ef9fe5` (v3.1.0-6), has an identical SKILL.md (verified by `git diff`); only
README.md differs. Pinning the tag therefore loses no pattern content and keeps
the attribution exact.

## 2. AIScientists-Dev/academic-humanizer

| field | value |
|---|---|
| source | https://github.com/AIScientists-Dev/academic-humanizer |
| pin | commit `94b88b23703bed7df507acae7d6d5876209a0cdf` (2026-07-03), version 0.3.3 in SKILL.md frontmatter |
| license | MIT — `vendor/academic-humanizer/LICENSE` (Copyright (c) 2026 AIScientists-Dev; the license text itself credits blader/humanizer) |
| upstream file | `vendor/academic-humanizer/SKILL.upstream.md` (261 lines) |
| upstream sha256 | `1f4501cb7331cffe9018960f8db045c719eea0658ce04e4af5e273ee59785a9c` |
| copied also | README.upstream.md, examples/before-after.upstream.md, LICENSE |

## Why `SKILL.md` became `SKILL.upstream.md`

`src/skills/loader.py` recursively loads **every** file named `SKILL.md`
under `skills/`. Keeping the upstream filename would register both upstream
skills as active Writer skills in addition to the adapted EDM-ARS skill
(`skills/writing/humanizer/SKILL.md`), injecting blog-oriented guidance into
an APA manuscript prompt and colliding on the `humanizer` name. The vendored
files are renamed to `SKILL.upstream.md` and are **byte-identical** to
upstream (sha256 above); only the filename changes. No upstream content is
edited; the adapted rules live in the parent `SKILL.md`, which states which
upstream patterns it changes and why.

## Upstream licence terms preserved verbatim

Both LICENSE files are copied unmodified. Per MIT, redistribution is permitted
with the copyright notice and permission notice included; both are in the
`LICENSE` files beside the vendored text.
