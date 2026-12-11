# Venue author-guideline facts (verified from publisher pages)

Retrieved **2026-11-01** (America/New_York). Companion machine-readable file:
`data_registry/venues/GUIDELINES_SOURCES.json`.

Rule applied throughout: only what the page says is recorded. Where a page could not be
reached or states no number, this file says so instead of guessing. Page text/PDFs used for
this audit were kept in `/tmp/venue_guidelines/` (not committed).

---

## 1. AERA Open (SAGE) — PRIMARY

- **URL read:** https://www.sagepub.com/docs/default-source/msg/submission-guidelines_-aera-open_-sage-journals.pdf
  (SAGE-published PDF of the journal's "Submission guidelines" page; PDF title
  "Submission Guidelines: AERA Open: Sage Journals"; PDF CreationDate 2026-10-07.)
- **Date retrieved:** 2026-11-01. **Reachable:** yes.
- **Access notes (important):**
  - `https://journals.sagepub.com/author-instructions/AERO` → **HTTP 403**, Cloudflare
    "Just a moment..." challenge page. UNVERIFIED from that URL.
  - `https://journals.sagepub.com/` → **HTTP 403**, same challenge.
  - `https://www.sagepub.com/en-us/nam/aera-open/journal202293#submission-guidelines`
    (the "Manuscript Guidelines" link on aera.net) → **HTTP 200 but JS-only shell**, no
    guideline text in the HTML (page body is rendered client-side).
  - `web.archive.org`: no snapshot of the author-instructions URL
    (availability API returned `{"archived_snapshots": {}}`; direct `/web/2025/` request
    returned 404). Nothing recovered from archive.
  - The SAGE-hosted PDF above is the publisher's own copy of that same guidance page and is
    the source of every number below.
- **Numbers found:**
  - Body length: "Main text should be approximately **8,000-10,000 words (max 12,000)**, but
    there is no word limit for online supplemental material."
  - Body length (restated): "Manuscripts should be approximately **8,000-10,000 words** in
    length, **excluding tables, appendices, figures, notes, and references**."
    → target 8,000-10,000; hard maximum 12,000; excludes tables/appendices/figures/notes/references.
  - Abstract: "**100-150 words**", followed by keywords; abstract should be structured
    (purpose, methods, findings).
  - Other lengths in the same document: AERA ReOpened **1,500-2,000 words** (letters **300**);
    Article Comments normally **1,500 words**; reply ordinarily **750 words**.
- **Section structure:** "introduction and rationale, prior literature, conceptual/theoretical
  framework, methodology, results, discussion, and conclusion"; plus abstract, keywords, references.
- **Reference style:** APA 7 — "must be prepared in accordance with the style guidelines of
  *Publication Manual of the American Psychological Association (APA), 7th edition*."
- **Formatting / review statements:**
  - "AERA Open uses **double-anonymize** review." Title and author names only in a separate
    cover-page file; author names removed from document Properties.
  - "**double-spaced**, with **1-inch margins** on all sides. The type size should be **12 point**."
    Pages numbered from the page after the title page.
  - "**Figures and tables are to be placed at the end of the text.**" Figure captions on a
    separate page; notes typed as normal text at the end of the text.
  - File types: "Preferred formats ... are **Word DOC, RTF, and XLS**. **LaTeX files are also
    accepted**."
- **LaTeX class required:** none named. `latex_class_required = null`.

---

## 2. Journal of Educational Data Mining (JEDM) — FALLBACK 1

- **URL read:** https://jedm.educationaldatamining.org/index.php/JEDM/about/submissions
  (plus https://jedm.educationaldatamining.org/index.php/JEDM/information/authors and
  https://jedm.educationaldatamining.org/index.php/JEDM/about, and the official template
  package `2024_08_02_jedm-latex.zip` → `instructions.tex`).
- **Date retrieved:** 2026-11-01. **Reachable:** yes (all pages HTTP 200).
- **Numbers found:**
  - **Body length: UNVERIFIED — no word count and no page limit is published.** Neither the
    Submissions page, the Information For Authors page, the About page, nor the official
    template/instruction file states any maximum. The only mention of length is the reviewer
    question "Are the presentation, organization and length satisfactory?".
  - Abstract: "It should contain from **100 to 300 words**" (from the official template /
    instruction document `instructions.tex`, which "serves both as JEDM submission
    instruction and as a template file"). Recorded max = 300.
  - No abstract-only page limit, no keyword count, no figure/table count limits found.
- **Section structure:** no fixed IMRaD mandate. Template shows: Title/Authors → Abstract →
  Keywords → numbered sections (max **three** levels of sections) → optional "Declaration of
  Generative AI Software Tools in the writing process" (before references) → Acknowledgments →
  References → Appendix (after references).
- **Reference style:** **ACM** — "References should follow the ACM standard" with the supplied
  `acmtrans.bst` + `jedm.cls`. Submissions page: for uncovered matters authors "are encouraged
  to consider APA style", but "some elements of APA style contradict JEDM's formatting
  requirements, so when in doubt, follow the JEDM guidelines."
- **Formatting / review statements:**
  - Final format must follow one of the two format packages: LaTeX (`jedm.cls`,
    `acmtrans.bst`) or MS Word (`jedm-docx.zip`).
  - Page geometry: letter paper, 2.75 cm left/right, 2.25 cm top/bottom; body Times Roman 12 pt;
    headings/title Helvetica.
  - Figures and tables: "for the review process, the figures should be **integrated into the
    text** rather than being inserted at the end of the document"; alt text required.
  - **Blinding is optional:** "You may submit an anonymized version of your manuscript. If you
    choose this possibility, the review process will be **double-blind**." Three anonymous
    referees. **Double spacing: not stated.**
  - Submission file must be **PDF**.
  - Conference-paper extensions: **1/3** new content + cover letter.
- **LaTeX class required:** no class is *required* (Word template is an accepted alternative);
  LaTeX submissions are expected to use the provided `jedm.cls`. `latex_class_required = null`
  (see note in the JSON).

---

## 3. Journal of Learning Analytics (JLA) — FALLBACK 2

- **URL read:** https://learning-analytics.info/index.php/JLA/guidelines (Author guidelines).
  Cross-checked: `/about/submissions`, `/about/editorialPolicies`, `/faq`, `/focusandscope`,
  and the journal layout template `https://solaresearch.org/wp-content/uploads/2018/05/jla-template.zip`
  (`sample.tex`).
- **Date retrieved:** 2026-11-01. **Reachable:** yes (all HTTP 200).
- **Numbers found (and a real internal conflict):**
  - Research papers, **Author guidelines page**: "should generally be **no longer than 8,000
    words** (**not including** the abstract, keywords, and reference list). **Text embedded in
    tables or figures will be included in this count.**" Longer papers considered case-by-case
    with justification.
  - Research papers, **/about/submissions**: 8,000 words **including** abstract, keywords,
    tables/figures, acknowledgements, reference list.
  - Research papers, **/about/editorialPolicies**: 8,000 words, **excluding** abstract, keywords,
    acknowledgements, references, but including table/figure text; references ≤ **2 pages**.
  - Research papers, **/faq**: "no longer than **9,000 words** ... includes the abstract, key
    words, tables/figures, acknowledgements, and reference list"; "up to **12,000 words** ...
    with a justification".
    → **Conflict is unresolved** (the site publishes 8,000 on three pages and 9,000/12,000 on
    the FAQ). The JSON records **8,000** (majority + the dedicated Author guidelines page) and
    flags the discrepancy. **Treat 9,000/12,000 as UNVERIFIED as the governing rule.**
  - Abstract: "**Abstracts shall not exceed 200 words**" (journal layout template `sample.tex`).
    The guidelines pages themselves state no abstract limit → the 200 comes from the template.
  - Other lengths: practical reports **3,000-5,000** (/about/submissions) vs "no longer than
    **6000**" (/guidelines); data and tools reports **4,000-6,000** (/about/submissions) vs
    **6,000** (/guidelines); book reviews **2,000**; commentary proposals **250**; commentaries
    **1,000**; conference-paper extensions need **25-30%** new contribution. Appendices do not
    count toward length; appendices over **2-3 pages** are posted as supplementary material.
- **Section structure:** title page with **only** title, abstract, keywords; then related
  literature, research objectives/question, methods, results, discussion; **"Notes for Practice"**
  bullet list is required for research papers (and "Notes for Research" for practical reports).
- **Reference style:** **APA 7** — "Make sure authors are using the **APA7** template"; references
  alphabetical by author, DOIs (or URLs) required; `apacite` used in the LaTeX template.
- **Formatting / review statements:**
  - "JLA conducts a **double-blind** review process"; no author identifying info on first page or
    in body; no acknowledgements; self-citations in the third person; scrub document properties.
  - Must follow the **Journal Layout Template** (Word or LaTeX); LaTeX submissions upload PDF +
    sources. **No explicit double-spacing statement** — formatting is delegated to the template.
  - Tables/figures placement is not prescribed beyond the template; table/figure **text counts**
    toward the word limit.
- **LaTeX class required:** none mandated; the supplied LaTeX template uses `JLA_article.cls`
  and a Word template is offered. `latex_class_required = null`.

---

## What stayed UNVERIFIED

| Venue | Item | Status |
|---|---|---|
| AERA Open | Live `journals.sagepub.com/author-instructions/AERO` page | **UNVERIFIED** — HTTP 403 Cloudflare; no archive snapshot. Numbers come from SAGE's own PDF of that page (2026-10-07). |
| JEDM | Manuscript word/page limit | **UNVERIFIED / not published** — no numeric limit anywhere in official guidance. |
| JEDM | Double-spacing requirement | **UNVERIFIED** — not stated. |
| JLA | Whether the governing research-paper cap is 8,000 or 9,000 (12,000 with justification) | **UNVERIFIED / conflicting** — journal's own pages disagree. |
| JLA | Abstract limit on the guidelines page itself | **Not stated there**; 200 words taken from the official layout template. |

## Practical consequence for the writing pipeline

- Safe body targets (excluding tables/figures/references where the venue says so):
  AERA Open **~8,000-10,000 (12,000 hard max)**; JLA **8,000 (safest reading)**; JEDM **no cap —
  aim for field-normal length**.
- Abstract caps: AERA Open **150**, JLA **200**, JEDM **300**.
- Reference style: AERA Open **APA 7**, JLA **APA 7**, JEDM **ACM** (not APA).
- None of the three requires a LaTeX class; all accept Word, so an APA-7 Word/LaTeX build is portable.
