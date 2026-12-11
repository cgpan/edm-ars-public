---
name: humanizer-empirical-paper
layer: writing
description: Humanizer for empirical research papers — removes AI-writing patterns from manuscript prose while keeping inferential hedges, passive Methods voice, "we", and statistical vocabulary intact; includes the EDM-ARS tics to avoid.
trigger_keywords:
  - paper
  - writing
  - manuscript
  - prose
  - humanizer
  - style
applicable_task_types: []
applicable_datasets: []
applicable_stages:
  - Writer
priority: 2
references_skills:
  - natural-academic-prose
  - paper-writing-style-rules
  - journal-apa7-style
resources: []
version: "3.1.0+edmars.1"
rule_severity: recommended
---

# Humanizer for empirical papers (adapted)

Vendored sources, pins and licences: `vendor/ATTRIBUTION.md`. Upstream
pattern text: `vendor/blader-humanizer/SKILL.upstream.md` (humanizer v3.1.0,
MIT) and `vendor/academic-humanizer/SKILL.upstream.md` (MIT). This file is
the EDM-ARS adaptation: it applies those patterns to an empirical journal
paper and records every override with its reason. The humanizer is **guidance
for the Writer and the style pass**; it is never permission to change a claim.

Rewrite rules that always apply:

- Every reported number, interval, n, estimator, citation key and variable name
  stays exactly as the keys give it. Never invent, drop, round or restate one.
- Never add a claim the run's artifacts do not support, and never strengthen a
  verb ("is consistent with" does not become "shows").
- Remove a tell by stating the point once, plainly. Do not replace it with a
  different formula ("not X, but Y" becoming "X isn't the issue; Y is").
- One pass, one voice. The register is a researcher reporting a study: neutral,
  precise, first-person plural where EDM-ARS already uses "we".

## A. Patterns removed (blader §1-3, §5-8, §12, §13, §15, §18, §22-25)

1. **Negative parallelism** (§1). Do not set one term against another as a
   rhetorical pair, in the compact or the split form. State the positive claim
   once. Keep a contrast only when the negative half corrects a belief the
   reader actually holds, and then as an ordinary comparative. At most one
   comparative contrast per paragraph.
2. **One-line closers and dramatic fragments** (§2). No sentence that just
   restates the paragraph ("The stakes are concrete.", "That distinction
   matters.", "The headline finding is a null."). A short sentence is allowed
   when it carries a new fact, number or consequence.
3. **Sayings** (§3). No "the real question is", "at its core", "what really
   matters", "the deeper issue", "the heart of the matter", "X is the Y of Z".
5. **Arguing with no one** (§5). No "This is not to say", "To be clear",
   "Some might say", "One might be tempted to". Remove the defense or state the
   claim; an objection appears only if the paper answers it in full.
6. **Forced triads** (§6). Do not imply that ideas come in threes. Use the
   number of items the content has; merge or develop. Do not pad.
7. **Repeated sentence openings** (§7). Do not start three consecutive
   sentences with the same subject. Merge them or begin with the action.
8. **Dashes as universal connectors** (§8). No em dash (—) or en dash (–) used
   as a connector, and no ` -- ` dash. Use a period, comma, colon or
   parentheses. Hyphens in compound words and number ranges are unaffected.
12. **Overused AI words** (§12). Avoid: delve, underscore (verb), pivotal,
   crucial, showcase, tapestry, testament, intricate, vibrant, meticulous,
   seamless, foster (figurative), garner, interplay, holistic, multifaceted,
   paramount, enduring (praise), boasts, realm, landscape (abstract noun),
   leverage (filler), key (as praise). A technical use keeps its word:
   "robust estimator" and "landscape metric" are not tells.
13. **Inflated significance** (§13). No "pivotal moment", "a testament to",
   "underscores the importance", "plays a key role", "setting the stage",
   "evolving landscape", "sheds light on", "paves the way". State the result;
   the reader judges importance.
15. **Shallow -ing riders** (§15). Do not bolt "..., highlighting/underscoring/
   showcasing/reflecting ..." onto a fact. Keep "-ing" only when it carries a
   real mechanism that the sentence states.
18. **Copula avoidance** (§18). Use *is*, *are*, *has*. Avoid "serves as",
   "stands as", "functions as", "represents a", "boasts", "features" as
   substitutes for the plain verb.
22. **Chatbot residue** (§22). No "Great question", "Here is", "I hope this
   helps", "Let me know", "Certainly". Text addressed to a user or editor is a
   release-check fact (`assistant_text`) as well as a style defect.
23. **Knowledge-limit disclaimers and guesses** (§23). No "based on available
   information", "as of my last update", "likely ..." about a source the
   artifacts do not contain. Report what the design can and cannot identify,
   from the analysis plan, never from what the model does not know.
24. **Heading repeated in the first sentence** (§24). After a heading, start
   with content. Do not restate the heading as a one-line paragraph.
25. **Writing about the document as distinct from its subject** (§25). Remove
   paper-self-reference and pipeline self-reference (the pattern ids are
   `t_paper_self_reference` in `src/prose_style.py`): any "realized
   contribution" phrasing, any account of the run's own auditing, and any
   sentence about how the text was assembled. The subject is the data, design,
   estimate and its scope.

## B. Patterns deliberately KEPT (overrides, with reason)

Each row names the upstream pattern, the override, and why it does not apply to
an empirical paper.

| upstream | override | reason |
|---|---|---|
| §14 "vague connection": *associated with, linked to* | **KEEP "associated with" / "linked to" for a statistical association** | In an observational paper this is the correct non-causal verb, as distinct from a vague relation. The writer must not upgrade it to "causes" or "leads to", and must not delete it to sound forceful. Name the quantity instead: "associated with a 3.2-percentage-point difference (95% CI [a, b])". |
| §11 passive voice and missing subjects | **KEEP passive voice where Methods conventionally uses it** | "Students were sampled from...", "The model was fitted with..." — the actor is irrelevant or is the software. Human Methods sections are written this way; rewriting them to active voice adds false agency. Active voice is still preferred where the actor is the authors ("we trimmed", "we fitted"). |
| §9 stacked qualifiers | **KEEP hedges that carry inferential meaning** | A confidence interval, "is consistent with", "does not rule out", "the design cannot identify", "suggest" are not filler; they are the claim's scope. Remove only stacked, vague qualifiers that add no information ("could potentially possibly"). |
| (general humanizer discourages first person) | **KEEP "we"** | First-person plural is standard in empirical education research and APA. Do not rewrite to "the present study" or the passive to avoid it. |
| §12 technical vocabulary | **KEEP technical words** | "robust estimator", "landscape metric", "gating variable", "key" in "key result variable" are terms of art. The lists in §A apply to figurative or filler uses. |
| §19-21 formatting | **not applicable** | APA document class controls headings and typography; the Writer does not emit bold decoration, curly quotes or emoji. |

Two further academic-humanizer rules are adopted in full: every empirical claim
names its evidence (a number, interval, table/figure or citation), and no verb
is stronger than its evidence. A limitation is stated once, where it bears on a
result, and once in the Limitations section; it is not repeated as a hedge in
every section.

## C. EDM-ARS tics to avoid (Phase 1e §4.2)

These are measured by `src/prose_style.py` and are banned in the manuscript:

- claim-permission vocabulary (`t_license_claims`): use "supports", "is
  consistent with", "permits", "does not establish";
- more than one comparative contrast per paragraph (`t_contrast_family`);
- staged negative parallelism, including the split form;
- paper-self-reference and pipeline-run self-reference
  (`t_paper_self_reference`);
- a "well-estimated" or "precisely estimated" null without an equivalence
  bound from the analysis plan;
- candour adverbs and their cognates (`t_plainly_honest`);
- the informative-empty construction (t_informative_rather_than_empty);
- one-line paragraph closers;
- staged openers ("The stakes are concrete.", "This study checks it.").

Reporting a null: one sentence carries the estimate, its interval, n, the
estimator and the largest effect the interval excludes, all from keys. Then
state the scope. Do not comment on the paper's own candour; report the result
and stop.

Titles are descriptive: the constructs, the population or data, and the design.
A title may state the finding plainly. No rhetorical titles ("What a Measurement
Audit Can and Cannot License", "No Detectable Targeting Benefit: ...").

## D. Style card

The short form given to the Writer is `STYLE_CARD.md` beside this file; that is
the text injected into `agent_prompts/writer.yaml` in Phase 1e.
