r"""Deterministic journal-format check for a compiled manuscript.

Requirement (2026-11-01): every Phase 1 paper is a full journal manuscript in
APA 7 style. Before this, nothing checked it. Six Phase 1 papers compiled with
\documentclass[sigconf]{acmart} and every gate, invariant and report called
them fine, because the only structural check in the system was the acmart one.

This module has no model, no network and no opinion about quality. It answers
one question -- "is this file a journal manuscript of the kind the venue
publishes?" -- as a list of named findings plus the numbers behind them, so a
run can record the answer and a reviewer can disagree with a specific line
rather than with "looks fine".

Every finding is ADVISORY. Nothing here blocks a release: a check is promoted
to blocking only after its false-positive rate has been measured, and this one
has not been.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from src.manuscript_linter import _extract_abstract, _strip_tex

ERROR = "error"
WARNING = "warning"
_JF_REL_TOK_RE = re.compile(r"[a-z0-9-]+(?:'s\b)?|[.,!?;:()]")

_JF_PREPS = frozenset({
    "of", "in", "on", "at", "by", "for", "with", "without", "from", "to", "into",
    "under", "across", "among", "within", "between", "through", "via", "as",
})
_JF_PP_OPEN_PREPS = frozenset({
    "of", "in", "on", "for", "with", "without", "across", "among", "within",
    "from", "under", "between", "by",
})
_JF_MODALS = frozenset({"can", "could", "may", "might", "will", "would", "should", "must"})
_JF_AUX_VERBS = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "do", "does", "did",
})
_JF_STOP_WORDS = (
    frozenset({"and", "or", "nor", "that", "which", "who", "whom", "whose", "where"})
    | _JF_PREPS
    | _JF_MODALS
    | _JF_AUX_VERBS
)
_JF_PURE_PRES_PL_VERBS = frozenset({
    "treat", "ignore", "analyze", "analyse", "conduct", "assume", "adopt", "employ", "omit",
    "combine", "rely", "apply", "perform", "examine", "cite", "exclude", "include", "retain",
    "stratify", "adjust", "standardize", "standardise", "rescale", "recode", "impute", "assess",
    "evaluate", "compare", "investigate", "explore", "collect", "gather", "administer", "define",
    "specify", "operationalize", "operationalise", "calibrate", "equate", "constrain", "allow",
    "permit", "require", "predict", "explain", "govern", "determine", "produce", "yield",
    "generate", "provide", "give", "indicate", "demonstrate", "confirm", "suggest", "imply",
    "reveal", "reflect", "capture", "represent", "describe", "observe", "discuss", "summarize",
    "summarise", "differ", "vary", "exceed", "proceed", "succeed", "embed", "imbed", "shred",
    "fail", "remain", "appear", "seem", "tend", "belong", "depend", "occur", "exist", "consist",
    "contain", "comprise", "involve", "entail", "extend", "build", "distort", "inflate",
    "attenuate", "violate", "undermine", "restrict", "improve", "weaken", "strengthen", "alter",
    "modify", "motivate", "justify", "obscure", "complicate", "preclude", "prevent", "hinder",
    "reduce", "understate", "overstate", "underestimate", "overestimate", "misstate",
    "misspecify", "converge", "diverge", "generalize", "generalise", "illustrate", "emphasize",
    "emphasise", "underscore", "establish", "verify", "validate", "substantiate", "corroborate",
    "contradict", "refute", "criticize", "criticise", "acknowledge", "recognize", "recognise",
    "characterize", "characterise", "classify", "categorize", "categorise", "quantify",
    "simulate", "transform", "normalize", "normalise", "dichotomize", "dichotomise",
    "disaggregate", "decompose", "differentiate", "accommodate", "incorporate", "integrate",
    "inform", "neglect", "overlook", "disregard", "exhibit", "display", "suffer", "conflate",
    "confound", "mediate", "outperform", "underperform", "handle", "manage", "discard",
    "remove", "delete", "depart", "arise", "emerge", "persist", "operate", "function", "behave",
    "downplay", "mischaracterize", "mischaracterise", "sidestep", "eschew", "forgo", "forego",
    "dismiss", "minimize", "minimise", "maximize", "maximise", "prioritize", "prioritise",
    "prefer", "choose", "argue", "contend", "assert", "posit", "propose", "hypothesize",
    "hypothesise", "postulate", "believe", "consider", "deem", "render", "prove",
})
_JF_3SG_ONLY_VERBS = frozenset({
    "is", "has", "does", "goes", "uses", "treats", "ignores", "analyzes", "conducts", "assumes",
    "adopts", "employs", "lacks", "omits", "combines", "relies", "applies", "performs",
    "examines", "cites", "excludes", "includes", "retains", "selects", "stratifies", "adjusts",
    "accounts", "corrects", "standardizes", "standardises", "rescales", "recodes", "imputes",
    "assesses", "evaluates", "compares", "investigates", "explores", "addresses", "collects",
    "gathers", "administers", "defines", "specifies", "operationalizes", "operationalises",
    "calibrates", "equates", "constrains", "fixes", "frees", "allows", "permits", "requires",
    "predicts", "explains", "governs", "determines", "produces", "yields", "generates",
    "provides", "gives", "indicates", "demonstrates", "confirms", "suggests", "implies",
    "reveals", "reflects", "captures", "represents", "describes", "observes", "discusses",
    "summarizes", "summarises", "differs", "varies", "exceeds", "proceeds", "succeeds",
    "embeds", "imbeds", "shreds", "fails", "remains", "appears", "seems", "tends", "belongs",
    "depends", "occurs", "exists", "consists", "contains", "comprises", "involves", "entails",
    "extends", "builds", "distorts", "inflates", "attenuates", "violates", "undermines",
    "restricts", "improves", "weakens", "strengthens", "alters", "modifies", "motivates",
    "justifies", "obscures", "complicates", "precludes", "prevents", "hinders", "reduces",
    "understates", "overstates", "underestimates", "overestimates", "misstates", "misspecifies",
    "converges", "diverges", "generalizes", "generalises", "illustrates", "emphasizes",
    "emphasises", "underscores", "establishes", "verifies", "validates", "substantiates",
    "corroborates", "contradicts", "refutes", "criticizes", "criticises", "acknowledges",
    "recognizes", "recognises", "characterizes", "characterises", "classifies", "categorizes",
    "categorises", "quantifies", "simulates", "transforms", "normalizes", "normalises",
    "dichotomizes", "dichotomises", "disaggregates", "decomposes", "differentiates",
    "accommodates", "incorporates", "integrates", "informs", "neglects", "overlooks",
    "disregards", "exhibits", "displays", "manifests", "suffers", "conflates", "confounds",
    "mediates", "moderates", "outperforms", "underperforms", "handles", "manages", "discards",
    "removes", "deletes", "departs", "arises", "emerges", "persists", "operates", "functions",
    "behaves", "downplays", "mischaracterizes", "mischaracterises", "sidesteps", "eschews",
    "forgoes", "foregoes", "dismisses", "minimizes", "minimises", "maximizes", "maximises",
    "prioritizes", "prioritises", "prefers", "chooses", "argues", "contends", "asserts",
    "posits", "proposes", "hypothesizes", "hypothesises", "postulates", "believes", "considers",
    "deems", "renders", "proves",
})
_JF_SUBJ_PL_NOUNS = frozenset({
    "authors", "researchers", "investigators", "analysts", "scholars", "colleagues",
    "studies", "analyses", "papers", "articles", "reports", "investigations", "reviews", "surveys", "evaluations",
    "models", "applications", "specifications", "approaches", "frameworks", "designs", "estimators", "procedures",
    "strategies", "methods", "methodologies", "treatments", "practices",
    "students", "respondents", "participants", "individuals", "examinees", "adolescents", "children", "learners", "people", "men", "women", "boys", "girls",
    "observations", "units", "cases", "records", "rows", "pupils", "schools", "classrooms", "classes", "teachers", "principals", "parents",
    "items", "indicators", "questions", "tasks", "variables", "measures", "scales", "subscales", "scores", "values", "weights", "strata", "zones", "replicates",
    "groups", "subgroups", "cohorts", "waves", "cycles", "grades", "countries", "states", "districts", "regions", "sectors", "systems",
    "samples", "subsamples", "populations", "data", "datasets", "databases", "files", "tables", "figures",
    "parameters", "loadings", "thresholds", "intercepts", "slopes", "variances", "residuals", "errors", "clusters", "effects", "factors",
    "dimensions", "domains", "constructs", "traits", "covariates", "predictors", "outcomes", "controls", "benchmarks", "indices", "statistics", "results", "findings",
    "estimates", "responses", "instruments", "assessments", "tests", "examinations", "inventories", "booklets", "forms", "modules", "administrations", "editions", "extracts",
    "teams", "psychometricians", "statisticians", "economists", "sociologists", "psychologists", "educators", "practitioners", "reviewers",
    "characteristics", "contexts", "settings", "conditions", "differences", "comparisons", "equations", "regressions", "simulations",
    "criteria", "phenomena", "curricula", "matrices", "hypotheses",
})
_JF_PL_ONLY_NOUNS = frozenset({
    "authors", "researchers", "investigators", "analysts", "scholars", "colleagues",
    "papers", "articles", "investigations", "evaluations", "applications", "specifications", "frameworks", "estimators", "procedures",
    "strategies", "methods", "methodologies", "treatments",
    "students", "respondents", "participants", "individuals", "examinees", "adolescents", "children", "learners", "people", "men", "women", "boys", "girls",
    "observations", "units", "rows", "pupils", "schools", "classrooms", "classes", "teachers", "principals", "parents",
    "items", "indicators", "variables", "subscales", "strata", "zones", "replicates",
    "subgroups", "cohorts", "countries", "districts", "regions", "sectors", "systems",
    "subsamples", "populations", "data", "datasets", "databases",
    "parameters", "loadings", "thresholds", "intercepts", "slopes", "variances", "residuals",
    "dimensions", "domains", "constructs", "traits", "covariates", "predictors", "outcomes", "benchmarks", "indices", "statistics", "findings",
    "responses", "instruments", "assessments", "examinations", "inventories", "booklets", "modules", "administrations", "editions", "extracts",
    "teams", "psychometricians", "statisticians", "economists", "sociologists", "psychologists", "educators", "practitioners", "reviewers",
    "characteristics", "contexts", "settings", "differences", "comparisons", "equations", "regressions", "simulations",
    "criteria", "phenomena", "curricula", "matrices", "hypotheses",
})
_JF_IRREG_PL_NOUNS = frozenset({
    "data", "children", "people", "men", "women", "boys", "girls", "criteria", "strata",
    "indices", "analyses", "matrices", "hypotheses", "phenomena", "curricula",
})
_JF_PREN_ED_ADJ_BASE = frozenset({
    "pooled", "weighted", "unweighted", "nested", "clustered", "unclustered", "standardized",
    "published", "existing", "observed", "imputed", "graded", "polytomous", "dichotomous",
    "fixed", "combined", "stratified", "sampled", "selected", "applied", "shared", "biased",
    "adjusted", "centered", "rescaled", "aggregated", "disaggregated", "recoded", "dichotomized",
    "modeled", "modelled", "estimated", "reported", "calculated", "computed", "derived", "simulated",
})
_JF_PL_V_HOMOGRAPHS = frozenset({
    "reports", "models", "analyses", "studies", "surveys", "reviews", "designs", "practices",
    "measures", "scales", "scores", "values", "weights", "samples", "clusters", "controls",
    "results", "estimates", "fits", "factors", "groups", "effects", "tests", "forms",
    "questions", "conditions", "approaches", "grades", "waves", "cycles", "cases", "records",
    "files", "tables", "figures", "errors", "tasks", "documents", "notes", "covers", "targets",
    "links", "shapes", "guides", "drives", "influences", "states", "fields", "indexes",
    "anchors", "spans", "ranges", "holds", "stays", "stands", "lies", "falls", "rises",
    "draws", "bases", "needs", "demands", "limits", "supports", "concerns", "frames",
    "tempers", "helps", "warrants", "increases", "decreases", "correlates", "loads",
    "replicates", "challenges", "critiques", "separates", "approximates", "aggregates",
    "partitions", "highlights", "biases", "changes", "shifts", "masks", "pools", "runs",
    "views", "drops", "centers", "centres", "contrasts", "focuses", "offers", "shows",
    "regards", "follows", "affects",
})
_JF_BASE_V_NOUN_HOMOGRAPHS = frozenset({
    "use", "lack", "pool", "run", "view", "regard", "fit", "model", "estimate", "report",
    "drop", "select", "sample", "weight", "cluster", "control", "account", "center", "centre",
    "aggregate", "measure", "test", "contrast", "study", "address", "focus", "target", "cover",
    "span", "field", "index", "score", "scale", "link", "anchor", "fix", "free", "demand",
    "influence", "shape", "drive", "offer", "show", "document", "note", "state", "review",
    "range", "pass", "hold", "stay", "stand", "lie", "fall", "rise", "rest", "draw", "base",
    "limit", "support", "concern", "frame", "temper", "help", "warrant", "increase", "decrease",
    "correlate", "load", "replicate", "challenge", "critique", "separate", "approximate",
    "partition", "highlight", "bias", "change", "shift", "mask", "guide", "correct", "affect",
    "moderate", "manifest",
})
_JF_INNER_PRES_PL_V_WORDS = frozenset({"are", "have", "do"}) | _JF_PURE_PRES_PL_VERBS | _JF_BASE_V_NOUN_HOMOGRAPHS
_JF_PERS_PRON = frozenset({"i", "you", "he", "she", "it", "we", "they"})
_JF_PL_ONLY_DET = frozenset({
    "these", "those", "both", "many", "several", "few", "various", "numerous",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
})
_JF_PL_QUANT_PRON = frozenset({"both", "all", "most", "many", "several", "some", "few", "others"})
_JF_AMBIG_DET = frozenset({
    "the", "their", "its", "his", "her", "such", "most", "some", "all",
    "prior", "previous", "earlier", "published", "past", "existing", "other",
})
_JF_SING_ONLY_DET = frozenset({"this", "that", "a", "an", "each", "every", "one", "another"})
_JF_SING_DET = (_JF_AMBIG_DET - frozenset({"most", "some", "all"})) | _JF_SING_ONLY_DET
_JF_ALL_DET = _JF_PL_ONLY_DET | _JF_AMBIG_DET | _JF_SING_ONLY_DET
_JF_STRICT_DET_FORBID_IN_NP = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "its",
    "our", "their", "each", "every", "either", "neither", "no", "any",
})
_JF_OBJ_OPEN_DET = _JF_ALL_DET | _JF_STRICT_DET_FORBID_IN_NP
_JF_NON_PL_S_WORDS = frozenset({
    "is", "was", "has", "does", "goes", "as", "its", "his", "ours", "yours", "hers", "theirs",
    "yes", "this", "thus", "whereas", "unless", "besides", "towards", "upwards", "downwards",
    "backwards", "forwards", "afterwards", "inwards", "outwards", "always", "sometimes",
    "perhaps", "nowadays", "overseas", "bias", "alias", "atlas", "canvas", "gas", "lens",
    "chaos", "cosmos", "ethos", "pathos", "news", "series", "species", "means", "mathematics",
    "psychometrics", "econometrics", "physics", "ethics", "civics", "linguistics",
})
_JF_MOD_ALLOWED_S_WORDS = frozenset({
    "its", "us", "previous", "census", "class", "analysis", "status", "focus", "process",
    "bias", "series", "species", "means", "news", "lens", "mathematics", "psychometrics",
    "econometrics", "physics", "ethics", "civics", "linguistics", "fixed-effects",
    "random-effects", "mixed-effects", "least-squares", "time-series", "cross-species",
})
_JF_LY_ADJ = frozenset({
    "early", "daily", "weekly", "monthly", "yearly", "family", "scholarly", "timely", "orderly",
    "likely", "unlikely", "costly", "friendly", "lively", "lonely", "lovely", "elderly", "bodily", "worldly",
})
_JF_MOD_ADV_FORBID = frozenset({
    "often", "always", "sometimes", "seldom", "also", "still", "never", "not", "only", "solely",
    "exclusively", "merely", "just", "even", "here", "there", "then", "thus", "therefore", "hence",
})
_JF_SING_SUBJ_NOUNS = frozenset({
    "study", "paper", "article", "investigation", "evaluation", "analysis", "literature", "work",
    "research", "survey", "review", "report", "model", "sample", "scale", "subscale", "design",
    "questionnaire", "instrument", "assessment", "inventory", "test", "examination", "booklet",
    "form", "module", "item", "indicator", "measure", "index", "score", "variable", "construct",
    "factor", "trait", "dimension", "domain", "estimator", "procedure", "method", "methodology",
    "approach", "strategy", "specification", "framework", "equation", "regression", "simulation",
    "dataset", "database", "extract", "cohort", "panel", "codebook", "manual", "guide", "project", "program",
})
_JF_AGENTIVE_3SG_HEADS = frozenset({
    "litcite", "it", "he", "she", "each", "one", "either", "neither",
    "study", "paper", "article", "investigation", "evaluation", "analysis", "literature",
    "work", "research", "survey", "review", "report", "model", "estimator", "specification",
    "procedure", "method", "methodology", "approach", "strategy", "framework", "design",
    "application", "simulation", "regression", "author", "researcher", "investigator",
    "analyst", "scholar", "team",
})
_JF_NON_PAST_ED = frozenset({
    "exceed", "proceed", "succeed", "breed", "bleed", "speed", "embed", "imbed", "shred",
    "unweighted", "unclustered", "unadjusted", "unbiased", "unstandardized", "unstandardised",
    "uncentered", "uncentred", "uncalibrated", "unobserved", "unmeasured", "unmodeled",
    "unmodelled", "unreported", "uncorrected", "unstratified", "unconstrained", "uncorrelated",
    "unconditional", "unbalanced", "unmatched", "unscaled",
})
_JF_PAST_IRREG = frozenset({
    "ran", "found", "took", "made", "gave", "held", "built", "kept", "left", "met", "led",
    "saw", "wrote", "spoke", "chose", "drew", "grew", "knew", "rose", "fell", "began",
    "came", "went", "did", "had", "was", "were", "sought", "brought", "told", "stood",
    "understood", "underwent", "overcame", "became", "arose", "drove", "said",
})
_JF_PREN_PL_V = frozenset({
    "use", "treat", "ignore", "analyze", "analyse", "conduct", "assume", "adopt", "employ",
    "lack", "omit", "pool", "combine", "rely", "apply", "perform", "run", "view", "regard",
    "examine", "cite", "are", "have", "do", "can", "may", "will",
})
_JF_PREN_3SG_V = frozenset({
    "uses", "treats", "ignores", "analyzes", "analyses", "conducts", "assumes", "adopts",
    "employs", "fits", "models", "estimates", "lacks", "omits", "pools", "combines", "relies",
    "applies", "performs", "runs", "reports", "views", "regards", "examines", "cites",
    "is", "has", "does", "can", "may", "will",
})
_JF_PP_ADJ_AFTER_HOM = frozenset({
    "weighted", "unweighted", "biased", "unbiased", "adjusted", "unadjusted", "standardized",
    "standardised", "centered", "centred", "rescaled", "imputed", "recoded", "dichotomized",
})


def _jf_is_pren_ed_adj(w: str) -> bool:
    return w in _JF_PREN_ED_ADJ_BASE or (len(w) >= 7 and w.startswith("un") and w.endswith("ed") and w.isalpha())


def _jf_is_sing_subj_noun(w: str) -> bool:
    return w in _JF_SING_SUBJ_NOUNS or w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence"))


def _jf_is_reg_pl_noun(w: str) -> bool:
    if w.endswith(("'s", "-effects", "-squares", "-series", "-species", "-means", "-metrics")):
        return False
    if w in _JF_SUBJ_PL_NOUNS:
        return True
    if (
        w in _JF_STOP_WORDS
        or w in _JF_STRICT_DET_FORBID_IN_NP
        or w in _JF_PURE_PRES_PL_VERBS
        or w in _JF_3SG_ONLY_VERBS
        or w in _JF_NON_PL_S_WORDS
        or w.endswith(("ss", "us", "is"))
    ):
        return False
    return len(w) >= 3 and w[-1] == "s" and w[-3:-1].isalpha()


def _jf_is_past_adv(w: str) -> bool:
    if w in ("not", "never", "also", "still", "often", "always", "sometimes", "seldom"):
        return True
    return len(w) >= 3 and w.endswith("ly") and w.isalpha() and w not in _JF_LY_ADJ


def _jf_is_past_v(w: str) -> bool:
    if w in _JF_PAST_IRREG or w in ("used", "tied"):
        return True
    return len(w) >= 5 and w.endswith("ed") and w.isalpha() and w not in _JF_NON_PAST_ED


def _jf_is_mod_base(toks: list[tuple[str, int, int]], idx: int) -> bool:
    w = toks[idx][0]
    if w.endswith("'s"):
        return True
    if idx == 1 and w == "the" and toks[0][0] in ("all", "both"):
        return True
    if (
        w in _JF_STOP_WORDS
        or w in _JF_STRICT_DET_FORBID_IN_NP
        or w in _JF_PURE_PRES_PL_VERBS
        or w in _JF_3SG_ONLY_VERBS
        or w in _JF_MOD_ADV_FORBID
        or (len(w) >= 3 and w.endswith("ly") and w.isalpha() and w not in _JF_LY_ADJ)
        or w in _JF_PERS_PRON
        or w in _JF_PL_ONLY_DET
        or w in ("author", "researcher", "investigator", "analyst", "scholar")
    ):
        return False
    nw = toks[idx + 1][0] if idx + 1 < len(toks) else ""
    nnw = toks[idx + 2][0] if idx + 2 < len(toks) else ""
    if w in ("both", "all", "most", "many", "several", "some", "few") and nw in _JF_BASE_V_NOUN_HOMOGRAPHS:
        return False
    if w in ("study", "paper", "article", "investigation", "evaluation", "analysis", "literature", "work", "research") and (
        nw in _JF_PL_V_HOMOGRAPHS or (nw.endswith("s") and not nw.endswith("'s") and nw not in _JF_PL_ONLY_NOUNS and (
            _jf_is_pren_ed_adj(nnw) or nnw in _JF_OBJ_OPEN_DET or nnw in _JF_BASE_V_NOUN_HOMOGRAPHS or _jf_is_sing_subj_noun(nnw)
        ))
    ):
        return False
    if w == "data" and (
        (nw in _JF_BASE_V_NOUN_HOMOGRAPHS or (nw.endswith("s") and nw[:-1] in _JF_BASE_V_NOUN_HOMOGRAPHS))
        and _jf_is_pren_ed_adj(nnw)
    ):
        return False
    if len(w) >= 2 and w[-1] == "s" and w[-2].isalpha():
        if (
            w not in _JF_MOD_ALLOWED_S_WORDS
            and not w.endswith(("ss", "us", "is", "-effects", "-squares", "-series", "-means", "-metrics"))
        ):
            return False
    return True


def _jf_is_mod_guarded(toks: list[tuple[str, int, int]], idx: int) -> bool:
    if not _jf_is_mod_base(toks, idx):
        return False
    w = toks[idx][0]
    if _jf_is_sing_subj_noun(w) and idx + 2 < len(toks):
        nw = toks[idx + 1][0]
        nnw = toks[idx + 2][0]
        if nw.endswith("s") and not nw.endswith("'s") and nw not in _JF_PL_ONLY_NOUNS and (
            _jf_is_pren_ed_adj(nnw)
            or nnw in _JF_OBJ_OPEN_DET
            or nnw in _JF_BASE_V_NOUN_HOMOGRAPHS
            or _jf_is_sing_subj_noun(nnw)
        ):
            return False
    return True


def _jf_is_sing_head(toks: list[tuple[str, int, int]], idx: int) -> bool:
    w = toks[idx][0]
    if (
        w.endswith("'s")
        or w in _JF_PERS_PRON
        or w in _JF_STRICT_DET_FORBID_IN_NP
        or w in _JF_PL_ONLY_DET
        or w in _JF_PL_QUANT_PRON
        or w in _JF_SUBJ_PL_NOUNS
        or w in _JF_PURE_PRES_PL_VERBS
        or w in _JF_3SG_ONLY_VERBS
        or w in _JF_STOP_WORDS
    ):
        return False
    nw = toks[idx + 1][0] if idx + 1 < len(toks) else ""
    if w in _JF_BASE_V_NOUN_HOMOGRAPHS and _jf_is_pren_ed_adj(nw):
        return False
    if w in ("report", "model", "estimate", "fit", "use"):
        return True
    if len(w) >= 2 and w[-1] == "s" and w[-2].isalpha():
        return w.endswith(("ss", "us", "is")) and w not in ("this", "thus", "whereas", "unless")
    return True


def _jf_is_pp_head(toks: list[tuple[str, int, int]], idx: int) -> bool:
    w = toks[idx][0]
    if w == "litcite":
        return True
    if (
        w.endswith("'s")
        or w in _JF_STOP_WORDS
        or w in _JF_STRICT_DET_FORBID_IN_NP
        or w in _JF_PURE_PRES_PL_VERBS
        or w in _JF_3SG_ONLY_VERBS
        or w in ("we", "our", "here")
    ):
        return False
    nw = toks[idx + 1][0] if idx + 1 < len(toks) else ""
    if w in _JF_BASE_V_NOUN_HOMOGRAPHS and _jf_is_pren_ed_adj(nw):
        return False
    if w in _JF_PL_V_HOMOGRAPHS and nw in _JF_PP_ADJ_AFTER_HOM:
        return False
    return True


def _jf_is_pp_mod(toks: list[tuple[str, int, int]], idx: int) -> bool:
    w = toks[idx][0]
    if w.endswith("'s"):
        return True
    if w in ("the", "a", "an", "this", "these", "those", "their", "its", "his", "her"):
        return idx > 0 and toks[idx - 1][0] in _JF_PP_OPEN_PREPS
    if w in _JF_IRREG_PL_NOUNS:
        return False
    if len(w) >= 2 and w[-1] == "s" and w[-2].isalpha():
        if (
            w not in _JF_NON_PL_S_WORDS
            and w not in _JF_MOD_ALLOWED_S_WORDS
            and not w.endswith(("ss", "us", "is", "-effects", "-squares", "-series", "-means", "-metrics"))
        ):
            return False
    return _jf_is_pp_head(toks, idx)


def _jf_pp_ends(toks: list[tuple[str, int, int]], start: int) -> list[int]:
    ends = [start]
    n = len(toks)
    first_pp_ends: list[int] = []
    if start < n and toks[start][0] in _JF_PP_OPEN_PREPS:
        j = start + 1
        if j < n and toks[j][0] in ("that", "the", "a", "an", "this", "these", "those", "their", "its", "his", "her"):
            j += 1
        for mcnt in range(4):
            h_idx = j + mcnt
            if h_idx >= n:
                break
            if mcnt > 0 and not _jf_is_pp_mod(toks, h_idx - 1):
                break
            if _jf_is_pp_head(toks, h_idx):
                first_pp_ends.append(h_idx + 1)
    ends.extend(first_pp_ends)
    for p1 in first_pp_ends:
        if p1 < n and toks[p1][0] in _JF_PP_OPEN_PREPS:
            j2 = p1 + 1
            if j2 < n and toks[j2][0] in ("that", "the", "a", "an", "this", "these", "those", "their", "its", "his", "her"):
                j2 += 1
            for mcnt2 in range(4):
                h2 = j2 + mcnt2
                if h2 >= n:
                    break
                if mcnt2 > 0 and not _jf_is_pp_mod(toks, h2 - 1):
                    break
                if _jf_is_pp_head(toks, h2):
                    ends.append(h2 + 1)
    return list(dict.fromkeys(ends))


def _jf_subj_np_ends(toks: list[tuple[str, int, int]], kind: str) -> list[int]:
    n = len(toks)
    if n == 0:
        return []
    w0 = toks[0][0]
    core_ends: list[int] = []
    direct_ends: list[int] = []

    if w0 == "litcite":
        if n >= 3 and toks[1][0] == "and" and toks[2][0] in ("colleagues", "coauthors", "co-authors", "associates", "collaborators", "litcite"):
            if kind in ("obj_past", "loc_past", "obj_pl", "loc_pl"):
                direct_ends.append(3)
        elif n < 2 or toks[1][0] != "and":
            if kind in ("obj_past", "loc_past"):
                direct_ends.append(1)
            elif kind == "inner_3sg":
                core_ends.append(1)
            elif kind in ("obj_pl", "loc_pl"):
                k = 1
                while k < n and _jf_is_past_adv(toks[k][0]):
                    k += 1
                if k < n and toks[k][0] in _JF_INNER_PRES_PL_V_WORDS:
                    direct_ends.append(1)
        out = list(direct_ends)
        for ce in core_ends:
            out.extend(_jf_pp_ends(toks, ce))
        return list(dict.fromkeys(out))

    if w0 in ("they", "we") or w0 in _JF_PL_QUANT_PRON:
        if kind in ("obj_past", "loc_past"):
            direct_ends.append(1)
        elif kind in ("obj_pl", "loc_pl"):
            core_ends.append(1)
    if w0 in ("it", "he", "she"):
        if kind in ("obj_past", "loc_past", "inner_3sg"):
            direct_ends.append(1)
    if w0 in ("each", "one", "either", "neither"):
        if kind in ("obj_past", "loc_past", "inner_3sg"):
            core_ends.append(1)
    if w0 in ("literature", "research", "work"):
        if kind in ("obj_past", "loc_past", "inner_3sg"):
            core_ends.append(1)

    if w0 in _JF_PL_ONLY_DET:
        if kind in ("obj_past", "loc_past", "obj_pl", "loc_pl"):
            for mcnt in range(3):
                h = 1 + mcnt
                if h >= n:
                    break
                if mcnt > 0 and not _jf_is_mod_base(toks, h - 1):
                    break
                if _jf_is_reg_pl_noun(toks[h][0]):
                    core_ends.append(h + 1)
    elif w0 in _JF_AMBIG_DET or w0.endswith("'s"):
        for mcnt in range(3):
            h = 1 + mcnt
            if h >= n:
                break
            if mcnt > 0 and not _jf_is_mod_guarded(toks, h - 1):
                break
            hw = toks[h][0]
            if kind in ("obj_pl", "loc_pl"):
                if _jf_is_reg_pl_noun(hw):
                    core_ends.append(h + 1)
            elif kind == "inner_3sg":
                if w0 not in ("most", "some", "all") and _jf_is_sing_head(toks, h):
                    core_ends.append(h + 1)
            else:
                if _jf_is_reg_pl_noun(hw) or _jf_is_sing_head(toks, h):
                    core_ends.append(h + 1)
    elif w0 in _JF_SING_ONLY_DET:
        if kind in ("obj_past", "loc_past", "inner_3sg"):
            for mcnt in range(3):
                h = 1 + mcnt
                if h >= n:
                    break
                if mcnt > 0 and not _jf_is_mod_guarded(toks, h - 1):
                    break
                if _jf_is_sing_head(toks, h):
                    core_ends.append(h + 1)
    elif w0 not in _JF_PERS_PRON and w0 not in _JF_PL_QUANT_PRON:
        for mcnt in range(3):
            h = mcnt
            if h >= n:
                break
            if mcnt > 0 and not _jf_is_mod_guarded(toks, h - 1):
                break
            hw = toks[h][0]
            if kind == "obj_past":
                if mcnt == 0:
                    if hw in _JF_SUBJ_PL_NOUNS and hw not in _JF_PL_V_HOMOGRAPHS:
                        core_ends.append(1)
                else:
                    if _jf_is_reg_pl_noun(hw):
                        core_ends.append(h + 1)
            elif kind == "obj_pl":
                if mcnt == 0:
                    if hw in _JF_SUBJ_PL_NOUNS and hw not in _JF_PL_V_HOMOGRAPHS:
                        core_ends.append(1)
                else:
                    if _jf_is_reg_pl_noun(hw):
                        core_ends.append(h + 1)
            elif kind == "loc_pl":
                if _jf_is_reg_pl_noun(hw):
                    core_ends.append(h + 1)
            elif kind == "loc_past":
                if _jf_is_reg_pl_noun(hw) or _jf_is_sing_head(toks, h):
                    core_ends.append(h + 1)
            elif kind == "inner_3sg":
                if not _jf_is_reg_pl_noun(hw) and _jf_is_sing_head(toks, h):
                    if not (mcnt >= 1 and w0 in _JF_IRREG_PL_NOUNS):
                        core_ends.append(h + 1)

    out = list(direct_ends)
    for ce in core_ends:
        out.extend(_jf_pp_ends(toks, ce))
    return list(dict.fromkeys(out))


def _jf_match_past_v_at(toks: list[tuple[str, int, int]], start: int, check_pren_guard: bool = False) -> int:
    n = len(toks)
    k = start
    while k < n and _jf_is_past_adv(toks[k][0]):
        k += 1
    if k >= n or not _jf_is_past_v(toks[k][0]):
        return -1
    vw = toks[k][0]
    if check_pren_guard and vw not in _JF_PAST_IRREG and _jf_is_pren_ed_adj(vw):
        for mod_cnt in (0, 1):
            nh = k + 1 + mod_cnt
            vi = nh + 1
            if vi >= n:
                continue
            if mod_cnt == 1:
                mw = toks[k + 1][0]
                if mw in _JF_STRICT_DET_FORBID_IN_NP or mw in ("one", "another") or not _jf_is_mod_guarded(toks, k + 1):
                    continue
            nhw = toks[nh][0]
            vw2 = toks[vi][0]
            vw3 = toks[vi + 1][0] if vi + 1 < n else ""
            if _jf_is_reg_pl_noun(nhw):
                if vw2 in _JF_PREN_PL_V or (vw2 in ("fit", "model", "estimate", "report") and vw3 not in ("and", "or", "nor")):
                    return -1
            if nhw in ("research", "work", "literature", "analysis", "study", "model", "paper", "survey") and vw2 in _JF_PREN_3SG_V:
                return -1
    return toks[k][2]


def _jf_match_pres_pl_v_at(toks: list[tuple[str, int, int]], start: int) -> int:
    n = len(toks)
    k = start
    while k < n and _jf_is_past_adv(toks[k][0]):
        k += 1
    if k >= n:
        return -1
    vw = toks[k][0]
    nw = toks[k + 1][0] if k + 1 < n else ""
    if vw in _JF_INNER_PRES_PL_V_WORDS:
        if vw in _JF_BASE_V_NOUN_HOMOGRAPHS and (
            nw in _JF_3SG_ONLY_VERBS or (_jf_is_past_v(nw) and not _jf_is_pren_ed_adj(nw))
        ):
            return -1
        return toks[k][2]
    if vw in _JF_MODALS:
        m = k + 1
        while m < n and _jf_is_past_adv(toks[m][0]):
            m += 1
        if m < n and (toks[m][0] == "be" or toks[m][0] in _JF_INNER_PRES_PL_V_WORDS):
            return toks[k][2]
    return -1


def _jf_match_pres_3sg_v_at(toks: list[tuple[str, int, int]], start: int) -> int:
    n = len(toks)
    k = start
    while k < n and _jf_is_past_adv(toks[k][0]):
        k += 1
    if k >= n:
        return -1
    vw = toks[k][0]
    nw = toks[k + 1][0] if k + 1 < len(toks) else ""
    if vw in ("is", "has", "does"):
        return toks[k][2]
    if (
        len(vw) >= 3
        and vw[-1] == "s"
        and vw[:-1].isalpha()
        and not vw.endswith(("ss", "us", "is"))
        and vw not in _JF_PL_ONLY_NOUNS
        and vw not in _JF_NON_PL_S_WORDS
        and vw not in ("across",)
        and nw not in _JF_MODALS
        and nw not in ("are", "were", "have", "do")
    ):
        return toks[k][2]
    return -1


def _jf_open_3sg_ok(toks: list[tuple[str, int, int]]) -> bool:
    if not toks:
        return False
    w0 = toks[0][0]
    if w0.endswith("'s") or w0 in _JF_SING_DET or w0 in ("it", "he", "she", "litcite", "literature", "research", "work"):
        return True
    if (
        w0 in _JF_STOP_WORDS
        or w0 in _JF_MOD_ADV_FORBID
        or (len(w0) >= 3 and w0.endswith("ly") and w0.isalpha() and w0 not in _JF_LY_ADJ)
        or w0 in _JF_PL_ONLY_DET
        or w0 in _JF_PL_QUANT_PRON
        or w0 in _JF_PERS_PRON
        or w0 in _JF_PURE_PRES_PL_VERBS
        or w0 in _JF_3SG_ONLY_VERBS
        or w0 in _JF_PL_ONLY_NOUNS
        or w0 in _JF_PL_V_HOMOGRAPHS
        or _jf_is_reg_pl_noun(w0)
    ):
        return False
    if w0 in _JF_BASE_V_NOUN_HOMOGRAPHS:
        return len(toks) >= 2 and _jf_is_sing_head(toks, 1) and not _jf_is_reg_pl_noun(toks[1][0])
    return True


def _classify_jf_rel_clause(after_rel: str, is_loc_rel: bool, rel_kw_lc: str) -> tuple[str, int]:
    toks: list[tuple[str, int, int]] = []
    for m in _JF_REL_TOK_RE.finditer(after_rel):
        t = m.group(0)
        if len(t) == 1 and t in ".,!?;:()":
            break
        toks.append((t.lower(), m.start(), m.end()))
        if len(toks) >= 24:
            break
    if not toks:
        return ("none", -1)

    if rel_kw_lc == "who":
        pe = _jf_match_past_v_at(toks, 0, check_pren_guard=False)
        if pe >= 0:
            return ("past", pe)
    else:
        # 1. Past-tense relative clause check
        pe_lead = _jf_match_past_v_at(toks, 0, check_pren_guard=True)
        if pe_lead >= 0:
            return ("past", pe_lead)
        past_kind = "loc_past" if is_loc_rel else "obj_past"
        for np_end in _jf_subj_np_ends(toks, past_kind):
            pe_np = _jf_match_past_v_at(toks, np_end, check_pren_guard=False)
            if pe_np >= 0:
                return ("past", pe_np)

        # 2. Inner plural present-tense check
        pl_kind = "loc_pl" if is_loc_rel else "obj_pl"
        for np_end in _jf_subj_np_ends(toks, pl_kind):
            ve_pl = _jf_match_pres_pl_v_at(toks, np_end)
            if ve_pl >= 0:
                return ("inner_pl", ve_pl)

        # 3. Inner 3sg present-tense check
        if is_loc_rel or _jf_open_3sg_ok(toks):
            for np_end in _jf_subj_np_ends(toks, "inner_3sg"):
                ve_3sg = _jf_match_pres_3sg_v_at(toks, np_end)
                if ve_3sg >= 0:
                    if not is_loc_rel and toks[0][0] in _JF_BASE_V_NOUN_HOMOGRAPHS:
                        if np_end > 2 or toks[0][0] in ("show", "note"):
                            continue
                        vk = np_end
                        while vk < len(toks) and _jf_is_past_adv(toks[vk][0]):
                            vk += 1
                        if vk >= len(toks) or toks[vk][0] not in _JF_3SG_ONLY_VERBS:
                            continue
                    if not is_loc_rel:
                        core_head = toks[np_end - 1][0]
                        for ti in range(np_end):
                            if toks[ti][0] in _JF_PP_OPEN_PREPS and ti > 0:
                                core_head = toks[ti - 1][0]
                                break
                        if core_head not in _JF_AGENTIVE_3SG_HEADS:
                            return ("past", ve_3sg)
                    return ("inner_3sg", ve_3sg)

    # 4. Subject-relative leading present-tense verb check
    if not is_loc_rel:
        k = 0
        while k < len(toks) and _jf_is_past_adv(toks[k][0]):
            k += 1
        if k < len(toks):
            lw = toks[k][0]
            lnw = toks[k + 1][0] if k + 1 < len(toks) else ""
            if (
                lw in ("are", "have", "do")
                or lw in _JF_PURE_PRES_PL_VERBS
                or (lw in ("use", "lack", "conduct", "contrast") and lnw != "of")
                or (
                    lw in _JF_BASE_V_NOUN_HOMOGRAPHS
                    and (rel_kw_lc == "who" or lnw in _JF_OBJ_OPEN_DET or _jf_is_pren_ed_adj(lnw))
                )
            ):
                return ("lead_pl", -1)
            if lw in _JF_3SG_ONLY_VERBS or (
                len(lw) >= 4
                and lw[-1] == "s"
                and lw[:-1].isalpha()
                and not lw.endswith(("ss", "us", "is"))
                and lw not in _JF_SUBJ_PL_NOUNS
                and lw not in _JF_PL_V_HOMOGRAPHS
                and lw not in _JF_NON_PL_S_WORDS
                and lw not in _JF_STOP_WORDS
                and (rel_kw_lc == "who" or lnw in _JF_OBJ_OPEN_DET or _jf_is_pren_ed_adj(lnw))
            ):
                return ("lead_3sg", -1)

    return ("none", -1)

#: ACM-specific constructs. The list is deliberately literal: each entry is a
#: string that only an acmart manuscript (or a model imitating one) contains.
ACM_MARKERS: tuple[tuple[str, str], ...] = (
    (r"\\begin\{CCSXML\}", "CCS concepts block"),
    (r"\\ccsdesc", "CCS concept descriptors"),
    (r"\\setcopyright", "ACM copyright block"),
    (r"\\copyrightyear", "ACM copyright year"),
    (r"\\acmDOI|\\acmISBN|\\acmConference|\\acmYear|\\acmBooktitle|\\acmPrice|\\acmJournal|\\acmSubmissionID", "ACM reference-format metadata"),
    (r"ACM-Reference-Format", "ACM reference format"),
    (r"\\Description\s*\{", "acmart \\Description"),
    (r"\\begin\{acks\}", "acmart acks environment"),
    (r"\\begin\{teaserfigure\}", "acmart teaser figure"),
    (r"\\settopmatter", "acmart top matter"),
    (r"\\begin\{CCSDescription\}", "ACM submission metadata"),
)

#: Environments that make a document two-column (sigconf's layout).
TWO_COLUMN_MARKERS: tuple[tuple[str, str], ...] = (
    (r"\\documentclass\s*\[[^\]]*sigconf", "sigconf document class option"),
    (r"\\documentclass\s*\[[^\]]*sigplan", "sigplan document class option"),
    (r"\\twocolumn\b", "two-column body"),
    (r"\\begin\{multicols\}", "multicolumn layout"),
)

#: Bibliographic styles that are APA. Everything else is reported.
APA_BIBLIO_STYLES = {
    "apa",
    "apa7",
    "apalike",
    "apa6",
    "apacite",
    "apa-6th-edition",
    "biblatex-apa",
}

#: Words that, near the end of an introduction, mark the research questions.
_RQ_PATTERNS = (
    r"research question",
    r"research questions? (?:are|is|were|address)",
    r"\bRQ ?\d",
    r"\bRQ ?s\b",
    r"(?:we|this (?:study|paper|article|manuscript)) (?:ask|asks|address|addresses|investigate|investigates|examine|examines)",
    r"(?:the|our) (?:aim|goal|purpose) (?:of this (?:study|paper)|is|was)",
    r"hypothes[ie]s",
)

_LITERATURE_TITLES = (
    r"literature",
    r"related work",
    r"background",
    r"theoretical (?:framing|framework|perspective|and institutional context|context)",
    r"conceptual framework",
    r"prior (?:work|research)",
    r"review of (?:the )?literature",
)
_METHOD_TITLES = (
    r"method",
    r"methods",
    r"materials and methods",
    r"research design",
    r"data and methods",
    r"data,\s*measures,\s*and\s*identification\s*strategy",
    r"identification\s*strategy",
)
_RESULTS_TITLES = (r"results?", r"findings", r"analysis and results")
_DISCUSSION_TITLES = (r"discussion", r"conclusions?", r"discussion and conclusions?")
_REFERENCES_TITLES = (r"references", r"bibliography", r"works cited")
_INTRODUCTION_TITLES = (r"introduction", r"overview")


#: A running head (APA 7) is at most 50 characters, including spaces. The
#: manuscript template emits one from \shorttitle; never truncate it with an
#: ellipsis -- that is what p1j printed on every page ("SMALL BUT RELIABLE: THE
#: INCREMENTAL PREDICTIVE..."), and no check noticed (F9).
RUNNING_HEAD_MAX_CHARS = 50

#: Headings whose second occurrence is a structural defect: the section plan
#: has one section per section type (F9 has two Limitations and two Future
#: Directions headings).
_LIMITATION_HEADING_RE = re.compile(r"\blimitation", re.IGNORECASE)
_FUTURE_HEADING_RE = re.compile(
    r"\bfuture\b|\bfurther work\b|\bnext steps\b", re.IGNORECASE
)

#: A citation command whose keys are counted per section for study overuse.
_CITE_COMMAND_RE = re.compile(
    r"\\(?:textcite|parencite|cite|citep|citet|autocite)\*?(?:\[[^\]]*\])*\{([^{}]+)\}"
)

#: Types of heading the structure check reads, deepest last.
#: Run-in \paragraph headings are excluded on purpose: they are not part of
#: the section plan, and a \paragraph{Calibration.} inside Analytic Strategy
#: next to a later subsection Calibration is not the F9 duplicate the owner
#: meant (that was a second Limitations and a second Future Directions at
#: subsection/section level).
_HEADING_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\s*\{([^{}]*)\}")
_HEADING_LEVEL = {
    "section": 1,
    "subsection": 2,
    "subsubsection": 3,
}


def strip_tex_commands(text: str) -> str:
    """Plain text of a small LaTeX fragment (titles, captions)."""
    out = text
    out = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", " ", out)
    out = out.replace("{", " ").replace("}", " ")
    out = re.sub(r"[~\\]", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def running_head(tex: str) -> dict[str, Any]:
    """The generated running head: text, length, truncation, too-long flag."""
    match = re.search(r"\\shorttitle\s*\{([^{}]*)\}", _strip_comments(tex))
    source = "shorttitle"
    if not match:
        match = re.search(r"\\title\s*\{([^{}]*)\}", _strip_comments(tex))
        source = "title"
    raw = match.group(1) if match else ""
    plain = strip_tex_commands(raw)
    truncated = "..." in raw or "\u2026" in raw
    return {
        "source": source,
        "raw": raw.strip(),
        "text": plain,
        "chars": len(plain),
        "truncated": truncated,
        "too_long": len(plain) > RUNNING_HEAD_MAX_CHARS,
    }


def _headings(tex: str) -> list[dict[str, Any]]:
    """Every section-level heading in document order."""
    cleaned = _strip_comments(tex)
    headings: list[dict[str, Any]] = []
    for match in _HEADING_RE.finditer(cleaned):
        title = strip_tex_commands(match.group(2))
        if title:
            headings.append(
                {
                    "level": _HEADING_LEVEL[match.group(1)],
                    "command": match.group(1),
                    "title": title,
                    "line": cleaned.count("\n", 0, match.start()) + 1,
                }
            )
    return headings


def _normalize_heading(title: str) -> str:
    text = title.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_duplicate_sections(tex: str) -> dict[str, Any]:
    """Duplicate headings and second Limitations/Future headings (F9).

    Two rules, both from §2.5:
    * one section per section type -- an exact duplicate heading (ignoring
      case and punctuation) is a defect, and a second Limitations or Future
      Directions heading is a defect even when worded differently;
    * the check counts all heading levels, because p1j's defect was a
      subsection 'Limitations'/'Future Directions' inside Discussion plus a
      later top-level 'Limitations and Future Work' section with its own
      subsections.
    """
    headings = _headings(tex)
    by_key: dict[str, list[dict[str, Any]]] = {}
    for heading in headings:
        by_key.setdefault(_normalize_heading(heading["title"]), []).append(heading)
    duplicates = [
        {"title": entries[0]["title"], "count": len(entries), "headings": entries}
        for entries in by_key.values()
        if len(entries) > 1
    ]
    limitations = [h for h in headings if _LIMITATION_HEADING_RE.search(h["title"])]
    futures = [h for h in headings if _FUTURE_HEADING_RE.search(h["title"])]
    return {
        "headings": headings,
        "duplicates": duplicates,
        "limitations": limitations,
        "futures": futures,
    }


def _bib_first_authors(bib: Optional[str]) -> dict[str, str]:
    """Map citation key -> first author surname, when a .bib is available."""
    if not bib:
        return {}
    authors: dict[str, str] = {}
    for match in re.finditer(r"@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", bib):
        key = match.group(1)
        tail = bib[match.end():match.end() + 800]
        author = re.search(r"author\s*=\s*\{(.*?)\}", tail, re.DOTALL)
        if not author:
            continue
        first = author.group(1).split(" and ")[0].strip()
        if "," in first:
            surname = first.split(",", 1)[0].strip()
        else:
            surname = first.split()[-1] if first.split() else ""
        if surname and len(surname) < 40:
            authors[key] = surname
    return authors


def find_study_overuse(tex: str, bib: Optional[str] = None) -> list[dict[str, Any]]:
    """Citation keys summarized in three or more top-level sections (F9).

    §2.5: 'A study summarized in three or more sections is flagged, and the
    later mentions become back-references.'  The deterministic form is the
    citation key: a key that appears in three distinct top-level sections is a
    study the paper returns to repeatedly.  Sections are the top-level
    \\section titles; body text before the first section is its own bucket.
    """
    cleaned = _strip_comments(tex)
    boundaries = [
        (m.start(), strip_tex_commands(m.group(1)))
        for m in re.finditer(r"\\section\*?\s*\{([^{}]*)\}", cleaned)
    ]

    def section_of(offset: int) -> str:
        name = "front matter"
        for start, title in boundaries:
            if offset >= start:
                name = title
            else:
                break
        return name

    #: A study is "summarized" when it is the subject of a narrative sentence
    #: with a reporting verb, not when it is one of a parenthetical set of
    #: back-references: the clean p1j copy keeps Mensah/Pai/Bulut citations in
    #: later sections as back-references and the owner's rule allows that.
    summary_verbs = re.compile(
        r"\b(?:report|find|show|argu|review|examin|estimat|compar|analy[sz]|"
        r"synthesi[sz]|meta-analy[sz]|document|observ|identif)"
        r"(?:s|es|ed|d|ing)?\b",
        re.IGNORECASE,
    )
    narrative_commands = re.compile(
        r"\\(?:textcite|citet|autocite)\*?(?:\[[^\]]*\])*\{([^{}]+)\}"
    )
    locations: dict[str, list[str]] = {}
    for match in narrative_commands.finditer(cleaned):
        section = section_of(match.start())
        sentence_end = re.search(r"[.!?]\s", cleaned[match.end():])
        window = cleaned[match.start():match.end() + (
            sentence_end.start() if sentence_end else 400
        )]
        if not summary_verbs.search(window):
            continue
        for key in (k.strip() for k in match.group(1).split(",")):
            if not key or "\\" in key:
                continue
            entries = locations.setdefault(key, [])
            if section not in entries:
                entries.append(section)
    first_authors = _bib_first_authors(bib)
    overused = []
    for key, sections in locations.items():
        if len(sections) >= 3:
            overused.append(
                {
                    "key": key,
                    "author": first_authors.get(key, ""),
                    "sections": sections,
                    "count": len(sections),
                }
            )
    overused.sort(key=lambda row: (-row["count"], row["key"]))
    return overused


@dataclass(frozen=True)
class Finding:
    """One named result of the check."""

    code: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass(frozen=True)
class JournalFormatReport:
    """The whole answer for one manuscript."""

    venue: str
    style: str
    findings: tuple[Finding, ...]
    metrics: dict[str, Any]

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == WARNING]

    @property
    def passed(self) -> bool:
        """True when no error-level finding fired. Warnings do not fail it."""
        return not self.errors

    @property
    def codes(self) -> list[str]:
        return [f.code for f in self.findings]

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue": self.venue,
            "style": self.style,
            "passed": self.passed,
            "error_codes": [f.code for f in self.errors],
            "warning_codes": [f.code for f in self.warnings],
            "findings": [f.to_dict() for f in self.findings],
            "metrics": dict(self.metrics),
        }

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"journal-format {verdict} ({self.venue or 'no venue'}): "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s); "
            f"{self.metrics.get('body_words', 0)} body words, "
            f"{self.metrics.get('abstract_words', 0)} abstract words"
        )


def _add(findings: list[Finding], code: str, severity: str, message: str) -> None:
    if not any(f.code == code and f.message == message for f in findings):
        findings.append(Finding(code=code, severity=severity, message=message))


def _split_sections(tex: str) -> list[tuple[str, str]]:
    """[(title, body)] for top-level section commands, in order."""
    pattern = re.compile(r"\\section\*?\s*\{([^{}]*)\}")
    matches = list(pattern.finditer(tex))
    sections: list[tuple[str, str]] = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(tex)
        sections.append((match.group(1).strip(), tex[start:end]))
    return sections


def _first_section(
    sections: list[tuple[str, str]], titles: tuple[str, ...]
) -> Optional[tuple[str, str]]:
    for title, body in sections:
        lowered = title.lower()
        if any(re.search(pattern, lowered) for pattern in titles):
            return title, body
    return None


def _words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-%.]*", text))


def _plain_body(tex: str) -> str:
    """Body text between the title block and the reference list, floats stripped."""
    body = tex
    if r"\maketitle" in body:
        body = body.split(r"\maketitle", 1)[1]
    for stopper in (
        r"\bibliography{",
        r"\begin{thebibliography}",
        r"\printbibliography",
        r"\appendix",
    ):
        if stopper in body:
            body = body.split(stopper, 1)[0]
    return _strip_tex(body)


def _strip_comments(tex: str) -> str:
    r"""The source without LaTeX comments.

    The ACM-element scan must read the document, not the prose about it: the
    journal template carries a comment explaining that it defines
    \Description, and scanning raw text flagged the template itself.
    """
    return re.sub(r"(?<!\\)%.*", "", tex)


def _documentclass(tex: str) -> Optional[str]:
    match = re.search(r"\\documentclass\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", tex)
    return match.group(1).strip() if match else None


def _bibliography_style(tex: str) -> Optional[str]:
    match = re.search(r"\\bibliographystyle\s*\{([^}]+)\}", tex)
    if match:
        return match.group(1).strip()
    match = re.search(r"\\usepackage\s*\[([^\]]*)\]\s*\{biblatex\}", tex)
    if match:
        style = re.search(r"style\s*=\s*([A-Za-z0-9\-]+)", match.group(1))
        if style:
            return style.group(1).strip()
    return None


def _thebibliography_entries(tex: str) -> list[str]:
    env = re.search(
        r"\\begin\{thebibliography\}(?:\{[^}]*\})?(.*?)\\end\{thebibliography\}",
        tex,
        re.DOTALL,
    )
    if not env:
        return []
    entries: list[str] = []
    for chunk in re.split(r"\\bibitem(?:\[[^\]]*\])?\{[^}]*\}", env.group(1)):
        text = chunk.strip()
        if text:
            entries.append(text)
    return entries


def check_journal_format(
    tex: str,
    profile: Any = None,
    *,
    bib: Optional[str] = None,
) -> JournalFormatReport:
    """Check one manuscript against the journal requirements.

    Args:
        tex: the full .tex source.
        profile: a src.venues.VenueProfile (preferred) or any object with
            name, required_class, body_words_max, body_words_min,
            abstract_words_max and limits_verified.
        bib: optional .bib source; used only to count entries when the tex
            carries no thebibliography environment.

    Returns:
        A JournalFormatReport. Advisory: passed is a statement about the
        file, not a release decision.
    """
    findings: list[Finding] = []
    venue = str(getattr(profile, "name", "") or "")
    required_class = str(getattr(profile, "required_class", "apa7") or "apa7")

    # Comments explain the manuscript; they are not part of it. The scans
    # below read the uncommented source.
    code_only = _strip_comments(tex)

    # -- class ---------------------------------------------------------
    klass = _documentclass(code_only)
    if klass is None:
        _add(findings, "JF_NO_CLASS", ERROR, "no \\documentclass in the manuscript")
    elif klass != required_class:
        _add(
            findings,
            "JF_WRONG_CLASS",
            ERROR,
            f"\\documentclass{{{klass}}} but this venue requires {{{required_class}}}",
        )

    # -- ACM elements --------------------------------------------------
    for pattern, label in ACM_MARKERS:
        if re.search(pattern, code_only):
            _add(
                findings,
                "JF_ACM_ELEMENT",
                ERROR,
                f"ACM element present: {label}",
            )
    for pattern, label in TWO_COLUMN_MARKERS:
        if re.search(pattern, code_only):
            _add(
                findings,
                "JF_TWO_COLUMN",
                ERROR,
                f"conference layout present: {label}",
            )

    # -- references ----------------------------------------------------
    style = _bibliography_style(tex)
    entries = _thebibliography_entries(tex)
    has_bibliography = bool(
        style
        or entries
        or r"\bibliography{" in tex
        or r"\printbibliography" in tex
        or r"\addbibresource" in tex
    )
    if style and style.lower() not in APA_BIBLIO_STYLES:
        _add(
            findings,
            "JF_REFERENCES_NOT_APA",
            ERROR,
            f"bibliography style {style!r} is not an APA style "
            f"(expected one of {sorted(APA_BIBLIO_STYLES)})",
        )
    elif not style and has_bibliography and not entries:
        _add(
            findings,
            "JF_REFERENCES_NOT_APA",
            WARNING,
            "no bibliographystyle and no thebibliography entries: APA style cannot be confirmed",
        )
    entry_failures = 0
    for entry in entries:
        plain = _strip_tex(entry)
        if not re.search(r"\((?:19|20)\d\d\)", plain) or not plain.strip().endswith("."):
            entry_failures += 1
    if entries and entry_failures:
        _add(
            findings,
            "JF_REFERENCE_ENTRY_NOT_APA",
            WARNING,
            f"{entry_failures} of {len(entries)} reference entries lack an APA (Year). pattern",
        )

    # -- sections ------------------------------------------------------
    sections = _split_sections(tex)
    titles = [t.lower() for t, _ in sections]

    # -- structure (Phase 1d §2.5): one section per section type ---------
    # F9: p1j passed this check with two Limitations and two Future
    # Directions headings, and with a running head truncated to 49 chars
    # plus an ellipsis. The owner's rule is that a duplicate is a failure,
    # so these are ERROR, not WARNING.
    structure = find_duplicate_sections(tex)
    for duplicate in structure["duplicates"]:
        where = "; ".join(
            f"{heading['command']} at line {heading['line']}" for heading in duplicate["headings"]
        )
        _add(
            findings,
            "JF_DUPLICATE_SECTION",
            ERROR,
            f"duplicate heading {duplicate['title']!r} appears "
            f"{duplicate['count']} times ({where})",
        )
    if len(structure["limitations"]) >= 2:
        _add(
            findings,
            "JF_DUPLICATE_SECTION",
            ERROR,
            "two or more Limitations headings: "
            + "; ".join(
                f"{h['title']!r} ({h['command']}, line {h['line']})"
                for h in structure["limitations"]
            ),
        )
    if len(structure["futures"]) >= 2:
        _add(
            findings,
            "JF_DUPLICATE_SECTION",
            ERROR,
            "two or more Future Directions headings: "
            + "; ".join(
                f"{h['title']!r} ({h['command']}, line {h['line']})"
                for h in structure["futures"]
            ),
        )
    head = running_head(tex)
    if head["truncated"]:
        _add(
            findings,
            "JF_RUNNING_HEAD_TRUNCATED",
            ERROR,
            f"the running head is truncated with an ellipsis at "
            f"{head['chars']} characters ({head['raw']!r}); generate one of "
            f"{RUNNING_HEAD_MAX_CHARS} characters or fewer and never truncate",
        )
    if head["too_long"]:
        _add(
            findings,
            "JF_RUNNING_HEAD_TOO_LONG",
            ERROR,
            f"the running head is {head['chars']} characters, over the "
            f"{RUNNING_HEAD_MAX_CHARS}-character limit ({head['text']!r})",
        )
    overuse = find_study_overuse(tex, bib)
    for row in overuse[:10]:
        author = f"{row['author']} et al. " if row["author"] else ""
        _add(
            findings,
            "JF_STUDY_OVERUSE",
            WARNING,
            f"{author}({row['key']}) is summarized in {row['count']} sections "
            f"({', '.join(row['sections'])}); later mentions should become "
            "back-references",
        )

    abstract_raw = _extract_abstract(tex)
    abstract_text = _strip_tex(abstract_raw) if abstract_raw else ""
    if not abstract_text.strip():
        _add(findings, "JF_MISSING_ABSTRACT", ERROR, "no abstract")

    intro = _first_section(sections, _INTRODUCTION_TITLES) or (
        sections[0] if sections else None
    )
    if intro is None:
        _add(findings, "JF_MISSING_INTRODUCTION", ERROR, "no introduction section")
    else:
        intro_text = _strip_tex(intro[1])
        tail = intro_text[int(len(intro_text) * 0.5):].lower()
        if not any(re.search(p, tail, re.IGNORECASE) for p in _RQ_PATTERNS):
            _add(
                findings,
                "JF_INTRO_NO_RESEARCH_QUESTION",
                ERROR,
                "the introduction does not end in a stated research question",
            )

    if _first_section(sections, _LITERATURE_TITLES) is None:
        _add(
            findings,
            "JF_MISSING_LITERATURE",
            ERROR,
            "no literature review or theoretical framing section",
        )

    method = _first_section(sections, _METHOD_TITLES)
    if method is None:
        _add(findings, "JF_MISSING_METHOD", ERROR, "no method section")
    else:
        method_text = _strip_tex(method[1]).lower()
        if not (re.search(r"\bsample\b", method_text) and re.search(r"\bdata\b", method_text)):
            _add(
                findings,
                "JF_METHOD_NO_DATA_SAMPLE",
                ERROR,
                "the method section does not describe the data and sample",
            )
        # "variables" is deliberately NOT a measures word: "the survey
        # clustering variable" is a design fact, not a measure, and counting
        # it would let a method section with no measures pass.
        if not re.search(
            r"\b(measures?|instrument(?:s)?|scale(?:s)?|operationali[sz]ed|predictors?|covariates?)\b",
            method_text,
        ):
            _add(
                findings,
                "JF_METHOD_NO_MEASURES",
                ERROR,
                "the method section does not describe the measures",
            )
        if not re.search(
            r"\b(analytic(?:al)? (?:strategy|approach|plan)|estimation|estimator|analysis procedure|model specification)\b",
            method_text,
        ):
            _add(
                findings,
                "JF_METHOD_NO_ANALYTIC_STRATEGY",
                ERROR,
                "the method section does not state the analytic strategy",
            )
        weights = re.search(r"\b(weights?|weighted|unweighted)\b", method_text)
        clustering = re.search(
            r"\b(cluster(?:ed|ing)?|psu|strata|stratified|design-based|robust standard errors|sandwich)\b",
            method_text,
        )
        if not clustering:
            from src import registry_resolver

            if registry_resolver.active() is not None:
                _m_pre = re.sub(r"(?<!\\)(?P<bs>(?:\\\\)*)%[^\n]*", r"\g<bs>", method[1])
                for _ in range(2):
                    _m_pre = re.sub(
                        r"\\(?:emph|textit|textbf|textrm|textsc|textup|textsf|texttt|text)\s*\{([^{}]*)\}",
                        r" \1 ",
                        _m_pre,
                    )
                _m_pre = re.sub(
                    r"\\(?:[tT]extcites?|[cC]itet\*?|[cC]iteauthor\*?|Autocites?)\*?"
                    r"(?:\s*\([^()]*\)){0,2}(?:(?:\s*\[[^\]]*\]){0,2}\s*\{[^{}]*\})+",
                    " LitCite ",
                    _m_pre,
                )
                _m_pre = re.sub(
                    r"\\(?:[cC]ref|[aA]utoref)\*?"
                    r"(?:\s*\([^()]*\)){0,2}(?:(?:\s*\[[^\]]*\]){0,2}\s*\{[^{}]*\})+",
                    " Xref ",
                    _m_pre,
                )
                _m_pre = re.sub(
                    r"\\(?:parencites?|cites?|citep|citealp|citeyear(?:par)?|autocites?|footcites?)\*?"
                    r"(?:\s*\([^()]*\)){0,2}(?:(?:\s*\[[^\]]*\]){0,2}\s*\{[^{}]*\})+",
                    " ",
                    _m_pre,
                )
                _m_cased = _strip_tex(_m_pre)
                _m_cased = re.sub(r"\.(?=\d)", "d", _m_cased)
                _m_one_wrap_ws = r"[ \t]*(?![ \t])(?:\n(?![ \t]*\n)[ \t]*(?![ \t]))?"
                _m_cased = re.sub(
                    r"(?<![A-Za-z0-9.])(?:"
                    r"[eE]\.g\.|[iI]\.e\.|[cC]f\.|[vV]s\.|[vV]iz\.|[aA]pprox\."
                    r"|U\.[SK]\.(?=['\"}]*(?!['\"}])" + _m_one_wrap_ws + r"(?:[a-z0-9,;:!?)\](~$\-]|'[a-z]|(?:PISA|TIMSS|PIRLS|NAEP|PIAAC|TALIS|ICILS|OECD|IEA|NCES|IES|Department|Bureau|Census|Office|Government|Congress|National|Federal|State|Public|Private|Catholic|Charter|English|Spanish|Grade|Grades|Eighth|Fourth|Ninth|Tenth|Twelfth|High|Middle|Elementary|Secondary)\b))"
                    r"|U\.(?=[SK]\.)"
                    r"|et\s+al\.(?=['\"}]*(?!['\"}])" + _m_one_wrap_ws + r"(?:[a-z0-9,;:!?)\](~$\-]|'[a-z]))"
                    r"|(?:[pP]p?|[Vv]ols?|[Nn]os?|[Cc]h(?:ap)?s?|[fF]igs?|[tT]abs?|[eE]qs?|[sS]ecs?)\.(?=" + _m_one_wrap_ws + r"(?:\d|\())"
                    r")",
                    lambda m_a: m_a.group(0).replace(".", ""),
                    _m_cased,
                )
                _m_lower = _m_cased.lower()
                clustering = re.search(
                    r"\b(?:(?:school|cluster|classroom|primary\s+sampling)\s+(?:identifier|id|variable|unit)s?"
                    r"\b(?:(?!,\s*(?:and|but|so|yet|while|whereas|although|though)\s+(?!(?:it|they|this\s+(?:identifier|id|variable|unit)|these\s+(?:identifiers|ids|variables|units)|is|are|was|were|has|have|had|remains?|remained)\b))[^.!?;:]){0,180}\b(?:not|never)\s+model(?:ed|led)"
                    r"|no\s+(?:school\s+|cluster\s+)?clustering\s+(?:is|was)\s+model(?:ed|led))\b",
                    _m_lower,
                )
                method_text = re.sub(
                    r"\((?:[^().!?\n]|\n(?![ \t]*\n)){0,120}\)",
                    lambda m_p: (
                        m_p.group(0)
                        if (
                            re.search(
                                r"\b(?:independent|single-level)\b",
                                m_p.group(0),
                                re.IGNORECASE,
                            )
                            or re.fullmatch(
                                r"\(\s*(?:(?:do|does|did|can|could|would|should|may|might|is|are|was|were)\s+not|not|never|cannot)\s*\)",
                                m_p.group(0),
                                re.IGNORECASE,
                            )
                        )
                        else " "
                    ),
                    _m_lower,
                )
                if not clustering:
                    _ppl_deg_mod_opt = r"(?:(?:almost|nearly|virtually|practically)\s+)?"
                    _ppl_restr_adv_pat = _ppl_deg_mod_opt + r"(?:only|solely|exclusively|merely|just)"
                    _ppl_freq_adv_pat = (
                        r"(?:(?:most|very|quite|more|less|almost|nearly)\s+)?"
                        r"(?:often|always|sometimes|seldom|(?!(?:only|solely|exclusively|merely|almost|nearly|virtually|practically)\b)[a-z]+ly)"
                    )
                    _indep_inline_mod_pat = (
                        r"(?:\s*,\s*(?:which|who|whom|whose)\b[^.!?;:,]{1,100},\s*"
                        r"|\s+(?:(?:both|either|neither)\s+|" + _ppl_restr_adv_pat + r"\s+|" + _ppl_freq_adv_pat + r"\s+)?"
                        r"(?:in|across|from|under|among|within|throughout|by|for|of)\s+"
                        r"(?:(?!(?:are|were|is|was|have|has|had|do|does|did|can|could|will|would|should|may|might|must|treated|treats|treating)\b)[a-z0-9-]+(?![a-z0-9-])(?:,\s*|\s+(?!,))){1,12}"
                        r"|\s+(?:[a-z0-9-]+(?![a-z0-9-])\s+){0,3}?)"
                    )
                    pos_indep_re = re.compile(
                        r"\b(?:"
                        r"independent\s+observations?"
                        r"|(?:treats?|treated|treating)\s+(?:the\s+)?(?:[a-z0-9-]+(?![a-z0-9-])\s+){0,3}?"
                        r"(?:students?|respondents?|participants?|observations?|individuals?|units?|cases?|rows?|pupils?|schools?|classrooms?)"
                        + _indep_inline_mod_pat
                        + r"as\s+independent"
                        r"|(?:students?|respondents?|participants?|observations?|individuals?|units?|cases?|rows?|pupils?)"
                        + _indep_inline_mod_pat
                        + r"(?:are|were|is|was)\s+(?:[a-z0-9-]+(?![a-z0-9-])\s+){0,2}?treated\s+as\s+independent"
                        r"|single-level\s+(?:estimation|models?|fits?|analyses|analysis)"
                        r")\b"
                    )
                    paren_adv_re = re.compile(
                        r",\s*(?:however|therefore|thus|moreover|furthermore|nevertheless|nonetheless|instead|"
                        r"in\s+practice|in\s+fact|of\s+course|for\s+example|in\s+turn|by\s+contrast)\s*,",
                        re.IGNORECASE,
                    )
                    clause_split_re = re.compile(
                        r"[.!?;:]['\")\]}]*|,\s+(?=(?P<conj>(?:and|but|so|yet|therefore|thus|hence|consequently|whereas|while|although|though)\s+)?"
                        r"(?:(?:here|instead|still|accordingly|nonetheless|nevertheless)\s+)?"
                        r"(?:we\s+(?:[a-z0-9-]+\s+){0,2}?(?:treat|treated|use|used|fit|estimate|estimated|model|modeled|modelled|adopt|adopted|rely|relied|analyze|analyzed|analyse|analysed)\b|"
                        r"litcite\s+(?:[a-z0-9-]+\s+){0,2}?(?:treats?|treated|uses?|used|adopted|adopts|assumed|assumes)\b|"
                        r"(?:the|this|our|all|each|prior|previous|earlier|published|past|existing)\s+(?:[a-z0-9-]+\s+){1,3}?"
                        r"(?:treats|uses|fits|estimates|models|adopts|relies|is|are|was|were|has|have|had|can|could|will|would|should|"
                        r"(?:treated|used|estimated|modeled|modelled|adopted)\b(?!\s+(?:in|by|for|on|at|from|with|under|across|within)\b))\b|"
                        r"(?:students?|respondents?|observations?|participants?|individuals?|units?|cases?|rows?|pupils?)"
                        r"(?:\s*,\s*(?:which|who|whom|whose)\b[^.!?;:,]{1,100},\s*|\s+(?:[a-z0-9-]+\s+){0,2}?)"
                        r"(?:are|were|is|was|can|could|will|would|should)\b|"
                        r"single-level\s+(?:estimation|models?|fits?|analyses|analysis)\s+(?:is|are|was|were|has|have|had|can|could|will|would|should)\b))",
                        re.IGNORECASE,
                    )
                    neg_contrast_re = re.compile(
                        r"\b(?:not|never|no|neither|nor|cannot|instead\s+of|rather\s+than|unlike|versus|vs\.?|without|whether|if|unless|"
                        r"reject(?:s|ed|ing)?|avoid(?:s|ed|ing)?)\b",
                        re.IGNORECASE,
                    )
                    prior_lit_core_pat = (
                        r"(?:(?:prior|previous|earlier|published|past|existing)\s+(?:[a-z0-9-]+\s+){0,2}"
                        r"(?:studies|study|work|research|analyses|analysis|papers?|literature|authors?|models?)|litcite)"
                    )
                    prior_lit_tail_tok = (
                        r"(?!(?:and|or|nor|litcite|we|our|here|(?:in|under|within|across)\s+which|which|who|whom|whose|where|"
                        r"notes?|noted|shows?|showed|states?|stated|reports?|reported|reporting|"
                        r"indicates?|indicated|observes?|observed|confirms?|confirmed|that|"
                        r"modeled|modelled|modeling|modelling|treat|treated|treats|treating|"
                        r"(?<!\btest )(?<!\bitem )(?<!\bscore )(?<!\bmodel )(?<!\bscale )(?<!\bdata )use|used|uses|using|"
                        r"adopt|adopted|adopts|adopting|employ|employed|employs|employing|"
                        r"(?<!\bmodel )(?<!\bitem )(?<!\bglobal )(?<!\blocal )(?<!\bpoor )(?<!\bgood )(?<!\bclose )(?<!\bexact )fit|fits|fitted|fitting|"
                        r"estimates|estimated|estimating|analyzed|analyzes|analysed|examined|examines|assume|assumed|assumes|assuming|"
                        r"rely|relied|relies|relying|viewed|views|viewing|regarded|regards|regarding|"
                        r"ran|run|running|conducted|conducts|conducting|performed|performs|performing|applied|applies|applying|"
                        r"clustered|accounted|adjusted|controlled|were|was|are|is|have|has|had|did|do|does|"
                        r"(?:this|the\s+present|the\s+current)\s+(?:study|paper|manuscript|analysis|investigation|article|report)|"
                        r"in\s+(?:this|the\s+present|the\s+current|our)\b)\b)[a-z0-9-]+(?![a-z0-9-])"
                    )
                    prior_lit_tail_body = (
                        r"(?:[ \t]*,\s*litcite)*(?:[ \t]*,?\s+(?:and|or)\s+litcite)?"
                        r"(?:\s+(?:of|in|on|for|with|across|among|within|from|about|under)\s+"
                        + prior_lit_tail_tok
                        + r"(?:(?:\s+(?!(?:and|or)\b)|,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
                        + prior_lit_tail_tok
                        + r"){0,14})?"
                        r"(?:(?:[ \t]*,\s*litcite)+(?:[ \t]*,?\s+(?:and|or)\s+litcite)?(?:\s*,)?)?"
                    )
                    prior_lit_tail_opt = r"(?>" + prior_lit_tail_body + r")"
                    prior_lit_serial_prefix_re = re.compile(
                        r"\b" + prior_lit_core_pat
                        + r"(?:[ \t]*,\s*litcite)*"
                        + r"\s+(?:of|in|on|for|with|across|among|within|from|about|under)\s+"
                        + prior_lit_tail_tok
                        + r"(?:\s+" + prior_lit_tail_tok + r"){0,4}"
                        + r"(?:,\s+" + prior_lit_tail_tok + r"(?:\s+" + prior_lit_tail_tok + r"){0,4}){1,6}\s*$",
                        re.IGNORECASE,
                    )
                    disc_open_opt = (
                        r"(?:(?:however|moreover|furthermore|nevertheless|nonetheless|instead|"
                        r"therefore|thus|accordingly|consequently|still|yet|and|but|here|"
                        r"specifically|in\s+contrast|by\s+contrast|for\s+example|for\s+instance)\s*,?\s+)?"
                    )
                    prior_lit_intro_pp_re = re.compile(
                        r"^\s*" + disc_open_opt + r"(?:in|across|under|among|within|from)\s+" + prior_lit_core_pat + prior_lit_tail_opt + r"\s*$",
                        re.IGNORECASE,
                    )
                    prior_lit_forbid_curr_pat = (
                        r"(?:\b(?:we|our|here)\b|"
                        r"(?:this|the\s+present|the\s+current)\s+(?:study|paper|manuscript|analysis|investigation|article|report)|"
                        r"in\s+(?:this|the\s+present|the\s+current|our)\b)"
                    )
                    prior_lit_coord_vp1_pat = (
                        r"(?:\s+(?:(?!" + prior_lit_forbid_curr_pat + r")[^.!?;:,]){1,120}?"
                        r"\s+(?:and|or)\s+(?:(?:also|still|often|typically|commonly|traditionally|frequently|generally|routinely|previously|then)\s+)*)"
                    )
                    prior_lit_aux_use_pat = (
                        r"(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*"
                        r"(?:(?:(?:model(?:ed|led|s|ing)?|treat(?:ed|s|ing)?|view(?:ed|s|ing)?|regard(?:ed|s|ing)?)\s+"
                        r"(?:the\s+)?(?:[a-z0-9-]+\s+){0,3}?as|"
                        r"use|used|uses|using|adopt|adopted|adopts|adopting|employ(?:ed|s|ing)?|relied\s+on|rely\s+on|relying\s+on|based\s+on|"
                        r"assume|assumed|assumes|assuming|with|under|via|through|"
                        r"fit|fits|fitted|fitting|estimat(?:ed|es|ing)|ran|run|running|conduct(?:ed|s|ing)?|"
                        r"perform(?:ed|s|ing)?|appl(?:ied|ies|ying)|report(?:ed|s|ing)?)\s+)"
                    )
                    prior_lit_active_head_pat = (
                        r"\b" + prior_lit_core_pat + prior_lit_tail_opt
                    )
                    prior_lit_obj_head_nouns = (
                        r"(?:authors?|researchers?|investigators?|analysts?|scholars?|"
                        r"studies|study|work|research|papers?|articles?|reports?|investigations?|reviews?|surveys?|evaluations?|"
                        r"literature|models?|analyses|analysis|applications?|"
                        r"specifications?|approaches|frameworks?|designs?|estimators?|procedures?|"
                        r"strategies|strategy|methods?|methodology|methodologies|treatments?|practices?)"
                    )
                    prior_lit_post_pp_subj_core = (
                        r"(?:(?:the|those|these|such|both|all|many|most|several|some|numerous|various|other|earlier|previous|prior|published|existing)\s+)?"
                        r"(?:(?!present\b|current\b|our\b)[a-z0-9-]+\s+){0,4}"
                        + prior_lit_obj_head_nouns
                    )
                    prior_lit_rel_clause_req = (
                        r"(?:\s*,\s*(?:(?:in|under|within|across)\s+which|which|who|where)"
                        r"|\s+(?:(?:in|under|within|across)\s+which|who|that|where))\b"
                        r"(?:(?!" + prior_lit_forbid_curr_pat + r")[^.!?;:,]){0,100}?"
                    )
                    prior_lit_bridge_forbid_pat = (
                        r"(?:"
                        + prior_lit_forbid_curr_pat
                        + r"|\b(?:motivat(?:e|es|ed|ing)|justif(?:y|ies|ied|ying)|inform(?:s|ed|ing)?|warrant(?:s|ed|ing)?|"
                        r"guid(?:e|es|ed|ing)|prompt(?:s|ed|ing)?|underpin(?:s|ned|ning)?|"
                        r"contrast(?:s|ed|ing)?\s+with|differ(?:s|ed|ing)?\s+from|depart(?:s|ed|ing)?\s+from)\b"
                        r"|\b(?:fitted|fit|estimated|reported|adopted|used|specified|tested|evaluated|conducted|performed|implemented|applied|presented|examined|described|outlined|introduced)\s+(?:(?:in|for|within|throughout)\s+(?:the|this)\s+(?:analysis|analyses|study|paper|manuscript|report|investigation|section)|here|below)\b"
                        r"|\b(?:" + prior_lit_obj_head_nouns + r")\s+(?:in|of|for|from|within)\s+(?:the|this)\s+(?:analysis|analyses|study|paper|manuscript|report|investigation|section)\b"
                        r"|\b(?:in|of|for|from|within)\s+(?:the|this)\s+(?:analysis|analyses|study|paper|manuscript|report|investigation|section)\s*,\s*(?:(?:in|under|within|across)\s+)?which\b"
                        r"|\b(?:this|these|our)\s+(?:[a-z0-9-]+\s+){0,8}" + prior_lit_obj_head_nouns + r"\b"
                        r"|\b(?:the\s+)?(?:present|current)\s+(?:[a-z0-9-]+\s+){0,8}" + prior_lit_obj_head_nouns + r"\b"
                        r")"
                    )
                    prior_lit_obj_head_only = (
                        r"\s+(?:(?!" + prior_lit_bridge_forbid_pat + r")[^.!?;:,]){1,80}?\b"
                        + prior_lit_obj_head_nouns
                        + r"(?![a-z0-9-])"
                    )
                    prior_lit_obj_rel_bridge_opt = (
                        r"(?:" + prior_lit_rel_clause_req + r"|" + prior_lit_obj_head_only + prior_lit_rel_clause_req + r")?"
                    )
                    prior_lit_obj_np_bridge_opt = (
                        r"(?:" + prior_lit_rel_clause_req + r"|" + prior_lit_obj_head_only + r"(?:" + prior_lit_rel_clause_req + r")?)?"
                    )
                    prior_lit_post_pp_verb_opt = (
                        r"(?:"
                        + prior_lit_post_pp_subj_core
                        + prior_lit_obj_rel_bridge_opt
                        + r"(?:"
                        + prior_lit_coord_vp1_pat
                        + r"(?:"
                        + prior_lit_aux_use_pat
                        + r")?|\s+"
                        + prior_lit_aux_use_pat
                        + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*))?"
                    )
                    prior_lit_post_pp_np_opt = (
                        r"(?:"
                        + prior_lit_post_pp_subj_core
                        + prior_lit_obj_np_bridge_opt
                        + r"(?:"
                        + prior_lit_coord_vp1_pat
                        + prior_lit_aux_use_pat
                        + r"|\s+"
                        + prior_lit_aux_use_pat
                        + r"(?:(?!"
                        + prior_lit_forbid_curr_pat
                        + r")[^.!?;:,]){1,100}?\s+(?:and|or)\s+|\s+"
                        + prior_lit_aux_use_pat
                        + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*))?"
                    )
                    prior_lit_post_obj_pat = (
                        r"(?:(?:(?:the|a|an|these|those|that|such|their|its|most|many|several|some|numerous|various|all|both|other)\s+){0,2}"
                        r"(?:prior|previous|earlier|published|past|existing)\s+(?:[a-z0-9-]+\s+){0,2}"
                        + prior_lit_obj_head_nouns
                        + r"|(?:(?:the|a|an|these|those|that|such|their|its)\s+)?(?:(?!present\b|current\b|our\b)[a-z0-9-]+\s+){0,2}"
                        + prior_lit_obj_head_nouns
                        + r"\s+(?:of|by|in|from)\s+litcite"
                        + r"|litcite)"
                    )
                    _coord_curr_pp_core = (
                        r"(?:here\b|(?:in|for|within|throughout|under|by)\s+(?:this|the\s+present|the\s+current|our)(?:\s+"
                        r"(?:study|paper|manuscript|analysis|analyses|investigation|article|report|section))?\b)"
                    )
                    _coord_curr_both_np_core = (
                        r"(?:this|the\s+present|the\s+current|our)\s+"
                        r"(?:study|paper|manuscript|analysis|analyses|investigation|article|report|section)\b"
                    )
                    _coord_curr_mod_pp = (
                        r"(?:\s*,?\s*(?:(?:across|under|for|within|throughout|in|on|with|without|during|by|at|via|using)\s+"
                        r"(?:(?!(?:we|they|it|is|are|was|were|has|have|had|can|could|will|would|should|may|might|must|did|does|do|"
                        r"holds?|held|ran|run|runs|converg(?:e|es|ed)|diverg(?:e|es|ed)|fails?|failed|pass(?:es|ed)?|"
                        r"shows?|showed|shown|exceed(?:s|ed)?|reaches?|reached|confirm(?:s|ed)?|demonstrat(?:e|es|ed)|"
                        r"indicat(?:e|es|ed)|produc(?:e|es|ed)|provid(?:e|es|ed)|conduct(?:s|ed)?|perform(?:s|ed)?|"
                        r"lack(?:s|ed)?|differ(?:s|ed)?|var(?:y|ies|ied)|remain(?:s|ed)?|stand(?:s)?|stood|appear(?:s|ed)?|"
                        r"emerg(?:e|es|ed)|follow(?:s|ed)?|depend(?:s|ed)?|rest(?:s|ed)?|support(?:s|ed)?|requir(?:e|es|ed)|allow(?:s|ed)?|"
                        r"function(?:s|ed)?|operat(?:e|es|ed)|behav(?:e|es|ed)|work(?:s|ed)?|scal(?:e|es|ed)|load(?:s|ed)?|correlat(?:e|es|ed)|replicat(?:e|es|ed)|generaliz(?:e|es|ed)|"
                        r"fell|rose|began|came|made|took|gave|found|kept|left|met|led|"
                        r"fits\b|fit\s+(?:well|badly|worse|better|[a-z]{4,}ly|in|with|under|by|across|to|the|a|an|our|this|these|ordinal|numeric|categorical|cfa|grm|irt|models?|items?|data)\b|"
                        r"uses\b|used\s+(?:to|in\s+this)|estimat(?:es|ed)\b|"
                        r"models\s+(?:the|a|an|our|this|item|student|survey|ordinal|latent)|"
                        r"reports\s+(?:the|a|an|our|this)|assumes?|assumed|treats?|treated|applies|applied|employs?|employed|yields?|yielded|"
                        r"(?!unweighted\b|weighted\b|clustered\b|unclustered\b|nested\b|stratified\b|pooled\b|combined\b|standardized\b|published\b|pre-?specified\b|fixed\b|graded\b|polytomous\b|dichotomous\b|observed\b|imputed\b)[a-z]{4,}ed\b(?=\s*(?:$|[.,;:]|\b(?:in|on|at|by|for|with|across|under|to|from|well|badly|worse|better|[a-z]{4,}ly)\b))|"
                        r"and|but|yet|so|because|since|given|whereas|while|although|though)\b)[a-z0-9-]+(?![a-z0-9-])\s*){1,5}"
                        r"|to\s+(?:maintain|preserve|enable|facilitate|ensure|match|allow|keep|retain)\b"
                        r"(?:\s+(?!(?:we|they|is|are|was|were|holds?|held|ran|converg(?:e|es|ed)|fails?|failed|and|but|yet|so|because|since|whereas|while|although|though)\b)[a-z0-9-]+(?![a-z0-9-])){0,5}))"
                    )
                    _coord_curr_end_guard = (
                        r"(?:\s+(?:alike|too|as\s+well)\b)?(?:\s*\([^()]{0,80}\))?"
                        r"(?:" + _coord_curr_mod_pp + r"){0,2}"
                        r"(?:\s+(?:alike|too|as\s+well)\b)?(?:\s*\([^()]{0,80}\))?\s*"
                        r"(?:$|(?:,\s*)?(?:and|but|yet|so|because|since|given\b|so\s+that|whereas|while|although|though|"
                        r"for\s+comparability|to\s+(?:maintain|preserve|enable|facilitate|ensure))\b)"
                    )
                    coord_curr_inline_re = re.compile(
                        r"\b(?:and|as\s+well\s+as)\s*,?\s*(?:(?:also|likewise)\s*,?\s*)?" + _coord_curr_pp_core,
                        re.IGNORECASE,
                    )
                    coord_curr_both_inline_re = re.compile(
                        r"\b(?:and|as\s+well\s+as)\s*,?\s*(?:(?:also|likewise)\s*,?\s*)?(?:"
                        + _coord_curr_pp_core
                        + r"|"
                        + _coord_curr_both_np_core
                        + r")",
                        re.IGNORECASE,
                    )
                    coord_curr_post_re = re.compile(
                        r"^\s*(?:(?P<ser_pl>(?:,\s*(?:(?:in|across|from|under|among|within|throughout|by)\s+)?"
                        + prior_lit_post_obj_pat
                        + r"\b)+)\s*,?\s*|\s*,?\s*)(?:and|as\s+well\s+as)\s*,?\s*(?:(?:also|likewise)\s*,?\s*)?"
                        + _coord_curr_pp_core
                        + _coord_curr_end_guard,
                        re.IGNORECASE,
                    )
                    coord_curr_both_post_re = re.compile(
                        r"^\s*,?\s*(?:and|as\s+well\s+as)\s*,?\s*(?:(?:also|likewise)\s*,?\s*)?(?:"
                        + _coord_curr_pp_core
                        + r"|"
                        + _coord_curr_both_np_core
                        + r")"
                        + _coord_curr_end_guard,
                        re.IGNORECASE,
                    )
                    _ppl_adv_no_overlap = r"(?:(?:therefore|thus|hence|here|still|instead|also|often|always|sometimes|seldom|[a-z]+ly)\s+)"
                    _be_aux_pat = r"(?:is|are|was|were|(?:has|have|had)\s+(?:(?:most|very|quite|more|less|almost|often|always|sometimes|seldom|[a-z]+ly)\s+)*been)"
                    _for_items_opt = (
                        r"(?:(?:for|on|across|with)\s+(?:(?:the|all|these|those)\s+)?"
                        r"(?:(?!prior\b|previous\b|earlier\b|published\b|past\b|existing\b|present\b|current\b|this\b|our\b|either\b|neither\b|in\b|by\b|from\b|under\b|among\b|within\b|throughout\b)[a-z0-9-]+(?![a-z0-9-])\s+){0,3}"
                        r"(?:items?|scales?|responses?|scores?|data|models?|analyses|assessments?|surveys?|indicators?|questions?|batteries)\s+)?"
                    )
                    _scope_ref_pat = (
                        r"(?:"
                        + prior_lit_post_obj_pat
                        + r"|"
                        + _coord_curr_pp_core
                        + r"|"
                        + _coord_curr_both_np_core
                        + r"|\b(?:elsewhere|other\s+(?:studies|work|research|papers?|analyses))\b)"
                    )
                    _clause_char_no_break = r"(?:(?![.!?;:]|,\s*(?:and|but|yet|so|while|whereas|although|though|because|since)\b).)"
                    _scope_either_or_pat = (
                        r"either\b(?="
                        + _clause_char_no_break + r"{1,80}?\b" + _scope_ref_pat + _clause_char_no_break + r"{0,60}?\bor\b"
                        r"|" + _clause_char_no_break + r"{1,80}?\bor\b\s*,?\s*(?:(?:in|across|from|under|among|within|throughout|by|for)\s+)?" + _scope_ref_pat
                        + r")"
                    )
                    post_prior_lit_re = re.compile(
                        r"^\s*(?:"
                        r"(?:" + _be_aux_pat + r"\s+"
                        r"(?P<ppl_v_only>" + _ppl_restr_adv_pat + r"\s+)?"
                        r"(?:(?:most|very|quite|more|less|almost|often|always|sometimes|seldom|(?!(?:only|solely|exclusively|merely|just)\b)[a-z]+ly)\s+)*"
                        r"(?:used|adopted|assumed|employed|modeled|modelled|applied|fitted|fit|estimated|reported|standard|common|routine|customary|prevalent)\s+)?"
                        + _for_items_opt
                        + r"(?:(?P<ppl_only>" + _ppl_restr_adv_pat + r"\s+)|(?P<ppl_pre_both>(?:both|either|neither)\s+)|(?:" + _ppl_freq_adv_pat + r"\s+))?"
                        r"(?:in|across|from|under|among|within|throughout|by)\s+(?P<ppl_both>(?:both|either|neither)\s+)?"
                        + prior_lit_post_obj_pat
                        + r"\b)",
                        re.IGNORECASE,
                    )
                    post_neg_re = re.compile(
                        r"^\s+(?:neither\b|(?:in|across|from|under|among|within|throughout|by|for|on)\s+neither\b|"
                        r"(?:(?:in|across|from|under|among|within|throughout|by|for|on)\s+)?" + _scope_either_or_pat + r"|"
                        + _coord_curr_pp_core + r"\s*,?\s*or\b|"
                        r"(?:" + _be_aux_pat + r"|has|have|had|can|could|would|should|may|might)\s+"
                        + _ppl_adv_no_overlap + r"{0,2}(?:(?:not|never|neither)\b|" + _scope_either_or_pat + r")|cannot\b|"
                        r"(?:" + _be_aux_pat + r"\s+"
                        + _ppl_adv_no_overlap + r"*(?:used|adopted|assumed|employed|modeled|modelled|applied|fitted|fit|estimated|reported|standard|common|routine|customary|prevalent)\s+"
                        + _for_items_opt
                        + r"(?:neither\b|(?:in|across|from|under|among|within|throughout|by|for|on)\s+neither\b|"
                        r"(?:(?:in|across|from|under|among|within|throughout|by|for|on)\s+)?" + _scope_either_or_pat + r"|"
                        + _coord_curr_pp_core + r"\s*,?\s*or\b))|"
                        r"(?:" + _be_aux_pat + r")\s+" + _ppl_adv_no_overlap + r"{0,2}(?:either\s+(?:(?!(?:used|adopted|applied|employed|retained|fitted|estimated|and|or)\b)[a-z0-9-]+(?![a-z0-9-])\s+(?:(?!(?:and|or)\b)[a-z0-9-]+(?![a-z0-9-])\s+){0,5}or\s+)?)?(?:rejected|avoided|inappropriate|untenable|implausible|invalid|biased|misspecified|inadequate|indefensible|misleading)\b|"
                        r"(?:either\s+)?(?:(?:can|could|would|should|may|might|will|does|do|did)\s+)?(?:either\s+)?"
                        r"(?:(?:[a-z]+ly|often|always|sometimes|seldom)\s+){0,2}(?:either\s+)?"
                        r"(?:understates?|understate|underestimated?|underestimate|biases?|bias|inflates?|inflate|"
                        r"distorts?|distort|ignores?|ignore|violates?|violate|misstates?|misstate|overstates?|overstate|"
                        r"compromises?|compromise|undermines?|undermine|invalidates?|invalidate)\b)",
                        re.IGNORECASE,
                    )
                    inline_prior_lit_re = re.compile(
                        r"\b(?:(?P<ind_only>" + _ppl_restr_adv_pat + r"\s+)|(?P<ind_pre_both>both\s+)|(?:" + _ppl_freq_adv_pat + r"\s+))?"
                        r"(?:in|across|from|under|among|within|throughout|by)\s+(?P<ind_both>both\s+)?"
                        + prior_lit_post_obj_pat
                        + r"\b",
                        re.IGNORECASE,
                    )
                    m_ind_nonrestr_re = re.compile(
                        r",\s*(?:which|who|whom|whose)\b[^.!?;:,]{1,100},\s*",
                        re.IGNORECASE,
                    )
                    m_ind_scope_or_re = re.compile(
                        r"\b" + _scope_either_or_pat + r"|" + _coord_curr_pp_core + r"\s*,?\s*or\b",
                        re.IGNORECASE,
                    )
                    _intro_subord_body_pat = (
                        r"(?:(?:because|since|although|though|even\s+though|while|whereas|with|without|"
                        r"given|despite|when|once|following|consistent\s+with|in\s+line\s+with|"
                        r"in\s+keeping\s+with|as\s+in|building\s+on|drawing\s+on|adapted\s+from|"
                        r"unlike|rather\s+than|instead\s+of|in\s+contrast\s+to|contrary\s+to|"
                        r"compared\s+(?:with|to)|relative\s+to|similar\s+to|as)\b|"
                        r"(?:under|in|for|across|among|within|from)\b(?!(?:[^.!?;:,]{0,80}\b" + prior_lit_core_pat + r"\b)))"
                        r"[^.!?;:,]{1,140}(?:,\s*(?:(?:and|or)\s+)?litcite\b[^.!?;:,]{0,40})*"
                        r"(?:,\s*(?:however|therefore|thus|moreover|furthermore|nevertheless|nonetheless|instead|"
                        r"in\s+practice|in\s+fact|of\s+course|for\s+example|in\s+turn|by\s+contrast))?,\s+"
                        r"(?!(?:which|who|whom|whose|where|and|or|nor)\b)"
                    )
                    intro_subord_bos_re = re.compile(
                        r"(?P<punc>^\s*|[.!?;:]['\")\]}]*\s*)" + disc_open_opt + _intro_subord_body_pat,
                        re.IGNORECASE,
                    )
                    intro_subord_mid_re = re.compile(
                        r"(?P<punc>[.!?;:]['\")\]}]*\s*)" + disc_open_opt + _intro_subord_body_pat,
                        re.IGNORECASE,
                    )
                    intro_prep_before_pl_re = re.compile(
                        r"(?:^\s*|[.!?;:]['\")\]}]*\s*)"
                        + disc_open_opt
                        + r"(?:(?:unlike|following|consistent\s+with|in\s+line\s+with|"
                        r"in\s+keeping\s+with|as\s+in|building\s+on|drawing\s+on|adapted\s+from|"
                        r"rather\s+than|instead\s+of|in\s+contrast\s+to|contrary\s+to|"
                        r"compared\s+(?:with|to)|relative\s+to|similar\s+to|with|without|given|despite|"
                        r"in|across|under|among|within|from)"
                        r"(?:\s+[^.!?;:,]{1,80}?\s+(?:as\s+in|in|from|by|with|to))?)\s+$",
                        re.IGNORECASE,
                    )
                    pl_nonrestr_strip_re = re.compile(
                        r"(?P<pl_head>" + prior_lit_active_head_pat + r")"
                        r"\s*,\s*(?:(?:in|under|within|across)\s+which|which|who|whom|whose|where)\b(?:(?!" + prior_lit_forbid_curr_pat + r")[^.!?;:,]){1,100},\s*",
                        re.IGNORECASE,
                    )
                    curr_nonrestr_strip_re = re.compile(
                        r"(\b(?:(?:this|the\s+present|the\s+current|our)\s+(?:study|paper|manuscript|analysis|investigation|article|report)|"
                        r"(?:ordinal|categorical|unweighted|single-group|one-factor|single-factor|item)\s+(?:cfa|wlsmv|estimation|calibration|models?|analyses|analysis)))"
                        r"\s*,\s*(?:(?:in|under|within|across)\s+which|which|who|whom|whose|where)\b[^.!?;:,]{1,100},\s*",
                        re.IGNORECASE,
                    )
                    closed_nonrestr_rel_re = re.compile(
                        r",\s*(?:(?:in|under|within|across)\s+which|which|who|whom|whose|where)\b[^.!?;:,]{1,100},\s*",
                        re.IGNORECASE,
                    )
                    isub_rem_forbid_re = re.compile(
                        r",\s*(?:and|or|nor)\s*(?:(?:the|a|an|all|any|such|naive|simple|standard|conventional|unweighted|pooled)\s+)*$|"
                        r"\b(?:which|who|whom|whose)\b|"
                        r"\b(?:study|studies|work|research|papers?|models?|analyses|analysis|authors?)\s+that\b",
                        re.IGNORECASE,
                    )
                    curr_after_cma_re = re.compile(
                        r"^\s*(?:(?:this|the\s+present|the\s+current|our)\s+(?:study|paper|manuscript|analysis|investigation|article|report)|we\b|here\b|in\s+(?:this|the\s+present|the\s+current|our)\b)",
                        re.IGNORECASE,
                    )
                    prior_lit_core_find_re = re.compile(r"\b" + prior_lit_core_pat, re.IGNORECASE)
                    prior_lit_intro_pp_verb_re = re.compile(
                        r"^\s*" + disc_open_opt + r"(?:in|across|under|among|within|from)\s+" + prior_lit_core_pat + prior_lit_tail_body + r"\s*,\s*" + prior_lit_post_pp_verb_opt + r"$",
                        re.IGNORECASE,
                    )
                    prior_lit_intro_pp_part_re = re.compile(
                        r"^\s*" + disc_open_opt + r"(?:in|across|under|among|within|from)\s+" + prior_lit_core_pat + prior_lit_tail_body + r"\s*,\s*"
                        + r"(?:" + prior_lit_post_pp_subj_core + prior_lit_obj_np_bridge_opt
                        + r"(?:" + prior_lit_coord_vp1_pat + r"(?:" + prior_lit_aux_use_pat + r")?|\s+" + prior_lit_aux_use_pat + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*))?$",
                        re.IGNORECASE,
                    )
                    prior_lit_intro_pp_np_re = re.compile(
                        r"^\s*" + disc_open_opt + r"(?:in|across|under|among|within|from)\s+" + prior_lit_core_pat + prior_lit_tail_body + r"\s*,\s*" + prior_lit_post_pp_np_opt + r"$",
                        re.IGNORECASE,
                    )
                    prior_lit_act_verb_re = re.compile(
                        prior_lit_active_head_pat
                        + prior_lit_obj_rel_bridge_opt
                        + r"(?:" + prior_lit_coord_vp1_pat + r"(?:" + prior_lit_aux_use_pat + r")?|\s+" + prior_lit_aux_use_pat + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*)$",
                        re.IGNORECASE,
                    )
                    prior_lit_act_part_re = re.compile(
                        prior_lit_active_head_pat
                        + prior_lit_obj_np_bridge_opt
                        + r"(?:" + prior_lit_coord_vp1_pat + r"(?:" + prior_lit_aux_use_pat + r")?|\s+" + prior_lit_aux_use_pat + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*)$",
                        re.IGNORECASE,
                    )
                    prior_lit_act_np_re = re.compile(
                        prior_lit_active_head_pat
                        + prior_lit_obj_np_bridge_opt
                        + r"(?:" + prior_lit_coord_vp1_pat + prior_lit_aux_use_pat
                        + r"|\s+" + prior_lit_aux_use_pat + r"(?:(?!" + prior_lit_forbid_curr_pat + r")[^.!?;:,]){1,100}?\s+(?:and|or)\s+"
                        + r"|\s+" + prior_lit_aux_use_pat
                        + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*)$",
                        re.IGNORECASE,
                    )
                    prior_lit_act_noun_re = re.compile(
                        prior_lit_active_head_pat
                        + prior_lit_obj_rel_bridge_opt
                        + r"(?:" + prior_lit_coord_vp1_pat + prior_lit_aux_use_pat + r"|\s+" + prior_lit_aux_use_pat + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*)$",
                        re.IGNORECASE,
                    )
                    prior_lit_head_end_re = re.compile(
                        prior_lit_active_head_pat
                        + r"(?:\s+" + prior_lit_aux_use_pat + r"|\s+(?:(?:have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also)\s+)*)$",
                        re.IGNORECASE,
                    )
                    prior_lit_rel_near_end_re = re.compile(r"\b(?:which|who|that|where)\b", re.IGNORECASE)
                    prior_lit_end_and_or_re = re.compile(r"\b(?:and|or)\s*$", re.IGNORECASE)
                    prior_lit_aux_use_search_re = re.compile(r"\b" + prior_lit_aux_use_pat, re.IGNORECASE)
                    prior_lit_forbid_curr_re = re.compile(prior_lit_forbid_curr_pat, re.IGNORECASE)
                    prior_lit_subord_reopen_re = re.compile(
                        r"\b(?:that|which|who|where|whereas|while|although|though|even\s+though|because|since|when|once)\b",
                        re.IGNORECASE,
                    )
                    prior_lit_rel_prep_end_re = re.compile(r"\b(?:in|under|within|across)\s+$", re.IGNORECASE)
                    _coord_pres_adv_opt = r"(?>(?:(?:also|still|here|instead|therefore|thus|then)\s+)*)"
                    prior_lit_coord_and_adv_end_re = re.compile(
                        r"\band\s+" + _coord_pres_adv_opt + r"$",
                        re.IGNORECASE,
                    )
                    prior_lit_coord_pres_base_re = re.compile(
                        r"\band\s+" + _coord_pres_adv_opt
                        + r"(?:(?:model|treat|view|regard)\s+(?:the\s+)?(?:[a-z0-9-]+\s+){0,3}?as|"
                        r"use|adopt|employ|assume|rely\s+on|fit|estimate|model|treat|apply|conduct|perform|run|report)\s+$",
                        re.IGNORECASE,
                    )
                    prior_lit_coord_pres_3sg_re = re.compile(
                        r"\band\s+" + _coord_pres_adv_opt
                        + r"(?:(?:models|treats|views|regards)\s+(?:the\s+)?(?:[a-z0-9-]+\s+){0,3}?as|"
                        r"uses|adopts|employs|assumes|relies\s+on|fits|estimates|models|treats|applies|conducts|performs|runs|reports)\s+$",
                        re.IGNORECASE,
                    )
                    prior_lit_head_noun_re = re.compile(r"\b" + prior_lit_core_pat, re.IGNORECASE)
                    prior_lit_act_prefix_re = re.compile(
                        r"^(?:\s*(?:[.!?;:,]['\")\]}]*\s*)?"
                        + disc_open_opt
                        + r"(?:(?:the|these|those|such|most|many|several|some|numerous|various|all|both|other|early)\s+){0,2}"
                        r"|.*\b(?:that|where|whereas|while|although|though|even\s+though|because|since|when|once)\s+"
                        r"(?:(?:the|these|those|such|most|many|several|some|numerous|various|all|both|other|early)\s+){0,2})$",
                        re.IGNORECASE,
                    )
                    prior_lit_complex_tail_end_re = re.compile(
                        r"(?:,\s*$|\b(?:as|on|with|under|via|through|use|used|uses|using|adopt|adopted|adopts|adopting|"
                        r"employ(?:ed|s|ing)?|assume|assumed|assumes|assuming|fit|fits|fitted|fitting|estimat(?:ed|es|ing)|"
                        r"ran|run|running|conduct(?:ed|s|ing)?|perform(?:ed|s|ing)?|appl(?:ied|ies|ying)|report(?:ed|s|ing)?|"
                        r"have|has|had|still|then|often|typically|commonly|traditionally|frequently|generally|routinely|previously|also|and|or|"
                        + prior_lit_obj_head_nouns
                        + r")\s*$)",
                        re.IGNORECASE,
                    )

                    def _sub_pre_matches_prior_lit(
                        sub_s: str, starts_part: bool, starts_verb: bool, is_np: bool, ind_lc: str = ""
                    ) -> bool:
                        raw_pl_starts = [m_pc.start() for m_pc in prior_lit_core_find_re.finditer(sub_s)]
                        if not raw_pl_starts:
                            return False
                        intro_re = (
                            prior_lit_intro_pp_part_re
                            if starts_part
                            else (prior_lit_intro_pp_np_re if is_np else prior_lit_intro_pp_verb_re)
                        )
                        if "," in sub_s and intro_re.match(sub_s) is not None:
                            return True
                        ends_and_or = prior_lit_end_and_or_re.search(sub_s) is not None
                        ind_pres_base = ind_lc.startswith("treat ")
                        ind_pres_3sg = ind_lc.startswith("treats ")
                        pl_starts: list[int] = []
                        skip_rel_subj_until = -1
                        rel_eval_cache: dict[tuple[int, bool, str], tuple[str, int]] = {}
                        for p_st in raw_pl_starts:
                            if p_st < skip_rel_subj_until:
                                continue
                            m_fc = prior_lit_forbid_curr_re.search(sub_s, 0, p_st)
                            if m_fc is not None and prior_lit_subord_reopen_re.search(sub_s, m_fc.end(), p_st) is None:
                                m_rel_fc = prior_lit_rel_near_end_re.search(sub_s, p_st)
                                if m_rel_fc is None:
                                    continue
                                after_rel = sub_s[m_rel_fc.end() :]
                                after_ends_and_adv = ends_and_or or prior_lit_coord_and_adv_end_re.search(after_rel) is not None
                                has_pres_base_cv = (
                                    (after_ends_and_adv and ind_pres_base)
                                    or prior_lit_coord_pres_base_re.search(after_rel) is not None
                                )
                                has_pres_3sg_cv = (
                                    (after_ends_and_adv and ind_pres_3sg)
                                    or prior_lit_coord_pres_3sg_re.search(after_rel) is not None
                                )
                                if has_pres_base_cv or has_pres_3sg_cv:
                                    rel_kw_lc = m_rel_fc.group(0).lower()
                                    is_loc_rel = rel_kw_lc == "where" or prior_lit_rel_prep_end_re.search(sub_s, p_st, m_rel_fc.start()) is not None
                                    cache_k = (m_rel_fc.start(), is_loc_rel, rel_kw_lc)
                                    cached_rel = rel_eval_cache.get(cache_k)
                                    if cached_rel is None:
                                        rk_c, rend_rel = _classify_jf_rel_clause(after_rel, is_loc_rel, rel_kw_lc)
                                        cached_rel = (rk_c, (m_rel_fc.end() + rend_rel) if rend_rel >= 0 else -1)
                                        rel_eval_cache[cache_k] = cached_rel
                                    rk, rend = cached_rel
                                    if rk == "past":
                                        skip_rel_subj_until = max(skip_rel_subj_until, rend)
                                        continue
                                    elif rk == "inner_pl":
                                        if has_pres_3sg_cv and not has_pres_base_cv:
                                            skip_rel_subj_until = max(skip_rel_subj_until, rend)
                                            continue
                                    elif rk == "inner_3sg":
                                        if has_pres_base_cv and not has_pres_3sg_cv:
                                            skip_rel_subj_until = max(skip_rel_subj_until, rend)
                                            continue
                                    elif rk == "lead_pl":
                                        if has_pres_3sg_cv and not has_pres_base_cv:
                                            continue
                                    elif rk == "lead_3sg":
                                        if has_pres_base_cv and not has_pres_3sg_cv:
                                            continue
                                    elif not is_loc_rel:
                                        m_hn = prior_lit_head_noun_re.match(sub_s, p_st, m_rel_fc.start())
                                        hn_last = m_hn.group(0).split()[-1].lower() if m_hn is not None else ""
                                        if has_pres_3sg_cv and hn_last in ("studies", "analyses", "papers", "authors", "models"):
                                            continue
                                        if has_pres_base_cv and hn_last in ("study", "work", "research", "analysis", "paper", "literature", "author", "model"):
                                            continue
                            pl_starts.append(p_st)
                        if not pl_starts:
                            return False
                        for p_st in reversed(pl_starts):
                            if prior_lit_head_end_re.match(sub_s, p_st) is not None:
                                return True
                        tail_115 = sub_s[-115:] if len(sub_s) > 115 else sub_s
                        can_match_complex = bool(
                            prior_lit_rel_near_end_re.search(tail_115)
                            or prior_lit_complex_tail_end_re.search(sub_s)
                        )
                        if not can_match_complex:
                            return False
                        if ends_and_or and not (starts_part or starts_verb):
                            if not is_np:
                                return False
                        act_re = (
                            prior_lit_act_part_re
                            if starts_part
                            else (
                                prior_lit_act_verb_re
                                if starts_verb
                                else (prior_lit_act_np_re if is_np else prior_lit_act_noun_re)
                            )
                        )
                        for p_st in reversed(pl_starts):
                            has_rel_after = prior_lit_rel_near_end_re.search(sub_s, p_st) is not None
                            if not has_rel_after and prior_lit_act_prefix_re.match(sub_s, 0, p_st) is None:
                                continue
                            has_au_after = prior_lit_aux_use_search_re.search(sub_s, p_st) is not None
                            if ends_and_or and is_np:
                                m_au = prior_lit_aux_use_search_re.search(sub_s, p_st)
                                if m_au is None or prior_lit_forbid_curr_re.search(sub_s, m_au.end()) is not None:
                                    continue
                            elif not has_rel_after and not has_au_after and not ends_and_or and (len(sub_s) - p_st) > 185:
                                continue
                            if act_re.match(sub_s, p_st) is not None:
                                return True
                        return False

                    for m_ind in pos_indep_re.finditer(method_text):
                        m_ind_core = m_ind_nonrestr_re.sub(" ", m_ind.group(0))
                        if neg_contrast_re.search(m_ind_core) or m_ind_scope_or_re.search(m_ind_core):
                            continue
                        m_ind_pl = inline_prior_lit_re.search(m_ind_core)
                        if m_ind_pl is not None:
                            if m_ind_pl.group("ind_only"):
                                continue
                            ind_has_both = bool(m_ind_pl.group("ind_pre_both") or m_ind_pl.group("ind_both"))
                            if not (
                                coord_curr_both_inline_re.search(m_ind_core[m_ind_pl.end() :])
                                if ind_has_both
                                else coord_curr_inline_re.search(m_ind_core[m_ind_pl.end() :])
                            ):
                                continue
                        post_sent_rem = re.split(
                            r"[.!?;:]",
                            method_text[m_ind.end() : min(len(method_text), m_ind.end() + 260)],
                            maxsplit=1,
                        )[0]
                        post_seg = post_sent_rem.split(",", 1)[0][:180]
                        if post_neg_re.search(post_sent_rem[:220]):
                            continue
                        m_ppl = post_prior_lit_re.search(post_seg)
                        if m_ppl is not None:
                            if m_ppl.group("ppl_only") or m_ppl.group("ppl_v_only"):
                                continue
                            after_ppl = post_sent_rem[m_ppl.end() :]
                            correl_op = (
                                (m_ppl.group("ppl_both") or m_ppl.group("ppl_pre_both") or "")
                                .strip()
                                .lower()
                            )
                            has_curr_coord = (
                                bool(coord_curr_both_post_re.match(after_ppl))
                                if correl_op == "both"
                                else (False if correl_op else bool(coord_curr_post_re.match(after_ppl)))
                            )
                            if not has_curr_coord:
                                continue
                        win_lo_raw = max(0, m_ind.start() - 260)
                        raw_window = method_text[win_lo_raw : m_ind.start()]
                        last_punc_rel = max((raw_window.rfind(ch) for ch in ".!?;:"), default=-1)
                        win_lo = (win_lo_raw + last_punc_rel) if last_punc_rel >= 0 else win_lo_raw
                        intro_subord_re = intro_subord_bos_re if win_lo == 0 else intro_subord_mid_re
                        raw_pre = method_text[win_lo : m_ind.start()]
                        if "," in raw_pre and prior_lit_core_find_re.search(raw_pre) is not None:
                            raw_pre = pl_nonrestr_strip_re.sub(
                                lambda m_pr: (
                                    m_pr.group("pl_head") + ", "
                                    if intro_prep_before_pl_re.search(raw_pre[: m_pr.start()])
                                    else m_pr.group("pl_head") + " "
                                ),
                                raw_pre,
                            )
                        if "," in raw_pre:
                            raw_pre = curr_nonrestr_strip_re.sub(r"\1 ", raw_pre)
                            for m_isub in reversed(list(intro_subord_re.finditer(raw_pre))):
                                rem_after_isub = raw_pre[m_isub.end() :]
                                if any(ch in rem_after_isub for ch in ".!?;:"):
                                    continue
                                rem_check = closed_nonrestr_rel_re.sub(" ", rem_after_isub)
                                if not isub_rem_forbid_re.search(rem_check):
                                    raw_pre = raw_pre[: m_isub.start()] + m_isub.group("punc") + rem_after_isub
                                    break
                        pre_clean = paren_adv_re.sub(" ", raw_pre) if "," in raw_pre else raw_pre
                        ctx_clean = pre_clean + method_text[
                            m_ind.start() : min(len(method_text), m_ind.end() + 45)
                        ]
                        last_split = 0
                        for sp in clause_split_re.finditer(ctx_clean):
                            if sp.end() <= len(pre_clean):
                                seg_before_comma = pre_clean[last_split : sp.start()]
                                if sp.group(0).startswith(",") and not sp.group("conj") and prior_lit_intro_pp_re.match(seg_before_comma):
                                    continue
                                if (
                                    sp.group(0).startswith(",")
                                    and (sp.group("conj") or "").strip().lower() in ("and", "or")
                                    and prior_lit_serial_prefix_re.search(seg_before_comma)
                                    and not curr_after_cma_re.match(ctx_clean[sp.end() :])
                                ):
                                    continue
                                if (
                                    sp.group(0).startswith(",")
                                    and (
                                        not sp.group("conj")
                                        or "," not in seg_before_comma
                                    )
                                    and re.search(
                                        r"\b(?:if|unless|whether)\b",
                                        seg_before_comma,
                                        re.IGNORECASE,
                                    )
                                ):
                                    continue
                                last_split = sp.end()
                        sub_pre = pre_clean[last_split:]
                        m_ind_g0_lc = m_ind.group(0).lower()
                        m_ind_starts_part = m_ind_g0_lc.startswith("treating")
                        m_ind_starts_verb = m_ind_g0_lc.startswith(("treat ", "treats ", "treated "))
                        m_ind_is_np = m_ind_g0_lc.startswith(("single-level", "independent observation"))
                        if not neg_contrast_re.search(sub_pre) and not _sub_pre_matches_prior_lit(
                            sub_pre, m_ind_starts_part, m_ind_starts_verb, m_ind_is_np, m_ind_g0_lc
                        ):
                            clustering = m_ind
                            break
        if not weights:
            _add(
                findings,
                "JF_METHOD_NO_WEIGHTS",
                ERROR,
                "the method section never says how survey weights were handled "
                "(stating that they were not used counts)",
            )
        if not clustering:
            _add(
                findings,
                "JF_METHOD_NO_CLUSTERING",
                ERROR,
                "the method section never says how clustering was handled "
                "(stating that observations were treated as independent counts)",
            )

    if _first_section(sections, _RESULTS_TITLES) is None:
        _add(findings, "JF_MISSING_RESULTS", ERROR, "no results section")

    discussion = _first_section(sections, _DISCUSSION_TITLES)
    if discussion is None:
        _add(findings, "JF_MISSING_DISCUSSION", ERROR, "no discussion section")
    else:
        discussion_headings = " ".join(
            strip_tex_commands(m.group(2))
            for m in _HEADING_RE.finditer(_strip_comments(discussion[1]))
        )
        discussion_text = (
            _strip_tex(discussion[1]) + " " + discussion_headings
        ).lower()
        if not re.search(r"\b(implication|contribution|practical significance)\w*", discussion_text):
            _add(
                findings,
                "JF_DISCUSSION_NO_IMPLICATIONS",
                WARNING,
                "the discussion states no implications",
            )
        if not re.search(r"\blimitation\w*\b", discussion_text) and not any(
            "limitation" in title for title in titles
        ):
            _add(
                findings,
                "JF_DISCUSSION_NO_LIMITATIONS",
                ERROR,
                "the discussion states no limitations",
            )
        if not re.search(r"\bfuture (?:work|research|studies)\b", discussion_text) and not any(
            "future" in title for title in titles
        ):
            _add(
                findings,
                "JF_DISCUSSION_NO_FUTURE_WORK",
                WARNING,
                "the discussion states no future work",
            )

    has_references = (
        _first_section(sections, _REFERENCES_TITLES) is not None
        or r"\bibliography{" in tex
        or r"\printbibliography" in tex
        or bool(entries)
    )
    if not has_references:
        _add(findings, "JF_MISSING_REFERENCES", ERROR, "no reference list")

    n_tables = len(re.findall(r"\\begin\{table\*?\}", tex))
    # Generated tables are pulled in with \input, not inlined; a paper with
    # two generated tables is not a paper with none.
    n_tables += len(re.findall(r"\\input\{tables/[^}]+\}", tex))
    n_figures = len(re.findall(r"\\begin\{figure\*?\}", tex))
    if n_tables == 0:
        _add(findings, "JF_NO_TABLES", WARNING, "no tables")
    if n_figures == 0:
        _add(findings, "JF_NO_FIGURES", WARNING, "no figures")

    # -- length --------------------------------------------------------
    body_words = _words(_plain_body(tex))
    abstract_words = _words(abstract_text)
    limit_max = getattr(profile, "body_words_max", None) if profile is not None else None
    limit_min = getattr(profile, "body_words_min", None) if profile is not None else None
    abstract_max = getattr(profile, "abstract_words_max", None) if profile is not None else None
    verified = bool(getattr(profile, "limits_verified", False)) if profile is not None else False

    if limit_max and body_words > int(limit_max):
        _add(
            findings,
            "JF_WORDS_OVER_LIMIT",
            ERROR,
            f"{body_words} body words exceeds the venue limit of {limit_max}",
        )
    if limit_min and body_words < int(limit_min):
        # A WARNING, deliberately: the venue states a target band, not a
        # rejection threshold. Exceeding the stated maximum is a formatting
        # violation the venue rejects; being under the band is a quality
        # question for a reviewer, and calling it an error would put every
        # short paper in the same bucket as an ACM submission.
        _add(
            findings,
            "JF_WORDS_UNDER_LIMIT",
            WARNING,
            f"{body_words} body words is below the venue's target band of {limit_min}",
        )
    if abstract_max and abstract_words > int(abstract_max):
        _add(
            findings,
            "JF_ABSTRACT_OVER_LIMIT",
            ERROR,
            f"{abstract_words} abstract words exceeds the venue limit of {abstract_max}",
        )
    if profile is not None and not verified:
        _add(
            findings,
            "JF_LIMITS_UNVERIFIED",
            WARNING,
            "the venue's length limits are UNVERIFIED (APA 7 defaults); "
            f"measured {body_words} body words, {abstract_words} abstract words",
        )

    metrics: dict[str, Any] = {
        "documentclass": klass,
        "required_class": required_class,
        "body_words": body_words,
        "abstract_words": abstract_words,
        "n_tables": n_tables,
        "n_figures": n_figures,
        "n_sections": len(sections),
        "sections": [t for t, _ in sections],
        "bibliography_style": style,
        "n_bibliography_entries": len(entries)
        or (len(re.findall(r"^@", bib or "", re.M)) or None),
        "running_head": head["text"],
        "running_head_chars": head["chars"],
        "running_head_truncated": head["truncated"],
        "running_head_source": head["source"],
        "duplicate_headings": [d["title"] for d in structure["duplicates"]],
        "limitations_headings": [h["title"] for h in structure["limitations"]],
        "future_headings": [h["title"] for h in structure["futures"]],
        "n_headings": len(structure["headings"]),
        "study_overuse": [
            {"key": row["key"], "count": row["count"], "sections": row["sections"]}
            for row in overuse[:20]
        ],
        "body_words_max": int(limit_max) if limit_max else None,
        "body_words_min": int(limit_min) if limit_min else None,
        "abstract_words_max": int(abstract_max) if abstract_max else None,
        "limits_verified": verified,
    }
    return JournalFormatReport(
        venue=venue, style="journal", findings=tuple(findings), metrics=metrics
    )


def strip_acm_commands(tex: str) -> tuple[str, int]:
    r"""Remove \Description{...} from a journal manuscript, keeping the text.

    acmart's \Description carries a figure's alternative text. The journal
    template defines it as a no-op so a manuscript cannot fail to compile, but
    it is an ACM construct and the journal-format check flags it. Rather than
    fail every journal paper with a figure, the Writer converts it to a LaTeX
    comment: the accessibility text survives in the source, typeset output
    changes by nothing, and the check stays honest.
    """
    removed = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal removed
        removed += 1
        return "% alt text (acmart \\Description, not typeset in APA): " + match.group(1)

    cleaned = re.sub(r"\\Description\s*\{([^{}]*)\}", _replace, tex)
    return cleaned, removed
