"""Phase 1f section 6: bibliography authors, E-value, canon and retrieval.

H11: an affiliation token must never become an author, and a compound surname
must not be printed as a one-letter family. The fixtures are the two entries
the owner named from the Phase 1e production runs:

* rev0_CAL_r2 b70bf511c2c1324638d178d9ffde9722ee621125
  author = {Prem Prasad Dahal and Laxmi G. C.}
  printed as "Dahal, P. P., & C., L. G. (2025)";

* rev2_ITR_r2 6ea7408a2b77cf76ae467b311cef2d2bd75cd8b0
  author = {Andong Wang and ... and Shu Yang North Carolina State University
            and Indiana University and U. Maryland and California State
            University and Long Beach}
  printed as "Zhang, Y.-S., University, S. Y. N. C. S., ... & Beach, L.".

The tests are offline: the fake transport replays the Crossref/OpenAlex records
that the live run resolved (the real DOIs are in the fixtures).
"""
from __future__ import annotations

import json
from typing import Any

import pytest

from src.bibliography import (
    BibliographyRecord,
    build_bibliography,
    enrich_with_crossref,
    format_author_list,
    record_from_crossref,
    record_from_openalex_work,
    record_from_reference,
    same_work,
)
from src.reference_resolver import (
    Reference,
    authors_need_repair,
    normalize_author_list,
    normalize_person_name,
    own_author_families,
    parse_bibtex,
)

# ---------------------------------------------------------------------------
# Fixtures: the two H11 production entries, verbatim author values
# ---------------------------------------------------------------------------

H11_CAL_KEY = "b70bf511c2c1324638d178d9ffde9722ee621125"
H11_CAL_AUTHORS = ("Prem Prasad Dahal", "Laxmi G. C.")
H11_CAL_TITLE = (
    "Perception of Mathematics Self-Efficacy and Its Role in Academic "
    "Achievement: A Systematic Review"
)
H11_CAL_DOI = "10.3126/mefc.v10i1.90995"

H11_ITR_KEY = "6ea7408a2b77cf76ae467b311cef2d2bd75cd8b0"
H11_ITR_AUTHORS = (
    "Andong Wang",
    "Kelly Wentzlof",
    "John W. Rajala",
    "M. Green",
    "Yun-Shu Zhang",
    "Shu Yang North Carolina State University",
    "Indiana University",
    "U. Maryland",
    "California State University",
    "Long Beach",
)
H11_ITR_TITLE = (
    "Transfer Learning for Individualized Treatment Rules: Application to "
    "Sepsis Patients Data from eICU-CRD and MIMIC-III Databases"
)
H11_ITR_DOI = "10.6339/25-jds1193"
H11_ITR_AUTHOR_NAMES = (
    "Andong Wang",
    "Kelly Wentzlof",
    "Johnny Rajala",
    "Miontranese Green",
    "Yunshu Zhang",
    "Shu Yang",
)

#: Real Crossref records for the two works, as the live lookup returned them
#: (2026-11-03). The author family/given pairs are the authoritative data.
CROSSREF_CAL = {
    "DOI": H11_CAL_DOI,
    "title": [
        "Perception of Mathematics Self-Efficacy and Its Role in Academic "
        "Achievement: A Systematic Review"
    ],
    "author": [
        {"given": "Prem Prasad", "family": "Dahal"},
        {"given": "Laxmi", "family": "G. C."},
    ],
    "issued": {"date-parts": [[2025, 9, 29]]},
    "container-title": ["Mathematics Education Forum Chitwan"],
    "type": "journal-article",
}

CROSSREF_ITR = {
    "DOI": H11_ITR_DOI,
    "title": [
        "Transfer Learning for Individualized Treatment Rules with "
        "Application to Sepsis Patients Data"
    ],
    "author": [
        {"given": "Andong", "family": "Wang"},
        {"given": "Kelly", "family": "Wentzlof"},
        {"given": "Johnny", "family": "Rajala"},
        {"given": "Miontranese", "family": "Green"},
        {"given": "Dr.Yunshu", "family": "Zhang"},
        {"given": "Dr.Shu", "family": "Yang"},
    ],
    "issued": {"date-parts": [[2025, 8, 7]]},
    "container-title": ["Journal of Data Science"],
    "page": "703-720",
    "type": "journal-article",
}

OPENALEX_ITR = {
    "id": "https://openalex.org/W4413254243",
    "title": (
        "Transfer Learning for Individualized Treatment Rules with "
        "Application to Sepsis Patients Data"
    ),
    "publication_year": 2025,
    "type": "article",
    "doi": "https://doi.org/" + H11_ITR_DOI,
    "authorships": [
        {
            "author": {"display_name": name},
            # Hostile institution fields: these must never become authors.
            "institutions": [
                {
                    "display_name": "North Carolina State University",
                    "type": "education",
                }
            ],
            "raw_affiliation_strings": [
                "Department of Statistics, North Carolina State University",
                "California State University, Long Beach",
            ],
            "raw_author_name": name,
        }
        for name in H11_ITR_AUTHOR_NAMES
    ],
    "primary_location": {
        "source": {
            "display_name": "Journal of Data Science",
            "host_organization_name": "School of Statistics, Renmin University",
        }
    },
    "biblio": {"volume": "23", "issue": "4", "first_page": "703", "last_page": "720"},
}

#: Two corrected entries from the real runs: a verified seed article and a
#: Crossref-rebuilt methods reference. Their author lists were already right
#: before the fix; the fix must keep them right.
CORRECTED_REAL_ENTRIES = {
    "seed_vanderweele_ding2017": {
        "raw_authors": ("Tyler J. VanderWeele", "Peng Ding"),
        "expected": "VanderWeele, Tyler J. and Ding, Peng",
    },
    "seed_meredith1993": {
        "raw_authors": ("Meredith, William",),
        "expected": "Meredith, William",
    },
}


def _reference(
    key: str,
    title: str,
    authors: tuple[str, ...],
    year: int,
    *,
    doi: str = "",
    journal: str = "",
    entry_type: str = "misc",
) -> Reference:
    raw = {"title": title, "year": str(year)}
    if journal:
        raw["journal"] = journal
    if doi:
        raw["doi"] = doi
    return Reference(
        key=key,
        title=title,
        authors=tuple(authors),
        year=year,
        doi=doi or None,
        entry_type=entry_type,
        raw=raw,
    )


def _fake_transport(
    *,
    crossref_items: dict[str, list[dict[str, Any]]] | None = None,
    openalex_results: dict[str, list[dict[str, Any]]] | None = None,
) -> Any:
    """A transport that replays the two public-metadata endpoints."""
    crossref_items = crossref_items or {}
    openalex_results = openalex_results or {}
    calls: list[tuple[str, dict[str, Any]]] = []

    def transport(url: str, params: dict[str, Any]) -> tuple[str, int]:
        calls.append((url, dict(params)))
        if url.rstrip("/") == "https://api.crossref.org/works":
            query = str(params.get("query.bibliographic") or "")
            for needle, items in crossref_items.items():
                if needle.lower() in query.lower():
                    return json.dumps({"message": {"items": items}}), 200
            return json.dumps({"message": {"items": []}}), 200
        if url.rstrip("/") == "https://api.openalex.org/works":
            query = str(params.get("search") or "")
            for needle, results in openalex_results.items():
                if needle.lower() in query.lower():
                    return json.dumps({"results": results}), 200
            return json.dumps({"results": []}), 200
        return "", 404

    transport.calls = calls  # type: ignore[attr-defined]
    return transport


# ---------------------------------------------------------------------------
# H11: the raw production entries are refused by the person gate
# ---------------------------------------------------------------------------


class TestH11PersonGate:
    def test_compound_initial_family_is_a_family_not_a_one_letter_surname(self):
        canonical, rejected = normalize_author_list(H11_CAL_AUTHORS)
        assert canonical == ["Dahal, Prem Prasad", "G. C., Laxmi"]
        assert rejected == []
        # The Phase 1e production rendering came from "Given Family" order.
        assert "Laxmi G. C." not in format_author_list(H11_CAL_AUTHORS)
        assert format_author_list(H11_CAL_AUTHORS) == (
            "Dahal, Prem Prasad and G. C., Laxmi"
        )

    def test_affiliation_tokens_are_never_authors(self):
        canonical, rejected = normalize_author_list(H11_ITR_AUTHORS)
        assert canonical == [
            "Wang, Andong",
            "Wentzlof, Kelly",
            "Rajala, John W.",
            "Green, M.",
            "Zhang, Yun-Shu",
            "Yang, Shu",
        ]
        # Every refused value is an institution fragment.
        assert rejected == [
            "Indiana University",
            "U. Maryland",
            "California State University",
            "Long Beach",
        ]
        joined = " ".join(canonical).lower()
        for token in ("university", "institute", "college", "department"):
            assert token not in joined

    def test_affiliation_tail_after_a_person_is_part_of_the_institution(self):
        # "Shu Yang North Carolina State University" carries a real person and
        # an institution; the institution leaves, the person stays.
        canonical = normalize_person_name(
            "Shu Yang North Carolina State University"
        )
        assert canonical == "Yang, Shu"
        assert normalize_person_name("Indiana University") == ""
        assert normalize_person_name("U. Maryland") == ""
        assert normalize_person_name("California State University") == ""

    def test_placeholder_author_is_refused_not_printed(self):
        assert normalize_person_name("Unknown Author") == ""
        assert normalize_person_name("Author, U.") == ""
        assert normalize_person_name("Anonymous") == ""

    def test_good_names_keep_their_family(self):
        assert normalize_person_name("Prem Prasad Dahal") == "Dahal, Prem Prasad"
        assert normalize_person_name("BALFANZ, R.") == "Balfanz, R."
        assert normalize_person_name("Jan van der Berg") == "van der Berg, Jan"
        assert normalize_person_name("Dr.Yunshu Zhang") == "Zhang, Yunshu"

    def test_raw_production_values_need_repair(self):
        assert authors_need_repair(H11_CAL_AUTHORS) is False  # normalizable
        assert authors_need_repair(H11_ITR_AUTHORS) is True   # affiliation tokens
        assert authors_need_repair(()) is True


# ---------------------------------------------------------------------------
# H11: the production bibliography path (finalize rebuild) is fixed
# ---------------------------------------------------------------------------


class TestH11BibliographyRebuild:
    def test_cal_entry_prints_the_compound_family_correctly(self):
        reference = _reference(H11_CAL_KEY, H11_CAL_TITLE, H11_CAL_AUTHORS, 2025)
        records, stats = enrich_with_crossref([reference], None)
        assert stats.n_dropped == 0
        bib = build_bibliography(records)
        assert "author    = {Dahal, Prem Prasad and G. C., Laxmi}" in bib
        # The exact Phase 1e defect strings cannot be produced any more.
        assert "Laxmi G. C." not in bib
        assert "& C., L. G." not in bib

    def test_itr_entry_is_replaced_from_crossref(self):
        reference = _reference(
            H11_ITR_KEY, H11_ITR_TITLE, H11_ITR_AUTHORS, 2025
        )
        transport = _fake_transport(
            crossref_items={"Transfer learning for individualized": [CROSSREF_ITR]}
        )
        records, stats = enrich_with_crossref([reference], transport)
        assert stats.n_replaced == 1
        assert stats.n_dropped == 0
        record = records[0]
        assert record.doi == H11_ITR_DOI
        assert record.authors == (
            "Wang, Andong",
            "Wentzlof, Kelly",
            "Rajala, Johnny",
            "Green, Miontranese",
            "Zhang, Yunshu",
            "Yang, Shu",
        )
        bib = build_bibliography(records)
        author_line = [
            line for line in bib.splitlines() if line.strip().startswith("author")
        ][0]
        assert "University" not in author_line
        assert "Maryland" not in author_line
        assert "Beach" not in author_line

    def test_itr_entry_falls_back_to_openalex_display_names(self):
        reference = _reference(
            H11_ITR_KEY, H11_ITR_TITLE, H11_ITR_AUTHORS, 2025
        )
        transport = _fake_transport(
            openalex_results={
                "Transfer Learning for Individualized": [OPENALEX_ITR]
            }
        )
        records, stats = enrich_with_crossref([reference], transport)
        assert stats.n_replaced == 1
        assert records[0].author_source == "openalex_authorship_display_names"
        assert records[0].authors == (
            "Wang, Andong",
            "Wentzlof, Kelly",
            "Rajala, Johnny",
            "Green, Miontranese",
            "Zhang, Yunshu",
            "Yang, Shu",
        )
        # The hostile institution fields in the fixture never reach the authors.
        assert all("University" not in author for author in records[0].authors)

    def test_unnormalizable_entry_without_authoritative_record_is_dropped(self):
        reference = _reference(
            "affiliation_only",
            "A paper with an affiliation-only author list",
            ("Indiana University", "U. Maryland"),
            2024,
        )
        records, stats = enrich_with_crossref([reference], _fake_transport())
        assert records == []
        assert stats.n_dropped == 1
        assert stats.dropped[0]["key"] == "affiliation_only"

    def test_replacement_never_swaps_a_different_work(self):
        reference = _reference(
            H11_ITR_KEY, H11_ITR_TITLE, H11_ITR_AUTHORS, 2025
        )
        different = {
            "DOI": "10.1/other",
            "title": ["A completely different paper about sepsis and teaching"],
            "author": [{"given": "Ada", "family": "Lovelace"}],
            "issued": {"date-parts": [[2025]]},
            "type": "journal-article",
        }
        transport = _fake_transport(
            crossref_items={
                "Transfer learning for individualized": [
                    different,
                    CROSSREF_ITR,
                ]
            }
        )
        records, stats = enrich_with_crossref([reference], transport)
        assert stats.n_replaced == 1
        assert records[0].doi == H11_ITR_DOI

    def test_two_corrected_real_entries_stay_correct(self):
        for key, fixture in CORRECTED_REAL_ENTRIES.items():
            reference = _reference(
                key,
                "A real reference",
                fixture["raw_authors"],
                2017,
            )
            records, _stats = enrich_with_crossref([reference], None)
            assert records[0].authors == tuple(fixture["expected"].split(" and "))
            assert format_author_list(fixture["raw_authors"]) == fixture["expected"]

    def test_crossref_structured_authors_are_family_first(self):
        message = dict(CROSSREF_CAL)
        record = record_from_crossref(H11_CAL_KEY, message)
        assert record.authors == ("Dahal, Prem Prasad", "G. C., Laxmi")
        bib = record.bibtex()
        assert "author    = {Dahal, Prem Prasad and G. C., Laxmi}" in bib

    def test_build_bibliography_never_prints_an_institution_author(self):
        # Direct unit check of the renderer: a raw bib entry polluted with
        # affiliations must not round-trip into the reference list.
        bib = """@misc{k1,
  author    = {Andong Wang and Indiana University and Long Beach},
  title     = {A study},
  year      = {2025},
}
"""
        references = parse_bibtex(bib)
        records, _stats = enrich_with_crossref(references, None)
        assert records
        printed = build_bibliography(records)
        author_line = [
            line for line in printed.splitlines() if "author" in line
        ][0]
        assert author_line == "  author    = {Wang, Andong},"



# ---------------------------------------------------------------------------
# H12: the E-value source rule and the automatic method citation
# ---------------------------------------------------------------------------

#: The owner's two H12 snippet shapes, as the six CAU papers wrote them: an
#: E-value research question and an estimator sentence that mentions the
#: E-value with no citation. Neither is a plain-text author-year citation.
CAU_EVALUE_TEX = r"""\section{Introduction}
RQ4. How fragile is the headline estimate to unmeasured confounding, as quantified by the E-value, and what do the balance and positivity diagnostics say about the credibility of the selection-on-observables strategy in this sample?

\section{Method}
Four estimators are applied to the same analytic sample: regression adjustment marginalized over the treated distribution, one-to-one nearest-neighbor propensity-score matching, inverse probability weighting with odds weights, and augmented inverse probability weighting. It is not evidence against unmeasured confounding, and we report an E-value alongside the estimates precisely to keep that distinction visible.

\section{Results}
We report the E-value for the point estimate and for the confidence-interval bound nearest the null; the point E-value is \val{results.sensitivity.e_value}.
"""

BIB_WITH_EVALUE = """@article{seed_vanderweele_ding2017,
  author    = {VanderWeele, Tyler J. and Ding, Peng},
  title     = {Sensitivity analysis in observational research: Introducing the E-value},
  year      = {2017},
  journal   = {Annals of Internal Medicine},
  doi       = {10.7326/m16-2607},
}
"""


class TestH12EvalueCitation:
    def test_verified_seed_is_the_tree_rule_source(self):
        from src.literature_seeds import (
            evalue_interpretation_sentence,
            evalue_method_bib_key,
            evalue_method_seed,
        )

        seed = evalue_method_seed()
        assert seed is not None
        assert seed["id"] == "vanderweele_ding2017"
        assert seed["verification"]["status"] == "verified"
        assert "crossref_search" in seed["verification"]["sources"]
        assert seed["doi"] == "10.7326/m16-2607"
        assert evalue_method_bib_key(seed) == "seed_vanderweele_ding2017"
        sentence = evalue_interpretation_sentence()
        from src.methods_checks import E_VALUE_TEMPLATE

        template = " ".join(E_VALUE_TEMPLATE.split()).lower()
        for phrase in (
            "minimum strength of association",
            "risk-ratio scale",
            "unmeasured confounder",
            "not a verdict that a result is fragile",
        ):
            assert phrase in template
            assert phrase in sentence.lower()
        assert sentence.startswith(
            "The E-value is the minimum strength of association"
        )
        assert sentence.endswith("not a verdict that a result is fragile.")

    def test_auto_cite_inserted_in_every_uncited_evalue_paragraph(self):
        from src.bibliography import ensure_evalue_method_citation

        before = ensure_evalue_method_citation(CAU_EVALUE_TEX, BIB_WITH_EVALUE)
        tex, bib, record = before
        assert record["fired"] is True
        assert record["key"] == "seed_vanderweele_ding2017"
        assert record["inserted"] == 3
        assert tex.count(r"\parencite{seed_vanderweele_ding2017}") == 3
        # The research question now carries the method citation...
        rq_line = [line for line in tex.splitlines() if line.startswith("RQ4.")][0]
        assert r"\parencite{seed_vanderweele_ding2017}" in rq_line
        # ...and it is placed before the terminal punctuation, not after it.
        # Phase 1j batch 38: right after the words "E-value" (class B, a test's
        # expected value; written down in docs/b38_design.md): at the sentence's
        # end it read as the source of whatever the sentence said last.
        assert "E-value \\parencite{seed_vanderweele_ding2017}" in rq_line
        assert "?\\parencite" not in rq_line and ".\\parencite" not in rq_line
        assert rq_line.endswith("?")
        assert bib == BIB_WITH_EVALUE
        assert record["added_entry"] is False

    def test_auto_cite_adds_the_verified_entry_when_the_writer_never_cited_it(self):
        from src.bibliography import ensure_evalue_method_citation

        empty_bib = """@article{k_other,
  author    = {Lovelace, Ada},
  title     = {Another study},
  year      = {2024},
  journal   = {Journal of Testing},
  doi       = {10.1/other},
}
"""
        tex, bib, record = ensure_evalue_method_citation(CAU_EVALUE_TEX, empty_bib)
        assert record["fired"] is True
        assert record["added_entry"] is True
        assert "@article{seed_vanderweele_ding2017," in bib
        assert "VanderWeele, Tyler J. and Ding, Peng" in bib
        assert "10.7326/m16-2607" in bib
        assert record["seed"]["verification_sources"] == [
            "crossref_search",
            "openalex_doi",
        ]

    def test_interpretation_comes_from_the_template_when_absent(self):
        from src.bibliography import ensure_evalue_method_citation

        tex, _bib, record = ensure_evalue_method_citation(
            CAU_EVALUE_TEX, BIB_WITH_EVALUE
        )
        assert record["interpretation_present"] is False
        assert record["interpretation_inserted"] is True
        assert "minimum strength of association" in tex
        assert "not a verdict that a result is fragile" in tex
        # The definition sits with the first E-value that reports a value, not
        # with the research question.
        rq_end = tex.split("\n\n")[0]
        assert "not a verdict that a result is fragile" not in rq_end

    def test_interpretation_is_not_duplicated_when_already_present(self):
        from src.bibliography import ensure_evalue_method_citation

        tex_with_interpretation = CAU_EVALUE_TEX.replace(
            "\\section{Results}",
            "The E-value is the minimum strength of association, on the "
            "risk-ratio scale, that an unmeasured confounder would need with "
            "both the treatment and the outcome to explain away the estimate."
            "\n\n\\section{Results}",
        )
        tex, _bib, record = ensure_evalue_method_citation(
            tex_with_interpretation, BIB_WITH_EVALUE
        )
        assert record["interpretation_present"] is True
        assert record["interpretation_inserted"] is False
        assert tex.count("not a verdict that a result is fragile") == 0

    def test_no_value_reported_means_no_interpretation_sentence(self):
        from src.bibliography import ensure_evalue_method_citation

        no_value_tex = r"""\section{Discussion}
The E-value was planned for this analysis but was not computed in this run, so no quantitative sensitivity statement is available.
"""
        tex, _bib, record = ensure_evalue_method_citation(
            no_value_tex, BIB_WITH_EVALUE
        )
        assert record["fired"] is True
        assert record["inserted"] == 1
        assert record["interpretation_inserted"] is False

    def test_unverified_seed_is_never_cited(self):
        from src.bibliography import ensure_evalue_method_citation

        payload = {
            "schema": "literature_seeds_v2",
            "topics": [
                {
                    "id": "causal_inference",
                    "works": [
                        {
                            "id": "vanderweele_ding2017",
                            "title": "Sensitivity analysis",
                            "authors": ["VanderWeele, Tyler J."],
                            "year": 2017,
                            "verification": {"status": "unverified"},
                        }
                    ],
                }
            ],
        }
        tex, bib, record = ensure_evalue_method_citation(
            CAU_EVALUE_TEX, BIB_WITH_EVALUE, seed_payload=payload
        )
        assert record["fired"] is False
        assert record["seed"]["available"] is False
        assert tex == CAU_EVALUE_TEX
        assert bib == BIB_WITH_EVALUE

    def test_existing_writer_entry_is_reused_not_duplicated(self):
        from src.bibliography import ensure_evalue_method_citation

        tex, bib, record = ensure_evalue_method_citation(
            CAU_EVALUE_TEX, BIB_WITH_EVALUE
        )
        assert record["added_entry"] is False
        assert bib.count("@article{seed_vanderweele_ding2017,") == 1
        assert record["key"] == "seed_vanderweele_ding2017"


class TestH12AdvisoryRule:
    """The Lead's H12 fix: E-value source is advisory, not a release fact."""

    def test_evalue_paragraph_emits_the_advisory_code_not_the_fact(self):
        from src.manuscript_checks import check_citation_outside_bibliography

        findings = check_citation_outside_bibliography(
            CAU_EVALUE_TEX, [], BIB_WITH_EVALUE
        )
        codes = {finding.code for finding in findings}
        assert "MS_EVALUE_UNCITED" in codes
        assert "citation_outside_bibliography" not in codes
        # The rule fires once per manuscript (finding de-duplication).
        assert sum(1 for f in findings if f.code == "MS_EVALUE_UNCITED") == 1

    def test_plain_text_author_year_without_entry_still_fires_the_fact(self):
        from src.manuscript_checks import check_citation_outside_bibliography

        tex = r"""\section{Method}
We compare against the Chen (2007) criteria of delta-CFI and delta-RMSEA.
"""
        findings = check_citation_outside_bibliography(tex, [], "")
        codes = {finding.code for finding in findings}
        assert "citation_outside_bibliography" in codes

    def test_evalue_uncited_count_is_one_before_and_zero_after_the_repair(self):
        from src.bibliography import count_evalue_uncited, ensure_evalue_method_citation

        assert count_evalue_uncited(CAU_EVALUE_TEX, BIB_WITH_EVALUE) == 1
        tex, bib, _record = ensure_evalue_method_citation(
            CAU_EVALUE_TEX, BIB_WITH_EVALUE
        )
        assert count_evalue_uncited(tex, bib) == 0



# ---------------------------------------------------------------------------
# Q31: canon verification for books and reports
# ---------------------------------------------------------------------------

OPENLIBRARY_ENTRY = {
    "bib_key": "ISBN:9780716728504",
    "info_url": "http://openlibrary.org/books/OL25096527M/Self_Efficacy",
    "details": {
        "title": "Self Efficacy",
        "subtitle": "The Exercise of Control",
        "publishers": ["W.H. Freeman"],
        "publish_date": "1977",
        "isbn_13": ["9780716728504"],
        "works": [{"key": "/works/OL3356970W"}],
    },
}

OPENLIBRARY_WORK = {
    "key": "/works/OL3356970W",
    "title": "Self-efficacy",
    "authors": [{"author": {"key": "/authors/OL545348A"}}],
}

OPENLIBRARY_AUTHOR = {"key": "/authors/OL545348A", "name": "Albert Bandura"}

OPENALEX_HERNAN = {
    "id": "https://openalex.org/W7206328795",
    "title": "Causal inference: what if",
    "publication_year": 2020,
    "type": "book",
    "doi": None,
    "authorships": [
        {
            "author": {"display_name": "Miguel Ángel Hernán"},
            "institutions": [{"display_name": "Harvard University"}],
            "raw_affiliation_strings": ["Harvard T.H. Chan School of Public Health"],
        },
        {
            "author": {"display_name": "James M. Robins"},
            "institutions": [{"display_name": "Harvard University"}],
            "raw_affiliation_strings": ["Harvard T.H. Chan School of Public Health"],
        },
    ],
    "primary_location": {"source": None},
}


def _q31_transport(
    *,
    crossref_items: list[dict[str, Any]] | None = None,
    openalex_results: list[dict[str, Any]] | None = None,
    openalex_work: dict[str, Any] | None = None,
    openlibrary_book: dict[str, Any] | None = None,
    openlibrary_work: dict[str, Any] | None = None,
    openlibrary_author: dict[str, Any] | None = None,
    catalogue_html: str | None = None,
) -> Any:
    """A transport for the three approved Q31 verification methods.

    LiteratureAPI's transport contract is (status, body).
    """
    calls: list[tuple[str, dict[str, Any]]] = []

    def transport(url: str, params: dict[str, Any]) -> tuple[int, str]:
        calls.append((url, dict(params)))
        if url.rstrip("/") == "https://api.crossref.org/works":
            return 200, json.dumps({"message": {"items": crossref_items or []}})
        if url.rstrip("/") == "https://api.openalex.org/works":
            return 200, json.dumps({"results": openalex_results or []})
        if url.startswith("https://api.openalex.org/works/"):
            if openalex_work is None:
                return 404, ""
            return 200, json.dumps(openalex_work)
        if url.rstrip("/") == "https://openlibrary.org/api/books":
            bibkey = str(params.get("bibkeys") or "")
            if openlibrary_book is None:
                return 200, json.dumps({})
            return 200, json.dumps({bibkey: openlibrary_book})
        if url == "https://openlibrary.org/works/OL3356970W.json":
            return 200, json.dumps(openlibrary_work or {})
        if url == "https://openlibrary.org/authors/OL545348A.json":
            return 200, json.dumps(openlibrary_author or {})
        if catalogue_html is not None and url.startswith("https://publisher.example/"):
            return 200, catalogue_html
        if url == "https://openlibrary.org/search.json":
            return 200, json.dumps({"docs": []})
        return 404, ""

    transport.calls = calls  # type: ignore[attr-defined]
    return transport


BANDURA_WORK = {
    "id": "bandura1997",
    "canon_role": "topic",
    "kind": "book",
    "author_families": ["Bandura"],
    "isbn": "9780716728504",
    "title": "Self-Efficacy: The Exercise of Control",
    "year": 1997,
    "venue": "W. H. Freeman",
}

HERNAN_WORK = {
    "id": "hernan_robins2020",
    "canon_role": "methods",
    "kind": "book",
    "author_families": ["Hernan", "Robins"],
    "isbn": "9781420076165",
    "openalex_id": "https://openalex.org/W7206328795",
    "title": "Causal Inference: What If",
    "year": 2020,
    "venue": "Chapman & Hall/CRC",
}


class TestQ31CanonVerification:
    def test_isbn_verifies_a_book_and_records_the_evidence_url(self):
        from src.literature_seeds import LiteratureAPI, verify_seed_work

        transport = _q31_transport(
            openlibrary_book=OPENLIBRARY_ENTRY,
            openlibrary_work=OPENLIBRARY_WORK,
            openlibrary_author=OPENLIBRARY_AUTHOR,
        )
        result = verify_seed_work(
            BANDURA_WORK, LiteratureAPI(transport=transport, cache_dir=None)
        )
        verification = result["verification"]
        assert verification["status"] == "verified"
        assert verification["verified_by"] == "openlibrary_isbn"
        assert verification["evidence_url"] == "https://openlibrary.org/isbn/9780716728504"
        assert result["authors"] == ["Bandura, Albert"]
        # The catalogue's abbreviated record still matches the stored title.
        assert "Exercise of Control" in result["title"]
        checks = {check["source"]: check for check in result["checks"]}
        assert checks["openlibrary_isbn"]["similarity"] == 1.0
        assert checks["openlibrary_isbn"]["authors"]["matched"] is True

    def test_openalex_work_id_verifies_a_report_from_display_names_only(self):
        from src.literature_seeds import LiteratureAPI, verify_seed_work

        transport = _q31_transport(openalex_work=OPENALEX_HERNAN)
        result = verify_seed_work(
            HERNAN_WORK, LiteratureAPI(transport=transport, cache_dir=None)
        )
        verification = result["verification"]
        assert verification["status"] == "verified"
        assert verification["verified_by"] == "openalex_id"
        assert verification["evidence_url"] == "https://openalex.org/W7206328795"
        assert result["authors"] == ["Hernán, Miguel Ángel", "Robins, James M."]
        # No institution string ever becomes an author.
        for author in result["authors"]:
            assert "Harvard" not in author
        checks = {check["source"]: check for check in result["checks"]}
        assert checks["openalex_id"]["status"] == "ok"
        assert checks["openalex_id"]["authors"]["matched"] is True

    def test_publisher_catalogue_page_is_a_verification_method(self):
        from src.literature_seeds import LiteratureAPI, verify_seed_work

        catalogue = (
            "<html><head><title>Catalogue</title></head><body>"
            "<h1>Causal Inference: What If</h1><p>Hernán and Robins, 2020</p>"
            "</body></html>"
        )
        work = dict(HERNAN_WORK)
        work.pop("openalex_id", None)
        work["publisher_catalogue_url"] = "https://publisher.example/causal-inference"
        transport = _q31_transport(catalogue_html=catalogue)
        result = verify_seed_work(work, LiteratureAPI(transport=transport, cache_dir=None))
        verification = result["verification"]
        assert verification["status"] == "verified"
        assert verification["verified_by"] == "publisher_catalogue"
        assert (
            verification["evidence_url"]
            == "https://publisher.example/causal-inference"
        )

    def test_no_approved_evidence_means_unverified_and_never_injected(self):
        from src.literature_seeds import LiteratureAPI, verify_seed_work

        transport = _q31_transport()
        result = verify_seed_work(BANDURA_WORK, LiteratureAPI(transport=transport, cache_dir=None))
        assert result["verification"]["status"] == "unverified"
        assert result["verification"]["sources"] == []
        assert result["verification"]["evidence_url"] == ""

    def test_429_is_retried_with_backoff(self):
        from src.literature_seeds import LiteratureAPI

        attempts = {"n": 0}

        def transport(url: str, params: dict[str, Any]) -> tuple[int, str]:
            attempts["n"] += 1
            if attempts["n"] < 3:
                return 429, ""
            return 200, json.dumps({"message": {"items": []}})

        sleeps: list[float] = []
        api = LiteratureAPI(
            transport=transport,
            cache_dir=None,
            sleep=sleeps.append,
            retries=3,
            min_interval_s=0.0,
            openalex_interval_s=0.0,
        )
        document = api.get_json("https://api.crossref.org/works", {"q": "x"})
        assert document == {"message": {"items": []}}
        assert attempts["n"] == 3
        assert len(sleeps) == 2
        assert sleeps[0] == 1.0 and sleeps[1] == 2.0

    def test_registry_records_the_q31_outcomes(self):
        """The shipped registry carries the five verified works + the Zumbo drop."""
        from src.literature_seeds import canon_topics, load_seeds

        payload = load_seeds()
        topics = canon_topics(payload)
        expected = {
            "bandura1997": "self_efficacy_educational_choice",
            "mcdonald1999": "measurement_invariance_irt",
            "hernan_robins2020": "causal_inference",
            "knowles2015": "dropout_prediction",
            "nces_hsls09_documentation": "survey_design",
        }
        found: dict[str, dict[str, Any]] = {}
        for topic_id, topic in topics.items():
            for work in topic.get("works") or []:
                found[str(work.get("id"))] = {"topic": topic_id, "work": work}
        for work_id, topic_id in expected.items():
            assert work_id in found, work_id
            assert found[work_id]["topic"] == topic_id
            verification = found[work_id]["work"]["verification"]
            assert verification["status"] == "verified"
            assert verification["verified_by"] in {
                "openlibrary_isbn",
                "openalex_id",
                "publisher_catalogue",
            }
            assert verification["evidence_url"].startswith("http")
        dropped = {str(entry.get("id")) for entry in payload.get("dropped_seeds") or []}
        assert "zumbo1999" in dropped
        assert not any(
            str(work.get("id")) == "zumbo1999"
            for topic in topics.values()
            for work in topic.get("works") or []
        )



# ---------------------------------------------------------------------------
# Section 6: dropout retrieval — canon anchoring and reference composition
# ---------------------------------------------------------------------------

DROPOUT_SPEC = {
    "task_type": "prediction",
    "research_question": (
        "Which student and school characteristics predict high school dropout, "
        "early warning, at-risk graduation and non-completion in HSLS:09?"
    ),
}


class TestDropoutRetrieval:
    def test_dropout_family_selects_the_anchored_depth(self):
        from src.literature_seeds import canon_counts, select_seeds

        seeds = select_seeds(DROPOUT_SPEC)
        assert len(seeds) == 14
        counts = canon_counts(seeds)
        assert counts["topic_canon"] >= 5
        assert counts["methods_canon"] >= 3
        non_core = [
            seed
            for seed in seeds
            if (seed.get("venue_record") or {}).get("is_core") is not True
        ]
        assert len(non_core) / len(seeds) <= 0.20

    def test_registry_dropout_canon_was_verified_through_the_approved_methods(self):
        from src.literature_seeds import canon_topics, load_seeds

        payload = load_seeds()
        topic = canon_topics(payload)["dropout_prediction"]
        ids = {str(work.get("id")): work for work in topic.get("works") or []}
        for work_id in (
            "rumberger1987",
            "alexander_entwisle_horsey1997",
            "rumberger_larson1998",
            "jimerson_egeland_sroufe_carlson2000",
            "lee_burkam2003",
            "neild_stoner_eby_furstenberg2008",
            "bowers_sprott2012",
            "knowles2015",
        ):
            assert work_id in ids, work_id
            verification = ids[work_id]["verification"]
            assert verification["status"] == "verified"
            assert verification["verified_by"] in {
                "crossref_search",
                "crossref_doi",
                "openalex_id",
                "openlibrary_isbn",
                "publisher_catalogue",
            }
        # The family depth is a registry decision, not a code constant.
        assert (payload["spec_families"]["dropout_prediction"]["max_seed_injections"]) == 14

    def test_composition_composes_to_the_anchor_profile_not_one_sided(self):
        """H31: two-sided composition replaces the old recent-only trim.

        The old rule kept every canon seed and trimmed only recent retrieved
        work, which pinned the released 1f median reference age at 13-16.5y
        against the pre-2022 p90 of 11.35. This test pins the cause fix: the
        canon minimum (3 methods + 5 topic seeds) is protected, excess old
        seeds are dropped when the anchor profile needs the room, no work is
        invented, and the report records target/achieved/band_met.
        """
        from src.literature_relevance import compose_reference_pool

        def seed(index: int, year: int, methods: bool) -> dict:
            canon = {
                "topic": True,
                "methods": methods,
                "topics": [],
                "role": "methods" if methods else "topic",
            }
            return {
                "title": "Canon seed %d" % index,
                "year": year,
                "seeded": True,
                "seed_reference": True,
                "seed_canon": canon,
                "seed_role": canon["role"],
                "relevance_score": 0.1,
            }

        # The released-cell shape: old canon seeds plus mostly-recent
        # retrieved work, and a few mid-age retrieved records.
        seeds = [seed(index, 2000 + index, index < 3) for index in range(10)]
        # K17: relevance and citation count are DISSOCIATED here (relevance
        # descends while citations rise). The pre-1i bin ranking ordered
        # citations first, so it would keep the most-cited (least relevant)
        # recent records; the relevance-first ranking keeps "Recent paper 0".
        retrieved = [
            {
                "title": "Recent paper %d" % index,
                "year": 2025,
                "relevance_score": 0.9 - index * 0.01,
                "citationCount": 50 + index,
            }
            for index in range(12)
        ] + [
            {
                "title": "Mid paper %d" % index,
                "year": 2018 + index,
                "relevance_score": 0.8,
                "citationCount": 20,
            }
            for index in range(4)
        ]
        composed, report = compose_reference_pool(
            retrieved + seeds, now_year=2026
        )
        kept_seeds = [record for record in composed if record.get("seeded")]
        kept_topic = [
            record
            for record in kept_seeds
            if (record.get("seed_canon") or {}).get("topic")
        ]
        kept_methods = [
            record
            for record in kept_seeds
            if (record.get("seed_canon") or {}).get("methods")
        ]
        # (a) the canon minimum is protected.
        assert len(kept_methods) >= 3, kept_methods
        assert len(kept_topic) >= 5, kept_topic
        # (b) nothing is invented and every composed item came from the pool.
        input_titles = {record["title"] for record in retrieved + seeds}
        assert {record["title"] for record in composed} <= input_titles
        # (c) the achieved position is recorded with target/band_met.
        for key in (
            "band",
            "achieved",
            "band_met",
            "target_slots",
            "target_count",
            "n_dropped",
            "n_protected_seeds",
        ):
            assert key in report, key
        assert report["band"]["median_age"] == [3.15, 11.35]
        assert report["band"]["last_2y_share"] == [0.0613, 0.4706]
        achieved = report["achieved"]
        assert achieved["median_age"] is not None
        assert 3.15 <= achieved["median_age"] <= 11.35, achieved
        assert 0.0613 <= achieved["last_2y_share"] <= 0.4706, achieved
        assert report["band_met"] is True
        # The old one-sided rule kept all ten seeds; the fix drops the excess
        # old seeds beyond the canon minimum instead of dropping recent work.
        assert len(kept_seeds) < len(seeds)
        # (d) K17: relevance ranks before citations inside an age bin. This is
        # the assertion the replaced test carried ("the highest-relevance
        # recent papers are the ones kept"), restored on a fixture where
        # relevance and citation count move in OPPOSITE directions.
        kept_titles = {record["title"] for record in composed}
        assert "Recent paper 0" in kept_titles, (
            "the most relevant recent paper must be kept; kept="
            + str(sorted(title for title in kept_titles if title.startswith("Recent")))
        )
        assert "Recent paper 11" not in kept_titles

    def test_composition_is_a_no_op_without_seeds(self):
        from src.literature_relevance import compose_reference_pool

        retrieved = [{"title": "p%d" % i, "year": 2025} for i in range(5)]
        composed, report = compose_reference_pool(retrieved, now_year=2026)
        assert composed == retrieved
        assert report["n_dropped"] == 0

    def test_filter_injects_every_family_selected_seed(self):
        from src.literature_relevance import filter_literature
        from src.literature_seeds import select_seeds

        seeds = select_seeds(DROPOUT_SPEC)
        result = filter_literature(
            DROPOUT_SPEC,
            ["dropout"],
            [],
            judge=lambda prompt: '{"decisions": []}',
            seeds=seeds,
            tangential_cap=0,
            min_relevant_pool=0,
        )
        assert result["report"]["n_seeded"] == len(seeds) == 14
        assert "reference_composition" in result["report"]


# ---------------------------------------------------------------------------
# Section 8 / H24: reference profile with true percentiles
# ---------------------------------------------------------------------------


class TestReferenceProfile:
    def test_true_percentile_is_interpolated_not_min_max(self):
        from src.literature_quality import true_percentile

        values = [0.0, 1.0, 2.0, 3.0, 4.0]
        assert true_percentile(values, 0.0) == 0.0
        assert true_percentile(values, 1.0) == 4.0
        p10 = true_percentile(values, 0.10)
        p90 = true_percentile(values, 0.90)
        assert p10 == 0.4
        assert p90 == 3.6
        # [min, max] would be [0.0, 4.0]: not what a p10-p90 label may show.
        assert (p10, p90) != (min(values), max(values))

    def test_anchor_profile_names_the_parse_failures(self):
        from src.literature_quality import anchor_reference_profile

        anchors = [
            {
                "label": "AERA_Open/1",
                "n_reference_entries": 60,
                "n_with_year": 58,
                "median_age": 9.0,
                "share_last_2y": 0.10,
                "share_older_than_10y": 0.45,
                "canon_any": 1,
            },
            {
                "label": "JEDM/1",
                "venue": "JEDM",
                "n_reference_entries": 1,
                "n_with_year": 1,
                "median_age": 1.0,
                "share_last_2y": 1.0,
                "share_older_than_10y": 0.0,
                "canon_any": 0,
            },
        ]
        report = anchor_reference_profile(anchors)
        assert report["n_papers"] == 2
        assert report["n_parsed_ok"] == 1
        assert report["n_parse_failures"] == 1
        failure = report["parse_failures"][0]
        assert failure["paper"] == "JEDM/1"
        assert failure["n_refs_parsed"] == 1
        assert report["percentiles_are_true"] is True
        assert report["last_2y_share"]["p10"] == 0.10

    def test_paper_row_uses_run_artifacts_and_marks_unmeasured(self, tmp_path):
        import json

        from src.literature_quality import phase1f_paper_reference_row

        run = tmp_path / "p1f_cell"
        run.mkdir()
        (run / "references.bib").write_text(
            """@article{seed_meredith1993,
  author    = {Meredith, William},
  title     = {Measurement invariance},
  year      = {1993},
  journal   = {Psychometrika},
  doi       = {10.1007/bf02294825},
}

@article{other,
  author    = {Lovelace, Ada},
  title     = {A recent paper},
  year      = {2025},
  journal   = {Journal of Testing},
  doi       = {10.1/other},
}
""",
            encoding="utf-8",
        )
        (run / "finalize.json").write_text(
            json.dumps(
                {
                    "references": {
                        "verified": 2,
                        "placeholder_authors": [],
                        "bibliography": {
                            "n_author_lists_replaced": 1,
                            "n_entries_dropped": 0,
                        },
                    },
                    "content_repairs": {
                        "evalue_citation": {
                            "fired": True,
                            "uncited_before": 1,
                            "uncited_after": 0,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        row = phase1f_paper_reference_row(run, cell="p1f_cell", family="dev")
        assert row["cell"] == "p1f_cell"
        assert row["n_references"] == 2
        assert row["n_verified"] == 2
        assert row["n_placeholder_or_malformed"] == 0
        assert row["topic_canon"] >= 1
        assert row["methods_canon"] >= 1
        assert row["evalue_msgs_uncited_before"] == 1
        assert row["evalue_msgs_uncited_after"] == 0
        assert row["evalue_autocite_fired"] is True
        assert row["bib_author_normalization"] == {"replaced": 1, "dropped": 0}

        empty = tmp_path / "empty_cell"
        empty.mkdir()
        missing = phase1f_paper_reference_row(empty, cell="empty_cell")
        assert isinstance(missing["n_references"], str)
        assert missing["n_references"].startswith("not measured:")

