"""2026-11-17: a reference taken from the verified seeds prints no provenance tag.

record_from_verified_seed wrote "verified seed (<sources>)" into the entry's
note, and a note prints. In dev round 103 both papers' reference lists ended
the E-value's source with "[verified seed (crossref_search, openalex_doi)]"
(references.bib once, paper.bbl twice, paper_final.txt). The verification
sources belong to the audit trail and stay there: the repair's own record
(content_repairs.evalue_citation.seed).
"""
from __future__ import annotations

import re

from src.bibliography import ensure_evalue_method_citation, record_from_verified_seed
from src.literature_seeds import evalue_method_seed, evalue_seed_evidence

TEX = r"""\section{Results}
The estimated effect was 0.07. The E-value for the point estimate was 1.38, and 1.34 for the interval.
"""
BIB = """@article{k_other,
  author    = {Lovelace, Ada},
  title     = {Another study},
  year      = {2024},
  journal   = {Journal of Testing},
  doi       = {10.1/other},
}
"""


def test_a_seed_record_has_no_note_and_its_entry_prints_none():
    seed = evalue_method_seed()
    assert seed is not None
    record = record_from_verified_seed(seed)
    assert record is not None
    assert record.note == ""
    entry = record.bibtex(mark_unverified=False)
    assert "verified seed" not in entry
    assert not re.search(r"^\s*note\s*=", entry, re.M)
    # What the entry is for stays: the work itself.
    assert entry.startswith("@article{seed_vanderweele_ding2017,")
    assert "10.7326/m16-2607" in entry


def test_the_audit_trail_keeps_the_verification_sources():
    seed = evalue_method_seed()
    evidence = evalue_seed_evidence(seed)
    assert evidence["available"] is True
    assert evidence["verification_sources"] == ["crossref_search", "openalex_doi"]


def test_the_entry_the_host_adds_for_an_e_value_carries_no_tag_and_the_record_carries_the_sources():
    tex, bib, record = ensure_evalue_method_citation(TEX, BIB)
    assert record["fired"] is True and record["added_entry"] is True
    added = bib[bib.index("@article{seed_vanderweele_ding2017,"):]
    assert "verified seed" not in bib
    assert not re.search(r"^\s*note\s*=", added, re.M)
    assert record["seed"]["verification_sources"] == ["crossref_search", "openalex_doi"]
    assert r"\parencite{seed_vanderweele_ding2017}" in tex
