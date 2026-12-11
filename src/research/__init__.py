"""Methodological-research track (Phase 2).

Two deterministic halves of the Phase 2 workflow live here, because they are
the parts that can be checked:

* :mod:`src.research.gap_discovery` -- the record a gap claim must carry
  before it is allowed to exist (nearest neighbours, what each leaves open,
  the gap type);
* :mod:`src.research.protocol` -- an ADEMP simulation protocol that is frozen
  by hash before any result exists, with the replication count derived from a
  target Monte Carlo standard error instead of picked.

Neither module calls a model or a network. Research judgement is not
mechanised here; what is mechanised is the bookkeeping that stops an
unchecked claim being called a gap.
"""
