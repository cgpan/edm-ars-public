"""DatasetAdapter abstraction: encapsulates dataset-specific knowledge.

Each dataset (HSLS:09, ELS:2002, etc.) implements this ABC so agents
can access dataset-specific constants without hardcoding them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping


class DatasetAdapter(ABC):
    """Abstract base for dataset-specific configuration."""

    @abstractmethod
    def get_name(self) -> str:
        """Return the dataset identifier (e.g. 'hsls09_public')."""
        ...

    @abstractmethod
    def get_temporal_order(self) -> list[str]:
        """Return ordered list of data collection waves."""
        ...

    @abstractmethod
    def get_missing_codes(self) -> list:
        """Return sentinel values that should be treated as missing/NA."""
        ...

    @abstractmethod
    def get_sample_size(self) -> int:
        """Return the full sample size for feasibility checks."""
        ...

    @abstractmethod
    def get_raw_data_filename(self) -> str:
        """Return the raw data CSV filename (not a full path)."""
        ...

    @abstractmethod
    def get_multilevel_warning(self) -> str | None:
        """Return a multilevel structure warning, or None if not applicable."""
        ...

    @abstractmethod
    def get_protected_attributes(self) -> list[str]:
        """Return variable names used for fairness/subgroup analysis."""
        ...


# Canonical temporal ordering for HSLS:09 — exported for backward-compatible imports
HSLS09_TEMPORAL_ORDER = [
    "base_year",
    "first_follow_up",
    "second_follow_up",
    "update_panel",
]


class HSLS09Adapter(DatasetAdapter):
    """Dataset adapter for the HSLS:09 public-use file."""

    def get_name(self) -> str:
        return "hsls09_public"

    def get_temporal_order(self) -> list[str]:
        return list(HSLS09_TEMPORAL_ORDER)

    def get_missing_codes(self) -> list:
        return [
            -9, -8, -7, -6, -5,
            "Missing",
            "Unit non-response",
            "Data suppressed",
            "Component not applicable",
            "Item legitimate skip/NA",
        ]

    def get_sample_size(self) -> int:
        return 23503

    def get_raw_data_filename(self) -> str:
        return "hsls_17_student_pets_sr_v1_0.csv"

    def get_multilevel_warning(self) -> str | None:
        return (
            "Multilevel structure (students nested in schools) is not modeled. "
            "This is a limitation."
        )

    def get_protected_attributes(self) -> list[str]:
        return ["X1SEX", "X1RACE", "X1SES", "X1SES_U", "X1SESQ5"]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class ELS2002Adapter(DatasetAdapter):
    """ELS:2002 public-use BY-F3 PETS student file (Arc G / Phase A).

    Key contrast with HSLS: the CSV stores NUMERIC CODES (negative
    sentinels), not labeled values — pd.to_numeric is safe, but
    sentinel codes must map to missing BEFORE imputation, and the
    continuous composites (BYSES1, BYMATHSE) have valid negative
    values where only exact codes <= -3 are sentinels.
    """

    def get_name(self) -> str:
        return "els_2002"

    def get_temporal_order(self) -> list[str]:
        return [
            "base_year",
            "first_follow_up",
            "second_follow_up",
            "third_follow_up",
        ]

    def get_missing_codes(self) -> list:
        return [-1, -2, -3, -4, -8, -9]

    def get_sample_size(self) -> int:
        return 16197

    def get_raw_data_filename(self) -> str:
        return "els_2002/els_02_12_byf3pststu_v1_0.csv"

    def get_multilevel_warning(self) -> str | None:
        return (
            "Multilevel structure (students nested in schools) is not "
            "modeled; ELS BRR replicate weights are excluded by tier-3 "
            "rules. This is a limitation."
        )

    def get_protected_attributes(self) -> list[str]:
        return ["BYSEX", "BYRACE", "BYSES1", "BYSES1QU"]


class DIDPanelAdapter(DatasetAdapter):
    """Pre-harmonized ELS x HSLS cross-cohort panel (Phase B)."""

    def get_name(self) -> str:
        return "did_els_hsls_panel"

    def get_temporal_order(self) -> list[str]:
        return ["base_wave", "follow_wave"]

    def get_missing_codes(self) -> list:
        return []

    def get_sample_size(self) -> int:
        return 16862

    def get_raw_data_filename(self) -> str:
        return "did_els_hsls_panel/panel.csv"

    def get_multilevel_warning(self) -> str | None:
        return (
            "School clustering is not carried into the harmonized panel; "
            "cross-cohort SEs are stratified-bootstrap only. This is a "
            "limitation."
        )

    def get_protected_attributes(self) -> list[str]:
        return ["low_ses", "female"]


class ASSISTments0910Adapter(DatasetAdapter):
    """ASSISTments 2009-10 skill-builder log data (V4 wave-2).

    Interaction LOG, not a survey: one row per problem attempt.
    original==1 filters main problems; correctness analyses use the
    FIRST attempt per (user, template). Responses are never imputed
    (sparsity is structural).
    """

    def get_name(self) -> str:
        return "assistments_0910"

    def get_temporal_order(self) -> list[str]:
        return ["single_year"]

    def get_missing_codes(self) -> list:
        return []

    def get_sample_size(self) -> int:
        return 4217  # students

    def get_raw_data_filename(self) -> str:
        return "assistments_0910/skill_builder_0910.csv"

    def get_multilevel_warning(self) -> str | None:
        return (
            "Attempts nest in students (user_id) and classes; analyses "
            "cluster at the student level. School/class IDs are tier-3."
        )

    def get_protected_attributes(self) -> list[str]:
        return []  # no demographics in the public log


#: Phase 1j batch 54a (class B: agents are told it, through the data report's
#: warnings). The multilevel warning of every run with a run registry; no
#: warning text is taken from a registry.
GENERATED_MULTILEVEL_WARNING = (
    "Any nesting of the units (for example, students in schools) is not "
    "modeled. This is a limitation."
)


class GeneratedDatasetAdapter(DatasetAdapter):
    """The adapter of a run that holds a registry of its own (batch 54a).

    It is made from the registry's content and sha256 and reads nothing after,
    so an adapter object does not change when the run's registry is reset. It
    is not in ``_DATASET_REGISTRY``: the factory gives it only while a run
    registry is active, for that registry's own name. Its fields (the note's
    point 8): the name; ``temporal_order``, else ``[]``; the declared missing
    codes (``missingness.sentinel_codes_or_labels``, where the hand-written
    registries declare them), else ``[]``; ``levels.student`` as the sample
    size, an int (refused if absent); ``data_file``; the variables flagged
    ``protected_attribute: true``, else ``[]``. ``[]`` and an int, because
    the task templates call two of them as defaults of ``.get()``.
    """

    def __init__(self, registry: Mapping[str, Any], sha256: str) -> None:
        from src import registry_resolver

        where = "for the generic adapter"
        name = registry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise registry_resolver.RunRegistryError(
                "The run registry " + where + " has no name."
            )
        self._name = name
        self._sample_size = registry_resolver.sample_size(registry, where)
        order = registry.get("temporal_order")
        self._temporal_order = list(order) if isinstance(order, (list, tuple)) else []
        missingness = registry.get("missingness")
        codes = (
            missingness.get("sentinel_codes_or_labels")
            if isinstance(missingness, Mapping)
            else None
        )
        self._missing_codes = list(codes) if isinstance(codes, (list, tuple)) else []
        self._data_file = str(registry.get("data_file") or "")
        protected = [
            str(entry["name"])
            for entry in registry_resolver.variable_entries(registry)
            if entry.get("protected_attribute") is True and entry.get("name")
        ]
        self._protected = list(dict.fromkeys(protected))
        self.registry_sha256 = str(sha256)

    def get_name(self) -> str:
        return self._name

    def get_temporal_order(self) -> list[str]:
        return list(self._temporal_order)

    def get_missing_codes(self) -> list:
        return list(self._missing_codes)

    def get_sample_size(self) -> int:
        return self._sample_size

    def get_raw_data_filename(self) -> str:
        return self._data_file

    def get_multilevel_warning(self) -> str | None:
        return GENERATED_MULTILEVEL_WARNING

    def get_protected_attributes(self) -> list[str]:
        return list(self._protected)


_DATASET_REGISTRY: dict[str, type[DatasetAdapter]] = {
    "hsls09_public": HSLS09Adapter,
    "els_2002": ELS2002Adapter,
    "did_els_hsls_panel": DIDPanelAdapter,
    "assistments_0910": ASSISTments0910Adapter,
}


def create_dataset_adapter(dataset_name: str) -> DatasetAdapter:
    """Create a DatasetAdapter instance for the given dataset name.

    Phase 1j batch 54a (the note's point 5): while a run registry is active,
    the generic adapter is given for that registry's own name only, and
    another name is refused with a plain error. With none active, every name
    is handled as before, an unknown one refused with the same message.
    """
    from src import registry_resolver

    current = registry_resolver.active()
    if current is not None:
        if dataset_name != current.name:
            raise registry_resolver.RunRegistryError(
                "A run registry for dataset " + repr(current.name) + " is active in "
                "this process; no adapter is given for dataset " + repr(dataset_name)
                + " while it is: a run with a run registry reads only its own registry."
            )
        return GeneratedDatasetAdapter(current.content(), current.sha256)
    cls = _DATASET_REGISTRY.get(dataset_name)
    if cls is None:
        raise ValueError(
            f"Unknown dataset: {dataset_name!r}. "
            f"Available: {sorted(_DATASET_REGISTRY.keys())}"
        )
    return cls()
