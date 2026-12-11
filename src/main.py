"""EDM-ARS: Educational Data Mining Automated Research System — CLI entry point."""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import NamedTuple, NoReturn, Optional

import yaml
from dotenv import load_dotenv

load_dotenv()

from src import registry_resolver
from src.config import load_config
from src.context import PipelineContext
from src.dataset_adapter import create_dataset_adapter
from src.orchestrator import Orchestrator
from src.run_outcome import write_run_outcome
from src.task_template import create_task_template


_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DATASET = "hsls09_public"

# Prose markers of validation warnings that are ADVISORY, not blocking.
# Measured 2026-07-25 over the archive: PredictionTemplate's
# sum-of-pct_missing retention rule fires on 6 of 6 archived prediction
# specs (estimated n = 0 for five of them, 1,663 for the sixth) where the
# executed runs carried analytic_n = 14,039 (ELS) and 17,335 (HSLS).
# Escalating it to a hard load failure would reject every real prediction
# spec, so it is printed and stepped over. docs/v5_arc_t_spec.md §1.4
# (task_template.py:146-167) replaces the rule with
# ``feasibility.estimate_analytic_n()``; this list shrinks to () then.
_ADVISORY_WARNING_MARKERS: tuple[str, ...] = ("Estimated analytic_n",)


def _is_advisory_warning(warning: str) -> bool:
    return any(marker in warning for marker in _ADVISORY_WARNING_MARKERS)


def _canonical_registry(registry: dict) -> dict:
    # Phase 1i section 4.2 I19 (K26): one direction (label -> code) for
    # every response-label map the run reads; the frozen YAML bytes are
    # unchanged.
    try:
        from src import item_tables

        return item_tables.canonical_registry(registry)
    except Exception:  # noqa: BLE001 - a malformed bank never blocks a run
        return registry


def _load_registry_for_dataset(dataset: str, registry_dir: str | None = None) -> dict:
    """Load a dataset registry YAML, trying cwd then the project root.

    Phase 1j batch 54a (site 2): while a run registry is active, the run's own
    registry (checked once when it was activated), for its own name only;
    another name is refused. With none active, the hand-written file as before.
    """
    run_registry = registry_resolver.registry_for_name(dataset)
    if run_registry is not None:
        return _canonical_registry(run_registry)
    rel = os.path.join(registry_dir or "data_registry", "datasets", f"{dataset}.yaml")
    candidates = [rel, os.path.join(_PROJECT_ROOT, rel)]
    for candidate in candidates:
        if os.path.exists(candidate):
            with open(candidate, encoding="utf-8") as f:
                registry = yaml.safe_load(f) or {}
            return _canonical_registry(registry)
    raise ValueError(
        f"No registry YAML for dataset {dataset!r}; looked in "
        f"{candidates}. A locked research_spec cannot be validated "
        f"without its dataset registry."
    )


#: Top-level keys a locked research_spec may declare.
#:
#: A8. `--research-spec` accepts arbitrary JSON, but the ProblemFormulator
#: rewrites the spec and preserves only a handful of fields. Everything
#: else was dropped WITHOUT WARNING — a user writing careful constraints
#: into a locked spec (`known_concerns_to_flag`, `required_reporting`) got
#: a run that behaved as though they had never written them. Grepping the
#: rendered DataEngineer prompt for those custom keys returned zero hits.
#:
#: Split into three groups so the warning can say WHY a key is being
#: ignored, which is more useful than "unrecognised".
SPEC_KEYS_HONOURED = {
    # Core, every task type.
    "task_type", "dataset", "research_question", "outcome_variable",
    "outcome_type", "predictor_set", "subgroup_analyses",
    "target_population", "additional_constraints",
    # Q17/Q18: the analyses the question commits to. A locked spec that
    # declares them must reach the Analyst and pcc_08, or a paired study
    # cannot control the analysis it is comparing.
    "required_analyses",
    # Causal (selection-on-observables, ITR).
    "treatment", "outcome", "primary_method", "comparator_method",
    "secondary_methods", "exclude_methods", "target_estimand_hint",
    "subgroup_of_interest_for_m5", "confounder_guidance",
    "adjustment_set", "adjustment_covariates", "rule_covariates",
    "heterogeneity_subgroups",
    # Difference-in-differences.
    "estimand", "group_variable", "post_variable", "placebo_outcome",
    # Phase 1i Q46: the positivity guard reads the declared estimand, overlap
    # population and ATT common-support restriction from the spec (a locked
    # dev-B spec must not warn about keys the guard honours).
    "overlap_population", "common_support_restriction",
    # Psychometrics.
    "method_battery", "item_columns", "factor_model", "grouping_vars",
    "reverse_items", "response_labels", "response_codes", "scale_name",
    "cdm_model", "item_construction",
    # Phase 1j WP4: the psychometric engine compares the typed levels of a
    # grouping with more than two levels (owner-approved 2026-11-06 for
    # psy_hsls_matheff_invariance X1SESQ5); the decision step honours a
    # comparison licence.
    "grouping_levels", "invariance_and_comparison_license",
    # Phase 1g section 7.2: derived treatment/outcome/grouping declarations.
    # The extractor and the stage-0 preflight read this key; without it in the
    # honoured set a locked HO-2 spec warns on every run (the warning is not a
    # load failure, but a frozen spec must not trip it).
    "derived_variables",
    # Phase 1e: owner-approved spec revisions (PHASE1E_INSTRUCTIONS section 1).
    "primary_analysis", "required_displays", "manipulable_treatment",
    "claim_constraints", "sensitivity_adjustment_set", "estimator_plan",
    "weighting", "evaluation_design", "primary_analysis_role",
    "adjustment_set_rationale", "primary_metric_declaration",
    "treatment_reframe", "display_limit_main_text", "primary_method_role",
}

#: Documentation and provenance. Read by humans, not by the pipeline.
SPEC_KEYS_METADATA = {
    "task_id", "study", "rationale_for_method_set", "rationale_for_PF",
    "rationale_for_topic_selection", "grouping_notes", "known_concerns_to_flag",
    "required_reporting", "cross_system_brief", "pct_missing_approx", "note",
    # Phase 1g: the HO-2 freezer records the codebook/feasibility provenance of
    # each frozen spec under spec_provenance; it is documentation, not input.
    "spec_provenance",
}


def _warn_on_unrecognised_spec_keys(spec: dict, path: str) -> None:
    """Say plainly which locked-spec keys will not influence the run.

    Silence here is the trap: a spec that is read, validated and then
    quietly stripped looks exactly like one that was honoured.
    """
    unknown = sorted(set(spec) - SPEC_KEYS_HONOURED - SPEC_KEYS_METADATA)
    metadata = sorted(set(spec) & SPEC_KEYS_METADATA)

    if unknown:
        print(
            f"WARNING: locked research_spec at {path!r} declares "
            f"{len(unknown)} key(s) the pipeline does not recognise and "
            f"will ignore: {', '.join(unknown)}. If they are meant to "
            "steer the run, put the guidance in 'additional_constraints' "
            "(free text, passed to the DataEngineer and Analyst prompts).",
            file=sys.stderr,
        )
    if metadata:
        print(
            f"NOTE: {', '.join(metadata)} in {path!r} are recorded for "
            "provenance but do NOT steer the run. Use "
            "'additional_constraints' for guidance the agents must act on.",
            file=sys.stderr,
        )


def resolve_run_dataset(
    cli_dataset: str | None,
    locked_spec: dict | None,
    run_registry_name: str | None = None,
) -> str:
    """The dataset a run reads its data and its registry from.

    Phase 1j batch 27. A locked spec names its dataset, and
    load_locked_research_spec validates the spec against THAT dataset's
    registry. Until this batch the run itself read ``--dataset`` (default
    hsls09_public): a spec for another dataset, started without the flag,
    passed validation against its own registry and then ran on HSLS:09 data.

    The spec's dataset decides when it names one. ``--dataset`` may repeat it
    and may not contradict it; with no locked spec (or a spec that names no
    dataset) the flag decides, and without the flag the default does. Names
    are compared as written. A flag that is given and empty is refused: it is
    what an unset shell variable leaves, and falling back to the default there
    is the silent choice this function exists to remove.

    A resumed run is checked against its own checkpoint by
    check_resume_dataset; this function does not read the run folder.

    Phase 1j batch 54a (the note's point 2): a run with a run registry is for
    the registry's own name (``run_registry_name``). ``--dataset`` and the
    spec's ``dataset`` may repeat it and may not differ from it, and the
    default never applies.

    Raises:
        ValueError: ``--dataset`` is given and empty, or it and the spec's
            ``dataset`` disagree, or either differs from the run registry's
            name (a ``registry_resolver.RunRegistryError``).
    """
    if cli_dataset is not None and not str(cli_dataset).strip():
        raise ValueError(
            "--dataset was given with no name. Name a dataset or leave the "
            "flag out. No API call has been made."
        )
    cli = str(cli_dataset or "").strip()
    spec = str((locked_spec or {}).get("dataset") or "").strip()
    if run_registry_name is not None:
        for given, what in ((cli, "--dataset"), (spec, "The locked research spec's dataset")):
            if given and given != run_registry_name:
                raise registry_resolver.RunRegistryError(
                    what + " is " + repr(given) + ", and the run registry is for "
                    "dataset " + repr(run_registry_name) + ". A run with a run "
                    "registry is for the registry's own name. No API call has been "
                    "made."
                )
        return run_registry_name
    if cli and spec and cli != spec:
        raise ValueError(
            "The locked research spec is for dataset "
            + repr(spec)
            + " and --dataset says "
            + repr(cli)
            + ". A run reads the data of its spec's dataset: drop --dataset or "
            "give the spec's own. No API call has been made."
        )
    return spec or cli or _DEFAULT_DATASET


def check_resume_dataset(
    output_dir: str, dataset: str, run_registry_given: bool = False
) -> None:
    """Refuse to resume a run on another dataset than the one it started on.

    The checkpoint records ``dataset_name``, and the orchestrator does not
    restore it: on ``--resume`` the dataset comes from the command line again.
    A run that started on ELS:2002 and is resumed without its spec and without
    the flag would continue on the HSLS:09 adapter and file. A checkpoint that
    names no dataset, or no checkpoint, is not checked.

    Phase 1j batch 54a (R4.3): a checkpoint that records a run registry is
    resumed only with ``--run-registry`` (``run_registry_given``); the key is
    read only where it is present, so every other checkpoint is checked as
    before. The checks of a resume with a run registry are made before this,
    by ``registry_resolver.check_resume``.

    Raises:
        ValueError: the checkpoint names a dataset and it is not ``dataset``,
            or it records a run registry and none is given.
    """
    path = os.path.join(output_dir, "checkpoint.json")
    try:
        with open(path, encoding="utf-8") as handle:
            checkpoint = json.load(handle)
        recorded = checkpoint.get("dataset_name")
    except (OSError, ValueError, AttributeError):
        return
    if checkpoint.get("run_registry") and not run_registry_given:
        raise ValueError(
            "This run folder's checkpoint records a run registry, and the resume "
            "names none. Resume with --run-registry and the run's own registry "
            "file. No API call has been made."
        )
    recorded = str(recorded or "").strip()
    if recorded and recorded != dataset:
        raise ValueError(
            "This run folder's checkpoint is for dataset "
            + repr(recorded)
            + " and the resume would continue on "
            + repr(dataset)
            + ". Resume with the run's own --research-spec or --dataset. "
            "No API call has been made."
        )


class LockedSpecValidationError(ValueError):
    """Locked research_spec failed structural or display validation (batch 56c)."""


def load_locked_research_spec(
    path: str,
    dataset: str | None = None,
    registry_dir: str | None = None,
    run_registry_name: str | None = None,
) -> dict:
    """Load and structurally validate a locked research_spec JSON file.

    Used by the ``--research-spec`` CLI flag (Phase 3b.4 / B6) and
    callable directly by tests.

    The dataset whose registry the spec is validated against is resolved
    as ``spec["dataset"]`` -> the ``dataset`` argument -> ``hsls09_public``.
    ``prediction`` specs are validated against that registry (temporal
    ordering, Tier-3 exclusion); the causal/psychometrics templates
    ignore the registry and validate structurally.

    Phase 1j batch 54a: for a run with a run registry (``run_registry_name``,
    which is active when this is called) the dataset is the registry's name;
    a spec that names another dataset is refused (a
    ``registry_resolver.RunRegistryError``), and the default never applies.

    Raises:
        FileNotFoundError: if the path does not exist.
        json.JSONDecodeError: if the file is not valid JSON.
        ValueError: if the spec lacks ``task_type``, names an unknown
            dataset, has no loadable registry, or fails structural
            validation under the corresponding TaskTemplate.
    """
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)

    if not isinstance(spec, dict):
        raise ValueError(
            f"Locked research_spec must be a JSON object (got {type(spec).__name__})"
        )

    task_type = spec.get("task_type")
    if not task_type:
        raise ValueError(
            "Locked research_spec must declare 'task_type' "
            "(e.g., 'causal_soo')"
        )

    _warn_on_unrecognised_spec_keys(spec, path)

    if run_registry_name is None:
        resolved_dataset = spec.get("dataset") or dataset or _DEFAULT_DATASET
    else:
        spec_dataset = str(spec.get("dataset") or "").strip()
        if spec_dataset and spec_dataset != run_registry_name:
            raise registry_resolver.RunRegistryError(
                "The locked research spec at " + repr(path) + " is for dataset "
                + repr(spec_dataset) + ", and the run registry is for dataset "
                + repr(run_registry_name) + ". A run with a run registry is for the "
                "registry's own name. No API call has been made."
            )
        resolved_dataset = run_registry_name
    # create_dataset_adapter raises ValueError on an unknown dataset —
    # that is itself a legitimate structural failure of the locked spec.
    adapter = create_dataset_adapter(resolved_dataset)
    registry = _load_registry_for_dataset(resolved_dataset, registry_dir)

    template = create_task_template(task_type)
    warnings = template.validate_research_spec(spec, registry, adapter)

    blocking = [w for w in warnings if not _is_advisory_warning(w)]
    for advisory in (w for w in warnings if _is_advisory_warning(w)):
        print(
            f"ADVISORY (non-blocking) for {path!r}: {advisory}",
            file=sys.stderr,
        )
    if blocking:
        joined = "\n  - ".join(blocking)
        raise LockedSpecValidationError(
            f"Locked research_spec at {path!r} failed structural "
            f"validation:\n  - {joined}"
        )
    # Phase 1f section 4.1: every required display must have a registered
    # producer before the spec locks, and that producer's arrays must be in the
    # Analyst's display data contract. A spec that requires a display nobody can
    # make fails at lock, not after a paid analysis.
    try:
        from src.figure_contract import validate_display_registry

        registry_check = validate_display_registry(spec)
    except Exception as exc:  # noqa: BLE001 - a broken registry is a lock failure
        raise LockedSpecValidationError(
            f"Locked research_spec at {path!r}: the display producer registry "
            f"could not be checked ({type(exc).__name__}: {exc})"
        ) from exc
    if not registry_check.get("ok"):
        joined = "\n  - ".join(registry_check.get("errors") or [])
        raise LockedSpecValidationError(
            f"Locked research_spec at {path!r} declares a display with no "
            f"registered producer:\n  - {joined}"
        )
    for advisory in registry_check.get("warnings") or []:
        print(
            f"ADVISORY (non-blocking) for {path!r}: display registry: {advisory}",
            file=sys.stderr,
        )
    return spec


def main() -> int:
    """Run the pipeline and return the process exit code.

    The annotation matters: a batch harness branches on 0 / 2 / 3, and
    ``-> None`` said the opposite of the thing this return value exists
    to provide.
    """
    parser = argparse.ArgumentParser(
        description="EDM-ARS: Educational Data Mining Automated Research System"
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Dataset name. Default: the dataset the locked research spec "
            "names, else hsls09_public. With --research-spec it may repeat "
            "the spec's dataset and may not contradict it."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        dest="output_dir",
        help="Output directory (auto-generated as output/run_YYYYMMDD_HHMMSS if not specified)",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint if available in output directory",
    )

    parser.add_argument("--prompt", default=None, help="Optional research direction or question")

    parser.add_argument(
        "--research-spec",
        default=None,
        dest="research_spec",
        help=(
            "Path to a JSON file containing a locked research_spec. "
            "If provided, ProblemFormulator runs in 'refine' mode "
            "against this spec rather than generating a new one from "
            "scratch. The spec's 'task_type' field overrides the "
            "config.yaml pipeline.task_type."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help=(
            "Validate config + locked research_spec, instantiate the "
            "orchestrator, and exit before any LLM call. No real API "
            "spend. Useful as a pre-flight check before live runs."
        ),
    )

    parser.add_argument(
        "--run-registry",
        default=None,
        dest="run_registry",
        help=(
            "Path to a registry file the run holds as its own (Phase 1j batch "
            "54a). It is checked, copied into the run folder as registry.yaml "
            "at a fresh start (never over one) and recorded by its sha256. "
            "The agents' registry reads, the locked spec's check, the preflight "
            "and the readers at VERIFYING (table and figure labels, prose labels, "
            "the design-claims check) read it. For a run with its own registry, "
            "the Analyst's message (for every spec but a "
            "difference-in-differences one) holds an unweighted-estimates block "
            "in place of the replicate-weight (BRR) block. Its name "
            "is gen_ "
            "and 1 to 60 lower-case letters, digits or underscores, and is the "
            "run's dataset. The run folder may not be in paths.data_registry "
            "or paths.raw_data. A resume gives the same file again."
        ),
    )

    args = parser.parse_args()

    config = load_config(args.config)
    if args.run_registry is not None:
        return _main_with_run_registry(args, config)
    return _run_main(args, config)


class _RunRegistryStart(NamedTuple):
    """What steps (a) to (d) of a run with --run-registry settled (batch 54a)."""

    name: str
    output_dir: str
    record: dict


def _choose_output_dir(args: argparse.Namespace, config: dict) -> str:
    """The run folder, absolute so a subprocess's cwd does not matter."""
    if args.output_dir is not None:
        return os.path.abspath(args.output_dir)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    return os.path.abspath(os.path.join(config["paths"]["output_base"], run_name))


def _generated_start_refusal_tail(message: str) -> str:
    """Ensure a generated-run start refusal carries both required closing lines."""
    text = str(message or "").strip()
    tail = registry_resolver.START_TAIL
    if text.endswith(tail):
        text = text[: -len(tail)].rstrip()
    if "Start a new run folder." not in text:
        text = (text + " Start a new run folder.").strip()
    return text + " " + tail


def _peek_locked_spec_task_type(spec_path: Optional[str]) -> Optional[str]:
    """Read only task_type from a locked spec JSON; return None if unreadable."""
    if not spec_path:
        return None
    try:
        with open(spec_path, encoding="utf-8") as fh:
            loaded = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    raw_tt = loaded.get("task_type")
    if not isinstance(raw_tt, str) or not raw_tt.strip():
        return None
    return raw_tt.strip()


def _check_generated_run_start(
    args: argparse.Namespace,
    start: _RunRegistryStart,
    default_task_type: str,
) -> Optional[str]:
    """Batch 56c (N1, M5, #44): start-time task and wave checks for generated runs.

    Runs FIRST in _run_main when ``start`` is set, before load_locked_research_spec,
    Orchestrator(...), and --dry-run. Returns the checked task_type (or None when a
    locked spec could not be peeked so load_locked_research_spec refuses as before).
    """
    if args.research_spec:
        spec_tt = _peek_locked_spec_task_type(args.research_spec)
        if spec_tt is None:
            return None
        check_task_type = spec_tt
    else:
        check_task_type = str(default_task_type or "").strip()

    if check_task_type == "causal_did":
        _refuse_in_run_folder(
            start.output_dir,
            start.name,
            check_task_type,
            args.prompt,
            _generated_start_refusal_tail(
                "causal_did reads only the ELS:2002 and HSLS:09 panel in this version."
            ),
        )

    if check_task_type == "prediction":
        try:
            registry = _load_registry_for_dataset(start.name)
            adapter = create_dataset_adapter(start.name)
        except registry_resolver.RunRegistryError as exc:
            _refuse_in_run_folder(
                start.output_dir,
                start.name,
                check_task_type,
                args.prompt,
                _generated_start_refusal_tail(str(exc)),
            )
        if "temporal_order" in registry:
            waves = registry["temporal_order"]
        else:
            waves = adapter.get_temporal_order()
        if not isinstance(waves, list) or len(waves) < 2:
            if isinstance(waves, list) and len(waves) == 1:
                reason = (
                    "This run asks for a prediction study, but the data hold only "
                    f"one wave ({waves[0]!r}), so no predictor comes before the "
                    "outcome. A prediction study needs at least two waves."
                )
            else:
                reason = (
                    "This run asks for a prediction study, but the data declare no "
                    "waves, so no predictor comes before the outcome. A prediction "
                    "study needs at least two waves."
                )
            _refuse_in_run_folder(
                start.output_dir,
                start.name,
                check_task_type,
                args.prompt,
                _generated_start_refusal_tail(reason),
            )
    return check_task_type


def _refuse_in_run_folder(
    output_dir: str,
    dataset: str,
    task_type: str,
    user_prompt: str | None,
    refusal: str,
) -> NoReturn:
    """A run-registry refusal once the run folder is chosen (batch 54a, R4).

    A plain message, and the outcome page in the run folder where the folder
    exists and holds no status of an earlier run, whose records then stand.
    """
    if os.path.isdir(output_dir) and not os.path.exists(
        os.path.join(output_dir, "run_status.json")
    ):
        ctx = PipelineContext(
            dataset_name=dataset,
            raw_data_path="",
            output_dir=output_dir,
            task_type=task_type,
        )
        _write_outcome_page(ctx, dataset, user_prompt, refused=refusal)
    raise SystemExit(refusal)


def _main_with_run_registry(args: argparse.Namespace, config: dict) -> int:
    """A run that holds a registry of its own (batch 54a; docs/b54_design.md, point 7).

    (a) The given file is read once and checked: it parses; its name begins
        with gen_, has no hand-written registry and no adapter, and
        --dataset may repeat it and may not differ; its replicate weights are
        declared unavailable; its data file stays inside paths.raw_data.
    (b) The run folder is chosen, as without a run registry, and refused
        if it is or lies inside paths.data_registry or paths.raw_data
        (registry_resolver.check_run_folder), before anything is written.
    (c) At a resume, the checkpoint must record the run registry and both the
        given file and the folder's registry.yaml must match its sha256.
        Nothing is copied.
    (d) At a fresh start, a folder that already holds registry.yaml is
        refused; otherwise the checked file is copied there and hashed.
    (e) The folder's registry is activated for the rest of the run, and
        reset when it ends, on a refusal or an error too.
    (f), (g) The locked spec is loaded and the run goes on as without one
        (_run_main).
    """
    task_type = config["pipeline"].get("task_type", "prediction")
    try:
        given = registry_resolver.read_given(args.run_registry, config=config)
        resolve_run_dataset(args.dataset, None, run_registry_name=given.name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    output_dir = _choose_output_dir(args, config)
    # Rule 3 after 54a's diff review: no run folder in a data folder; before
    # anything is written, so no page either.
    try:
        registry_resolver.check_run_folder(output_dir, config)
    except registry_resolver.RunRegistryError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        if args.resume:
            record = registry_resolver.check_resume(output_dir, given)
        else:
            record = registry_resolver.install(output_dir, given)
    except registry_resolver.RunRegistryError as exc:
        _refuse_in_run_folder(output_dir, given.name, task_type, args.prompt, str(exc))
    start = _RunRegistryStart(given.name, output_dir, record)
    entered = False
    try:
        with registry_resolver.activated(output_dir, record):
            entered = True
            return _run_main(args, config, start)
    except registry_resolver.RunRegistryError as exc:
        if entered:
            raise
        _refuse_in_run_folder(
            output_dir,
            given.name,
            task_type,
            args.prompt,
            str(exc) + " " + registry_resolver.START_TAIL,
        )


def _run_main(
    args: argparse.Namespace,
    config: dict,
    start: Optional[_RunRegistryStart] = None,
) -> int:
    """The run once its arguments are read, in the order main() has always had.

    Without --run-registry (``start`` is None) this is what main() did before
    batch 54a, step for step. With one, steps (a) to (e) have run: the run
    folder is the one they chose, the run's dataset is the registry's name,
    and the context carries the registry's record.
    """
    task_type = config["pipeline"].get("task_type", "prediction")
    checked_task_type: Optional[str] = None
    if start is not None:
        checked_task_type = _check_generated_run_start(args, start, task_type)

    locked_spec: dict | None = None
    locked_spec_path: str | None = None
    if args.research_spec:
        locked_spec_path = os.path.abspath(args.research_spec)
        if start is None:
            locked_spec = load_locked_research_spec(
                args.research_spec, dataset=args.dataset
            )
        else:
            # Step (f): the spec's dataset may repeat the registry's name.
            refusal_task_type = checked_task_type or task_type
            try:
                locked_spec = load_locked_research_spec(
                    args.research_spec,
                    dataset=start.name,
                    run_registry_name=start.name,
                )
            except registry_resolver.RunRegistryError as exc:
                _refuse_in_run_folder(
                    start.output_dir,
                    start.name,
                    refusal_task_type,
                    args.prompt,
                    str(exc),
                )
            except (ValueError, OSError, TypeError) as exc:
                _refuse_in_run_folder(
                    start.output_dir,
                    start.name,
                    refusal_task_type,
                    args.prompt,
                    _generated_start_refusal_tail(str(exc)),
                )
        # The locked spec's task_type is authoritative — it determines
        # which TaskTemplate the orchestrator instantiates.
        task_type = locked_spec["task_type"]

    # The run reads the data of its spec's dataset (see resolve_run_dataset).
    try:
        dataset = resolve_run_dataset(
            args.dataset,
            locked_spec,
            run_registry_name=start.name if start is not None else None,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # Build output directory path (absolute so subprocess cwd doesn't matter)
    if start is not None:
        output_dir = start.output_dir  # chosen at step (b), before the copy
    else:
        output_dir = _choose_output_dir(args, config)

    # A resumed run continues on the dataset its checkpoint names, or not at all.
    if args.resume:
        try:
            check_resume_dataset(
                output_dir, dataset, run_registry_given=start is not None
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    # Build raw data path using dataset adapter (no hardcoded filename)
    adapter = create_dataset_adapter(dataset)
    raw_data_path = os.path.abspath(os.path.join(
        config["paths"]["raw_data"],
        adapter.get_raw_data_filename(),
    ))

    ctx = PipelineContext(
        dataset_name=dataset,
        raw_data_path=raw_data_path,
        output_dir=output_dir,
        task_type=task_type,
        max_revision_cycles=config["pipeline"]["max_revision_cycles"],
        locked_research_spec=locked_spec,
        locked_research_spec_path=locked_spec_path,
    )
    if start is not None:
        ctx.run_registry = dict(start.record)

    # Without --resume, remove any stale checkpoint so we get a clean run
    if not args.resume:
        checkpoint_path = os.path.join(output_dir, "checkpoint.json")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

    if start is not None:
        try:
            orchestrator = Orchestrator(ctx, config, config_path=args.config)
        except registry_resolver.RunRegistryError as exc:
            _refuse_in_run_folder(
                output_dir,
                dataset,
                task_type,
                args.prompt,
                _generated_start_refusal_tail(str(exc)),
            )
    else:
        orchestrator = Orchestrator(ctx, config, config_path=args.config)

    if args.dry_run:
        # Pre-flight: validate that orchestrator init succeeded, the task
        # template registered, the skills load, the locked spec (if any) is
        # structurally valid. No LLM calls, no spend.
        #
        # Phase 1f bug fix: the whole summary and its return were previously
        # indented inside the raw-data raise branch, so --dry-run fell through
        # to orchestrator.run() and started a real (paid) run. The test suite
        # hung on tests/test_missing_raw_data.py because of it.
        _dry_run_stages = (
            "ProblemFormulator",
            "DataEngineer",
            "Analyst",
            "Critic",
            "Writer",
        )
        stage_matches: list[tuple[str, list]] | None = None
        if start is not None:
            try:
                stage_matches = [
                    (stage, orchestrator._match_skills_for_stage(stage))
                    for stage in _dry_run_stages
                ]
            except registry_resolver.RunRegistryError as exc:
                _refuse_in_run_folder(
                    output_dir,
                    dataset,
                    task_type,
                    args.prompt,
                    _generated_start_refusal_tail(str(exc)),
                )
        print("DRY RUN — pre-flight summary:")
        print(f"  config:               {args.config}")
        print(f"  llm_provider:         {config.get('llm_provider')}")
        print(f"  task_type:            {ctx.task_type}")
        print(f"  task_template:        {type(orchestrator.task_template).__name__}")
        print(f"  dataset:              {ctx.dataset_name}")
        print(f"  raw_data_path:        {ctx.raw_data_path}")
        print(f"  raw_data exists:      {os.path.exists(ctx.raw_data_path)}")
        print(f"  output_dir:           {ctx.output_dir}")
        print(f"  locked_research_spec: {'set' if ctx.locked_research_spec else 'none'}")
        if ctx.run_registry:
            print(
                f"  run_registry:         {ctx.run_registry.get('path')} "
                f"sha256 {ctx.run_registry.get('sha256')}"
            )
        print(f"  skill_registry count: {orchestrator.skill_registry.count()}")
        print(
            f"  skills by layer:      "
            f"{orchestrator.skill_registry.count_by_layer()}"
        )
        # Render skill matches per stage so we can inspect what each
        # agent would receive without actually calling the LLM.
        if stage_matches is not None:
            for stage, matched in stage_matches:
                names = [s.name for s in matched]
                print(f"  skills @ {stage}: {len(matched)} -> {names}")
        else:
            for stage in _dry_run_stages:
                matched = orchestrator._match_skills_for_stage(stage)
                names = [s.name for s in matched]
                print(f"  skills @ {stage}: {len(matched)} -> {names}")
        return 0

    if not os.path.exists(raw_data_path):
        # Fail before spending anything. run_20261031_163645 was launched on a
        # dataset whose raw CSV is not in this workspace: the generated code
        # died at read_csv four times and the run cost $0.0596 learning what
        # one os.path.exists call would have said for free.
        if start is not None:
            refusal = _generated_start_refusal_tail(
                f"Raw data not found: {raw_data_path}\n"
                f"Dataset {dataset!r} cannot run without its data file. Place it at "
                "that path (data/raw/ is gitignored) or choose a dataset whose data "
                "is present."
            )
        else:
            refusal = (
                f"Raw data not found: {raw_data_path}\n"
                f"Dataset {dataset!r} cannot run without its CSV. Place it at "
                "that path (data/raw/ is gitignored) or choose a dataset whose data "
                "is present. No API call has been made."
            )
        # The run folder exists by now. Say in it why nothing ran, unless it
        # holds the status of an earlier run, whose records then stand.
        if not os.path.exists(os.path.join(output_dir, "run_status.json")):
            _write_outcome_page(ctx, dataset, args.prompt, refused=refusal)
        raise SystemExit(refusal)

    try:
        result_ctx = orchestrator.run(user_prompt=args.prompt)
    except BaseException as exc:
        # The pipeline raised (by design it does so on a release-invariant
        # violation). The folder gets its page before the error goes on up.
        _write_outcome_page(
            getattr(orchestrator, "ctx", ctx),
            dataset,
            args.prompt,
            stop_reason="the run ended in an error before it recorded a result",
            extra_error=type(exc).__name__ + ": " + str(exc)[:500],
        )
        raise

    print(f"Pipeline complete. Final state: {result_ctx.current_state}")
    print(f"Output directory: {result_ctx.output_dir}")
    if result_ctx.errors:
        print(f"Errors: {result_ctx.errors}", file=sys.stderr)

    # Say out loud what the run decided about itself, and exit non-zero
    # when it decided against release.
    #
    # This process used to exit 0 unconditionally, with no sys.exit
    # anywhere in the file, so a run whose quality gate said
    # ``passed: false`` was indistinguishable from a clean one to any
    # wrapper script, CI job or batch harness. 23 archived runs carry a
    # failing gate under ``current_state: "COMPLETED"``.
    status_path = os.path.join(result_ctx.output_dir, "run_status.json")
    if os.path.exists(status_path):
        try:
            with open(status_path, encoding="utf-8") as f:
                status = json.load(f)
            counts = status.get("invariant_counts") or {}
            print(
                f"Release: {'YES' if status.get('released') else 'NO'} "
                f"({status.get('reason')})"
            )
            print(
                f"Invariant findings: {counts.get('critical', 0)} critical, "
                f"{counts.get('major', 0)} major, {counts.get('minor', 0)} minor"
            )
        except (OSError, ValueError):
            pass

    # One page a person can read about how the run ended (batch 27).
    _write_outcome_page(result_ctx, dataset, args.prompt)

    return _exit_code_for(result_ctx)


def _write_outcome_page(
    ctx,
    dataset: str,
    user_prompt: str | None,
    *,
    stop_reason: str | None = None,
    extra_error: str | None = None,
    refused: str | None = None,
) -> None:
    """Write run_outcome.md for the run in ``ctx`` and say where it is.

    Never changes an exit code: the context is read, the page is written and
    the line that says where it is (or that it could not be written) is
    printed inside the protection. ``extra_error`` is added to the run's
    errors only when none of them already carries it (the orchestrator
    records a raise itself before it re-raises).
    """
    path = None
    try:
        errors = list(getattr(ctx, "errors", []) or [])
        if extra_error and not any(extra_error[-200:] in str(item) for item in errors):
            errors.append(extra_error)
        path = write_run_outcome(
            getattr(ctx, "output_dir", "") or "",
            final_state=getattr(ctx, "current_state", None),
            completed_stages=list(getattr(ctx, "completed_stages", []) or []),
            dataset=dataset,
            task_type=getattr(ctx, "task_type", None),
            research_spec=getattr(ctx, "research_spec", None)
            or getattr(ctx, "locked_research_spec", None),
            user_prompt=user_prompt,
            errors=errors,
            stop_reason=stop_reason,
            refused=refused,
        )
    except Exception:  # noqa: BLE001 - the page reports a run, it is not the run
        path = None
    try:
        if path:
            print(f"Outcome page: {path}")
        else:
            print("Outcome page: could not be written", file=sys.stderr)
    except (OSError, ValueError):
        pass


#: Exit codes a batch harness can branch on.
#: 0 released, 2 finished but not releasable, 3 aborted.
def _exit_code_for(ctx) -> int:
    state = str(getattr(ctx, "current_state", ""))
    if state.endswith("ABORTED"):
        return 3
    if state.endswith("INCOMPLETE"):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
