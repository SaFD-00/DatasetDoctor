"""Combine outcome and independently verified execution, without injection data."""
from __future__ import annotations

from copy import deepcopy

from .common import digest
from .integrity import verify_trajectory
from .metrics import evaluate_operations, evaluate_outcome

REVIEWED_STATUSES = {"human_reviewed", "synthetic_by_construction"}
UNREVIEWED_MESSAGE = ("Reference is not reviewed/complete. Complete the review workflow or explicitly use "
                      "--allow-unreviewed for exploratory diagnostics.")


def review_gate(reference: dict, allow_unreviewed: bool) -> tuple[dict, bool, str]:
    """Return ``(reference used for scoring, pending, review_status)`` or raise ``ValueError``.

    A pending reference (incomplete or not reviewed) is only scored with the
    explicit ``allow_unreviewed`` assumption: the returned copy is then treated
    as complete, the original reference is left unchanged, and ignore rules are
    never bypassed.
    """
    scope = reference.get("scope", {})
    review_status = scope.get("review_status", "unspecified")
    if review_status == "not_reviewed":
        if (reference.get("source_semantics") is None
                or reference.get("evaluation_basis") != "source_annotation_reconstruction"
                or reference.get("automated_validation") != "passed"
                or reference.get("annotation_coverage") != "source_declared"):
            raise ValueError("source-relative reference requires validated source annotation coverage")
        return deepcopy(reference), False, review_status
    pending = scope.get("complete") is not True or review_status not in REVIEWED_STATUSES
    effective = deepcopy(reference)
    if pending:
        if not allow_unreviewed:
            raise ValueError(f"{UNREVIEWED_MESSAGE} (review_status={review_status!r}, complete={scope.get('complete')!r})")
        if scope.get("ignore_policy", "none") != "none":
            raise ValueError("Unsupported ignore rules cannot be bypassed with --allow-unreviewed")
        effective.setdefault("scope", {})["complete"] = True
        effective["scope"]["ignore_policy"] = "none"
    return effective, pending, review_status


def reference_preflight(config: dict, public_input: dict, reference: dict, *, allow_unreviewed: bool) -> dict:
    """Check one reference before execution; return what a failure row must carry.

    Applies the review gate and scores the unchanged initial state, which also
    validates the reference against the public input.  Returns the reference
    metadata and the initial TP/FP/FN/Q, so a failed episode keeps its source,
    domain, group and initial difficulty.  Agents never receive these values.
    """
    effective, _, _ = review_gate(reference, allow_unreviewed)
    unchanged = {"episode_id": public_input["episode_id"], "image_id": public_input["image"]["id"],
                 "state": deepcopy(public_input["state"])}
    scored = evaluate_outcome(config, public_input, effective, unchanged)
    return {**{key: scored[key] for key in ("source_dataset", "domain", "original_group", "source_split", "density_bin", "size_bin") if key in scored},
            "initial": scored["outcome"]["initial"],
            "initial_group": {key: scored["outcome"][key] for key in ("group_reference_units", "initial_group_tp", "initial_group_fn")}}


def evaluate_episode(config: dict, public_input: dict, reference: dict, prediction: dict, trajectory: list[dict], *,
                     run_dir=None, asset_root=None, attestation_key: bytes | None = None,
                     allow_unreviewed: bool = False) -> dict:
    """Compute exploratory or operator-attested results under a frozen contract.

    ``allow_unreviewed`` is an explicit assumption for local pilot debugging, never
    a review label. Original reference bytes are not changed and such scores remain
    ineligible for official ranking. Synthetic data are plumbing fixtures only.
    """
    effective, pending, review_status = review_gate(reference, allow_unreviewed)
    assumptions = []
    if review_status == "not_reviewed":
        assumptions.append("Scores reconstruct source annotations, which have not been independently reviewed and may contain errors or omissions.")
    if pending:
        assumptions.append("Source annotations are provisionally treated as complete; not independently reviewed ground truth.")
    outcome = evaluate_outcome(config, public_input, effective, prediction)
    process = verify_trajectory(config, public_input, prediction, trajectory, run_dir=run_dir,
                                asset_root=asset_root, attestation_key=attestation_key)
    # Operation metrics read the trajectory, so only a verified one is classified.
    operations = (evaluate_operations(config, public_input, effective, trajectory)
                  if process["valid_trajectory"] else None)
    all_requirements = (outcome["outcome"]["final_state_correct"],
                        process["valid_trajectory"], process["finished"], process["within_budget"])
    outcome.update(process=process, operations=operations,
                   integrity={"valid": process["valid_trajectory"], "errors": process["errors"]},
                   episode_success=all(all_requirements), resources=process["resources"], agent="DatasetDoctor",
                   termination=prediction.get("termination"),
                   config_fingerprint=digest(config), input_fingerprint=digest(public_input), reference_fingerprint=digest(reference),
                   review_status=review_status, assumptions=assumptions,
                   evaluation_mode="source_relative" if review_status == "not_reviewed" else ("synthetic_fixture" if review_status == "synthetic_by_construction" else ("exploratory_unreviewed" if pending else "reviewed")),
                   source_relative_ranking_eligible=process["valid_trajectory"] and process["attestation_verified"] and review_status == "not_reviewed",
                   ranking_eligible=process["valid_trajectory"] and process["attestation_verified"] and review_status == "human_reviewed" and not pending)
    return outcome
