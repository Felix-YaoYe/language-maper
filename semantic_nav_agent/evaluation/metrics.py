from __future__ import annotations

from typing import Any


def decision_accuracy(decisions: list[dict[str, Any]], oracle_path_ids: list[str]) -> float:
    if not decisions:
        return 0.0
    correct = sum(
        1
        for decision, oracle in zip(decisions, oracle_path_ids)
        if decision.get("selected_path") == oracle
    )
    return correct / len(decisions)


def collision_rate(verification_results: list[dict[str, Any]]) -> float:
    if not verification_results:
        return 0.0
    failed = sum(1 for result in verification_results if not result.get("passed", False))
    return failed / len(verification_results)
