"""
Phase classification criteria for two-qubit density matrix states:
- Phase I: Active (viable integrity + sufficient binding & coherence)
- Phase II: Suppressed (viable integrity, but binding/coherence below Phase I bar; reversible I <-> II)
- Phase III: Gone / True Death (integrity at or below collapse threshold; irreversible)
"""

from dataclasses import dataclass
import numpy as np

from src.two_site_dm import l1_coherence, mutual_information, negativity


@dataclass(frozen=True)
class PhaseCriteria:
    dead_integrity_threshold: float = 0.15
    min_negativity_phase_1: float = 0.15
    min_coherence_phase_1: float = 0.40
    min_mutual_info_phase_1: float = 0.20


def classify_dm_phase(
    rho: np.ndarray,
    integrity: float,
    criteria: PhaseCriteria = PhaseCriteria(),
) -> dict:
    """
    Compute state metrics and classify into 'Phase I', 'Phase II', or 'Phase III'.
    """
    coh = l1_coherence(rho)
    mi = mutual_information(rho)
    neg = negativity(rho)

    if integrity <= criteria.dead_integrity_threshold:
        phase = "Phase III"
    elif (
        neg >= criteria.min_negativity_phase_1
        and coh >= criteria.min_coherence_phase_1
        and mi >= criteria.min_mutual_info_phase_1
    ):
        phase = "Phase I"
    else:
        phase = "Phase II"

    return {
        "phase": phase,
        "integrity": float(integrity),
        "coherence_l1": coh,
        "mutual_information": mi,
        "negativity": neg,
    }
