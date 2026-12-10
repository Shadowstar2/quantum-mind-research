"""
Reusable two-qubit density matrix (rho_AB) utilities and three-phase dynamics
for Phase I (active), Phase II (suppressed, reversible I <-> II), and
Phase III (gone / true death, irreversible thermal dissipation).
"""

import numpy as np


def partial_trace_b(rho: np.ndarray) -> np.ndarray:
    """Trace out subsystem B (dim 2) from a 4x4 two-qubit density matrix -> rho_A."""
    reshaped = rho.reshape(2, 2, 2, 2)
    return np.einsum("iajb->ij", reshaped)


def partial_trace_a(rho: np.ndarray) -> np.ndarray:
    """Trace out subsystem A (dim 2) from a 4x4 two-qubit density matrix -> rho_B."""
    reshaped = rho.reshape(2, 2, 2, 2)
    return np.einsum("aibj->ij", reshaped)


def von_neumann_entropy(rho: np.ndarray, eps: float = 1e-12) -> float:
    """Compute S(rho) = -Tr(rho log2 rho) in bits."""
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    pos = evals[evals > eps]
    return float(-np.sum(pos * np.log2(pos)))


def l1_coherence(rho: np.ndarray) -> float:
    """Sum of magnitudes of off-diagonal entries in the computational basis."""
    off_diag = rho - np.diag(np.diag(rho))
    return float(np.sum(np.abs(off_diag)))


def mutual_information(rho: np.ndarray) -> float:
    """Quantum mutual information I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB)."""
    rho_a = partial_trace_b(rho)
    rho_b = partial_trace_a(rho)
    val = von_neumann_entropy(rho_a) + von_neumann_entropy(rho_b) - von_neumann_entropy(rho)
    return float(max(0.0, val))


def negativity(rho: np.ndarray) -> float:
    """Entanglement negativity from partial transpose on subsystem B."""
    reshaped = rho.reshape(2, 2, 2, 2)
    rho_tb = np.transpose(reshaped, (0, 3, 2, 1)).reshape(4, 4)
    evals = np.linalg.eigvalsh(0.5 * (rho_tb + rho_tb.conj().T))
    return float(max(0.0, 0.5 * (np.sum(np.abs(evals)) - 1.0)))


def check_no_signaling(rho_before: np.ndarray, rho_after_b_operation: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Verify that a local operation on subsystem B leaves the reduced state of A (rho_A)
    unchanged within numerical tolerance.
    """
    rho_a_before = partial_trace_b(rho_before)
    rho_a_after = partial_trace_b(rho_after_b_operation)
    return bool(np.allclose(rho_a_before, rho_a_after, atol=tol))


def make_target_state(binding_weight: float, mix_noise: float) -> np.ndarray:
    """
    Construct a normalized 4x4 state blending:
    - a coherent bound Bell-like state |Phi+> = (|00> + |11>) / sqrt(2)
    - a classically correlated diagonal state
    - a maximally mixed thermal noise floor (I / 4)
    """
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0)
    rho_bound = np.outer(phi_plus, phi_plus.conj())
    rho_classical = np.diag([0.45, 0.05, 0.05, 0.45]).astype(complex)
    rho_noise = 0.25 * np.eye(4, dtype=complex)

    b = float(np.clip(binding_weight, 0.0, 1.0))
    n = float(np.clip(mix_noise, 0.0, 1.0))

    w_bound = b * (1.0 - 0.8 * n)
    w_class = (1.0 - b) * (1.0 - 0.5 * n)
    w_noise = max(0.0, 1.0 - w_bound - w_class)

    total = w_bound + w_class + w_noise
    return (w_bound * rho_bound + w_class * rho_classical + w_noise * rho_noise) / total


def step_dm(
    rho: np.ndarray,
    integrity: float,
    target_binding: float,
    target_noise: float,
    dephasing: float,
    integrity_decay: float = 0.0,
    dt: float = 0.1,
    dead_threshold: float = 0.15,
):
    """Advance integrity and rho_{AB} by one step across reversible and Phase III regimes."""
    new_integrity = float(np.clip(integrity - integrity_decay * dt, 0.0, 1.0))
    new_noise = float(np.clip(target_noise, 0.0, 1.0))

    if new_integrity <= dead_threshold:
        thermal_target = 0.25 * np.eye(4, dtype=complex)
        alpha = min(1.0, (dephasing + 0.6) * dt)
        new_rho = (1.0 - alpha) * rho + alpha * thermal_target
    else:
        target_rho = make_target_state(
            binding_weight=target_binding * new_integrity,
            mix_noise=new_noise,
        )
        beta = min(1.0, dephasing * dt)
        new_rho = (1.0 - beta) * rho + beta * target_rho

        damp = np.exp(-dephasing * new_noise * dt)
        off_diag_mask = 1.0 - np.eye(4)
        new_rho = new_rho * (1.0 - off_diag_mask * (1.0 - damp))

    new_rho = 0.5 * (new_rho + new_rho.conj().T)
    new_rho = new_rho / np.trace(new_rho)
    return new_rho, new_integrity


if __name__ == "__main__":
    state = make_target_state(binding_weight=0.95, mix_noise=0.05)
    # Apply a local Pauli-Z / phase flip on qubit B only: I_2 (x) sigma_z
    op_b = np.kron(np.eye(2, dtype=complex), np.diag([1.0, -1.0]))
    after_b = op_b @ state @ op_b.conj().T
    print("No-signaling check passed:", check_no_signaling(state, after_b))
