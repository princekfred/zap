"""Spin classification of closed-shell-reference PySCF spin-flip EOM roots.

The test applies S² to R|Phi0> in a determinant basis.  For a restricted
closed-shell reference, the CC cluster operator is a spin scalar and hence
commutes with S².  Therefore a spin-pure R|Phi0> yields a spin-pure physical
EOM state exp(T)R|Phi0>.  The reported diagnostic is not a physical-state
expectation value for spin-mixed states.
"""

import math

import numpy as np
from pyscf.fci import cistring, spin_op


def _apply_ops(state, operations):
    """Apply creation/annihilation operators in right-to-left order."""
    sign = 1
    for create, orbital in operations:
        occupied = bool(state & (1 << orbital))
        if occupied == create:
            return None
        if (state & ((1 << orbital) - 1)).bit_count() & 1:
            sign = -sign
        state ^= 1 << orbital
    return state, sign


def _sf_determinant_state(eom, vector):
    """Convert R|Phi0> to PySCF's alpha-string/beta-string FCI convention."""
    nocc, nmo = eom.nocc, eom.nmo
    nvir = nmo - nocc
    if nocc < 1 or nocc + 1 > nmo:
        raise ValueError("A spin-flip sector needs occupied and virtual orbitals")
    nelec = (nocc - 1, nocc + 1)
    alpha = [int(s) for s in cistring.make_strings(range(nmo), nelec[0])]
    beta = [int(s) for s in cistring.make_strings(range(nmo), nelec[1])]
    ia = {s: i for i, s in enumerate(alpha)}
    ib = {s: i for i, s in enumerate(beta)}
    out = np.zeros((len(alpha), len(beta)), dtype=np.result_type(vector, float))
    # In the chosen determinant convention all alpha spin orbitals precede beta.
    ref = ((1 << nocc) - 1) | (((1 << nocc) - 1) << nmo)
    r1, r2 = eom.vector_to_amplitudes(vector, nmo, nocc)
    r1 = eom.spatial2spin(r1)
    r2 = eom.spatial2spin(r2)

    def occ(index):
        return index // 2 + (nmo if index % 2 else 0)

    def vir(index):
        return nocc + index // 2 + (nmo if index % 2 else 0)

    mask = (1 << nmo) - 1

    def add(ops, coeff):
        result = _apply_ops(ref, ops)
        if result is not None:
            state, sign = result
            out[ia[state & mask], ib[state >> nmo]] += sign * coeff

    for i, a in np.argwhere(r1 != 0):
        add([(False, occ(i)), (True, vir(a))], r1[i, a])
    # Antisymmetric spin-orbital tensor: the full sum has a factor of 1/4.
    for i, j, a, b in np.argwhere(r2 != 0):
        add([(False, occ(i)), (False, occ(j)), (True, vir(b)), (True, vir(a))],
            r2[i, j, a, b] * 0.25)
    return out


def _contract_ss(state, nmo, nelec):
    # PySCF's contract_ss allocates real work arrays.
    out = spin_op.contract_ss(state.real, nmo, nelec)
    if np.iscomplexobj(state):
        out = out + 1j * spin_op.contract_ss(state.imag, nmo, nelec)
    return out


def classify_spin_flip(eom, energies, vectors, groups, degeneracy_tol=1e-10,
                       spin_tol=1e-6, max_fci_elements=5_000_000):
    """Return spin diagnostics for packed spin-flip roots.

    ``energies`` are Hartree, ``vectors`` are rows, and ``groups`` are spatial
    irrep labels. Degenerate roots of the same spatial irrep are spin-resolved
    as a group. Results retain original ordering but degenerate roots may be
    rotated; only their spin labels, not the input vectors, are returned.
    ``s2`` is the eigenvalue of S² in the R|Phi0> space, and ``residual`` is
    ||(S² - s2) R|Phi0>|| / ||R|Phi0>||. A label is given only for a pure
    triplet or quintet. Other or incomplete subspaces are marked unresolved.
    """
    energies = np.asarray(energies)
    vectors = np.asarray(vectors)
    if len(energies) != len(vectors) or len(groups) != len(energies):
        raise ValueError("energies, vectors, and groups must have the same length")
    nelec = (eom.nocc - 1, eom.nocc + 1)
    if min(nelec) < 0 or max(nelec) > eom.nmo:
        raise ValueError("A spin-flip sector needs occupied and virtual orbitals")
    ndet = math.comb(eom.nmo, nelec[0]) * math.comb(eom.nmo, nelec[1])
    if ndet * len(energies) > max_fci_elements:
        raise ValueError(
            f"Spin analysis requires {ndet} determinants x {len(energies)} roots, "
            f"exceeding the {max_fci_elements} element limit; reduce the active "
            "space or use a scalable spin-adapted method"
        )
    states = [_sf_determinant_state(eom, vector).reshape(-1) for vector in vectors]
    shape = (cistring.num_strings(eom.nmo, nelec[0]),
             cistring.num_strings(eom.nmo, nelec[1]))
    out = [None] * len(energies)
    pending = set(range(len(energies)))
    while pending:
        i = min(pending)
        group = [j for j in sorted(pending)
                 if groups[j] == groups[i]
                 and abs(energies[j] - energies[i]) <= degeneracy_tol]
        pending.difference_update(group)
        columns = np.column_stack([states[j] for j in group])
        u, singular, _ = np.linalg.svd(columns, full_matrices=False)
        rank = np.count_nonzero(singular > singular[0] * 1e-10) if singular.size else 0
        if rank != len(group):
            for j in group:
                out[j] = {"s2": None, "multiplicity": None,
                          "label": "unresolved", "residual": None}
            continue
        q = u[:, :rank]
        sq = np.column_stack([_contract_ss(q[:, k].reshape(shape), eom.nmo, nelec).ravel()
                              for k in range(rank)])
        small = q.conj().T @ sq
        s2_values, rotation = np.linalg.eigh((small + small.conj().T) / 2)
        for j, s2, coeff in zip(group, s2_values, rotation.T):
            state = q @ coeff
            ss_state = sq @ coeff
            residual = float(np.linalg.norm(ss_state - s2 * state))
            multiplicity = None
            if residual <= spin_tol:
                if abs(s2 - 2.0) <= spin_tol:
                    multiplicity = 3
                elif abs(s2 - 6.0) <= spin_tol:
                    multiplicity = 5
            out[j] = {"s2": float(s2), "multiplicity": multiplicity,
                      "label": {3: "triplet", 5: "quintet"}.get(multiplicity, "unresolved"),
                      "residual": residual}
    return out
