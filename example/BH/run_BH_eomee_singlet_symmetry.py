"""Write symmetry-resolved BH singlet EE-EOM-CCSD excitation energies."""

import argparse
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf, symm
from pyscf.cc import eom_rccsd

from run_BH_eomee_table import (
    DEFAULT_FOCK_FILE,
    HARTREE_TO_EV,
    read_bhre_setup,
    root_irrep_weights,
)


def singlet_roots_by_irrep(mycc, orbital_irreps):
    """Diagonalize the singlet Jacobian in separate C2v symmetry blocks.

    Symmetry separation avoids assigning arbitrary rotated vectors in a
    degenerate manifold to individual irreducible representations.
    """
    eom = eom_rccsd.EOMEESinglet(mycc)
    size = eom.vector_size()
    basis_vectors = np.eye(size)
    irreps = []
    for vector in basis_vectors:
        weights = root_irrep_weights(eom, vector, orbital_irreps)
        irrep = max(weights, key=weights.get)
        if weights[irrep] < 1 - 1e-10:
            raise RuntimeError("A packed EOM basis vector mixes C2v irreps")
        irreps.append(irrep)

    imds = eom.make_imds()
    matrix = np.column_stack([eom.matvec(vector, imds) for vector in basis_vectors])
    labels = np.asarray(irreps)
    cross_block = labels[:, None] != labels[None, :]
    cross_error = np.max(np.abs(matrix[cross_block])) if np.any(cross_block) else 0
    if cross_error > 1e-8:
        raise RuntimeError(f"C2v blocks mix: maximum matrix element {cross_error:.3g}")

    roots = []
    for irrep in ("A1", "A2", "B1", "B2"):
        indices = np.flatnonzero(labels == irrep)
        if not len(indices):
            continue
        block = matrix[np.ix_(indices, indices)]
        energies, vectors = np.linalg.eig(block)
        if np.max(np.abs(energies.imag)) > 1e-8:
            raise RuntimeError(f"{irrep} block has complex eigenvalues")
        residuals = np.linalg.norm(block @ vectors - vectors * energies, axis=0)
        if np.max(residuals) > 1e-7:
            raise RuntimeError(f"{irrep} block has unconverged eigenpairs")
        roots.extend((float(energy.real), irrep) for energy in energies)
    return sorted(roots, key=lambda item: (item[0], item[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fock-file", type=Path, default=DEFAULT_FOCK_FILE)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--nroots", type=int, default=25,
        help="Minimum number of roots; include any degenerate partners at the cutoff",
    )
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")
    output = args.output or args.fock_file.parent / "eomee_ccsd_singlet_symmetry.txt"

    basis, atoms, active_nmo = read_bhre_setup(args.fock_file)
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", charge=0, spin=0,
                symmetry="C2v", verbose=0)
    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    if active_nmo > mf.mo_coeff.shape[1]:
        raise ValueError("BH active-orbital count exceeds the PySCF orbital count")
    frozen_virtuals = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen_virtuals or None)
    mycc.verbose = 0
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")

    irrep_bits = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}
    orbital_irreps = [
        irrep_bits[symm.irrep_id2name("C2v", int(irrep))]
        for irrep in mf.orbsym[:active_nmo]
    ]
    roots = singlet_roots_by_irrep(mycc, orbital_irreps)
    if args.nroots > len(roots):
        raise ValueError(f"Requested {args.nroots} roots; only {len(roots)} available")
    noutput = args.nroots
    while (noutput < len(roots) and
           abs(roots[noutput][0] - roots[noutput - 1][0]) * HARTREE_TO_EV < 1e-5):
        noutput += 1
    distance = np.linalg.norm(np.subtract(atoms[1][1], atoms[0][1]))
    lines = [
        "PySCF singlet EE-EOM-CCSD for BH",
        f"Source setup: {args.fock_file}",
        f"B-H distance: {distance:.5f} bohr",
        f"Basis: {basis}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy: {mf.e_tot:.12f} Eh",
        f"CCSD total energy: {mycc.e_tot:.12f} Eh",
        "Point group: C2v; roots obtained by diagonalizing each symmetry block.",
        f"Roots requested: {args.nroots}; reported: {noutput} including degenerate partners.",
        "Root  C2v irrep  Excitation energy (Eh)  Excitation energy (eV)  Total energy (Eh)",
    ]
    for index, (energy, irrep) in enumerate(roots[:noutput], start=1):
        lines.append(
            f"{index:4d}  {irrep:<9}  {energy:22.12f}  "
            f"{energy * HARTREE_TO_EV:22.9f}  {mycc.e_tot + energy:17.12f}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {noutput} singlet roots to {output}")


if __name__ == "__main__":
    main()
