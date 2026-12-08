"""Write triplet and spin-flip EE-EOM-CCSD root reports for a BH setup."""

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


def write_report(sector, eom_class, mycc, mf, orbital_irreps, args, setup):
    eom = eom_class(mycc)
    if sector == "triplet":
        # PySCF's packed mixed-spin doubles include diagonal coordinates that
        # are forbidden by antisymmetry. Project them out of the Jacobian.
        nocc = eom.nocc
        nvir = eom.nmo - nocc
        nov = nocc * nvir
        start = nov + nocc * (nocc - 1) // 2 * nvir * (nvir - 1) // 2
        forbidden = [start + i * (i + 1) // 2 + i for i in range(nov)]
        allowed = np.setdiff1d(np.arange(eom.vector_size()), forbidden)
        if args.nroots > len(allowed):
            raise ValueError(f"triplet: at most {len(allowed)} physical roots available")
        imds = eom.make_imds()
        basis_vectors = np.eye(eom.vector_size())[:, allowed]
        jacobian = np.column_stack(
            [eom.matvec(vector, imds)[allowed] for vector in basis_vectors.T]
        )
        eigenvalues, eigenvectors = np.linalg.eig(jacobian)
        if np.max(np.abs(eigenvalues.imag)) > 1e-8:
            raise RuntimeError("triplet: complex eigenvalues in projected Jacobian")
        order = np.argsort(eigenvalues.real)[: args.nroots]
        energies = eigenvalues[order].real
        selected = eigenvectors[:, order]
        residuals = np.linalg.norm(jacobian @ selected - selected * energies, axis=0)
        if np.max(residuals) > 1e-7:
            raise RuntimeError(f"triplet: maximum eigenpair residual {max(residuals):.3g}")
        vectors = np.zeros((len(energies), eom.vector_size()), dtype=selected.dtype)
        vectors[:, allowed] = selected.T
    else:
        energies, vectors = eom.kernel(nroots=args.nroots)
        energies = np.atleast_1d(energies)
        vectors = np.atleast_2d(vectors)
        converged = np.atleast_1d(eom.converged).astype(bool)
        if len(converged) != len(energies) or not np.all(converged):
            unconverged = np.flatnonzero(~converged) + 1
            raise RuntimeError(f"{sector}: roots {unconverged.tolist()} did not converge")
    if len(energies) != args.nroots:
        raise RuntimeError(f"{sector}: requested {args.nroots} roots but got {len(energies)}")

    basis, atoms, active_nmo = setup
    distance = np.linalg.norm(np.subtract(atoms[1][1], atoms[0][1]))
    lines = [
        f"PySCF {sector} EE-EOM-CCSD for BH",
        f"Source setup: {args.fock_file}",
        f"B-H distance: {distance:.5f} bohr",
        f"Basis: {basis}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy: {mf.e_tot:.12f} Eh",
        f"CCSD total energy: {mycc.e_tot:.12f} Eh",
        "Irreps are dominant components; degenerate eigenvectors can mix irreps.",
    ]
    if sector == "spin-flip":
        lines.append(
            "Spin-flip roots can include triplet components; they are not all quintets."
        )
    else:
        lines.append(
            "Triplet roots exclude redundant zero modes; numbering differs from the table."
        )
    lines.append(
        "Root  Dominant C2v irrep  Weight  Excitation energy (Eh)  "
        "Excitation energy (eV)  Total energy (Eh)"
    )
    for index, (energy, vector) in enumerate(zip(energies, vectors), start=1):
        weights = root_irrep_weights(eom, vector, orbital_irreps)
        irrep = max(weights, key=weights.get)
        energy = float(energy)
        lines.append(
            f"{index:4d}  {irrep:<18}  {weights[irrep]:6.3f}  "
            f"{energy:22.12f}  {energy * HARTREE_TO_EV:22.9f}  "
            f"{mycc.e_tot + energy:17.12f}"
        )
    filename_sector = "triplet_projected" if sector == "triplet" else "spin_flip"
    output = args.output_dir / f"eomee_ccsd_{filename_sector}.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {len(energies)} {sector} roots to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fock-file", type=Path, default=DEFAULT_FOCK_FILE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sector", choices=["triplet", "spin-flip", "both"], default="both")
    parser.add_argument("--nroots", type=int, default=25)
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")
    if args.output_dir is None:
        args.output_dir = args.fock_file.parent

    setup = read_bhre_setup(args.fock_file)
    basis, atoms, active_nmo = setup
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
    sectors = {"triplet": eom_rccsd.EOMEETriplet, "spin-flip": eom_rccsd.EOMEESpinFlip}
    for sector, eom_class in sectors.items():
        if args.sector in ("both", sector):
            write_report(sector, eom_class, mycc, mf, orbital_irreps, args, setup)


if __name__ == "__main__":
    main()
