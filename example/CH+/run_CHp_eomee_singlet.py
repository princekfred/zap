"""Run singlet EE-EOM-CCSD for CH+ using an existing geometry output."""

import argparse
import re
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf, symm
from pyscf.cc import eom_rccsd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOCK_FILE = (
    PROJECT_ROOT / "outputs" / "CH+re" / "CH+ Full operator" / "fock.txt"
)
HARTREE_TO_EV = 27.211386245988


def read_chp_setup(fock_file):
    text = Path(fock_file).read_text(encoding="utf-8")
    basis_match = re.search(r"^Basis set:\s*(\S+)\s*$", text, re.MULTILINE)
    nmo_match = re.search(
        r"^Number of spatial orbitals:\s*(\d+)\s*$", text, re.MULTILINE
    )
    lines = text.splitlines()
    geometry_start = next(
        (i + 1 for i, line in enumerate(lines) if line.strip() == "Geometry (bohr):"),
        None,
    )
    if not basis_match or not nmo_match or geometry_start is None:
        raise ValueError(f"Could not read CH+ setup from {fock_file}")

    atom_line = re.compile(
        r"^\s*([A-Z][a-z]?)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s*$"
    )
    atoms = []
    for line in lines[geometry_start:]:
        match = atom_line.match(line)
        if not match:
            if atoms:
                break
            continue
        symbol, x, y, z = match.groups()
        atoms.append((symbol, (float(x), float(y), float(z))))
    if not atoms:
        raise ValueError(f"No geometry atoms found in {fock_file}")
    return basis_match.group(1), atoms, int(nmo_match.group(1))


def singlet_irrep_weights(eom, vector, orbital_irreps):
    r1, r2 = eom.vector_to_amplitudes(vector, eom.nmo, eom.nocc)
    nocc = eom.nocc
    nvir = eom.nmo - nocc
    weights = np.zeros(4)
    for i in range(nocc):
        for a in range(nvir):
            irrep = orbital_irreps[i] ^ orbital_irreps[nocc + a]
            weights[irrep] += abs(r1[i, a]) ** 2
    for i in range(nocc):
        for j in range(nocc):
            for a in range(nvir):
                for b in range(nvir):
                    irrep = (
                        orbital_irreps[i]
                        ^ orbital_irreps[j]
                        ^ orbital_irreps[nocc + a]
                        ^ orbital_irreps[nocc + b]
                    )
                    weights[irrep] += abs(r2[i, j, a, b]) ** 2
    if weights.sum() == 0:
        raise ValueError("Could not classify an EOM root by C2v symmetry")
    return weights / weights.sum()


def assign_root_irreps(energies, vectors, eom, orbital_irreps):
    labels = ["A1", "A2", "B1", "B2"]
    weights = [
        singlet_irrep_weights(eom, vector, orbital_irreps) for vector in vectors
    ]
    assigned = [None] * len(energies)
    groups = []
    start = 0
    for i in range(1, len(energies) + 1):
        same_energy = (
            i < len(energies)
            and abs(float(energies[i]) - float(energies[i - 1]))
            * HARTREE_TO_EV
            < 1e-5
        )
        if not same_energy:
            groups.append(list(range(start, i)))
            start = i

    for group in groups:
        if len(group) == 1:
            index = group[0]
            assigned[index] = labels[int(np.argmax(weights[index]))]
            continue
        totals = np.sum([weights[index] for index in group], axis=0)
        counts = np.floor(totals).astype(int)
        remaining = len(group) - int(counts.sum())
        fractional = totals - counts
        for irrep_index in np.argsort(-fractional)[:remaining]:
            counts[irrep_index] += 1
        group_labels = [
            labels[irrep_index]
            for irrep_index, count in enumerate(counts)
            for _ in range(count)
        ]
        for index, label in zip(group, group_labels):
            assigned[index] = label
    return assigned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fock-file", type=Path, default=DEFAULT_FOCK_FILE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--nroots", type=int, default=25)
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")

    basis, atoms, active_nmo = read_chp_setup(args.fock_file)
    output_file = args.output or args.fock_file.parent / "eomee_ccsd_singlet.txt"
    distance = abs(atoms[1][1][2] - atoms[0][1][2])
    mol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=1,
        spin=0,
        symmetry="C2v",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    if active_nmo > mf.mo_coeff.shape[1]:
        raise ValueError("CH+ active-orbital count exceeds the PySCF orbital count")

    frozen_virtuals = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen_virtuals or None)
    mycc.verbose = 0
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")

    eom = eom_rccsd.EOMEESinglet(mycc)
    excitation_energies, eom_vectors = eom_rccsd.eomee_ccsd_singlet(
        eom, nroots=args.nroots
    )
    excitation_energies = np.atleast_1d(excitation_energies)
    eom_vectors = np.asarray(eom_vectors)
    irrep_bits = {"A1": 0, "A2": 1, "B1": 2, "B2": 3}
    orbital_irreps = [
        irrep_bits[symm.irrep_id2name("C2v", int(irrep))]
        for irrep in mf.orbsym[:active_nmo]
    ]
    root_irreps = assign_root_irreps(
        excitation_energies, eom_vectors, eom, orbital_irreps
    )

    lines = [
        "PySCF singlet EE-EOM-CCSD for CH+",
        f"Source setup: {args.fock_file}",
        f"B-H distance: {distance:.5f} bohr",
        f"Basis: {basis}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy: {mf.e_tot:.12f} Eh",
        f"CCSD total energy: {mycc.e_tot:.12f} Eh",
        "Root  C2v irrep  Excitation energy (Eh)  Excitation energy (eV)  Total energy (Eh)",
    ]
    for root, (energy, irrep) in enumerate(
        zip(excitation_energies, root_irreps), start=1
    ):
        energy = float(energy)
        lines.append(
            f"{root:4d}  {irrep:<9}  {energy:22.12f}  "
            f"{energy * HARTREE_TO_EV:22.9f}  "
            f"{mycc.e_tot + energy:17.12f}"
        )

    output_text = "\n".join(lines) + "\n"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(output_text, encoding="utf-8")
    print(output_text, end="")
    print(f"Saved output to {output_file}")


if __name__ == "__main__":
    main()
