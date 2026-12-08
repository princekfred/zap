"""Run triplet EE-EOM-CCSD for BH at 2.0 R_e using the existing BH2re setup."""

import argparse
import re
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import eom_rccsd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BH2RE_DIR = PROJECT_ROOT / "outputs" / "BH2re" / "BH Full operator"
DEFAULT_FOCK_FILE = BH2RE_DIR / "fock.txt"
DEFAULT_OUTPUT_FILE = BH2RE_DIR / "eomee_ccsd_triplet.txt"
HARTREE_TO_EV = 27.211386245988


def read_bh_setup(fock_file):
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
        raise ValueError(f"Could not read BH setup from {fock_file}")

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fock-file", type=Path, default=DEFAULT_FOCK_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--nroots", type=int, default=25)
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")

    basis, atoms, active_nmo = read_bh_setup(args.fock_file)
    mol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=0,
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    if active_nmo > mf.mo_coeff.shape[1]:
        raise ValueError("BH2re active-orbital count exceeds the PySCF orbital count")

    frozen_virtuals = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen_virtuals or None)
    mycc.verbose = 0
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")

    eom = eom_rccsd.EOMEETriplet(mycc)
    excitation_energies, _ = eom_rccsd.eomee_ccsd_triplet(
        eom, nroots=args.nroots
    )
    excitation_energies = np.atleast_1d(excitation_energies)

    distance = abs(atoms[1][1][2] - atoms[0][1][2])
    lines = [
        "BH2.0 triplet EE-EOM-CCSD",
        f"Source setup: {args.fock_file}",
        f"B-H distance: {distance:.5f} bohr",
        f"Basis: {basis}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy: {mf.e_tot:.12f} Eh",
        f"CCSD total energy: {mycc.e_tot:.12f} Eh",
        "Root  Excitation energy (Eh)  Excitation energy (eV)  Total energy (Eh)",
    ]
    for root, energy in enumerate(excitation_energies, start=1):
        energy = float(energy)
        lines.append(
            f"{root:4d}  {energy:22.12f}  {energy * HARTREE_TO_EV:22.9f}  "
            f"{mycc.e_tot + energy:17.12f}"
        )

    output_text = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output_text, encoding="utf-8")
    print(output_text, end="")
    print(f"Saved output to {args.output}")


if __name__ == "__main__":
    main()
