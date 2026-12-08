"""Run PySCF singlet EE-EOM-CCSD for the BHre active space.

The geometry, basis, and active-orbital count are read from the existing
BHre full-operator fock.txt output. The conventional RCCSD reference is
recomputed because the saved t1_t2.txt contains QSC-UCCSD parameters, not
RCCSD cluster amplitudes.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf
from pyscf.cc import eom_rccsd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOCK_FILE = PROJECT_ROOT / "outputs" / "BHre" / "BH Full operator" / "fock.txt"
DEFAULT_OUTPUT_FILE = (
    PROJECT_ROOT / "outputs" / "BHre" / "BH Full operator" / "eomee_ccsd_singlet.txt"
)


def read_bhre_setup(fock_file):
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

    atoms = []
    atom_line = re.compile(
        r"^\s*([A-Z][a-z]?)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s+([-+\d.eE]+)\s*$"
    )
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
    parser.add_argument(
        "--nroots",
        type=int,
        default=25,
        help="Number of singlet EOM roots (default: 25)",
    )
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")

    basis, atoms, active_nmo = read_bhre_setup(args.fock_file)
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
        raise ValueError(
            f"BHre output requests {active_nmo} orbitals, but PySCF produced "
            f"only {mf.mo_coeff.shape[1]}"
        )

    frozen_virtuals = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen_virtuals or None)
    mycc.verbose = 0
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")

    eom = eom_rccsd.EOMEESinglet(mycc)
    excitation_energies, _ = eom_rccsd.eomee_ccsd_singlet(
        eom, nroots=args.nroots
    )
    excitation_energies = np.atleast_1d(excitation_energies)

    lines = [
        "PySCF singlet EE-EOM-CCSD for BHre",
        f"Source setup: {args.fock_file}",
        f"Geometry (bohr): {atoms}",
        f"Basis: {basis}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy (Eh): {mf.e_tot:.12f}",
        f"CCSD total energy (Eh): {mycc.e_tot:.12f}",
        "Root  Excitation energy (Eh)  Total energy (Eh)",
    ]
    for root, omega in enumerate(excitation_energies, start=1):
        omega = float(omega)
        lines.append(f"{root:4d}  {omega:22.12f}  {mycc.e_tot + omega:17.12f}")

    output_text = "\n".join(lines) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output_text, encoding="utf-8")
    print(output_text, end="")
    print(f"Saved output to {args.output}")


if __name__ == "__main__":
    main()
