#!/usr/bin/env python3
"""Calculate a closed-shell reference-state CCSD(T) energy from a JSON input.

Usage: python spin_eom/run_ccsd_t.py spin_eom/bh.json [--output report.txt]
"""

import argparse
import json
from pathlib import Path

from pyscf import cc, gto, scf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input JSON, as for run.py")
    parser.add_argument("--output", type=Path, help="Report file path")
    args = parser.parse_args()

    config = json.loads(args.input.read_text(encoding="utf-8"))
    molecule = config["molecule"]
    group = molecule.get("symmetry", "C1")
    unit = molecule.get("unit", "Angstrom")
    charge = int(molecule.get("charge", 0))
    mol = gto.M(
        atom=molecule["atoms"],
        basis=molecule["basis"],
        unit=unit,
        charge=charge,
        spin=0,
        symmetry=group,
        verbose=int(config.get("verbosity", 0)),
    )
    if mol.nelectron % 2:
        raise ValueError("This workflow requires an even-electron closed-shell reference")

    mf = scf.RHF(mol).run()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    active_nmo = int(molecule.get("active_nmo", mf.mo_coeff.shape[1]))
    nocc = mol.nelectron // 2
    if not nocc < active_nmo <= mf.mo_coeff.shape[1]:
        raise ValueError(
            f"active_nmo must be greater than nocc={nocc} and at most "
            f"{mf.mo_coeff.shape[1]}"
        )
    frozen = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen or None).run()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")
    triples_correction = float(mycc.ccsd_t())
    ccsdt_total = float(mycc.e_tot + triples_correction)

    output = args.output
    if output is None:
        output_dir = Path(config.get("output_dir", "results"))
        if not output_dir.is_absolute():
            output_dir = args.input.resolve().parent / output_dir
        output = output_dir / "ccsd_t.txt"
    lines = [
        "PySCF closed-shell reference-state CCSD(T)",
        f"Input file: {args.input}",
        f"Geometry ({unit}):",
    ]
    for symbol, coords in molecule["atoms"]:
        lines.append(f"  {symbol}  " + "  ".join(f"{float(c):.10f}" for c in coords))
    lines += [
        f"Basis: {molecule['basis']}",
        f"Charge: {charge}",
        "Reference: RHF, spin 0",
        f"Point group: {group}",
        f"Electrons: {mol.nelectron}",
        f"Retained spatial orbitals: {active_nmo}",
        f"Occupied spatial orbitals: {nocc}",
        f"Total spatial orbitals before freezing: {mf.mo_coeff.shape[1]}",
        f"Frozen virtual orbital indices (zero-based): {frozen}",
        f"RHF converged: {mf.converged}",
        f"CCSD converged: {mycc.converged}",
        f"RHF total energy: {mf.e_tot:.12f} Eh",
        f"CCSD correlation energy: {mycc.e_corr:.12f} Eh",
        f"CCSD total energy: {mycc.e_tot:.12f} Eh",
        f"(T) correction: {triples_correction:.12f} Eh",
        f"CCSD(T) total energy: {ccsdt_total:.12f} Eh",
        "The (T) correction is for the reference state, not EOM excitation energies.",
    ]
    text = "\n".join(lines) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"Saved output to {output}")


if __name__ == "__main__":
    main()
