#!/usr/bin/env python3
"""Input-driven symmetry-resolved EOM-CCSD calculations.

Usage: python run.py input.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf, symm
from pyscf.cc import eom_rccsd

from spin_analysis import classify_spin_flip


HARTREE_TO_EV = 27.211386245988
ABELIAN_GROUPS = ("C1", "Ci", "Cs", "C2", "C2v", "C2h", "D2", "D2h")


def component_weights(eom, vector, orbital_ids):
    """Identify spatial irreps of an EOM vector from its amplitudes."""
    singles, doubles = eom.vector_to_amplitudes(vector, eom.nmo, eom.nocc)
    if not isinstance(doubles, tuple):
        doubles = (doubles,)
    weights = np.zeros(8)
    nocc = eom.nocc
    nvir = eom.nmo - nocc
    for i in range(nocc):
        for a in range(nvir):
            weights[orbital_ids[i] ^ orbital_ids[nocc + a]] += abs(singles[i, a]) ** 2
    for block in doubles:
        for i in range(nocc):
            for j in range(nocc):
                for a in range(nvir):
                    for b in range(nvir):
                        irrep = (orbital_ids[i] ^ orbital_ids[j] ^
                                 orbital_ids[nocc + a] ^ orbital_ids[nocc + b])
                        weights[irrep] += abs(block[i, j, a, b]) ** 2
    total = weights.sum()
    if total == 0:
        raise RuntimeError("Could not classify an EOM basis vector by symmetry")
    return weights / total


def sector_roots(mycc, sector, group, orbital_ids, max_dimension):
    """Construct and diagonalize a small EOM Jacobian in spatial-irrep blocks."""
    cls = {"singlet": eom_rccsd.EOMEESinglet,
           "triplet": eom_rccsd.EOMEETriplet,
           "spin_flip": eom_rccsd.EOMEESpinFlip}[sector]
    eom = cls(mycc)
    size = eom.vector_size()
    if size > max_dimension:
        raise ValueError(
            f"{sector} EOM dimension {size} exceeds max_dense_dimension "
            f"{max_dimension}; use a smaller active space or explicitly increase "
            "the limit if you have sufficient time and memory"
        )

    allowed = np.arange(size)
    if sector == "triplet":
        # The antisymmetric mixed-spin doubles have redundant packed diagonal
        # coordinates, which produce spurious zero eigenvalues in PySCF.
        no = eom.nocc
        nv = eom.nmo - no
        nov = no * nv
        offset = nov + no * (no - 1) // 2 * nv * (nv - 1) // 2
        forbidden = [offset + i * (i + 1) // 2 + i for i in range(nov)]
        allowed = np.setdiff1d(allowed, forbidden)

    unit = np.eye(size)[:, allowed]
    sym_ids = []
    for vector in unit.T:
        weights = component_weights(eom, vector, orbital_ids)
        irrep_id = int(np.argmax(weights))
        if weights[irrep_id] < 1 - 1e-10:
            raise RuntimeError("EOM basis vector is not symmetry-pure")
        sym_ids.append(irrep_id)
    sym_ids = np.asarray(sym_ids)

    imds = eom.make_imds()
    matrix = np.column_stack([eom.matvec(vector, imds)[allowed] for vector in unit.T])
    off_block = sym_ids[:, None] != sym_ids[None, :]
    max_off_block = float(np.max(np.abs(matrix[off_block]))) if off_block.any() else 0.0
    if max_off_block > 1e-8:
        raise RuntimeError(f"{sector}: symmetry blocks mix ({max_off_block:.3g} Eh)")

    roots = []
    for irrep_id in sorted(set(sym_ids)):
        indexes = np.flatnonzero(sym_ids == irrep_id)
        block = matrix[np.ix_(indexes, indexes)]
        values, vectors = np.linalg.eig(block)
        if np.max(np.abs(values.imag)) > 1e-8:
            raise RuntimeError(f"{sector}: complex eigenvalues in irrep {irrep_id}")
        residuals = np.linalg.norm(block @ vectors - vectors * values, axis=0)
        if np.max(residuals) > 1e-7:
            raise RuntimeError(f"{sector}: EOM eigenpair residual exceeds tolerance")
        name = "A" if group == "C1" else symm.irrep_id2name(group, int(irrep_id))
        for k, value in enumerate(values):
            full = np.zeros(size, dtype=vectors.dtype)
            full[allowed[indexes]] = vectors[:, k]
            roots.append({"energy": float(value.real), "irrep": name,
                          "vector": full})
    roots.sort(key=lambda root: (root["energy"], root["irrep"]))
    return eom, roots, max_off_block


def selected_roots(roots, count, tolerance_ev):
    """Keep complete degenerate groups at the requested energy cutoff."""
    if count > len(roots):
        raise ValueError(f"Requested {count} roots; only {len(roots)} exist")
    end = count
    cutoff = roots[count - 1]["energy"]
    while end < len(roots) and (roots[end]["energy"] - cutoff) * HARTREE_TO_EV <= tolerance_ev:
        end += 1
    return roots[:end]


def write_text_report(path, sector, roots, molecule, input_file, group, active_nmo,
                      rhf_energy, ccsd_energy):
    """Write a human-readable EOM-CCSD report."""
    unit = molecule.get("unit", "Angstrom")
    title = sector.replace("_", "-")
    lines = [
        f"PySCF {title} EE-EOM-CCSD",
        f"Source setup: {input_file}",
        f"Geometry ({unit}):",
    ]
    for symbol, coordinates in molecule["atoms"]:
        lines.append(f"  {symbol:<3} " + "  ".join(f"{float(x):.10f}" for x in coordinates))
    lines.extend([
        f"Basis: {molecule['basis']}",
        f"Active spatial orbitals: {active_nmo}",
        f"RHF total energy: {rhf_energy:.12f} Eh",
        f"CCSD total energy: {ccsd_energy:.12f} Eh",
        "Irreps are assigned by diagonalizing point-group symmetry blocks.",
    ])
    if sector == "spin_flip":
        lines.append("Spin-flip roots can include triplet and quintet states.")
        lines.append("Degenerate states of the same irrep can be spin-resolved combinations.")
    header = (f"Root  {group} irrep  Excitation energy (Eh)  "
              "Excitation energy (eV)  Total energy (Eh)")
    if sector == "spin_flip":
        header += "  Spin        S^2"
    lines.append(header)
    for index, root in enumerate(roots, start=1):
        energy = root["energy"]
        line = (f"{index:4d}  {root['irrep']:<9}  {energy:22.12f}  "
                f"{energy * HARTREE_TO_EV:22.9f}  {ccsd_energy + energy:17.12f}")
        if sector == "spin_flip":
            spin = root["spin"]
            s2 = "unresolved" if spin["s2"] is None else f"{spin['s2']:.6f}"
            line += f"  {spin['label']:<10}  {s2:>10}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON input file")
    args = parser.parse_args()
    config = json.loads(args.input.read_text(encoding="utf-8"))
    molecule = config["molecule"]
    group = molecule.get("symmetry", "C1")
    if group not in ABELIAN_GROUPS:
        raise ValueError(f"symmetry must be one of {', '.join(ABELIAN_GROUPS)}")
    count = int(config.get("nroots", 25))
    max_dimension = int(config.get("max_dense_dimension", 500))
    degeneracy_ev = float(config.get("degeneracy_tolerance_ev", 1e-5))
    spin_tolerance = float(config.get("spin_tolerance", 1e-6))
    spin_degeneracy_eh = float(config.get("spin_degeneracy_tolerance_eh", 1e-10))
    if count < 1 or max_dimension < 1 or degeneracy_ev < 0 or spin_tolerance <= 0 or spin_degeneracy_eh < 0:
        raise ValueError("nroots, max_dense_dimension, and spin_tolerance must be positive; degeneracy tolerances must be nonnegative")

    mol = gto.M(atom=molecule["atoms"], basis=molecule["basis"],
                unit=molecule.get("unit", "Angstrom"),
                charge=int(molecule.get("charge", 0)), spin=0,
                symmetry=group, verbose=int(config.get("verbosity", 0)))
    if mol.nelectron % 2:
        raise ValueError("This workflow requires an even-electron closed-shell reference")
    mf = scf.RHF(mol).run()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    active_nmo = int(molecule.get("active_nmo", mf.mo_coeff.shape[1]))
    nocc = mol.nelectron // 2
    if not nocc < active_nmo <= mf.mo_coeff.shape[1]:
        raise ValueError(f"active_nmo must be greater than nocc={nocc} and at most {mf.mo_coeff.shape[1]}")
    frozen = list(range(active_nmo, mf.mo_coeff.shape[1]))
    mycc = cc.CCSD(mf, frozen=frozen or None).run()
    if not mycc.converged:
        raise RuntimeError("CCSD did not converge")
    if group == "C1":
        orbital_ids = [0] * active_nmo
    else:
        orbital_ids = [int(x) for x in mf.orbsym[:active_nmo]]
        if any(x < 0 or x > 7 for x in orbital_ids):
            raise ValueError("Only Abelian point-group irreps with IDs 0–7 are supported")

    output_dir = Path(config.get("output_dir", "results"))
    if not output_dir.is_absolute():
        output_dir = args.input.resolve().parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"molecule": molecule, "nroots_requested": count,
               "rhf_total_energy_eh": float(mf.e_tot),
               "ccsd_total_energy_eh": float(mycc.e_tot),
               "spin_diagnostics_note": (
                   "Singlet and triplet S2 values follow from their spin-adapted "
                   "solver sectors; spin-flip S2 is tested on R|reference>. "
                   "Degenerate same-irrep labels may refer to rotated combinations."
               ),
               "sectors": {}}
    for sector in ("singlet", "triplet", "spin_flip"):
        eom, roots, off_block = sector_roots(mycc, sector, group, orbital_ids, max_dimension)
        if sector == "spin_flip":
            assignments = classify_spin_flip(
                eom, np.array([root["energy"] for root in roots]),
                np.array([root["vector"] for root in roots]),
                [root["irrep"] for root in roots],
                degeneracy_tol=spin_degeneracy_eh,
                spin_tol=spin_tolerance,
            )
            if len(assignments) != len(roots):
                raise RuntimeError("Spin analysis returned an incorrect number of roots")
            for root, assignment in zip(roots, assignments):
                root["spin"] = assignment
        report = selected_roots(roots, count, degeneracy_ev)
        output = output_dir / f"eomee_ccsd_{sector}.txt"
        write_text_report(output, sector, report, molecule, args.input, group,
                          active_nmo, mf.e_tot, mycc.e_tot)
        summary["sectors"][sector] = {"file": output.name, "roots": len(report),
                                      "max_off_block_element": off_block}
        print(f"Wrote {len(report)} {sector} roots to {output}")
    (output_dir / "calculation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
