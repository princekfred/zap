"""Produce a Table I-style, all-state EE-EOM-CCSD report for BH geometries."""

import argparse
import re
from pathlib import Path

import numpy as np
from pyscf import cc, gto, scf, symm
from pyscf.cc import eom_rccsd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BHRE_DIR = PROJECT_ROOT / "outputs" / "BHre" / "BH Full operator"
DEFAULT_FOCK_FILE = BHRE_DIR / "fock.txt"
DEFAULT_CASCI_FILE = BHRE_DIR / "CASCI_output.txt"
EQUILIBRIUM_BOND_BOHR = 2.3289
HARTREE_TO_EV = 27.211386245988

PAPER_CASCI_EV = {
    1.0: {"³Σ⁺": 8.402, "¹Σ⁺": 8.111, "⁵Σ⁻": 8.161, "³Π": 1.300, "¹Π": 3.376, "¹Δ": 6.957, "³Δ": 11.903},
    1.5: {"³Σ⁺": 3.691, "¹Σ⁺": 8.109, "⁵Σ⁻": 5.815, "³Π": 1.660, "¹Π": 2.518, "¹Δ": 7.406, "³Δ": 9.509},
    2.0: {"³Σ⁺": 1.265, "¹Σ⁺": 6.136, "⁵Σ⁻": 4.297, "³Π": 0.888, "¹Π": 1.027, "¹Δ": 7.371, "³Δ": 7.928},
}

TABLE_STATES = [
    {"state": "³Σ⁺", "sector": "triplet", "irreps": ["A1"]},
    {"state": "¹Σ⁺", "sector": "singlet", "irreps": ["A1"]},
    {"state": "⁵Σ⁻", "sector": "spin-flip", "irreps": ["A2"]},
    {"state": "³Π", "sector": "triplet", "irreps": ["B1", "B2"]},
    {"state": "¹Π", "sector": "singlet", "irreps": ["B1", "B2"]},
    {"state": "¹Δ", "sector": "singlet", "irreps": ["A1", "A2"]},
    {"state": "³Δ", "sector": "triplet", "irreps": ["A1", "A2"]},
]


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


def read_casci_energies(casci_file):
    values = []
    in_states = False
    for line in Path(casci_file).read_text(encoding="utf-8").splitlines():
        if line.strip() == "# casci_state_energies_hartree":
            in_states = True
            continue
        if in_states and line.strip() and not line.lstrip().startswith("#"):
            values.append(float(line.strip()))
    if not values:
        raise ValueError(f"No CASCI energy list found in {casci_file}")
    return values


def geometry_factor(atoms):
    if len(atoms) != 2:
        raise ValueError("Expected a diatomic BH geometry")
    distance = abs(atoms[1][1][2] - atoms[0][1][2])
    factor = round(distance / EQUILIBRIUM_BOND_BOHR, 1)
    if factor not in PAPER_CASCI_EV:
        raise ValueError(f"Unsupported BH bond-length factor {factor} R_e")
    return factor


def root_irrep_weights(eom, vector, orbital_irreps):
    amplitudes = eom.vector_to_amplitudes(vector, eom.nmo, eom.nocc)
    if isinstance(amplitudes[1], tuple):
        r1, r2_blocks = amplitudes
        r2_blocks = list(r2_blocks)
    else:
        r1, r2 = amplitudes
        r2_blocks = [r2]

    nocc = eom.nocc
    nvir = eom.nmo - nocc
    weights = np.zeros(4)
    for i in range(nocc):
        for a in range(nvir):
            irrep = orbital_irreps[i] ^ orbital_irreps[nocc + a]
            weights[irrep] += abs(r1[i, a]) ** 2
    for r2 in r2_blocks:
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
    weights /= weights.sum()
    return dict(zip(["A1", "A2", "B1", "B2"], weights.tolist()))


def run_sector(mycc, cls, orbital_irreps, nroots):
    eom = cls(mycc)
    energies, vectors = eom.kernel(nroots=nroots)
    energies = np.atleast_1d(energies)
    vectors = np.asarray(vectors)
    return [
        {
            "root": i,
            "energy_ev": float(energy) * HARTREE_TO_EV,
            "irrep_weights": root_irrep_weights(eom, vector, orbital_irreps),
        }
        for i, (energy, vector) in enumerate(zip(energies, vectors), start=1)
    ]


def dominant_irrep(root):
    return max(root["irrep_weights"], key=root["irrep_weights"].get)


def degenerate_pairs(roots, target_irreps, weight_threshold=1.5):
    pairs = []
    for root in roots:
        group = [
            other
            for other in roots
            if abs(other["energy_ev"] - root["energy_ev"]) < 1e-5
        ]
        if len(group) < 2:
            continue
        root_ids = {item["root"] for item in group}
        if any(root_ids == {item["root"] for item in old} for old in pairs):
            continue
        target_weight = sum(
            item["irrep_weights"][irrep]
            for item in group
            for irrep in target_irreps
        )
        if target_weight >= weight_threshold:
            pairs.append(group[:2])
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fock-file", type=Path, default=DEFAULT_FOCK_FILE)
    parser.add_argument("--casci-file", type=Path, default=DEFAULT_CASCI_FILE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--nroots", type=int, default=25)
    args = parser.parse_args()
    if args.nroots < 1:
        parser.error("--nroots must be at least 1")

    basis, atoms, active_nmo = read_bhre_setup(args.fock_file)
    re_factor = geometry_factor(atoms)
    output_file = args.output or args.fock_file.parent / "eomee_ccsd_table.txt"
    mol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=0,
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
        raise ValueError("BHre active-orbital count exceeds the PySCF orbital count")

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
    sectors = {
        "singlet": run_sector(
            mycc, eom_rccsd.EOMEESinglet, orbital_irreps, args.nroots
        ),
        "triplet": run_sector(
            mycc, eom_rccsd.EOMEETriplet, orbital_irreps, args.nroots
        ),
        "spin-flip": run_sector(
            mycc, eom_rccsd.EOMEESpinFlip, orbital_irreps, args.nroots
        ),
    }

    casci = read_casci_energies(args.casci_file)
    casci_ground = casci[0]
    rows = []
    for state in TABLE_STATES:
        reference_ev = PAPER_CASCI_EV[re_factor][state["state"]]
        casci_levels = [
            (energy - casci_ground) * HARTREE_TO_EV for energy in casci[1:]
        ]
        casci_ev = min(casci_levels, key=lambda energy: abs(energy - reference_ev))
        sector_roots = sectors[state["sector"]]
        if len(state["irreps"]) == 1:
            irrep = state["irreps"][0]
            candidates = [
                root
                for root in sector_roots
                if root["irrep_weights"][irrep] >= 0.5
            ]
            delta_roots = {
                root["root"]
                for pair in degenerate_pairs(sector_roots, ["A1", "A2"])
                for root in pair
            }
            candidates = [root for root in candidates if root["root"] not in delta_roots]
            if state["sector"] == "spin-flip":
                candidates = [
                    root
                    for root in candidates
                    if not any(
                        triplet["irrep_weights"][irrep] >= 0.5
                        and abs(root["energy_ev"] - triplet["energy_ev"]) < 1e-5
                        for triplet in sectors["triplet"]
                    )
                ]
            if not candidates:
                raise RuntimeError(
                    f"No unpaired {state['sector']} root found for {state['state']} ({irrep})"
                )
            selected = [
                min(candidates, key=lambda root: abs(root["energy_ev"] - reference_ev))
            ]
        else:
            # Degenerate partners may be returned as rotated combinations of
            # the two C2v components, so identify them by their shared energy.
            pair_groups = degenerate_pairs(sector_roots, state["irreps"])
            if not pair_groups:
                raise RuntimeError(
                    f"No degenerate {state['sector']} pair found for {state['state']}"
                )
            selected = min(
                pair_groups,
                key=lambda group: abs(
                    np.mean([root["energy_ev"] for root in group]) - reference_ev
                ),
            )
        eom_ev = float(np.mean([root["energy_ev"] for root in selected]))
        roots = ", ".join(
            f"{state['sector']} {root['root']} ({dominant_irrep(root)})"
            for root in selected
        )
        rows.append((state["state"], casci_ev, eom_ev, roots))

    lines = [
        f"BH {re_factor:.1f} Rₑ EE-EOM-CCSD excitations",
        "",
        f"Excitation energies in eV at R = {re_factor:.1f} Rₑ = {abs(atoms[1][1][2] - atoms[0][1][2]):.5f} bohr.",
        "The CASCI values are read from the existing output; EE-EOM-CCSD values use the singlet, triplet, and spin-flip sectors.",
        "",
        "Geom.    State   CASCI (eV)   EE-EOM-CCSD (eV)   EOM roots",
        "-------- -----   ----------   ----------------   ---------",
    ]
    for state, casci_ev, eom_ev, roots in rows:
        lines.append(f"{re_factor:.1f} Rₑ    {state:<5}   {casci_ev:>10.3f}   {eom_ev:>16.3f}   {roots}")
    lines.extend(
        [
            "",
            f"RHF total energy: {mf.e_tot:.12f} Eh. CCSD total energy: {mycc.e_tot:.12f} Eh.",
        ]
    )

    output_text = "\n".join(lines) + "\n"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(output_text, encoding="utf-8")
    print(output_text, end="")
    print(f"Saved output to {output_file}")


if __name__ == "__main__":
    main()
