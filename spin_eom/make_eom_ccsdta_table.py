#!/usr/bin/env python3
"""Compare selected EOM-CCSD(T)(a)* roots with the existing BH/CH+ CASCI table.

Match states by multiplicity, spatial symmetry and proximity of the uncorrected
EOM-CCSD(T)(a) excitation energy to the EOM-CCSD root in the existing table.
Energy-based matches do not establish wavefunction overlaps or state identity.
"""

import argparse
import csv
import re
from pathlib import Path

HARTREE_TO_EV = 27.211386245988
STATE_SYMMETRY = {
    '³Σ⁺': (3, ('A1',)), '¹Σ⁺': (1, ('A1',)),
    '⁵Σ⁻': (5, ('A2',)), '³Π': (3, ('B1', 'B2')),
    '¹Π': (1, ('B1', 'B2')), '¹Δ': (1, ('A1', 'A2')),
    '³Δ': (3, ('A1', 'A2')),
}
SPIN_NAMES = {1: 'singlet', 3: 'triplet', 5: 'quintet'}


def read_previous(path):
    text = path.read_text(encoding='utf-8')
    title = re.search(r'^(BH|CH\+)\s+(\d+\.\d+) Rₑ\s', text, re.MULTILINE)
    geometry = re.search(r'^Excitation energies in eV at R = .*$', text, re.MULTILINE)
    pattern = re.compile(r'^\s*(\d+\.\d+)\s+Rₑ\s+(\S+)\s+(\S+)\s+(\S+)\s+', re.MULTILINE)
    rows = [(state, float(casci), float(eom)) for _, state, casci, eom in pattern.findall(text)]
    if not title or not geometry or len(rows) != len(STATE_SYMMETRY):
        raise ValueError(f'Cannot read geometry and seven states from {path}')
    if {state for state, _, _ in rows} != set(STATE_SYMMETRY):
        raise ValueError(f'Unexpected state names in {path}')
    return title.group(1), float(title.group(2)), geometry.group(0), rows


def read_roots(path):
    with path.open(newline='', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
    roots = []
    for index, row in enumerate(entries, start=1):
        roots.append({'row': index, 'spin': int(row['multiplicity']), 'irrep': row['irrep'],
                      'omega_ev': float(row['omega_eh']) * HARTREE_TO_EV,
                      'excitation_ev': float(row['excitation_ev']),
                      'ccsd_ground': float(row['ccsd_ground_eh']),
                      'parent_ground': float(row['hbar_reference_eh'])})
    if not roots:
        raise ValueError('No EOM roots found')
    for field in ('ccsd_ground', 'parent_ground'):
        if any(abs(root[field] - roots[0][field]) > 1e-9 for root in roots):
            raise ValueError(f'EOM roots do not share {field}')
    return roots


def partners(roots, spin, irreps, tolerance):
    """Pair components with the same multiplicity and uncorrected energy."""
    left = [r for r in roots if r['spin'] == spin and r['irrep'] == irreps[0]]
    right = [r for r in roots if r['spin'] == spin and r['irrep'] == irreps[1]]
    return [(a, b) for a in left for b in right
            if abs(a['omega_ev'] - b['omega_ev']) <= tolerance]


def select_root(roots, state, old_eom_ev, max_difference, pair_tolerance):
    spin, irreps = STATE_SYMMETRY[state]
    if len(irreps) == 2:
        candidates = partners(roots, spin, irreps, pair_tolerance)
        if not candidates:
            raise RuntimeError(f'No degenerate {spin}-fold {irreps} pair for {state}')
        selected = min(candidates, key=lambda group: abs(sum(r['omega_ev'] for r in group) / 2 - old_eom_ev))
        if abs(selected[0]['excitation_ev'] - selected[1]['excitation_ev']) > pair_tolerance:
            raise RuntimeError(f'Corrected components of {state} are not degenerate')
    else:
        candidates = [r for r in roots if r['spin'] == spin and r['irrep'] == irreps[0]]
        # A1 and A2 also contain Delta components; exclude the paired ones from Sigma candidates.
        delta_ids = {r['row'] for pair in partners(roots, spin, ('A1', 'A2'), pair_tolerance) for r in pair}
        candidates = [r for r in candidates if r['row'] not in delta_ids]
        if not candidates:
            raise RuntimeError(f'No unpaired {spin}-fold {irreps[0]} candidate for {state}')
        selected = (min(candidates, key=lambda root: abs(root['omega_ev'] - old_eom_ev)),)
    match_error = abs(sum(r['omega_ev'] for r in selected) / len(selected) - old_eom_ev)
    if match_error > max_difference:
        raise RuntimeError(f'{state}: closest symmetry-compatible match differs from EOM-CCSD by {match_error:.6f} eV')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous_table', type=Path, help='Existing eomee_ccsd_table.txt')
    parser.add_argument('--roots', type=Path, help='EOM-CCSD(T)(a)* CSV (default: same directory)')
    parser.add_argument('--output', type=Path, help='Output table (default: same directory)')
    parser.add_argument('--max-match-ev', type=float, default=0.05)
    parser.add_argument('--pair-tolerance-ev', type=float, default=1e-5)
    args = parser.parse_args()
    if args.max_match_ev <= 0 or args.pair_tolerance_ev <= 0:
        parser.error('tolerances must be positive')
    folder = args.previous_table.parent
    input_roots = args.roots or folder / 'eomee_ccsdta_star.csv'
    output = args.output or folder / 'eomee_ccsdta_star_table.txt'
    molecule, factor, geometry, old_rows = read_previous(args.previous_table)
    roots = read_roots(input_roots)
    rows = []
    for state, casci_ev, old_eom_ev in old_rows:
        selected = select_root(roots, state, old_eom_ev, args.max_match_ev, args.pair_tolerance_ev)
        corrected_ev = sum(r['excitation_ev'] for r in selected) / len(selected)
        names = ', '.join(f"{SPIN_NAMES[r['spin']]} row {r['row']} ({r['irrep']})" for r in selected)
        rows.append((state, casci_ev, corrected_ev, names))
    reference = 'Table I' if molecule == 'BH' else 'Table II'
    lines = [f'{molecule} {factor:.1f} Rₑ EE-EOM-CCSD(T)(a)* excitations', '', geometry,
             f'CASCI values follow the existing {reference} comparison; energies are in eV.',
             'States are matched to EOM-CCSD by spin, symmetry and uncorrected energy; no wavefunction-overlap check was performed.',
             'Root row numbers refer to data rows in eomee_ccsdta_star.csv.', '',
             'Geom.    State   CASCI (eV)   EE-EOM-CCSD(T)(a)* (eV)   EOM roots',
             '-------- -----   ----------   ------------------------   ---------']
    for state, casci_ev, corrected_ev, names in rows:
        lines.append(f'{factor:.1f} Rₑ    {state:<5}   {casci_ev:>10.3f}   {corrected_ev:>24.3f}   {names}')
    lines.extend(['', f"CCSD ground-state energy: {roots[0]['ccsd_ground']:.12f} Eh.",
                  f"CCSD(T)(a) parent energy for excitation energies: {roots[0]['parent_ground']:.12f} Eh."])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Saved comparison table to {output}')


if __name__ == '__main__':
    main()
