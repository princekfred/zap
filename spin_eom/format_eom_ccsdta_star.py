#!/usr/bin/env python3
"""Convert an EOM-CCSD(T)(a)* CSV report to a plain-text energy table."""

import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='EOM-CCSD(T)(a)* CSV file')
    parser.add_argument('--output', type=Path, help='Text report (default: input with .txt extension)')
    args = parser.parse_args()
    with args.input.open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('The input report has no states')
    ccsd = float(rows[0]['ccsd_ground_eh'])
    parent = float(rows[0]['hbar_reference_eh'])
    if not all(math.isfinite(x) for x in (ccsd, parent)):
        raise ValueError('The reference energies must be finite')
    for row in rows:
        if abs(float(row['ccsd_ground_eh']) - ccsd) > 1e-9 or abs(float(row['hbar_reference_eh']) - parent) > 1e-9:
            raise ValueError('The input rows do not share a common reference')
    lines = [
        'EE-EOM-CCSD(T)(a)* excitation energies',
        f'CCSD ground-state energy: {ccsd:.12f} Eh',
        f'Excitation energy reference, CCSD(T)(a): {parent:.12f} Eh',
        'Multiplicity: 1 = singlet, 3 = triplet, 5 = quintet',
        'Triples correction is the state-dependent (a)* correction.',
        '',
        'Multiplicity  Irrep    Total energy (Eh)    Excitation (eV)   Triples correction (Eh)',
        '------------  -----    -----------------    ---------------   -----------------------',
    ]
    for row in rows:
        multiplicity = int(row['multiplicity'])
        irrep = row['irrep']
        energy = float(row['energy_eh'])
        excitation = float(row['excitation_ev'])
        correction = float(row['triples_correction_eh'])
        if multiplicity not in (1, 3, 5) or not all(math.isfinite(x) for x in (energy, excitation, correction)):
            raise ValueError('The input contains an invalid or non-finite state')
        lines.append(f'{multiplicity:^12d}  {irrep:<5}  {energy:>21.12f}  {excitation:>17.9f}  {correction:>24.12f}')
    output = args.output or args.input.with_suffix('.txt')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Wrote {len(rows)} states to {output}')


if __name__ == '__main__':
    main()
