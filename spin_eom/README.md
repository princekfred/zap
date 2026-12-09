# Symmetry and spin analysis for EOM-CCSD

This small, input-driven PySCF workflow calculates singlet, triplet and spin-flip EOM-CCSD excitation energies for a molecule with a restricted closed-shell reference. It assigns Abelian point-group irreps and checks the spin of spin-flip roots without external reference energies.

## Requirements and run

Use Python 3 with NumPy, SciPy and PySCF (the repository's `requirements.txt` includes these). For example:

```bash
python -m pip install numpy scipy pyscf
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python spin_eom/run.py spin_eom/bh.json
```

Run this command from the repository root. The two sample inputs, `bh.json` and `ch_plus.json`, reproduce the equilibrium geometries used in this repository. Copy either to a new JSON file and edit it for your molecule. The atom list contains element symbols and Cartesian coordinates; set `unit` to `Bohr` or `Angstrom` to match the coordinates, specify charge and a PySCF basis, and choose a compatible Abelian point group. C1 is always a useful choice if symmetry is unknown. An even electron count and a valid closed-shell RHF reference are required.

```json
{
  "molecule": {
    "atoms": [["B", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 2.3289]]],
    "unit": "Bohr",
    "basis": "6-31g",
    "charge": 0,
    "symmetry": "C2v",
    "active_nmo": 6
  },
  "nroots": 25,
  "output_dir": "bh_results"
}
```

`active_nmo` is the total number of retained spatial orbitals, including **all** occupied orbitals. Virtual orbitals after that index are frozen. Omit it to keep all orbitals. The code does not freeze core orbitals. The supported symmetry values are `C1`, `Ci`, `Cs`, `C2`, `C2v`, `C2h`, `D2`, and `D2h`. The geometry must be compatible with the specified group. `nroots` is the number requested in each sector; all partners at the energy cutoff are included, so a file can contain more rows. If a sector has fewer roots than requested, reduce `nroots`.

Output paths are relative to the input file, unless `output_dir` is absolute. The program writes `eomee_ccsd_singlet.txt`, `eomee_ccsd_triplet.txt`, `eomee_ccsd_spin_flip.txt`, and `calculation.json`. Rerunning with the same output directory replaces those files. The text reports include the geometry, RHF and CCSD reference energies, irreps, excitation energies, and total energies; the spin-flip report also shows the spin assignment and S². Total energy is CCSD reference energy plus excitation energy; the ground state is not included among the EOM roots.

## Reference-state CCSD(T)

The same input format can also be used for a closed-shell reference-state CCSD(T) calculation:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python spin_eom/run_ccsd_t.py spin_eom/bh.json
```

This writes `ccsd_t.txt` in the input's `output_dir`; pass `--output PATH` to choose a report location. The report records the RHF and CCSD energies, the perturbative triples correction and the CCSD(T) total energy. The six inputs in `spin_eom/inputs` reproduce the BH and CH+ geometries used in the repository's full-operator outputs. The (T) correction applies to the reference state; it does not provide a triples correction to EOM excitation energies.

## EOM excited-state triples: EOM-CCSD(T)(a)*

`run_eom_ccsdta_star.py` uses the separate CCpy package to calculate state-specific neutral-excitation triples corrections. This is **EOM-CCSD(T)(a)***, a specific approximation distinct from other EOM-CCSD(T) variants and from ground-state CCSD(T). The calculations saved with the BH and CH+ full-operator outputs used CCpy 0.0.5, revision `1acfa2c97b6947cd2ba4ed8880e4447a21a0b596`. Install CCpy and its compiled dependencies following its [installation instructions](https://github.com/piecuch-group/ccpy), then run for example:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python spin_eom/run_eom_ccsdta_star.py \
  spin_eom/inputs/bh_re.json --per-irrep 4 --output bh_eom_ccsdta_star.csv
```

The output CSV contains the multiplicity, point-group irrep, total and excitation energies, the state-dependent star correction, and spin and left/right eigenvalue diagnostics. Excitation energies use the CCSD(T)(a) parent reference printed in `hbar_reference_eh`, not the ordinary ground-state CCSD(T) energy. Singlet, triplet, and quintet roots are targeted separately; `s2` and `spin_residual` test the spin of the excitation vector relative to the closed-shell reference. Repeated eigenvectors are omitted; the printed count records how many were removed. `--per-irrep` requests a number of initial guesses per irrep and multiplicity, not a guarantee that all states are found. Left/right root convergence and the spin and spatial symmetry of each reported root are checked. The saved outputs include metadata files stating their coverage and any omitted duplicates; the omitted states were not recovered.

To generate a plain-text table with the CCSD ground energy and the multiplicity, irrep, total energy, excitation energy and triples correction of each root:

```bash
python spin_eom/format_eom_ccsdta_star.py bh_eom_ccsdta_star.csv
```

The text file is written beside the CSV; use `--output PATH` to select a different location.

To create a Table I-style BH or Table II-style CH+ comparison from an existing EOM-CCSD table and the corrected CSV in the same directory, run:

```bash
python spin_eom/make_eom_ccsdta_table.py 'outputs/BHre/BH Full operator/eomee_ccsd_table.txt'
```

The generated `eomee_ccsdta_star_table.txt` matches states by spin, symmetry, and proximity to the earlier EOM-CCSD root. These assignments are not verified by wavefunction overlaps.

## How spin is assigned

The singlet and triplet EOM sectors are spin-adapted; their S² values are the values implied by the sector, and their spin-residual fields are blank. The spin-flip sector can contain both triplet and quintet components. For each spin-flip root, the code constructs the excitation state `R|reference>`, applies the spin-squared operator, and tests the spin eigenvalue and residual. For a restricted closed-shell reference, the CC cluster operator is spin scalar and commutes with S², so a spin-pure excitation state gives a spin-pure EOM state. S² = 2 identifies a triplet and S² = 6 identifies a quintet. A state failing the purity check is marked `unresolved`; its reported S² is a diagnostic of the excitation-state subspace, not necessarily the expectation value of the physical CC wavefunction.

Within an exactly degenerate group of the same spatial symmetry, the code resolves S² in the group's span; the labels then refer to spin-pure linear combinations, not necessarily the original arbitrary eigenvectors. The reported spin-flip `spin_residual` is the norm of `(S² - s2)R|reference>` after normalization. The `eom_residual` is for the underlying EOM eigenvector. Neither these spin labels nor an A1/A2/etc. label alone establishes a linear-molecule term symbol such as Σ or Δ.

## Limits and optional settings

The implementation is for a spin-free Hamiltonian and restricted closed-shell reference. It does not support open-shell references, spin-orbit coupling, frozen cores, or general non-Abelian groups. RHF and CCSD convergence alone do not guarantee that a single-reference calculation is reliable, especially for stretched bonds. EOM-CCSD accuracy and the retained orbital space remain modeling choices.

The code explicitly builds dense EOM Jacobians and determinant-space spin vectors. It is intended for small active spaces. The default maximum EOM dimension is 500; `max_dense_dimension` in the input can change that limit. A separate fixed guard limits the spin-analysis determinant count times the number of roots to five million. Calculations exceeding either limit fail with an explanation.

Optional top-level settings are `degeneracy_tolerance_ev` (default `1e-5`, used to include partners at the output cutoff), `spin_degeneracy_tolerance_eh` (default `1e-10`, used when resolving spin within a degenerate group), `spin_tolerance` (default `1e-6`, used for both the spin-purity residual and closeness to S² = 2 or 6), and `verbosity` (default `0`, passed to PySCF).
