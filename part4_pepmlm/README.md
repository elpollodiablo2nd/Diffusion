# Part 4 — PepMLM peptide binder generation against BHRF1

De novo linear peptide binders (15 aa) against the EBV apoptosis regulator BHRF1
(UniProt P03182), generated with PepMLM-650M and evaluated in silico.

## Steps

```
.venv/bin/python part4_pepmlm/step1_data.py        # download UniProt/PDB/AlphaFold data -> data/
.venv/bin/python part4_pepmlm/step2_generate.py    # PepMLM-650M sampling (N=300, L=15, seed 42) + PPL -> out/peptides_raw.csv
.venv/bin/python part4_pepmlm/step3_dock.py        # smina docking (Vina + DFIRE scoring) + LightDock-DFIRE -> out/docking.csv, out/control.json
.venv/bin/python part4_pepmlm/step4_colabfold.py   # ColabFold AF2-multimer v3 on top 20 -> out/colabfold.csv
.venv/bin/python part4_pepmlm/step5_report.py      # ranked out/peptides.csv + out/report.md
```

## Notes (CPU-only sandbox, 4 GiB memory cap)

- Standalone AutoDock Vina 1.2.x OOMs for ligands with >=~120 atoms in a 4 GiB
  cgroup (measured: 15-mer = 154 atoms -> ~4.0 GB anon-rss -> OOM-kill), so the Vina
  scoring function is run through smina 2020.12.10 (a Vina 1.1.2 fork) with
  `--scoring vina`; the smina column uses smina's default DFIRE-based scoring.
  Ligands are docked rigid (TORSDOF 0) — exhaustive search over 60+ torsions is
  infeasible; 3D conformers are generated with RDKit (ETKDGv3 + MMFF).
- Docking box: center (89.82, -44.23, -17.41) = BID chain B centroid in 8SM5,
  size 26x20x28 A; receptor = BHRF1 chain A trimmed to 22 A around the box center;
  exhaustiveness 16, 9 poses, seed 42.
- Redock control: BID BH3 18-mer (8SM5 chain B) redocked into apo BHRF1; requires
  heavy-atom RMSD < 2 A (see out/control.json).
- LightDock 0.9.4's GSO swarm and Cython scoring do not run under Python 3.12 here,
  so LightDock's DFIRE potential table is evaluated (numpy) over 150 restraint-centered
  poses per peptide at the 8SM5 interface residues.
- ColabFold: alphafold2_multimer_v3, 1 recycle, 1 model, JAX CPU, per-complex FASTA;
  ipTM is computed from the PAE matrix with the AlphaFold predicted-TM formula
  (this ColabFold version does not dump ipTM directly).
- Binaries (vina 1.2.3, smina 2020.12.10 + deps) live in bin/ (gitignored); wrappers
  bin/vina and bin/smina set LD_LIBRARY_PATH/BABEL_* automatically.
