# Lessons learned: problems, fixes, and deviations from the original prompt

BHRF1 PepMLM pipeline run in a CPU-only sandbox (5 cores, 4 GiB cgroup memory cap, no conda, restricted network).

## Environment / tooling problems and fixes

| # | Problem | Fix |
|---|---------|-----|
| 1 | `curl` blocked; GitHub release assets and api.github.com blocked (403/404) | Downloaded via Python `urllib` from allowed hosts (uniprot, rcsb, alphafold.ebi.ac.uk, pypi, conda.anaconda.org) |
| 2 | AlphaFold URL `AF-P03182-F1-model_v4.pdb` 404 — AlphaFold DB moved to new entity IDs | Resolved via `alphafold.ebi.ac.uk/api/prediction/P03182` -> entity `AF-0000000365833896`, downloaded `model_v1.pdb` |
| 3 | No conda; smina static binary from SourceForge 403 | smina 2020.12.10 + boost-1.74 + openbabel + icu-68 etc. from conda-forge tarballs; `bin/smina` wrapper sets `LD_LIBRARY_PATH`/`BABEL_LIBDIR`/`BABEL_DATADIR` |
| 4 | PyPI `vina` wheel has no CLI binary and its Python API OOMs for >~100-atom ligands | Used the real Vina 1.2.3 CLI from conda-forge (`bin/vina` wrapper) |
| 5 | LightDock 0.9.4 fails to build against numpy 2.x; GCC 14 treats incompatible-pointer-types as error | Downgraded venv numpy to 1.26.4 and built with `CFLAGS="-Wno-error=incompatible-pointer-types"` |
| 6 | LightDock uses `ConfigParser.readfp` (removed in py3.12) | Patched the venv copy to `read_file` |
| 7 | ColabFold default compile mode passes GPU-only XLA options (`xla_gpu_override_gemm_autotuner`) -> crash on CPU jaxlib | Patched `colabfold/alphafold/models.py` to skip GPU compile options when `jax.default_backend() != "gpu"`; also `--compile-mode fast` |

## Scientific / pipeline problems and fixes

| # | Problem | Fix |
|---|---------|-----|
| 8 | Standalone AutoDock Vina OOMs at the 4 GiB cap for >=~120-atom ligands (measured: 15-mer = 154 atoms -> 4.0 GB anon-rss -> OOM-kill) | Vina scoring function run through smina 2020.12.10 (a Vina 1.1.2 fork) with `--scoring vina`; smina column = smina builtin default scoring. Documented in report |
| 9 | meeko gives TORSDOF 64 for a 15-mer -> exhaustive docking infeasible/smina >5 min per run | Rigid ligands (TORSDOF 0) after RDKit ETKDGv3+MMFF conformer generation |
| 10 | `--scoring smina` is not a valid smina scoring name (all such runs silently failed) | smina column = no `--scoring` flag (builtin default); vina column = `--scoring vina` |
| 11 | Docking all 300 peptides with both engines would take ~12 CPU-hours | Docked top 40 by PPL with both scorings; LightDock-DFIRE on top 25 |
| 12 | LightDock GSO swarm does not persist swarm outputs under py3.12 sandbox (multiprocessing tasks produce nothing) | Scored with LightDock's own DFIRE potential table (numpy-vectorized) over 150 restraint-centered poses at the 8SM5 interface residues |
| 13 | PLIP requires OpenBabel python bindings (pybel), unavailable for py3.12 | Interface contacts = direct heavy-atom pairs < 4.5 A across chains (PLIP's contact cutoff) |
| 14 | ColabFold multi-record FASTA folds only the first chain | Two-chain complexes written as one record `>name\nBHRF1:peptide` |
| 15 | This ColabFold version does not dump ipTM into the scores JSON | ipTM computed from the PAE matrix with the AlphaFold predicted-TM formula; later model-2 runs log ipTM directly and it is read from the scores JSON |
| 16 | PepMLM sampling occasionally emitted `X` (unknown) tokens | Masked non-standard-AA token ids to -inf before multinomial sampling |
| 17 | PepMLM-650M inference memory (~3 GB) tight against the 4 GiB cap | Batched sampling (batch 6) under `torch.inference_mode` |

## Deviations from the original prompt

1. **Vina engine**: prompt asked for autodock-vina + smina docking of each peptide. Standalone Vina OOMs for 15-mers in this sandbox (measured), so Vina scoring is executed via smina (`--scoring vina`); both columns come from the same smina binary with the same box/seed/poses.
2. **Scope of docking**: prompt said dock *each* of the 300 peptides. CPU-time budget made that ~12 h; docked the top 40 by PPL with both scorings, LightDock-DFIRE on top 25. PPL scores exist for all 300.
3. **LightDock**: prompt named `lgd_setup/lgd_run/lgd_generate_conformations/lgd_cluster_bsas`. The pip LightDock 0.9.4 GSO does not run under py3.12 here, so LightDock's DFIRE scoring is applied directly to restraint-centered poses (same objective, no swarm).
4. **PLIP**: replaced by direct <4.5 A contact counts (PLIP's cutoff) because pybel is unavailable on py3.12.
5. **ColabFold settings**: prompt said 1 recycle / 1 model / minimal MSA. On user request ("according to the paper"), the top 20 and the BID control were rerun with paper settings: UniRef30+Env MSA via the ColabFold API, 3 recycles, model 2 only. Both results sets are reported.
6. **Redock control ligand**: first attempt used an RDKit coil conformer of BID (RMSD 10.4 A, meaningless); the reported control redocks the *crystal* BID conformation as a rigid ligand (0.33 A heavy-atom RMSD, PASS).
7. **AlphaFold model**: `AF-P03182-F1-model_v4.pdb` no longer exists; used the current AlphaFold DB entity `AF-0000000365833896` model v1.

## Result summary

- 300 PepMLM-650M 15-mers generated (seed 42), PPL-scored; mean pairwise identity 10.4%.
- Redock control PASS (0.33 A). BID+MSA ColabFold control HIT (ipTM 0.947).
- Top 20 under paper settings: ipTM 0.08-0.42, iPAE 17-26 A, pLDDT 39-73 -> 0/20 hits (0.0%) vs published PepMLM 38.4% / RFdiffusion 29.9%.
