# PepMLM 15-mer binder discovery — EDA-A2 (PDB 1RJ8, chain B)

Target: EDA-A2 TNF homology domain, 140 aa (1RJ8 chain B, res 248-389).
Generation: PepMLM-650M, 300 x 15-mers, seed 42, temperature 1.0, CPU.
Docking: smina 2020.12.10 (--scoring vina; identical to smina DFIRE column
on this target), rigid ligands, box centered on the exposed outer-face loop
(res 316-341) of the monomer, exhaustiveness 8, 9 poses, seed 42.

- 300 peptides generated; top 60 by PPL docked.
- Vina best-score over docked set: min -7.3, median -2.0 kcal/mol; 0 of 56 docked peptides <= -10 kcal/mol.
- Spearman correlation PPL vs vina_best over docked set: 0.094.
- PPL recomputed with residue-level masking (paper pseudo-PPL: each peptide
  residue masked one at a time).
- ColabFold AF2-multimer v3 (JAX CPU, MMseqs2 UniRef+Env MSA via ColabFold API,
  3 recycles, model 2) validated the top 15 by the new ranking: pLDDT 83-87,
  ipTM 0.17-0.41, interface PAE 14.8-20.3 A; best interface PEP0238
  (FGGAGVKDSAARALC) ipTM 0.41 / ipAE 14.8. No strong AF2 binder (ipTM < 0.8).

## Top 15 15-mer candidates (combined PPL + vina rank)

| rank | peptide_id | sequence | ppl | vina_best | ipTM | iface_PAE |
|---|---|---|---|---|---|---|
| 1 | PEP0098 | VGSKPLPAPVVPLQP | 7.4 |  | 0.17 | 20.1 |
| 2 | PEP0034 | FSGDLPARLRPLSGG | 8.0 |  | 0.23 | 18.8 |
| 3 | PEP0238 | FGGAGVKDSAARALC | 9.2 | -1.5 | 0.41 | 14.8 |
| 4 | PEP0106 | GSSGLALARDLRLLL | 12.0 | -6.3 | 0.21 | 19.5 |
| 5 | PEP0096 | VSSGEYLSVARQLSQ | 10.9 |  | 0.19 | 19.6 |
| 6 | PEP0236 | PSCGGLPLAALRDGC | 14.4 | -5.9 | 0.23 | 18.7 |
| 7 | PEP0271 | QGGGKYLSRSSSCGC | 15.9 | -6.0 | 0.19 | 19.6 |
| 8 | PEP0059 | GSGLLSPPSLGRFGC | 16.5 | -5.2 | 0.37 | 16.0 |
| 9 | PEP0030 | GCPADALAARVLAGC | 15.8 | -2.1 | 0.21 | 19.1 |
| 10 | PEP0146 | QSLGDIPVPPLLQTL | 12.4 |  | 0.17 | 20.3 |
| 11 | PEP0166 | ASGDDDLERSSLKLC | 16.9 | -4.4 | 0.34 | 16.0 |
| 12 | PEP0250 | HSLGPDQPASLELRL | 12.5 |  | 0.19 | 19.2 |
| 13 | PEP0287 | SCGSDYLPGPARLCA | 12.8 |  | 0.19 | 19.4 |
| 14 | PEP0138 | SSTNPKSPPALALHT | 17.7 | -4.0 | 0.36 | 16.5 |
| 15 | PEP0105 | SSIEDLPVPPALART | 13.0 |  | 0.23 | 18.5 |
