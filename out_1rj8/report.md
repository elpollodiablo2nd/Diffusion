# PepMLM 15-mer binder discovery — EDA-A2 (PDB 1RJ8, chain B)

Target: EDA-A2 TNF homology domain, 140 aa (1RJ8 chain B, res 248-389).
Generation: PepMLM-650M, 300 x 15-mers, seed 42, temperature 1.0, CPU.
Docking: smina 2020.12.10 (--scoring vina; identical to smina DFIRE column
on this target), rigid ligands, box centered on the exposed outer-face loop
(res 316-341) of the monomer, exhaustiveness 8, 9 poses, seed 42.

- 300 peptides generated; top 60 by PPL docked.
- Vina best-score over docked set: min -7.3, median -2.0 kcal/mol; 0 of 56 docked peptides <= -10 kcal/mol.
- Spearman correlation PPL vs vina_best over docked set: -0.070.
- ColabFold AF2-multimer validation skipped: AF2 params download blocked (HTTP 403).

## Top 15 15-mer candidates (combined PPL + vina rank)

| rank | peptide_id | sequence | ppl | vina_best |
|---|---|---|---|---|
| 1 | PEP0180 | GGNEVVLRRPRRLLL | 31.8 | -3.8 |
| 2 | PEP0219 | GCLPPKLVRCRRRRR | 32.1 | -3.8 |
| 3 | PEP0228 | TASALLLPAAPRARS | 31.5 | -2.0 |
| 4 | PEP0094 | GGVGPYLPSLLLRGL | 34.7 | -4.8 |
| 5 | PEP0182 | PGPGLLLAPQLLAPK | 37.6 | -6.2 |
| 6 | PEP0081 | SSPPGLLSAAALVSC | 36.9 | -4.9 |
| 7 | PEP0116 | AGGPKKLPPPPASSC | 40.3 | -5.9 |
| 8 | PEP0186 | SSPGALMPRRRAGRT | 42.3 | -7.3 |
| 9 | PEP0166 | ASGDDDLERSSLKLC | 40.7 | -4.4 |
| 10 | PEP0007 | SSGAVALLANRRIGT | 35.2 | 3.2 |
| 11 | PEP0203 | QCGSSYAAPPLLPTC | 44.2 | -4.8 |
| 12 | PEP0271 | QGGGKYLSRSSSCGC | 45.4 | -6.0 |
| 13 | PEP0193 | SSPLLASAGARALPP | 37.0 | 3.2 |
| 14 | PEP0175 | GCPHFLLAQPPHALL | 45.7 | -6.1 |
| 15 | PEP0236 | PSCGGLPLAALRDGC | 45.8 | -5.9 |
