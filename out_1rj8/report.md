# PepMLM 15-mer binder discovery — EDA-A2 (PDB 1RJ8, chain B)

Target: EDA-A2 TNF homology domain, 140 aa (1RJ8 chain B, res 248-389).
Generation: PepMLM-650M, 300 x 15-mers, seed 42, temperature 1.0, CPU.
Docking: smina 2020.12.10 (--scoring vina; identical to smina DFIRE column
on this target), rigid ligands, box centered on the exposed outer-face loop
(res 316-341) of the monomer, exhaustiveness 8, 9 poses, seed 42.

- 300 peptides generated; top 60 by PPL docked.
- Vina best-score over docked set: min -7.3, median -2.0 kcal/mol; 0 of 56 docked peptides <= -10 kcal/mol.
- Spearman correlation PPL vs vina_best over docked set: -0.070.
- ColabFold AF2-multimer v3 (JAX CPU, single-sequence MSA, 3 recycles, model 2)
  validated the top 15: ipTM 0.06-0.21, interface PAE 23.6-27.1 A (no strong
  binder by AF2; best interface PEP0193 ipTM 0.21 / ipAE 23.6).

## Top 15 15-mer candidates (combined PPL + vina rank)

| rank | peptide_id | sequence | ppl | vina_best | ipTM | iface_PAE |
|---|---|---|---|---|---|---|
| 1 | PEP0180 | GGNEVVLRRPRRLLL | 31.8 | -3.8 | 0.07 | 26.8 |
| 2 | PEP0219 | GCLPPKLVRCRRRRR | 32.1 | -3.8 | 0.10 | 25.9 |
| 3 | PEP0228 | TASALLLPAAPRARS | 31.5 | -2.0 | 0.12 | 25.3 |
| 4 | PEP0094 | GGVGPYLPSLLLRGL | 34.7 | -4.8 | 0.08 | 26.6 |
| 5 | PEP0182 | PGPGLLLAPQLLAPK | 37.6 | -6.2 | 0.07 | 26.6 |
| 6 | PEP0081 | SSPPGLLSAAALVSC | 36.9 | -4.9 | 0.08 | 25.2 |
| 7 | PEP0116 | AGGPKKLPPPPASSC | 40.3 | -5.9 | 0.06 | 27.1 |
| 8 | PEP0186 | SSPGALMPRRRAGRT | 42.3 | -7.3 | 0.11 | 26.3 |
| 9 | PEP0166 | ASGDDDLERSSLKLC | 40.7 | -4.4 | 0.07 | 26.4 |
| 10 | PEP0007 | SSGAVALLANRRIGT | 35.2 | 3.2 | 0.08 | 25.9 |
| 11 | PEP0203 | QCGSSYAAPPLLPTC | 44.2 | -4.8 | 0.07 | 26.2 |
| 12 | PEP0271 | QGGGKYLSRSSSCGC | 45.4 | -6.0 | 0.09 | 26.5 |
| 13 | PEP0193 | SSPLLASAGARALPP | 37.0 | 3.2 | 0.21 | 23.6 |
| 14 | PEP0175 | GCPHFLLAQPPHALL | 45.7 | -6.1 | 0.09 | 25.2 |
| 15 | PEP0236 | PSCGGLPLAALRDGC | 45.8 | -5.9 | 0.08 | 25.6 |
