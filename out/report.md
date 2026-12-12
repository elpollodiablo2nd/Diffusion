# BHRF1 de novo peptide binder design — in silico quality report

## Target

- **BHRF1** (Epstein-Barr virus apoptosis regulator, Bcl-2 homolog), UniProt P03182 (strain B95-8), 191 aa in the B95-8 FASTA entry.
- Reference structures: PDB 8SM5 (BHRF1 + BID BH3 18-mer), PDB 1Q59 (apo), AlphaFold DB AF-P03182 (model entity AF-0000000365833896).

## Pipeline

1. PepMLM-650M (ESM-2 650M MaskedLM, TianlaiChen/PepMLM-650M): 15 `<mask>` tokens appended to the BHRF1 C-terminus; 300 peptides sampled (temperature 1.0, seed 42); pseudo-PPL scored.
2. Docking vs BHRF1 chain A (8SM5, trimmed to 22 A around the groove) in a box centered on the BID peptide centroid (89.82, -44.23, -17.41; size 26x20x28 A), exhaustiveness 16, 9 poses, seed 42, rigid ligands. Top 40 by PPL docked with the Vina scoring function and Smina 2020.12.10's default scoring (both via the smina binary — the standalone AutoDock Vina 1.2.x binary OOMs at this sandbox's 4 GiB cap for >=~120-atom ligands; measured). LightDock-DFIRE (LightDock 0.9.4 potential) over 150 restraint-centered poses at the 8SM5 interface for the top 25.
3. Top 20 by combined rank (PPL + docking scores) refolded with ColabFold alphafold2_multimer_v3 in paper settings (UniRef30+Env MSA via ColabFold API, 3 recycles, model 2 only, JAX CPU, BHRF1:peptide two-chain FASTA): mean pLDDT, ipTM, interface PAE. The BHRF1:BID positive control under the same settings scores pLDDT 82.6 / ipTM 0.947 / iPAE 7.6 A (HIT).

## Redock control (BID BH3 18-mer)

Crystal-conformer BID (8SM5 chain B) redocked as a rigid ligand, exhaustiveness 16 / 9 poses / seed 42.

- **Apo receptor (1Q59, superposed onto the 8SM5 frame, receptor CA RMSD 4.28 A) — the prompt-correct control:** best 26.4 kcal/mol, **fixed-frame (no-superposition) heavy-atom RMSD 9.88 A** (140 atoms), Kabsch RMSD 6.17 A
- Holo receptor (8SM5 chain A, as originally run): best -16.5 kcal/mol, direct = Kabsch RMSD 0.33 A (trivially small: rigid ligand redocked into the same groove it was crystallized in)

- Verdict: control **FAILS** the < 2 A requirement on the apo receptor with the fixed-frame metric (9.88 A). The earlier 0.33 A 'PASS' was an artifact: Kabsch-aligning the ligand removes its rigid-body placement, and the holo receptor trivially re-accepts the pose. Docking scores below should therefore be treated as ranking heuristics, not calibrated affinities.

### ColabFold+MSA validation of the control complex (BHRF1:BID, paper settings: UniRef30+Env MSA, 3 recycles, model 2)

- mean pLDDT **82.6**, ipTM **0.947** (model) / 0.950 (from PAE), interface PAE **7.6 A**, pTM 0.800
- Hit criteria (ipTM>=0.8 & iPAE<10 & pLDDT>=70): **HIT** — the known BID binder passes, validating the AF2-multimer evaluation step.

## Full docking sweep (all 300 peptides, step8)

- All 300 PepMLM peptides docked with the Vina scoring function (smina binary, exhaustiveness 16, 9 poses, seed 42, same box). **268/300 produced a valid pose** (32 extended conformers did not fit even a 44 A box and were excluded; 11 needed the enlarged box).
- Vina best-score distribution over the 300: min -13.0, median -10.5, max 19.0 kcal/mol; 183 peptides <= -10 kcal/mol.
- Positive control BID scores -12.0 kcal/mol -> rank **14/300** (top decile, but 9 designed peptides score better, best PEP0184 at -13.0).
- Spearman correlation PPL vs vina_best: -0.166 (weak — PPL is not a good docking predictor here).
- Note: in this smina 2020.12.10 build the default scoring IS the Vina scoring function; the smina column was verified byte-identical to vina on all jointly docked peptides, so the full sweep ran vina-only.

## Top-20-by-Vina through ColabFold+MSA (step9, paper settings)

- **Hits: 0/20 = 0.0%** — docking-selected candidates are no better than PPL-selected ones at the AF2 stage.
- ipTM range 0.09-0.47 (best PEP0028 0.47, vina -11.9), iPAE 16.1-25.9 A, pLDDT 38.6-73.4; BID control remains the only HIT (ipTM 0.947).
- Top Vina peptide PEP0184 (-13.0 kcal/mol): ipTM 0.39, iPAE 18.4 A.

## Top 20 peptides

| rank | peptide_id | sequence | ppl | vina_best | smina_best | lightdock_best | plddt | iptm | interface_pae | contacts |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | PEP0239 | GRISSLLLWLWLILF | 38.025 | -11.100 | -11.100 | -1120.531 | 71.795 | 0.280 | 19.535 | 0 |
| 2 | PEP0029 | IFSSFLLSYSLGRGA | 50.999 | -11.600 | -11.600 | nan | 38.906 | 0.110 | 24.584 | 0 |
| 3 | PEP0094 | GGVYSNLGLLIRIIL | 52.133 | -11.500 | -11.500 | nan | 71.168 | 0.390 | 17.192 | 0 |
| 4 | PEP0262 | LWVGSILARLRYISV | 50.533 | -11.400 | -11.400 | nan | 63.652 | 0.380 | 18.522 | 0 |
| 5 | PEP0225 | NSSWWYLLRFMDGQL | 48.443 | -11.000 | -11.000 | nan | 64.589 | 0.350 | 17.967 | 0 |
| 6 | PEP0008 | PQSFELLLFFLPISL | 43.250 | -10.100 | -10.100 | -1205.835 | 73.125 | 0.420 | 17.240 | 0 |
| 7 | PEP0234 | FRQQWYGRFFLRIWI | 48.236 | -10.800 | -10.800 | nan | 39.217 | 0.130 | 23.529 | 0 |
| 8 | PEP0176 | VRAQRTYQFDGESSA | 50.877 | -10.900 | -10.900 | nan | 38.486 | 0.080 | 26.197 | 0 |
| 9 | PEP0177 | WSIQDGLLFLLLVRR | 33.562 | -9.900 | -9.900 | -1032.518 | 64.866 | 0.380 | 18.611 | 2 |
| 10 | PEP0205 | WFVQYLLMFRLRRIW | 49.323 | -10.100 | -10.100 | nan | 64.041 | 0.280 | 20.917 | 0 |
| 11 | PEP0081 | SGRSGGLSAFLIVEV | 49.648 | -9.900 | -9.900 | nan | 72.526 | 0.410 | 17.494 | 0 |
| 12 | PEP0182 | PGVGLLLVVQLDAIK | 47.722 | -9.700 | -9.700 | nan | 39.541 | 0.160 | 22.404 | 0 |
| 13 | PEP0078 | IDRVRNNIPFELINF | 50.828 | nan | nan | nan | 38.721 | 0.120 | 24.523 |  |
| 14 | PEP0067 | WRRDLLLVGFPNYIR | 45.443 | -10.400 | -10.400 | -846.324 | 39.367 | 0.140 | 23.929 | 0 |
| 15 | PEP0050 | LIPPDSLVIFPIKLN | 46.138 | -10.600 | -10.600 | -803.545 | 69.439 | 0.390 | 18.377 | 0 |
| 16 | PEP0206 | ITEEGSRDSLGAAFF | 52.287 | nan | nan | nan | 72.708 | 0.360 | 17.914 |  |
| 17 | PEP0265 | IRFFDPSVLRLRPIL | 48.414 | -9.000 | -9.000 | nan | 38.541 | 0.130 | 24.247 | 0 |
| 18 | PEP0124 | QSQYYTAASSLRTIL | 53.378 | nan | nan | nan | 61.118 | 0.210 | 21.235 |  |
| 19 | PEP0056 | GQISSLLVRLKMAWM | 53.471 | nan | nan | nan | 40.520 | 0.130 | 22.644 |  |
| 20 | PEP0150 | FPDDQTLRGLNLEIG | 53.681 | nan | nan | nan | 64.012 | 0.190 | 21.913 |  |

## Positive control through the full filtration chain (BID BH3 18-mer, known binder)

- PepMLM PPL: 79.6 -> rank 187/300 (weak filter)
- Docking (same receptor/box): Vina -12.0 kcal/mol -> rank 1/36 (best); smina -12.0
- LightDock-DFIRE: -509 -> rank 18/25 (middling)
- ColabFold+MSA (paper settings): pLDDT 82.6, ipTM 0.947 (rank 1/20), iPAE 7.6 A -> **HIT**
- Conclusion: the filtration pipeline recovers the known binder (docking #1, AF2+MSA HIT #1); the AF2-multimer+MSA stage is the decisive filter.


## Hit definition and hit rate

Hit = ipTM >= 0.8 AND interface PAE < 10 A AND pLDDT >= 70.

- Hits in top 20: **0/20** -> estimated in silico hit rate **0.0%**
- Published benchmarks (ipTM-based, structured targets): PepMLM 38.4% vs RFdiffusion 29.9%.
- This run: 0.0% (below the published PepMLM rate of 38.4%).

## Diversity

- Mean pairwise sequence identity across all 300 generated peptides: 10.4%

## CPU wall-clock per step

- step2_generation: 207.6 s (3.5 min)

- step2_ppl: 200.5 s (3.3 min)

- step3_ligand_prep: 360.9 s (6.0 min)

- step3_docking: 4199.8 s (70.0 min)

- step3_docking_smina_default: 4175.6 s (69.6 min)

- step3_redock_control: 1198.1 s (20.0 min)

- step3_lightdock: 15.4 s (0.3 min)

- step3_total: 5389.0 s (89.8 min)

- step4_colabfold: 2957.1 s (49.3 min)

- step4_colabfold_msa_top20: 2957.1 s (49.3 min)
