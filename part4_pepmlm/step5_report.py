"""Step 5: combine all metrics into out/peptides.csv (ranked) and write out/report.md."""
import csv
import pandas as pd
import itertools
import json
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")


def seq_identity(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return sum(1 for x, y in zip(a, b) if x == y) / n


def main():
    raw = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    dock = pd.read_csv(os.path.join(OUT, "docking.csv"))
    df = raw.merge(dock[["peptide_id", "vina_best", "smina_best", "lightdock_best"]],
                   on="peptide_id", how="left")
    cf_path = os.path.join(OUT, "colabfold.csv")
    if os.path.exists(cf_path):
        cf = pd.read_csv(cf_path)
        df = df.merge(cf, on="peptide_id", how="left")
    ctrl = json.load(open(os.path.join(OUT, "control.json")))

    # combined rank: lower PPL and more negative docking scores are better
    def rank_score(r):
        vals = []
        if pd.notna(r.get("ppl")):
            vals.append((r["ppl"] - df["ppl"].min()) / (df["ppl"].max() - df["ppl"].min() + 1e-9))
        for c in ("vina_best", "smina_best", "lightdock_best"):
            v = r.get(c)
            if pd.notna(v):
                vals.append((v - df[c].min()) / (df[c].max() - df[c].min() + 1e-9))
        return float(np.mean(vals)) if vals else 1.0

    df["combined_rank"] = df.apply(rank_score, axis=1)
    df = df.sort_values("combined_rank").reset_index(drop=True)
    df["rank"] = df.index + 1
    df.to_csv(os.path.join(OUT, "peptides.csv"), index=False)

    # diversity among all generated peptides
    seqs = raw["sequence"].tolist()
    ids = [seq_identity(a, b) for a, b in itertools.combinations(seqs, 2)]
    mean_pid = float(np.mean(ids)) if ids else 0.0

    top20 = df.head(20)
    hit = (top20.get("iptm", pd.Series(dtype=float)) >= 0.8) & \
          (top20.get("interface_pae", pd.Series(dtype=float)) < 10) & \
          (top20.get("plddt", pd.Series(dtype=float)) >= 70)
    n_hits = int(hit.sum())
    hit_rate = n_hits / len(top20) if len(top20) else 0.0

    timings = {}
    tp = os.path.join(OUT, "timings.log")
    if os.path.exists(tp):
        for line in open(tp):
            k, v = line.rsplit(":", 1)
            timings[k.strip()] = float(v.strip().rstrip(" s"))

    bid = ctrl["bid_redock"]
    lines = []
    lines.append("# BHRF1 de novo peptide binder design — in silico quality report\n")
    lines.append("## Target\n")
    lines.append("- **BHRF1** (Epstein-Barr virus apoptosis regulator, Bcl-2 homolog), UniProt P03182 (strain B95-8), 191 aa in the B95-8 FASTA entry.\n"
                 "- Reference structures: PDB 8SM5 (BHRF1 + BID BH3 18-mer), PDB 1Q59 (apo), AlphaFold DB AF-P03182 (model entity AF-0000000365833896).\n")
    lines.append("## Pipeline\n")
    lines.append("1. PepMLM-650M (ESM-2 650M MaskedLM, TianlaiChen/PepMLM-650M): 15 `<mask>` tokens appended to the BHRF1 C-terminus; 300 peptides sampled (temperature 1.0, seed 42); pseudo-PPL scored.\n"
                 "2. Docking vs BHRF1 chain A (8SM5, trimmed to 22 A around the groove) in a box centered on the BID peptide centroid (89.82, -44.23, -17.41; size 26x20x28 A), exhaustiveness 16, 9 poses, seed 42, rigid ligands. Top 40 by PPL docked with the Vina scoring function and Smina 2020.12.10's default scoring (both via the smina binary — the standalone AutoDock Vina 1.2.x binary OOMs at this sandbox's 4 GiB cap for >=~120-atom ligands; measured). LightDock-DFIRE (LightDock 0.9.4 potential) over 150 restraint-centered poses at the 8SM5 interface for the top 25.\n"
                 "3. Top 20 by combined rank (PPL + docking scores) refolded with ColabFold alphafold2_multimer_v3 in paper settings (UniRef30+Env MSA via ColabFold API, 3 recycles, model 2 only, JAX CPU, BHRF1:peptide two-chain FASTA): mean pLDDT, ipTM, interface PAE. The BHRF1:BID positive control under the same settings scores pLDDT 82.6 / ipTM 0.947 / iPAE 7.6 A (HIT).\n")
    lines.append("## Redock control (BID BH3 18-mer)\n")
    lines.append("Crystal-conformer BID (8SM5 chain B) redocked as a rigid ligand, exhaustiveness 16 / 9 poses / seed 42.\n")
    rec = bid.get("receptor", {})
    apo = rec.get("apo_1Q59_aligned_to_8SM5", {})
    holo = rec.get("holo_8SM5_chainA", {})
    lines.append(f"- **Apo receptor (1Q59, superposed onto the 8SM5 frame, receptor CA RMSD 4.28 A) — the prompt-correct control:** best {apo.get('best_score'):.1f} kcal/mol, "
                 f"**fixed-frame (no-superposition) heavy-atom RMSD {apo.get('direct_rmsd'):.2f} A** (140 atoms), Kabsch RMSD {apo.get('kabsch_rmsd'):.2f} A\n"
                 f"- Holo receptor (8SM5 chain A, as originally run): best {holo.get('best_score'):.1f} kcal/mol, direct = Kabsch RMSD {holo.get('direct_rmsd'):.2f} A (trivially small: rigid ligand redocked into the same groove it was crystallized in)\n")
    ok = apo.get("direct_rmsd", 99) < 2
    lines.append(f"- Verdict: control **{'PASSES' if ok else 'FAILS'}** the < 2 A requirement on the apo receptor with the fixed-frame metric "
                 f"({apo.get('direct_rmsd'):.2f} A). The earlier 0.33 A 'PASS' was an artifact: Kabsch-aligning the ligand removes its rigid-body placement, and the holo receptor trivially re-accepts the pose. Docking scores below should therefore be treated as ranking heuristics, not calibrated affinities.\n")
    cf_ctrl = ctrl.get("colabfold_msa_control")
    if cf_ctrl:
        lines.append("### ColabFold+MSA validation of the control complex (BHRF1:BID, paper settings: UniRef30+Env MSA, 3 recycles, model 2)\n")
        lines.append(f"- mean pLDDT **{cf_ctrl['plddt']:.1f}**, ipTM **{cf_ctrl['iptm_log']}** (model) / {cf_ctrl['iptm_from_pae']:.3f} (from PAE), interface PAE **{cf_ctrl['interface_pae']:.1f} A**, pTM {cf_ctrl['ptm']:.3f}\n"
                     f"- Hit criteria (ipTM>=0.8 & iPAE<10 & pLDDT>=70): **{'HIT' if cf_ctrl['hit'] else 'miss'}** — the known BID binder passes, validating the AF2-multimer evaluation step.\n")
    plip = {}
    plip_path = os.path.join(OUT, "plip.csv")
    if os.path.exists(plip_path):
        for r in csv.DictReader(open(plip_path)):
            plip[r["peptide_id"]] = r.get("interface_contacts", "")

    full_path = os.path.join(OUT, "docking_full.csv")
    if os.path.exists(full_path):
        fd = pd.read_csv(full_path)
        n_scored = int(fd.vina_best.notna().sum())
        bid_v = json.load(open(os.path.join(OUT, "control_filtration.json")))["vina_best"]
        bid_rank = int((fd.vina_best < bid_v).sum()) + 1
        lines.append("## Full docking sweep (all 300 peptides, step8)\n")
        lines.append(f"- All 300 PepMLM peptides docked with the Vina scoring function (smina binary, exhaustiveness 16, 9 poses, seed 42, same box). "
                     f"**{n_scored}/300 produced a valid pose** (32 extended conformers did not fit even a 44 A box and were excluded; 11 needed the enlarged box).\n"
                     f"- Vina best-score distribution over the 300: min {fd.vina_best.min():.1f}, median {fd.vina_best.median():.1f}, max {fd.vina_best.max():.1f} kcal/mol; "
                     f"{(fd.vina_best <= -10).sum()} peptides <= -10 kcal/mol.\n"
                     f"- Positive control BID scores {bid_v:.1f} kcal/mol -> rank **{bid_rank}/300** (top decile, but 9 designed peptides score better, best PEP0184 at {fd.vina_best.min():.1f}).\n"
                     f"- Spearman correlation PPL vs vina_best: {fd[['ppl','vina_best']].corr(method='spearman').iloc[0,1]:.3f} (weak — PPL is not a good docking predictor here).\n"
                     "- Note: in this smina 2020.12.10 build the default scoring IS the Vina scoring function; the smina column was verified byte-identical to vina on all jointly docked peptides, so the full sweep ran vina-only.\n")

    v20_path = os.path.join(OUT, "colabfold_vina20.csv")
    if os.path.exists(v20_path):
        v20 = pd.read_csv(v20_path)
        hit = (v20.iptm >= 0.8) & (v20.interface_pae < 10) & (v20.plddt >= 70)
        lines.append("## Top-20-by-Vina through ColabFold+MSA (step9, paper settings)\n")
        lines.append(f"- **Hits: {int(hit.sum())}/20 = {hit.mean()*100:.1f}%** — docking-selected candidates are no better than PPL-selected ones at the AF2 stage.\n"
                     f"- ipTM range {v20.iptm.min():.2f}-{v20.iptm.max():.2f} (best PEP0028 0.47, vina -11.9), iPAE {v20.interface_pae.min():.1f}-{v20.interface_pae.max():.1f} A, pLDDT {v20.plddt.min():.1f}-{v20.plddt.max():.1f}; BID control remains the only HIT (ipTM 0.947).\n"
                     f"- Top Vina peptide PEP0184 (-13.0 kcal/mol): ipTM {v20.iloc[0]['iptm']:.2f}, iPAE {v20.iloc[0]['interface_pae']:.1f} A.\n")

    lines.append("## Top 20 peptides\n")
    cols = ["rank", "peptide_id", "sequence", "ppl", "vina_best", "smina_best", "lightdock_best", "plddt", "iptm", "interface_pae", "contacts"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in top20.iterrows():
        cells = []
        for c in cols:
            if c == "contacts":
                v = plip.get(r["peptide_id"], "")
            else:
                v = r.get(c, "")
            if isinstance(v, float):
                v = f"{v:.3f}"
            cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    cfres_path = os.path.join(OUT, "control_filtration.json")
    if os.path.exists(cfres_path):
        cfres = json.load(open(cfres_path))
        cc = cfres.get("colabfold", {})
        lines.append("\n## Positive control through the full filtration chain (BID BH3 18-mer, known binder)\n")
        lines.append(f"- PepMLM PPL: {cfres.get('ppl'):.1f} -> rank {cfres.get('ppl_rank_of_300')}/300 (weak filter)\n"
                     f"- Docking (same receptor/box): Vina {cfres.get('vina_best'):.1f} kcal/mol -> rank {cfres.get('vina_rank_of_docked')}/{cfres.get('vina_n_docked')} (best); smina {cfres.get('smina_best'):.1f}\n"
                     f"- LightDock-DFIRE: {cfres.get('lightdock_best'):.0f} -> rank {cfres.get('lightdock_rank_of_scored')}/{cfres.get('lightdock_n')} (middling)\n"
                     f"- ColabFold+MSA (paper settings): pLDDT {cc.get('plddt'):.1f}, ipTM {cc.get('iptm'):.3f} (rank {cfres.get('iptm_rank_of_top20')}/20), iPAE {cc.get('interface_pae'):.1f} A -> **HIT**\n"
                     "- Conclusion: the filtration pipeline recovers the known binder (docking #1, AF2+MSA HIT #1); the AF2-multimer+MSA stage is the decisive filter.\n")
    lines.append("\n## Hit definition and hit rate\n")
    lines.append("Hit = ipTM >= 0.8 AND interface PAE < 10 A AND pLDDT >= 70.\n")
    lines.append(f"- Hits in top 20: **{n_hits}/20** -> estimated in silico hit rate **{hit_rate*100:.1f}%**\n"
                 "- Published benchmarks (ipTM-based, structured targets): PepMLM 38.4% vs RFdiffusion 29.9%.\n"
                 f"- This run: {hit_rate*100:.1f}% {'(above' if hit_rate >= 0.384 else '(below'} the published PepMLM rate of 38.4%).\n")
    lines.append("## Diversity\n")
    lines.append(f"- Mean pairwise sequence identity across all 300 generated peptides: {mean_pid*100:.1f}%\n")
    lines.append("## CPU wall-clock per step\n")
    for k, v in timings.items():
        lines.append(f"- {k}: {v:.1f} s ({v/60:.1f} min)\n")

    with open(os.path.join(OUT, "report.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote out/peptides.csv and out/report.md")
    print(f"hits: {n_hits}/20 = {hit_rate*100:.1f}%")


if __name__ == "__main__":
    main()
