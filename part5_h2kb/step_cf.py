"""H-2Kb ColabFold+MSA step: fold top 20 by combined PPL+vina rank plus the
known test peptide QLSPFPFDL (positive control). Paper settings: UniRef30+Env MSA
via ColabFold API, 3 recycles, model 2 only, JAX CPU. Paper hit def: designed
ipTM >= test ipTM (0.9)."""
import os
import subprocess
import sys
import time

import pandas as pd

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out_h2kb")
VVENV = os.path.join(REPO, ".venv")
sys.path.insert(0, os.path.join(REPO, "part4_pepmlm"))
from step4_colabfold import parse_metrics

TEST_PEP = "QLSPFPFDL"


def read_target():
    return "".join(l.strip() for l in open(os.path.join(REPO, "data_h2kb", "h2kb_chainA.fasta")) if not l.startswith(">"))


def main():
    t0 = time.time()
    target = read_target()
    dock = pd.read_csv(os.path.join(OUT, "docking.csv")).dropna(subset=["vina_best"])
    dock["combined"] = dock["ppl"] / dock["ppl"].max() - dock["vina_best"] / 10.0
    top = dock.nsmallest(20, "combined")
    os.makedirs(os.path.join(OUT, "cf_fasta"), exist_ok=True)
    rows = []
    items = [(r["peptide_id"], r["sequence"], r["vina_best"]) for _, r in top.iterrows()]
    items.append(("TESTBINDER", TEST_PEP, None))
    for i, (pid, seq, vina) in enumerate(items, 1):
        fasta = os.path.join(OUT, "cf_fasta", f"{pid}.fasta")
        open(fasta, "w").write(f">{pid}\n{target}:{seq}\n")
        outdir = os.path.join(OUT, "cf_results", pid)
        done = os.path.join(outdir, f"{pid}.done.txt")
        if not os.path.exists(done):
            subprocess.run([os.path.join(VVENV, "bin", "colabfold_batch"), fasta, outdir,
                            "--model-type", "alphafold2_multimer_v3", "--num-recycle", "3",
                            "--num-models", "1", "--model-order", "2", "--compile-mode", "fast"],
                           capture_output=True)
        p, iptm, ipae = parse_metrics(outdir, pid, len(target))
        rows.append({"peptide_id": pid, "sequence": seq, "vina_best": vina,
                     "plddt": p, "iptm": iptm, "interface_pae": ipae})
        print(f"{i}/{len(items)} {pid} iptm={iptm} ipae={ipae} plddt={p}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "colabfold.csv"), index=False)
    test_iptm = df.loc[df.peptide_id == "TESTBINDER", "iptm"].iloc[0]
    hits_rel = (df.iptm >= test_iptm).sum() - 1  # exclude the control itself
    hits_abs = ((df.iptm >= 0.8) & (df.interface_pae < 10) & (df.plddt >= 70) & (df.peptide_id != "TESTBINDER")).sum()
    print(f"test binder ipTM={test_iptm:.3f}; paper-style hits (>=test): {hits_rel}/20; absolute hits: {hits_abs}/20; took {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
