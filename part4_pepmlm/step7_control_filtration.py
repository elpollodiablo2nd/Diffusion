"""Step 7: full positive control — run the known binder BID BH3 (8SM5 chain B)
through EVERY filtration step of the pipeline and report where it ranks:

1. PepMLM pseudo-PPL given BHRF1 context (vs the 300 candidates)
2. smina docking, Vina + default scoring, same receptor/box as candidates
3. LightDock-DFIRE restraint-centered pose score (same as top-25 set)
4. ColabFold+MSA (paper settings) — BHRF1:BID complex

Output: out/control_filtration.json (+ printed table)."""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "out")
DOCK = os.path.join(OUT, "dock")

import step3_dock as s3

BID_SEQ = "DIIRNIARHLAQVGDSMD"


def pepmlm_ppl(seq):
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM
    from step2_generate import read_fasta

    target = read_fasta(os.path.join(REPO, "data", "P03182.fasta"))
    tok = AutoTokenizer.from_pretrained("TianlaiChen/PepMLM-650M")
    model = EsmForMaskedLM.from_pretrained("TianlaiChen/PepMLM-650M")
    model.eval()
    with torch.inference_mode():
        enc = tok(target + seq, add_special_tokens=True)["input_ids"]
        input_ids = torch.tensor([enc])
        labels = torch.full_like(input_ids, -100)
        start = 1 + len(target)
        labels[0, start:] = input_ids[0, start:]
        logits = model(input_ids=input_ids).logits
        logp = torch.log_softmax(logits[0, :-1], dim=-1)
        nll = -logp.gather(-1, labels[0, 1:].clamp(min=0).unsqueeze(-1)).squeeze(-1)
        m = labels[0, 1:] != -100
        return float(torch.exp(nll[m].mean()).item())


def main():
    raw = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    dock = pd.read_csv(os.path.join(OUT, "docking.csv"))
    cf = pd.read_csv(os.path.join(OUT, "colabfold.csv"))
    ctrl = json.load(open(os.path.join(OUT, "control.json")))

    res = {"peptide": "BID_BH3", "sequence": BID_SEQ}

    # 1. PepMLM PPL
    res["ppl"] = pepmlm_ppl(BID_SEQ)
    ppl_rank = int((raw["ppl"] < res["ppl"]).sum()) + 1  # lower PPL = better
    res["ppl_rank_of_300"] = ppl_rank
    res["ppl_percentile"] = round(100 * ppl_rank / len(raw), 1)

    # 2. docking with same receptor/box as candidates (holo 8SM5 trim)
    lig = os.path.join(DOCK, "bid_filtration.pdbqt")
    s3.peptide_to_pdbqt(BID_SEQ, lig)
    scores = {}
    for sc in ("vina", "smina"):
        _, _, best, _ = s3.dock_one(("BIDFILT", lig, sc))
        scores[sc] = best
    res["vina_best"] = scores["vina"]
    res["smina_best"] = scores["smina"]
    d = dock.dropna(subset=["vina_best"])
    res["vina_rank_of_docked"] = int((d["vina_best"] < scores["vina"]).sum()) + 1
    res["vina_n_docked"] = len(d)

    # 3. LightDock-DFIRE
    rec_res = s3.interface_residues(os.path.join(REPO, "data", "8SM5.pdb"), "A", "B")
    ld = s3.run_lightdock([{"peptide_id": "BIDFILT", "sequence": BID_SEQ}],
                          os.path.join(DOCK, "receptor.pdb"), rec_res, 4, n_poses=150)
    res["lightdock_best"] = ld.get("BIDFILT")
    dl = dock.dropna(subset=["lightdock_best"])
    res["lightdock_rank_of_scored"] = int((dl["lightdock_best"] < res["lightdock_best"]).sum()) + 1
    res["lightdock_n"] = len(dl)

    # 4. ColabFold+MSA (already run in step4 control)
    cc = ctrl.get("colabfold_msa_control", {})
    res["colabfold"] = {"plddt": cc.get("plddt"), "iptm": cc.get("iptm_log"),
                        "interface_pae": cc.get("interface_pae"), "hit": cc.get("hit")}
    # where would BID rank among the top-20 by ipTM / iPAE?
    res["iptm_rank_of_top20"] = int((cf["iptm"] > cc.get("iptm_log", 0)).sum()) + 1
    res["ipaE_rank_of_top20"] = int((cf["interface_pae"] < cc.get("interface_pae", 99)).sum()) + 1

    json.dump(res, open(os.path.join(OUT, "control_filtration.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
