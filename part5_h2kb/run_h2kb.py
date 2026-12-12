"""H-2Kb (2OI9) run following the PepMLM paper approach:
target = chain A sequence; generate 9-mers with PepMLM-650M (top-k=3 sampling),
rank by PPL, dock top 40 into the peptide groove, then ColabFold+MSA on top 20
+ the known test peptide QLSPFPFDL as positive control.
Paper hit definition: designed ipTM >= test binder ipTM (0.9 for QLSPFPFDL).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out_h2kb")
DATA = os.path.join(REPO, "data_h2kb")
sys.path.insert(0, os.path.join(REPO, "part4_pepmlm"))
import step3_dock as s3
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

TEST_PEP = "QLSPFPFDL"


def target_seq():
    s = PDBParser(QUIET=True).get_structure("x", os.path.join(DATA, "2OI9.pdb"))[0]["A"]
    return "".join(seq1(r.get_resname()) for r in s if r.id[0] == " ")


def generate(target, n=300, length=9):
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM
    tok = AutoTokenizer.from_pretrained("TianlaiChen/PepMLM-650M")
    model = EsmForMaskedLM.from_pretrained("TianlaiChen/PepMLM-650M").eval()
    mask_id = tok.mask_token_id
    enc = tok(target, add_special_tokens=True)["input_ids"]
    prefix = torch.tensor([enc])
    ppl_rows = []
    seqs = []
    with torch.inference_mode():
        for i in range(n):
            inp = torch.cat([prefix, torch.full((1, length), mask_id)], dim=1)
            out = model(input_ids=inp)
            logits = out.logits[0, len(enc):-1]  # exclude CLS of peptide? positions of masks
            # positions: len(enc) .. len(enc)+length-1 are masks (last token is SEP? no sep added by tokenizer default? esm adds eos)
            logits = out.logits[0, len(enc):len(enc) + length]
            probs = torch.softmax(logits, dim=-1)
            topk = torch.topk(probs, 3, dim=-1).indices
            choice = topk[torch.arange(length), torch.randint(0, 3, (length,))]
            pep = tok.convert_ids_to_tokens(choice.tolist())
            seq = "".join(p.replace("▁", "") for p in pep)
            if any(c not in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                continue
            seqs.append(seq)
            # PPL
            enc2 = tok(target + seq, add_special_tokens=True)["input_ids"]
            ids = torch.tensor([enc2])
            labels = torch.full_like(ids, -100)
            start = 1 + len(target)
            labels[0, start:] = ids[0, start:]
            lg = model(input_ids=ids).logits[0, :-1]
            logp = torch.log_softmax(lg, dim=-1)
            nll = -logp.gather(-1, labels[0, 1:].clamp(min=0).unsqueeze(-1)).squeeze(-1)
            m = labels[0, 1:] != -100
            ppl = float(torch.exp(nll[m].mean()))
            ppl_rows.append((seq, ppl))
            if (i + 1) % 25 == 0:
                print(f"generated {i+1}", flush=True)
    df = pd.DataFrame(ppl_rows, columns=["sequence", "ppl"]).drop_duplicates("sequence")
    df["peptide_id"] = [f"H2_{i:04d}" for i in range(len(df))]
    return df


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "dock", "ligands"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "dock", "poses"), exist_ok=True)
    target = target_seq()
    open(os.path.join(DATA, "h2kb_chainA.fasta"), "w").write(f">H2KB_A\n{target}\n")
    print("target len", len(target), flush=True)

    gen_path = os.path.join(OUT, "peptides_raw.csv")
    if not os.path.exists(gen_path):
        df = generate(target)
        df.to_csv(gen_path, index=False)
    df = pd.read_csv(gen_path)
    print("generated", len(df), flush=True)

    # groove box: centroid of peptide chain Q
    s = PDBParser(QUIET=True).get_structure("x", os.path.join(DATA, "2OI9.pdb"))[0]["Q"]
    coords = np.array([a.coord for r in s if r.id[0] == " " for a in r])
    center = coords.mean(0)
    print("box center", center.round(2), flush=True)

    # receptor: chain A only, pdbqt
    rec_pdb = os.path.join(OUT, "dock", "receptor.pdb")
    with open(os.path.join(DATA, "2OI9.pdb")) as f:
        lines = [l for l in f if l.startswith("ATOM") and l[21] == "A"]
    open(rec_pdb, "w").write("".join(lines) + "END\n")
    subprocess.run([os.path.join(REPO, ".venv/bin/mk_prepare_receptor.py"), "-i", rec_pdb,
                    "-o", os.path.join(OUT, "dock", "receptor"),
                    "-p", os.path.join(OUT, "dock", "receptor.pdbqt")], check=True, capture_output=True)

    # dock top 40 by PPL (vina scoring via smina binary)
    top = df.nsmallest(40, "ppl")
    dock_rows = []
    for i, (_, r) in enumerate(top.iterrows(), 1):
        pid, seq = r["peptide_id"], r["sequence"]
        lig = os.path.join(OUT, "dock", "ligands", pid + ".pdbqt")
        if not os.path.exists(lig):
            s3.peptide_to_pdbqt(seq, lig)
        log = os.path.join(OUT, "dock", "poses", pid + "_vina.log")
        best = None
        if os.path.exists(log):
            for line in open(log):
                p = line.strip().split()
                if p and p[0].isdigit():
                    best = float(p[1]); break
        if best is None:
            cmd = [os.path.join(s3.BIN, "smina"), "--receptor", os.path.join(OUT, "dock", "receptor.pdbqt"),
                   "--ligand", lig, "--center_x", str(center[0]), "--center_y", str(center[1]),
                   "--center_z", str(center[2]), "--size_x", "30", "--size_y", "30", "--size_z", "30",
                   "--exhaustiveness", "16", "--num_modes", "9", "--seed", "42", "--cpu", "1",
                   "--scoring", "vina", "--out", os.path.join(OUT, "dock", "poses", pid + "_vina.pdbqt"),
                   "--log", log]
            subprocess.run(cmd, capture_output=True)
            for line in open(log):
                p = line.strip().split()
                if p and p[0].isdigit():
                    best = float(p[1]); break
        dock_rows.append({"peptide_id": pid, "sequence": seq, "ppl": r["ppl"], "vina_best": best})
        if i % 10 == 0:
            print(f"docked {i}/40, {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(dock_rows).to_csv(os.path.join(OUT, "docking.csv"), index=False)
    print("docking done", flush=True)


if __name__ == "__main__":
    main()
