"""Step 12: paper-faithful pseudo-PPL for H-2Kb peptides.
For each peptide, mask ONE binder residue at a time (rest of the peptide visible,
target sequence always visible), collect log-prob of the true residue, and
PPL = exp(-mean logp) over positions (Salazar et al. 2019 pseudo-perplexity).
Compare with the one-shot PPL and with AF2 ipTM / Vina on the 60-peptide spectrum.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out_h2kb")


def main():
    t0 = time.time()
    target = "".join(l.strip() for l in open(os.path.join(REPO, "data_h2kb", "h2kb_chainA.fasta")) if not l.startswith(">"))
    gen = pd.read_csv(os.path.join(OUT, "peptides_raw.csv"))
    tok = AutoTokenizer.from_pretrained("TianlaiChen/PepMLM-650M")
    model = EsmForMaskedLM.from_pretrained("TianlaiChen/PepMLM-650M").eval()
    mask_id = tok.mask_token_id
    base = tok(target, add_special_tokens=True)["input_ids"]
    n0 = len(base)
    rows = []
    with torch.inference_mode():
        for i, r in gen.iterrows():
            seq = r["sequence"]
            pep_ids = tok(seq, add_special_tokens=False)["input_ids"]
            L = len(pep_ids)
            logps = []
            for j in range(L):
                ids = base + pep_ids[:j] + [mask_id] + pep_ids[j + 1:]
                out = model(input_ids=torch.tensor([ids])).logits[0]
                logp = torch.log_softmax(out[n0 + j], dim=-1)[pep_ids[j]]
                logps.append(float(logp))
            ppl_pr = float(np.exp(-np.mean(logps)))
            rows.append({"peptide_id": r["peptide_id"], "sequence": seq,
                         "ppl_oneshot": r["ppl"], "ppl_perres": ppl_pr})
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{len(gen)} ppl_perres median so far "
                      f"{np.median([x['ppl_perres'] for x in rows]):.2f} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ppl_perresidue.csv"), index=False)

    spec = pd.read_csv(os.path.join(OUT, "colabfold_full_spectrum.csv"))
    m = spec.merge(df, on=["peptide_id", "sequence"], how="left")
    c = m[m.peptide_id != "TESTBINDER"]
    print("\n--- correlations on 60-peptide spectrum ---")
    print(f"per-residue PPL vs ipTM: spearman={c[['ppl_perres','iptm']].corr(method='spearman').iloc[0,1]:.3f} "
          f"pearson={c[['ppl_perres','iptm']].corr().iloc[0,1]:.3f}")
    print(f"one-shot PPL vs ipTM:    spearman={c[['ppl_oneshot','iptm']].corr(method='spearman').iloc[0,1]:.3f} "
          f"pearson={c[['ppl_oneshot','iptm']].corr().iloc[0,1]:.3f}")
    print(f"per-residue vs one-shot PPL: spearman={c[['ppl_perres','ppl_oneshot']].corr(method='spearman').iloc[0,1]:.3f}")
    print(f"per-residue PPL vs vina: spearman={c[['ppl_perres','vina_best']].corr(method='spearman').iloc[0,1]:.3f}")
    print(f"\nper-residue PPL range: {c.ppl_perres.min():.1f}-{c.ppl_perres.max():.1f}, median {c.ppl_perres.median():.1f}")
    print(f"one-shot  PPL range: {c.ppl_oneshot.min():.1f}-{c.ppl_oneshot.max():.1f}, median {c.ppl_oneshot.median():.1f}")
    print(f"took {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
