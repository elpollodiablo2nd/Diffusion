"""Step 2: de novo peptide binder generation against BHRF1 with PepMLM-650M.

Appends a span of L mask tokens to the C-terminus of the BHRF1 sequence,
samples N peptides by filling the mask span (temperature sampling), and
scores each peptide with pseudo-perplexity (PPL). Fixed seeds throughout.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
OUT = os.path.join(REPO, "out")


def read_fasta(path):
    seq = []
    with open(path) as f:
        for line in f:
            if not line.startswith(">"):
                seq.append(line.strip())
    return "".join(seq)


def log_time(step, seconds):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "timings.log"), "a") as f:
        f.write(f"{step}: {seconds:.1f} s\n")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--length", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--target-fasta", default=os.path.join(DATA, "P03182.fasta"))
    ap.add_argument("--label", default="BHRF1")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--ppl-mode", choices=["masked", "conditional"], default="masked",
                    help="masked = paper-style pseudo-PPL: each peptide residue is masked "
                         "one at a time (residue-level masking) and scored by the true "
                         "residue's log-prob; conditional = old full-context PPL")
    ap.add_argument("--ppl-batch", type=int, default=16)
    args = ap.parse_args()
    OUT = args.out

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    target = read_fasta(args.target_fasta)
    print(f"{args.label} sequence ({len(target)} aa): {target}")

    model_id = "TianlaiChen/PepMLM-650M"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = EsmForMaskedLM.from_pretrained(model_id)
    model.eval()
    t0 = time.time()
    mask_id = tok.mask_token_id
    eos_id = tok.eos_token_id

    base_ids = tok(target, add_special_tokens=True)["input_ids"]  # cls + target
    prompt = base_ids + [mask_id] * args.length + [eos_id]

    # ---- generation: fill the mask span by sampling each masked position ----
    gen = torch.Generator().manual_seed(args.seed)
    peptides = []
    n_done = 0
    with torch.inference_mode():
        while n_done < args.n:
            b = min(args.batch, args.n - n_done)
            input_ids = torch.tensor([prompt] * b)
            logits = model(input_ids=input_ids).logits  # [b, T, V]
            mask_pos = torch.arange(len(base_ids), len(base_ids) + args.length)
            logits_m = logits[:, mask_pos, :] / args.temperature  # [b, L, V]
            std_aa_ids = torch.tensor(tok.convert_tokens_to_ids(list("ACDEFGHIKLMNPQRSTVWY")))
            mask_nonstd = torch.ones(logits_m.shape[-1], dtype=torch.bool)
            mask_nonstd[std_aa_ids] = False
            logits_m[:, :, mask_nonstd] = -float("inf")
            probs = torch.softmax(logits_m, dim=-1)
            sampled = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=gen)
            sampled = sampled.reshape(b, args.length)
            for row in sampled:
                ids = row.tolist()
                seq = tok.convert_tokens_to_string(tok.convert_ids_to_tokens(ids))
                peptides.append(seq.replace(" ", ""))
            n_done += b
            print(f"generated {n_done}/{args.n}", flush=True)
    peptides = peptides[: args.n]
    t_gen = time.time() - t0
    log_time("step2_generation", t_gen)
    print(f"generation wall-clock: {t_gen:.1f} s")

    # ---- pseudo-perplexity for each generated peptide ----
    t1 = time.time()
    if args.ppl_mode == "masked":
        # Paper-style pseudo-PPL with residue-level masking: mask one peptide
        # residue at a time and score the true residue's log-prob at the mask.
        target_ids = tok(target, add_special_tokens=False)["input_ids"]
        cls_id = tok.cls_token_id
        eos_id = tok.eos_token_id
        rows = []
        for pi, p in enumerate(peptides):
            pids = tok(p, add_special_tokens=False)["input_ids"]
            for i in range(len(pids)):
                ids = [cls_id] + target_ids + pids[:i] + [mask_id] + pids[i + 1:] + [eos_id]
                rows.append((pi, 1 + len(target_ids) + i, pids[i], ids))
        nll_sum = [0.0] * len(peptides)
        n_cnt = [0] * len(peptides)
        with torch.inference_mode():
            for i in range(0, len(rows), args.ppl_batch):
                chunk = rows[i : i + args.ppl_batch]
                maxlen = max(len(r[3]) for r in chunk)
                input_ids = torch.full((len(chunk), maxlen), tok.pad_token_id, dtype=torch.long)
                for r, (_, _, _, ids) in enumerate(chunk):
                    input_ids[r, : len(ids)] = torch.tensor(ids)
                logits = model(input_ids=input_ids).logits
                logp = torch.log_softmax(logits, dim=-1)
                for r, (pi, pos, true_id, _) in enumerate(chunk):
                    nll_sum[pi] += -logp[r, pos, true_id].item()
                    n_cnt[pi] += 1
        ppls = [float(np.exp(nll_sum[pi] / n_cnt[pi])) for pi in range(len(peptides))]
    else:
        ppls = []
        with torch.inference_mode():
            for i in range(0, len(peptides), args.batch):
                chunk = peptides[i : i + args.batch]
                b = len(chunk)
                enc = [tok(target + p, add_special_tokens=True)["input_ids"] for p in chunk]
                maxlen = max(len(e) for e in enc)
                pad_id = tok.pad_token_id
                input_ids = torch.full((b, maxlen), pad_id, dtype=torch.long)
                labels = torch.full((b, maxlen), -100, dtype=torch.long)
                for r, e in enumerate(enc):
                    input_ids[r, : len(e)] = torch.tensor(e)
                    start = 1 + len(target)  # cls + target
                    labels[r, start : len(e)] = torch.tensor(e[start:])
                out = model(input_ids=input_ids, labels=labels)
                logits = out.logits
                shift_logits = logits[:, :-1, :]
                shift_labels = labels[:, 1:]
                logp = torch.log_softmax(shift_logits, dim=-1)
                nll = -logp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                mask = shift_labels != -100
                for r in range(b):
                    m = mask[r]
                    ppls.append(float(torch.exp(nll[r][m].mean()).item()))
    t_ppl = time.time() - t1
    log_time("step2_ppl", t_ppl)
    print(f"PPL ({args.ppl_mode}) wall-clock: {t_ppl:.1f} s")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "peptides_raw.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["peptide_id", "sequence", "length", "ppl"])
        for i, (p, ppl) in enumerate(zip(peptides, ppls)):
            w.writerow([f"PEP{i+1:04d}", p, len(p), f"{ppl:.4f}"])
    print(f"wrote {len(peptides)} peptides to {args.out}/peptides_raw.csv")


if __name__ == "__main__":
    main()
