"""Step 10: dedicated H-2Kb deck — pipeline + new results. Output: out/H2KB_pipeline_results.pptx"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt

REPO = "/workspace/github__elpollodiablo2nd__Diffusion"
OUT = os.path.join(REPO, "out")
H2 = os.path.join(REPO, "out_h2kb")
FIG = os.path.join(OUT, "figures")
FIGH2 = os.path.join(H2, "figures")
os.makedirs(FIGH2, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})

hd = pd.read_csv(os.path.join(H2, "colabfold.csv"))
hd_c = hd[hd.peptide_id != "TESTBINDER"].copy()
hd_c["abs_hit"] = (hd_c.iptm >= 0.8) & (hd_c.interface_pae < 10) & (hd_c.plddt >= 70)
tb = hd[hd.peptide_id == "TESTBINDER"].iloc[0]
gen = pd.read_csv(os.path.join(H2, "peptides_raw.csv"))
dock = pd.read_csv(os.path.join(H2, "docking.csv")).dropna(subset=["vina_best"])
cf_bhrf1 = pd.read_csv(os.path.join(OUT, "colabfold.csv"))
ctrl_bhrf1 = json.load(open(os.path.join(OUT, "control_filtration.json")))

# fig A: pipeline schematic
fig, ax = plt.subplots(figsize=(12, 3.0))
ax.axis("off")
steps = [
    ("Target", "H-2Kb heavy chain\n2OI9 chain A (175 aa)\n+ test peptide QLSPFPFDL"),
    ("PepMLM-650M", "300 9-mers, top-k=3\nsampling, seed 42\n+ pseudo-PPL ranking"),
    ("Docking", "Vina scoring (smina bin)\ngroove box, exh 16\n9 poses, top 40 by PPL"),
    ("ColabFold+MSA", "AF2-multimer v3\nUniRef30+Env MSA\n3 recycles, model 2"),
    ("Verdict", "top 20 + test binder\nhit = ipTM>=0.8 &\niPAE<10 & pLDDT>=70"),
]
for i, (t, s) in enumerate(steps):
    x = i * 2.4
    ax.add_patch(plt.Rectangle((x, 0.6), 2.0, 1.6, facecolor="#FDECEC", edgecolor="#C53030", lw=2))
    ax.text(x + 1.0, 1.85, t, ha="center", va="center", fontsize=13, fontweight="bold", color="#C53030")
    ax.text(x + 1.0, 1.15, s, ha="center", va="center", fontsize=9)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 2.4, 1.4), xytext=(x + 2.0, 1.4),
                    arrowprops=dict(arrowstyle="-|>", color="#C53030", lw=2))
ax.set_xlim(-0.2, 12.2)
ax.set_ylim(0.3, 2.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGH2, "h2_pipeline.png"), bbox_inches="tight")
plt.close(fig)

# fig B: PPL distribution + vina distribution
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
a1.hist(gen["ppl"], bins=25, color="#C53030", edgecolor="white")
a1.set_xlabel("pseudo-perplexity (PepMLM-650M)")
a1.set_ylabel("peptides")
a1.set_title(f"300 generated 9-mers (PPL median {gen['ppl'].median():.1f})")
a2.hist(dock["vina_best"], bins=15, color="#2B6CB0", edgecolor="white")
a2.axvline(-12.0, color="#22543D", ls="--", lw=1.5, label="BID-level control ref (-12.0)")
a2.set_xlabel("Vina best score (kcal/mol)")
a2.set_title(f"Docking top 40 by PPL (n={len(dock)})")
a2.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIGH2, "h2_gen_dock.png"), bbox_inches="tight")
plt.close(fig)

# fig C: ipTM of top 20 with hits highlighted + test binder
fig, ax = plt.subplots(figsize=(11, 4.6))
d = hd_c.sort_values("iptm", ascending=False).reset_index(drop=True)
colors = ["#C53030" if h else "#A0AEC0" for h in d["abs_hit"]]
ax.bar(range(len(d)), d["iptm"], color=colors, edgecolor="white")
ax.axhline(0.8, color="#C53030", ls="--", lw=1.5, label="hit threshold 0.8")
ax.axhline(tb["iptm"], color="#2B6CB0", ls=":", lw=1.5, label=f"test binder QLSPFPFDL ({tb['iptm']:.2f})")
ax.set_xticks(range(len(d)))
ax.set_xticklabels(d["sequence"], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("ipTM")
ax.set_title(f"H-2Kb top 20 by combined rank: {int(d.abs_hit.sum())}/20 hits = {d.abs_hit.mean()*100:.0f}% (red) — paper aggregate 38%")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIGH2, "h2_iptm_top20.png"), bbox_inches="tight")
plt.close(fig)

# fig D: comparison BHRF1 vs H-2Kb
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4))
a1.hist(cf_bhrf1["iptm"], bins=10, alpha=0.65, color="#2B6CB0", label=f"BHRF1 (n={len(cf_bhrf1)})")
a1.hist(hd_c["iptm"], bins=10, alpha=0.65, color="#C53030", label=f"H-2Kb (n={len(hd_c)})")
a1.axvline(0.8, color="k", ls="--", lw=1.5)
a1.set_xlabel("ipTM (AF2+MSA, paper settings)")
a1.set_ylabel("peptides")
a1.set_title("ipTM distributions")
a1.legend(fontsize=9)
hb = int(((cf_bhrf1.iptm >= 0.8) & (cf_bhrf1.interface_pae < 10) & (cf_bhrf1.plddt >= 70)).sum())
hh = int(d.abs_hit.sum())
bars = a2.bar(["BHRF1", "H-2Kb"], [hb / 20 * 100, hh / 20 * 100], color=["#2B6CB0", "#C53030"], edgecolor="white")
for b, h in zip(bars, [hb, hh]):
    a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{h}/20 = {b.get_height():.0f}%", ha="center", fontweight="bold")
a2.axhline(38, color="#22543D", ls="--", lw=1.5, label="PepMLM paper 38%")
a2.set_ylabel("absolute hit rate (%)")
a2.set_title("Same pipeline, different target")
a2.legend(fontsize=9)
a2.set_ylim(0, 45)
fig.tight_layout()
fig.savefig(os.path.join(FIGH2, "h2_vs_bhrf1.png"), bbox_inches="tight")
plt.close(fig)

# ================= deck =================
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def title(slide, text, size=30):
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.9))
    tf = tb.text_frame
    tf.text = text
    r = tf.paragraphs[0].runs[0]
    r.font.size = Pt(size)
    r.font.bold = True


def bullets(slide, items, left=0.6, top=1.35, width=12.1, height=5.7, size=17):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "• " + it
        p.runs[0].font.size = Pt(size)
        p.space_after = Pt(8)


def pic(slide, path, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)


# 1 title
s = prs.slides.add_slide(BLANK)
title(s, "De novo peptide binders against H-2Kb MHC class I", 34)
bullets(s, [
    "PepMLM-650M (target-sequence-conditioned) + docking + ColabFold AF2-multimer+MSA, following the PepMLM paper protocol",
    "Target: H-2Kb heavy chain, PDB 2OI9 chain A (175 aa); positive control: crystal peptide QLSPFPFDL (chain Q)",
    "Result: 7/20 in silico hits (33%) vs paper's 38% aggregate — and 0/40 on BHRF1 with the identical pipeline",
], top=1.7, size=20)

# 2 pipeline
s = prs.slides.add_slide(BLANK)
title(s, "Pipeline (paper approach)")
pic(s, os.path.join(FIGH2, "h2_pipeline.png"), 0.4, 1.3, width=12.5)
bullets(s, [
    "300 9-mers generated by top-k=3 sampling, ranked by pseudo-PPL; top 40 docked (Vina scoring, exhaustiveness 16, 9 poses, seed 42)",
    "Top 20 by combined PPL+docking rank co-folded with H-2Kb using AF2-multimer v3, UniRef30+Env MSA, 3 recycles, model 2 (JAX CPU)",
], top=5.55, height=1.8, size=14)

# 3 generation + docking
s = prs.slides.add_slide(BLANK)
title(s, "Generation and docking (N=300, L=9)")
pic(s, os.path.join(FIGH2, "h2_gen_dock.png"), 0.5, 1.4, width=12.3)

# 4 AF2 results
s = prs.slides.add_slide(BLANK)
title(s, "ColabFold+MSA: 7/20 hits, test binder 0.88")
pic(s, os.path.join(FIGH2, "h2_iptm_top20.png"), 0.7, 1.35, width=11.9)

# 5 comparison
s = prs.slides.add_slide(BLANK)
title(s, "Same pipeline on BHRF1 gave 0/40 — target difficulty, not pipeline failure")
pic(s, os.path.join(FIGH2, "h2_vs_bhrf1.png"), 0.5, 1.4, width=12.3)

# 6 controls
s = prs.slides.add_slide(BLANK)
title(s, "Controls", 30)
bullets(s, [
    f"Test binder QLSPFPFDL co-folded under identical settings: ipTM {tb['iptm']:.2f}, iPAE {tb['interface_pae']:.1f} A, pLDDT {tb['plddt']:.1f} (paper reports 0.9) -> validator works",
    f"BHRF1 positive control (BID BH3) under identical settings: ipTM {ctrl_bhrf1['colabfold']['iptm']:.3f} -> HIT; BHRF1 candidates max 0.42 -> 0/20",
    "BHRF1 redock control (corrected): 9.88 A fixed-frame RMSD on apo 1Q59 -> docking scores are ranking heuristics only",
    "smina default scoring verified identical to Vina in this build; full BHRF1 sweep (300 peptides) docked vina-only",
], size=17)

# 7 top hits table
s = prs.slides.add_slide(BLANK)
title(s, "Top H-2Kb candidates", 28)
cols = ["rank", "sequence", "vina", "pLDDT", "ipTM", "iPAE", "hit"]
top10 = hd_c.sort_values("iptm", ascending=False).head(10)
tbl = s.shapes.add_table(len(top10) + 1, len(cols), Inches(0.5), Inches(1.4),
                         Inches(12.3), Inches(5.3)).table
for j, c in enumerate(cols):
    cell = tbl.cell(0, j)
    cell.text = c
    cell.text_frame.paragraphs[0].runs[0].font.bold = True
    cell.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
for i, (_, r) in enumerate(top10.iterrows(), 1):
    vals = [str(i), r["sequence"], f"{r['vina_best']:.1f}", f"{r['plddt']:.1f}",
            f"{r['iptm']:.2f}", f"{r['interface_pae']:.1f}", "HIT" if r["abs_hit"] else ""]
    for j, v in enumerate(vals):
        cell = tbl.cell(i, j)
        cell.text = v
        para = cell.text_frame.paragraphs[0]
        if para.runs:
            para.runs[0].font.size = Pt(13)

# 8 takeaways
s = prs.slides.add_slide(BLANK)
title(s, "Takeaways", 30)
bullets(s, [
    "On an easy, in-distribution target (MHC groove, deep training signal, clear anchor motif) the pipeline reproduces the paper: 33% vs 38% aggregate",
    "Hits carry the canonical H-2Kb motif: Pro at position 2 + hydrophobic (F/L/V) C-terminus — interpretable, motif-consistent designs",
    "On BHRF1 (shallow groove, hard target) the same pipeline gives 0/40 — sample size and target class drive the hit rate",
    "To push BHRF1: larger library (10^3-10^4), all 5 AF2 models, BH3-motif seeding",
    "Details: out_h2kb/report.md, out/report.md, out/lessons.md; PR #1",
], size=18)

path = os.path.join(OUT, "H2KB_pipeline_results.pptx")
prs.save(path)
print("saved", path, "slides:", len(prs.slides._sldIdLst))
