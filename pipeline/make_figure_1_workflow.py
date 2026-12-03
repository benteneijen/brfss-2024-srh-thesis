"""Figure 1 of the thesis: methodological workflow (design A).

Usage:  python pipeline/make_figure_1_workflow.py [--out OUTPUT_FOLDER]
Writes figure_1_methodology_workflow.png (300 dpi) and .pdf.
Dashed boxes = analyses added after the primary LightGBM test evaluation.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "DejaVu Sans"
FILL, EDGE, TXT = "#E8F1FB", "#3F5466", "#1F2A33"
POST_FILL = "#FFFFFF"
ARROW = "#3F5466"

W_IN, H_IN = 6.3, 6.25
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
ax.set_xlim(0, 16); ax.set_ylim(0.9, 16.8); ax.axis("off")

def box(x, y, w, h, title, body=None, dashed=False, fs=7.2):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=POST_FILL if dashed else FILL, ec=EDGE, lw=1.0,
                                ls=(0, (4, 2)) if dashed else "-", zorder=3))
    if body:
        ax.text(x, y + h/2 - 0.22, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=TXT, zorder=4)
        ax.text(x, y + h/2 - 0.58, body, ha="center", va="top", fontsize=fs - 0.6, color=TXT, zorder=4, linespacing=1.25)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=TXT, zorder=4, linespacing=1.25)
    return dict(x=x, y=y, w=w, h=h, l=x - w/2, r=x + w/2, t=y + h/2, b=y - h/2)

def cylinder(x, y, w, h, title, body):
    e = 0.36
    ax.add_patch(Rectangle((x - w/2, y - h/2 + e/2), w, h - e, fc=FILL, ec="none", zorder=3))
    ax.add_patch(Ellipse((x, y - h/2 + e/2), w, e, fc=FILL, ec=EDGE, lw=1.0, zorder=2.9))
    ax.plot([x - w/2, x - w/2], [y - h/2 + e/2, y + h/2 - e/2], color=EDGE, lw=1.0, zorder=3.1)
    ax.plot([x + w/2, x + w/2], [y - h/2 + e/2, y + h/2 - e/2], color=EDGE, lw=1.0, zorder=3.1)
    ax.add_patch(Ellipse((x, y + h/2 - e/2), w, e, fc=FILL, ec=EDGE, lw=1.0, zorder=3.2))
    ax.text(x, y + 0.08, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=TXT, zorder=4)
    ax.text(x, y - 0.32, body, ha="center", va="center", fontsize=6.6, color=TXT, zorder=4)
    return dict(x=x, y=y, l=x - w/2, r=x + w/2, t=y + h/2, b=y - h/2)

def arrow(pts):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=ARROW, lw=1.0, zorder=2, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.0, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=2)

def container(x0, y0, x1, y1, label):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#F6F8FA", ec="#B7C2CC", lw=0.9, zorder=1))
    ax.text(x0 + 0.25, y1 - 0.22, label, ha="left", va="top", fontsize=7.0, fontweight="bold", color="#4A5866", zorder=4, linespacing=1.2)

# ---------- top row: data preparation ----------
YT = 15.75
cyl = cylinder(2.3, YT, 3.6, 1.35, "BRFSS 2024", "N = 457,670")
an = box(7.4, YT, 4.2, 1.35, "Analytic sample", "valid SRH response (GENHLTH)\nN = 456,360")
sp = box(12.25, YT, 4.2, 1.35, "Stratified 80/20 split", "stratified on SRH, seed 42")
arrow([(cyl["r"], YT), (an["l"], YT)])
arrow([(an["r"], YT), (sp["l"], YT)])

# ---------- containers ----------
XL, XR = 4.3, 12.25
container(0.55, 1.75, 8.05, 14.45, "Model development\n(training data only)")
container(8.45, 1.75, 15.95, 14.45, "Final evaluation\n(held-out test set)")

BW, BH = 6.6, 1.32
def stack(top_y, heights, gap):
    ys=[]; t=top_y
    for h in heights:
        ys.append(t - h/2); t = t - h - gap
    return ys
HL = [1.05, 1.55, 1.32, 1.32, 1.32, 1.32, 1.05]
ys_left = stack(13.4, HL, 0.42)
tr = box(XL, ys_left[0], BW, 1.05, "Training set (80%)\nn = 365,088")
pp = box(XL, ys_left[1], BW, 1.55, "Fold-wise preprocessing",
         "nominal: Missing category · binary: 0 + indicator\nordinal/count: median + indicator\none-hot encoding · scaling (logistic models)")
cv = box(XL, ys_left[2], BW, BH, "Stratified 5-fold cross-validation",
         "same frozen folds for all models\nselection criterion: Macro F1")
bl = box(XL, ys_left[3], BW, BH, "Baseline comparison",
         "MLR · Random Forest · LightGBM\nunweighted vs. class-weighted")
tu = box(XL, ys_left[4], BW, BH, "LightGBM tuning",
         "50 random configurations per specification\nprimary: unweighted · secondary: balanced")
od = box(XL, ys_left[5], BW, BH, "Ordinal benchmark",
         "Ordered Logistic Regression vs. Ordered Forest\nbest candidate carried forward", dashed=True)
fm = box(XL, ys_left[6], BW, 1.05, "Final models refitted\non full training set")
for a, b in [(tr, pp), (pp, cv), (cv, bl), (bl, tu), (tu, od), (od, fm)]:
    arrow([(XL, a["b"]), (XL, b["t"])])

HR = [1.05, 1.55, 1.32, 1.55, 1.32]
ys_right = stack(13.4, HR, (13.4 - sum(HR) - (13.4 - sum(HL) - 6*0.42)) / 4)
te = box(XR, ys_right[0], BW, 1.05, "Test set (20%)\nn = 91,272")
fe = box(XR, ys_right[1], BW, 1.55, "Final test evaluation",
         "MLR · RF · LightGBM · Ordered Forest\nMacro F1 · balanced accuracy · QWK · MAE · RPS\nclass-specific metrics · confusion matrices")
rb = box(XR, ys_right[2], BW, BH, "Robustness analyses",
         "BRFSS survey weights · complete-case sample")
ph = box(XR, ys_right[3], BW, 1.55, "Uncertainty and subgroups",
         "paired bootstrap 95% CIs (1,000 resamples)\nperformance by age, sex, race/ethnicity,\nand income", dashed=True)
sh = box(XR, ys_right[4], BW, BH, "Model interpretation",
         "class-specific SHAP values (primary model)")
for a, b in [(te, fe), (fe, rb), (rb, ph), (ph, sh)]:
    arrow([(XR, a["b"]), (XR, b["t"])])

# split -> train / test
yb = 14.78
ax.plot([sp["x"], sp["x"]], [sp["b"], yb], color=ARROW, lw=1.0, zorder=2)
ax.plot([XL, XR], [yb, yb], color=ARROW, lw=1.0, zorder=2)
arrow([(XL, yb), (XL, tr["t"])])
arrow([(XR, yb), (XR, te["t"])])

# final models -> final test evaluation
xg = 8.25
arrow([(fm["r"], fm["y"]), (xg, fm["y"]), (xg, fe["y"]), (fe["l"], fe["y"])])

# ---------- legend ----------
ax.add_patch(FancyBboxPatch((0.7, 1.08), 0.75, 0.42, boxstyle="round,pad=0,rounding_size=0.08",
                            fc=FILL, ec=EDGE, lw=1.0, zorder=3))
ax.text(1.65, 1.29, "Primary analysis", va="center", fontsize=6.6, color=TXT)
ax.add_patch(FancyBboxPatch((4.5, 1.08), 0.75, 0.42, boxstyle="round,pad=0,rounding_size=0.08",
                            fc=POST_FILL, ec=EDGE, lw=1.0, ls=(0, (4, 2)), zorder=3))
ax.text(5.45, 1.29, "Added after the primary LightGBM test evaluation", va="center", fontsize=6.6, color=TXT)

plt.subplots_adjust(0, 0, 1, 1)
parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs" / "figures"))
out = Path(parser.parse_args().out); out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "figure_1_methodology_workflow.png", dpi=300)
fig.savefig(out / "figure_1_methodology_workflow.pdf")
print(f"Saved Figure 1 to {out}")
