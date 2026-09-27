"""
MOF QML manuscript figure regeneration
========================================
Figures are numbered to match Manuscript_24_September.docx:

Figure 1  : conceptual MOF schematic (external artwork; no plotting code)
Figure 2  : quantum kernel + three QNN ansatz circuits
Figure 3  : QSVR vs QKRR
Figure 4  : QNN test-R2 distributions
Figure 5  : QLSTM test-R2 distributions
Figure 6  : leakage-controlled QLSTM + RF + Ridge stacking
Figure 7  : native-gate depolarizing noise sweep
Figure 8  : prediction-level Gate-Folding ZNE
Figure 9  : common-identity Top-20 QNN screening

Supplementary:
Figure S1 : classical model comparison
Figure S2 : clean/noisy/ZNE summary

The plotting code intentionally uses the numerical results reported in the
24 September manuscript where complete tabulated values are available.
For Figures 4, 5, 7 and the full screening data, the notebook can read the
result artifacts produced by the training notebook:
    qnn_results.pkl
    qlstm_results.pkl
    Noise_Sweep_AllTargets.csv
    ZNE_AllTargets.csv
    QLSTM_RF_Ridge_Stacking_All8.csv
    MOF_common_identity_QNN_screening_TOP20.csv

No scientific result is silently changed by this script.
"""

from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = Path("manuscript_figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600
FONT = "Times New Roman"

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": [FONT, "Liberation Serif", "DejaVu Serif"],
    "font.weight": "bold",
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.3,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "figure.dpi": 120,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.7,
    "mathtext.fontset": "stix",
})

COLORS = {
    "blue": "#4472C4",
    "green": "#70AD47",
    "orange": "#ED7D31",
    "purple": "#7B4FA0",
    "red": "#C0392B",
    "gold": "#FFC000",
    "gray": "#777777",
}

def savefig(fig, stem):
    """Save PNG, TIFF and vector PDF at publication resolution."""
    stem = OUTPUT_DIR / stem
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=DPI, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[saved] {stem.name}.png / .tiff / .pdf")
    plt.close(fig)

def bold_ticks(ax):
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

def load_pickle_if_exists(name):
    path = Path(name)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)

# ---------------------------------------------------------------------------
# Manuscript-verified numerical values
# ---------------------------------------------------------------------------

TARGETS = ["GSA", "VSA", "UG", "UV"]

CLASSICAL_TPS = {
    "GSA": [0.9806, 0.9816, 0.9842, 0.9853],
    "VSA": [0.9437, 0.9484, 0.9666, 0.9665],
    "UG":  [0.9935, 0.9955, 0.9950, 0.9962],
    "UV":  [0.9549, 0.9576, 0.9599, 0.9613],
}
CLASSICAL_PS = {
    "GSA": [0.9815, 0.9824, 0.9847, 0.9860],
    "VSA": [0.9448, 0.9494, 0.9666, 0.9672],
    "UG":  [0.9945, 0.9966, 0.9957, 0.9971],
    "UV":  [0.9805, 0.9820, 0.9814, 0.9818],
}

# Current manuscript values, not the older values in the obsolete plotting cells.
QK_TPS = {
    "QSVR": [0.8999, 0.9024, 0.7175, 0.9029],
    "QKRR": [0.9062, 0.9058, 0.8136, 0.9163],
}
QK_PS = {
    "QSVR": [0.9252, 0.8833, 0.7611, 0.9725],
    "QKRR": [0.9301, 0.8990, 0.7951, 0.9730],
}

STACKING = pd.DataFrame({
    "Dataset": ["TPS"]*4 + ["PS"]*4,
    "Target": ["GSA", "VSA", "UG", "UV"]*2,
    "QLSTM_R2": [0.9565,0.9124,0.8774,0.9118,0.9568,0.8427,0.8356,0.9487],
    "RF_R2":    [0.9850,0.9673,0.9963,0.9617,0.9857,0.9681,0.9971,0.9825],
    "Stack_R2": [0.9850,0.9673,0.9963,0.9617,0.9857,0.9681,0.9971,0.9825],
})

ZNE = pd.DataFrame({
    "DatasetTarget": [
        "TPS/GSA","TPS/VSA","TPS/UG","TPS/UV",
        "PS/GSA","PS/VSA","PS/UG","PS/UV"
    ],
    "Ansatz": ["Ansatz3","Ansatz3","Ansatz3","Ansatz2",
               "Ansatz2","Ansatz1","Ansatz3","Ansatz1"],
    "BaseGamma": [0.002,0.002,0.002,0.004,0.004,0.008,0.002,0.010],
    "CleanR2": [0.9669,0.9258,0.9818,0.9326,0.9720,0.9227,0.9782,0.9750],
    "NoisyR2": [0.8930,0.8645,0.8787,0.8311,0.9043,0.8144,0.8465,0.8576],
    "ZNER2":   [0.9398,0.9054,0.9449,0.8994,0.9485,0.8760,0.9280,0.9162],
    "Gain":    [0.0468,0.0409,0.0662,0.0683,0.0442,0.0616,0.0815,0.0586],
})

SCREENING = pd.DataFrame({
    "Rank": list(range(1,21)),
    "MOF": [
        "str_m3_o14_o23_f0_nbo.sym.55.out",
        "hypotheticalMOF_5061520_i_2_j_20_k_5_m_4_cat_1",
        "hypotheticalMOF_5078258_i_2_j_27_k_25_m_10",
        "str_m2_o7_o21_f0_pcu.sym.200.out",
        "str_m2_o15_o23_f0_nbo.sym.2.out",
        "str_m3_o12_o20_f0_pcu.sym.105.out",
        "str_m3_o6_o23_f0_pcu.sym.177.out",
        "str_m3_o8_o25_f0_pcu.sym.189.out",
        "str_m9_o7_o27_f0_sra.sym.42.out",
        "hypotheticalMOF_5038622_i_1_j_21_k_1_m_11",
        "hypotheticalMOF_5059681_i_2_j_19_k_7_m_6",
        "str_m3_o12_o29_f0_pcu.sym.93.out",
        "hypotheticalMOF_3000564_i_1_j_25_k_25_m_1_cat_1",
        "EQOGUN_CSD17",
        "str_m2_o14_o22_f0_nbo.sym.113.out",
        "str_m3_o6_o29_f0_pcu.sym.10.out",
        "str_m1_o8_o16_f0_pcu.sym.215.out",
        "str_m1_o11_o22_f0_pcu.sym.88.out",
        "str_m1_o4_o20_f0_pcu.sym.43.out",
        "str_m3_o3_o17_f0_pcu.sym.13.out",
    ],
    "TPS": [5.2819,5.2790,5.2794,5.2802,5.2768,5.2789,5.2771,5.2742,5.2779,5.2769,
            5.2702,5.2729,5.2708,5.2683,5.2620,5.2690,5.2722,5.2626,5.2631,5.2436],
    "PS": [5.7915,5.7923,5.7917,5.7900,5.7905,5.7862,5.7865,5.7887,5.7838,5.7844,
           5.7852,5.7781,5.7766,5.7776,5.7792,5.7714,5.7669,5.7639,5.7599,5.7642],
    "Mean": [5.5367,5.5356,5.5355,5.5351,5.5336,5.5326,5.5318,5.5315,5.5309,5.5307,
             5.5277,5.5255,5.5237,5.5229,5.5206,5.5202,5.5196,5.5133,5.5115,5.5039],
})

# ---------------------------------------------------------------------------
# Figure 2: circuits
# ---------------------------------------------------------------------------

def wire(ax, y, x0, x1):
    ax.plot([x0,x1], [y,y], color="#333333", lw=1.6, zorder=1)

def gate(ax, x, y, label, color, width=0.75, height=0.46, fs=8.5):
    ax.add_patch(FancyBboxPatch(
        (x-width/2, y-height/2), width, height,
        boxstyle="round,pad=0.05", facecolor=color,
        edgecolor="white", lw=1.3, zorder=4))
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold", zorder=5)

def cnot(ax, x, yc, yt):
    ax.plot([x,x], [yc,yt], color="#333333", lw=1.6, zorder=2)
    ax.add_patch(Circle((x,yc), 0.07, fc="#333333", ec="white", lw=0.8, zorder=5))
    ax.add_patch(Circle((x,yt), 0.13, fc="white", ec="#333333", lw=1.5, zorder=5))
    ax.plot([x,x], [yt-0.13,yt+0.13], color="#333333", lw=1.2, zorder=6)
    ax.plot([x-0.13,x+0.13], [yt,yt], color="#333333", lw=1.2, zorder=6)

def draw_ansatz(ax, title, ansatz):
    ys = np.array([3,2,1,0], dtype=float)
    for y in ys:
        wire(ax, y, -0.25, 6.4)
    for i,y in enumerate(ys):
        ax.text(-0.38,y,rf"$q_{i}$",ha="right",va="center",fontsize=10)
    ax.add_patch(FancyBboxPatch(
        (-0.15,-0.45),0.62,3.9,boxstyle="round,pad=0.08",
        facecolor="#AED6F1",edgecolor="#1B4F72",lw=1.6))
    ax.text(0.16,1.5,"Amplitude\nEmbedding",ha="center",va="center",
            fontsize=8.5,fontweight="bold",color="#1B4F72")
    x=1.05
    if ansatz == 1:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$R_X$",COLORS["blue"])
        x += 1.0
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.5
    elif ansatz == 2:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot$",COLORS["orange"],fs=8)
        x += 1.0
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.5
    else:
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot_1$",COLORS["green"],fs=7.5)
        x += 0.9
        for i in range(3):
            cnot(ax,x+i*0.35,ys[i],ys[i+1])
        cnot(ax,x+1.05,ys[3],ys[0])
        x += 1.45
        for i,y in enumerate(ys):
            gate(ax,x,y,r"$Rot_2$",COLORS["purple"],fs=7.5)
        x += 1.0
        for i in range(2):
            cnot(ax,x+i*0.4,ys[i],ys[i+2])
        cnot(ax,x+0.85,ys[0],ys[3])
    for y in ys:
        ax.add_patch(FancyBboxPatch(
            (6.0,y-0.23),0.55,0.46,boxstyle="round,pad=0.05",
            facecolor="#C8922A",edgecolor="white",lw=1.2))
        ax.text(6.275,y,"Z",ha="center",va="center",color="white",fontweight="bold",fontsize=9)
    ax.set_xlim(-0.8,6.8); ax.set_ylim(-0.8,4.0)
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=8)

fig, axes = plt.subplots(2,2,figsize=(14,8))
fig.suptitle("Quantum circuit architectures", fontsize=16, fontweight="bold", y=0.98)

ax=axes[0,0]
# The quantum-kernel feature map uses five qubits, one for each geometric descriptor.
ys=np.array([4,3,2,1,0],dtype=float)
for y in ys: wire(ax,y,-0.25,7.0)
for i,y in enumerate(ys):
    ax.text(-0.38,y,rf"$q_{i}$",ha="right",va="center",fontsize=9.5)
ax.add_patch(FancyBboxPatch((-0.15,-0.45),0.7,4.9,boxstyle="round,pad=0.08",
                            facecolor="#AED6F1",edgecolor="#1B4F72",lw=1.6))
ax.text(0.20,2.0,"Angle\nEmbedding",ha="center",va="center",
        fontsize=8.0,fontweight="bold",color="#1B4F72")
for i,y in enumerate(ys):
    gate(ax,1.2,y,rf"$R_Y(x_{i+1})$",COLORS["blue"],width=0.95,fs=7)
for i in range(4):
    cnot(ax,2.35+i*0.28,ys[i],ys[i+1])
# ring closure
cnot(ax,3.55,ys[4],ys[0])
for i,y in enumerate(ys):
    gate(ax,4.55,y,rf"$R_Y^{{-1}}(x_{i+1})$",COLORS["purple"],width=1.20,fs=6.5)
for y in ys:
    ax.add_patch(FancyBboxPatch((6.0,y-0.23),0.55,0.46,boxstyle="round,pad=0.05",
                                facecolor="#C8922A",edgecolor="white"))
    ax.text(6.275,y,"M",ha="center",va="center",color="white",fontweight="bold")
ax.set_xlim(-0.8,7.0); ax.set_ylim(-0.8,5.0); ax.axis("off")
ax.set_title("(a) 5-qubit kernel: AngleEmbedding + CNOT ring + adjoint",fontsize=11.5)

draw_ansatz(axes[0,1], "(b) Ansatz 1: RX + ring CNOT", 1)
draw_ansatz(axes[1,0], "(c) Ansatz 2: Rot + ring CNOT", 2)
draw_ansatz(axes[1,1], "(d) Ansatz 3: double Rot + skip CNOT", 3)
fig.subplots_adjust(top=0.88,wspace=0.10,hspace=0.25)
savefig(fig,"Figure_2")

# ---------------------------------------------------------------------------
# Figure 3: QSVR/QKRR
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1,2,figsize=(13,5.8),sharey=True)
for ax,(label,data) in zip(axes,[("TPS",QK_TPS),("PS",QK_PS)]):
    x=np.arange(4); w=0.34
    b1=ax.bar(x-w/2,data["QSVR"],w,label="QSVR",color=COLORS["orange"])
    b2=ax.bar(x+w/2,data["QKRR"],w,label="QKRR",color=COLORS["blue"])
    for bars in [b1,b2]:
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.008,
                    f"{b.get_height():.4f}",ha="center",va="bottom",fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(TARGETS)
    ax.set_title(f"{label} (500-sample quantum-kernel subset)")
    ax.set_ylabel("Test $R^2$")
    ax.set_ylim(0.65,1.00)
    ax.legend()
    bold_ticks(ax)
fig.suptitle("Quantum kernel regression performance",fontsize=16,fontweight="bold")
fig.subplots_adjust(top=0.84)
savefig(fig,"Figure_3")

# ---------------------------------------------------------------------------
# Figures 4 and 5: QNN/QLSTM boxplots
# ---------------------------------------------------------------------------

qnn_results = load_pickle_if_exists("qnn_results.pkl")
qlstm_results = load_pickle_if_exists("qlstm_results.pkl")

def boxplot_figure(results, model_name, dataset, target_names, filename):
    if results is None:
        raise FileNotFoundError(
            f"{model_name} results are required for the 20-run boxplots. "
            f"Expected {model_name.lower()}_results.pkl in the working directory."
        )
    fig, axes = plt.subplots(1,4,figsize=(17,5.5),sharey=True)
    ansatze=["Ansatz1","Ansatz2","Ansatz3"]
    ansatz_colors=[COLORS["blue"],COLORS["orange"],COLORS["green"]]
    for j,tname in enumerate(target_names):
        vals=[]
        for a in ansatze:
            arr=results.get((dataset,a,tname),{}).get("R2",[])
            vals.append(np.asarray(arr,dtype=float))
        bp=axes[j].boxplot(vals,positions=[1,2,3],widths=0.45,patch_artist=True,
                           showfliers=True,medianprops={"color":"black","lw":2})
        for patch,color in zip(bp["boxes"],ansatz_colors):
            patch.set_facecolor(color); patch.set_alpha(0.70)
        axes[j].set_title(tname.replace(" at TPS","").replace(" at PS",""))
        axes[j].set_xticks([1,2,3]); axes[j].set_xticklabels(ansatze)
        axes[j].grid(axis="y",alpha=0.25)
        axes[j].set_ylim(0.75,1.01)
        if j==0: axes[j].set_ylabel("Test $R^2$")
        bold_ticks(axes[j])
    fig.suptitle(f"{model_name} test $R^2$ — {dataset} (20 independent runs)",
                 fontsize=15,fontweight="bold")
    fig.subplots_adjust(top=0.82,wspace=0.12)
    savefig(fig,filename)

boxplot_figure(qnn_results,"QNN","TPS",
               ["GSA","VSA","UG at TPS","UV at TPS"],"Figure_4_TPS")
boxplot_figure(qnn_results,"QNN","PS",
               ["GSA","VSA","UG at PS","UV at PS"],"Figure_4_PS")
boxplot_figure(qlstm_results,"QLSTM","TPS",
               ["GSA","VSA","UG at TPS","UV at TPS"],"Figure_5_TPS")
boxplot_figure(qlstm_results,"QLSTM","PS",
               ["GSA","VSA","UG at PS","UV at PS"],"Figure_5_PS")

# ---------------------------------------------------------------------------
# Figure 6: stacking
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1,2,figsize=(14,5.5),sharey=True)
for ax,(ds,sub) in zip(axes,STACKING.groupby("Dataset",sort=False)):
    x=np.arange(4); w=0.25
    ax.bar(x-w,sub["QLSTM_R2"],w,label="QLSTM",color=COLORS["orange"])
    ax.bar(x,sub["RF_R2"],w,label="Random Forest",color=COLORS["blue"])
    ax.bar(x+w,sub["Stack_R2"],w,label="QLSTM + RF + Ridge",color=COLORS["green"])
    ax.set_xticks(x); ax.set_xticklabels(sub["Target"])
    ax.set_title(ds)
    ax.set_ylim(0.80,1.01)
    ax.set_ylabel("Test $R^2$")
    ax.legend(fontsize=8)
    bold_ticks(ax)
fig.suptitle("Leakage-controlled QLSTM + Random Forest + Ridge stacking",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.82)
savefig(fig,"Figure_6")

# ---------------------------------------------------------------------------
# Figure 7: native-gate noise sweep
# ---------------------------------------------------------------------------

noise_csv=Path("Noise_Sweep_AllTargets.csv")
if noise_csv.exists():
    noise=pd.read_csv(noise_csv)
    # Normalize common column names from the training notebook.
    if "Test_R2" not in noise.columns and "R2" in noise.columns:
        noise=noise.rename(columns={"R2":"Test_R2"})
    fig,ax=plt.subplots(figsize=(10.5,6.5))
    for (ds,target),sub in noise.groupby(["Dataset","Target"],sort=False):
        sub=sub.sort_values("gamma")
        label=f"{ds}/{target.replace(' at TPS','').replace(' at PS','')}"
        ax.plot(sub["gamma"],sub["Test_R2"],marker="o",lw=1.8,ms=4,label=label)
    ax.set_xlabel("Per-gate depolarizing probability $\\gamma$")
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Native-gate depolarizing-noise sensitivity")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=min(-0.05,noise["Test_R2"].min()-0.02),top=1.01)
    ax.legend(ncol=2,fontsize=8,frameon=True)
    bold_ticks(ax)
    savefig(fig,"Figure_7")
else:
    print("[skip] Figure 7: Noise_Sweep_AllTargets.csv not found.")

# ---------------------------------------------------------------------------
# Figure 8: Gate-Folding ZNE
# ---------------------------------------------------------------------------

fig,ax=plt.subplots(figsize=(12,6.5))
x=np.arange(len(ZNE))
w=0.25
ax.bar(x-w,ZNE["CleanR2"],w,label="Clean",color=COLORS["gray"])
ax.bar(x,ZNE["NoisyR2"],w,label="Noisy",color=COLORS["red"])
ax.bar(x+w,ZNE["ZNER2"],w,label="Prediction-level ZNE",color=COLORS["blue"])
for i,g in enumerate(ZNE["Gain"]):
    ax.text(i+w,ZNE.loc[i,"ZNER2"]+0.008,f"+{g:.4f}",
            ha="center",va="bottom",fontsize=8,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
ax.set_ylabel("Test $R^2$")
ax.set_ylim(0.75,1.01)
ax.set_title("Native-gate Gate-Folding ZNE results")
ax.legend()
bold_ticks(ax)
fig.subplots_adjust(bottom=0.23,top=0.88)
savefig(fig,"Figure_8")

# ---------------------------------------------------------------------------
# Figure 9: common-identity screening
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(1,2,figsize=(15,8),gridspec_kw={"width_ratios":[1,1.25]})
top10=SCREENING.iloc[:10]
x=np.arange(10); w=0.28
axes[0].bar(x-w/2,top10["TPS"],w,label="TPS prediction",color=COLORS["blue"])
axes[0].bar(x+w/2,top10["PS"],w,label="PS prediction",color=COLORS["orange"])
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(r) for r in top10["Rank"]])
axes[0].set_xlabel("Rank")
axes[0].set_ylabel("Predicted usable gravimetric uptake")
axes[0].set_title("Top 10: TPS and PS predictions")
axes[0].legend()

y=np.arange(20)[::-1]
axes[1].barh(y,SCREENING["Mean"],height=0.55,color=COLORS["green"])
axes[1].set_yticks(y)
axes[1].set_yticklabels([f"{r}. {n[:28]}" for r,n in zip(SCREENING["Rank"],SCREENING["MOF"])],fontsize=8)
axes[1].set_xlabel("Mean predicted UG")
axes[1].set_title("Top 20 common-identity screening")
for yi,val in zip(y,SCREENING["Mean"]):
    axes[1].text(val+0.002,yi,f"{val:.4f}",va="center",fontsize=7)
bold_ticks(axes[0]); bold_ticks(axes[1])
fig.suptitle("Common-identity held-out QNN screening of Top-20 MOFs",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(left=0.07,right=0.98,wspace=0.28,top=0.88)
savefig(fig,"Figure_9")

# ---------------------------------------------------------------------------
# Supplementary Figure S1: classical models
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(2,4,figsize=(16,7),sharey=False)
for row,(ds,data) in enumerate([("TPS",CLASSICAL_TPS),("PS",CLASSICAL_PS)]):
    for col,t in enumerate(TARGETS):
        vals=data[t]
        axes[row,col].bar(["SVR","KRR","XGB","RF"],vals,
                           color=[COLORS["blue"],COLORS["green"],COLORS["gold"],COLORS["purple"]])
        axes[row,col].set_title(f"{ds} — {t}")
        axes[row,col].set_ylabel("Test $R^2$")
        axes[row,col].set_ylim(min(vals)-0.01,1.005)
        bold_ticks(axes[row,col])
fig.suptitle("Figure S1 — Classical model comparison",fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.87,hspace=0.35,wspace=0.25)
savefig(fig,"Figure_S1")

# ---------------------------------------------------------------------------
# Supplementary Figure S2: ZNE summary
# ---------------------------------------------------------------------------

fig,axes=plt.subplots(1,2,figsize=(15,5.5))
x=np.arange(len(ZNE))
axes[0].bar(x-0.22,ZNE["CleanR2"],0.22,label="Clean",color=COLORS["gray"])
axes[0].bar(x,ZNE["NoisyR2"],0.22,label="Noisy",color=COLORS["red"])
axes[0].bar(x+0.22,ZNE["ZNER2"],0.22,label="ZNE",color=COLORS["blue"])
axes[0].set_xticks(x); axes[0].set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
axes[0].set_ylabel("Test $R^2$"); axes[0].set_title("(a) Clean, noisy and ZNE")
axes[0].legend(fontsize=8)
axes[1].bar(x,ZNE["Gain"],color=COLORS["blue"])
for i,v in enumerate(ZNE["Gain"]):
    axes[1].text(i,v+0.002,f"+{v:.4f}",ha="center",fontsize=8,fontweight="bold")
axes[1].set_xticks(x); axes[1].set_xticklabels(ZNE["DatasetTarget"],rotation=35,ha="right")
axes[1].set_ylabel("$\\Delta R^2 = R^2_{ZNE}-R^2_{noisy}$")
axes[1].set_title("(b) ZNE improvement")
bold_ticks(axes[0]); bold_ticks(axes[1])
fig.suptitle("Figure S2 — Native-gate noise sensitivity and ZNE",
             fontsize=15,fontweight="bold")
fig.subplots_adjust(top=0.84,bottom=0.24,wspace=0.25)
savefig(fig,"Figure_S2")

print("\nDone. Publication figures are in:", OUTPUT_DIR.resolve())
