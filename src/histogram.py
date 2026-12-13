from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

df = pd.read_csv("data/darwin.csv")
healthy = df[df["class"] == "H"]
patient = df[df["class"] == "P"]

# Get the 18 base feature names from Task 1 (excluding Tasks 11 and 21)
base_features = [c[:-1] for c in df.columns if c.endswith("1") and not c[-2].isdigit()]

Path("results").mkdir(exist_ok=True)
with PdfPages("results/all_histograms.pdf") as pdf:
    for task in range(1, 26):
        fig, axes = plt.subplots(6, 3, figsize=(12, 16))
        for ax, feat in zip(axes.flat, base_features):
            col = f"{feat}{task}"
            ax.hist(healthy[col], bins=15, alpha=0.6, label="H", color="#4C78A8")
            ax.hist(patient[col], bins=15, alpha=0.6, label="P", color="#E45756")
            ax.set_title(col, fontsize=9)
        axes[0, 0].legend()
        fig.suptitle(f"Task {task} — All 18 Features", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print("Saved 25 pages (all 450 histograms) to results/all_histograms.pdf")