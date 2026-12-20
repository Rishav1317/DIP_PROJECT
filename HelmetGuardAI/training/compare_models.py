import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="HelmetGuardAI/results/eval_summary.json")
    parser.add_argument("--report-md", type=str, default="HelmetGuardAI/reports/model_comparison.md")
    parser.add_argument("--chart", type=str, default="HelmetGuardAI/results/model_comparison.png")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    lines = [
        "# HelmetGuard AI — Measured Benchmark & Lighting Ablation Report\n",
        "| Experiment | Condition | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Size (MB) | Latency (ms) | FPS | Peak VRAM (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    labels = []
    map50_vals = []
    fps_vals = []

    for exp_name, cond_dict in data.items():
        for cond, m in cond_dict.items():
            lines.append(
                f"| {exp_name} | {cond} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
                f"{m['mAP50']:.4f} | {m['mAP50_95']:.4f} | {m['model_size_mb']} | {m['latency_ms']} | {m['fps']} | {m['peak_vram_mb']} |"
            )
            if cond == "daylight":
                labels.append(exp_name)
                map50_vals.append(m["mAP50"] * 100)
                fps_vals.append(m["fps"])

    md_path = Path(args.report_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Markdown table to: {md_path}")

    if labels:
        x = np.arange(len(labels))
        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.bar(x - 0.18, map50_vals, width=0.35, label="mAP@50 (%)", color="#2563eb")
        ax1.set_ylabel("mAP@50 (%)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=20, ha="right")
        ax1.set_ylim(0, 105)

        ax2 = ax1.twinx()
        ax2.bar(x + 0.18, fps_vals, width=0.35, label="FPS", color="#10b981")
        ax2.set_ylabel("FPS")

        fig.suptitle("HelmetGuard AI — Model Accuracy (mAP@50) vs Speed (FPS)")
        fig.tight_layout()
        chart_path = Path(args.chart)
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(chart_path, dpi=200)
        print(f"Saved comparison chart to: {chart_path}")

if __name__ == "__main__":
    main()
