import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    metrics = [
        ("json", "Valid JSON"),
        ("tool", "Tool choice"),
        ("arguments", "Arguments\n(requests for a call)"),
        ("execution", "Result\n(requests for a call)"),
        ("false_call", "Unwanted call\n(no-call requests)"),
    ]
    fig, ax = plt.subplots(figsize=(9.1, 4.2), layout="constrained")
    for offset, method, label, color in [
        (-0.24, "default", "Default prompt", "#65737c"),
        (0, "prompt", "Detailed prompt", "#ac742f"),
        (0.24, "lora", "Detailed prompt + LoRA", "#148392"),
    ]:
        scores = report["methods"][method]
        values = [100 * scores[key][0] / scores[key][1] for key, _ in metrics]
        ax.bar([i + offset for i in range(len(metrics))], values, width=0.22, label=label, color=color)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Share of relevant cases (%)")
    ax.set_xticks(range(len(metrics)), [name for _, name in metrics])
    ax.set_title("Inventory tool calls on held-out schemas", loc="left")
    ax.legend(ncols=3, loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
