import json
import matplotlib.pyplot as plt
from pathlib import Path

runs = [
    'det_exp01_resnet50_ssd_smoothl1',
    'det_exp02_resnet50_ssd_ciou_adamw',
    'det_exp03_resnet50_ciou_sgd_ablation',
    'det_exp04_resnet50_smoothl1_adamw_ablation',
    'det_exp05_mobilenetv2_ciou_adamw',
    'det_exp06_resnet50_diou_adamw_ablation',
    'det_exp07_resnet50_siou_adamw_ablation',
]

for run in runs:
    json_path = Path(f'experiments/results/{run}/metrics_val.json')
    if not json_path.exists():
        print(f'Skipping {run} — not found')
        continue

    with open(json_path) as f:
        data = json.load(f)

    classes = list(data['tier2']['per_class_ap'].keys())
    values  = list(data['tier2']['per_class_ap'].values())

    max_val = max(values)
    colors  = []
    for v in values:
        if v == max_val:
            colors.append('#58A6FF')
        elif v >= 0.10:
            colors.append('#3FB950')
        elif v >= 0.05:
            colors.append('#E6812A')
        else:
            colors.append('#F85149')

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('#0D1117')
    ax.set_facecolor('#161B22')

    bars = ax.barh(classes, values, color=colors,
                   edgecolor='#30363D', height=0.6)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}',
            va='center', fontsize=9,
            color='#E6EDF3', fontweight='bold'
        )

    ax.set_xlabel('Average Precision (AP)', color='#8B949E', fontsize=10)
    ax.set_title(
        f'Per-Class AP — {run}\n'
        f'mAP={data["tier1"]["map"]:.4f}  '
        f'mAP50={data["tier1"]["map50"]:.4f}  '
        f'mAP75={data["tier1"]["map75"]:.4f}',
        color='#E6EDF3', fontsize=10, fontweight='bold', pad=10
    )

    ax.tick_params(colors='#8B949E', labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#30363D')

    ax.set_xlim(0, max(values) + 0.06)
    ax.xaxis.label.set_color('#8B949E')

    from matplotlib.patches import Patch
    legend = [
        Patch(color='#58A6FF', label='Best class'),
        Patch(color='#3FB950', label='AP >= 0.10'),
        Patch(color='#E6812A', label='AP >= 0.05'),
        Patch(color='#F85149', label='AP < 0.05'),
    ]
    ax.legend(handles=legend, loc='lower right', fontsize=8,
              facecolor='#161B22', labelcolor='#E6EDF3',
              edgecolor='#30363D')

    plt.tight_layout()
    out = Path(f'experiments/results/{run}/per_class_ap.png')
    plt.savefig(out, dpi=120, facecolor='#0D1117', bbox_inches='tight')
    plt.close()
    print(f'Saved -> {out}')

print('\nDone. All per-class AP charts saved.')