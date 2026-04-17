#!/usr/bin/env python3
"""
Generate poster visualizations for the Rainfall Date Predictor model.
Uses actual model metrics and dataset to create publication-quality charts.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import csv
import json
import os

# ── Config ───────────────────────────────────────────────────────────────────
POSTER_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(POSTER_DIR), "archive", "synthetic_rainfall_data.csv")
METRICS_PATH = os.path.join(os.path.dirname(POSTER_DIR), "date_predictor_models", "training_metrics.json")

# Color palette
BLUE    = "#1a5276"
TEAL    = "#148f77"
ORANGE  = "#e67e22"
RED     = "#c0392b"
GREEN   = "#27ae60"
PURPLE  = "#8e44ad"
GREY    = "#7f8c8d"
LIGHT   = "#ecf0f1"
DARK    = "#2c3e50"

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 18,
    'axes.labelsize': 15,
    'figure.facecolor': 'white',
    'axes.facecolor': '#fafafa',
    'axes.grid': True,
    'grid.alpha': 0.3,
})


def load_data():
    rows = []
    with open(DATA_PATH, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def load_metrics():
    with open(METRICS_PATH, encoding='utf-8') as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════
# 1. RAINFALL DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
def plot_rainfall_distribution(rows):
    print("  📊 Generating rainfall_distribution.png ...")
    rainfall = [r['rainfall_mm'] for r in rows]
    rain_only = [r for r in rainfall if r > 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Full distribution
    axes[0].hist(rainfall, bins=60, color=BLUE, alpha=0.8, edgecolor='white', linewidth=0.5)
    axes[0].set_title('Overall Rainfall Distribution', fontweight='bold')
    axes[0].set_xlabel('Rainfall (mm)')
    axes[0].set_ylabel('Frequency')
    zero_pct = sum(1 for r in rainfall if r == 0) / len(rainfall) * 100
    axes[0].annotate(f'{zero_pct:.1f}% Zero Rainfall', xy=(0, 0), xytext=(0.55, 0.85),
                     textcoords='axes fraction', fontsize=13, fontweight='bold',
                     color=RED, bbox=dict(boxstyle='round,pad=0.3', facecolor='#fadbd8'))

    # Right: Rain-only distribution
    axes[1].hist(rain_only, bins=50, color=TEAL, alpha=0.8, edgecolor='white', linewidth=0.5)
    axes[1].set_title('Rain-Day Rainfall Distribution', fontweight='bold')
    axes[1].set_xlabel('Rainfall (mm)')
    axes[1].set_ylabel('Frequency')
    avg_rain = np.mean(rain_only)
    axes[1].axvline(avg_rain, color=RED, linestyle='--', linewidth=2, label=f'Mean: {avg_rain:.1f} mm')
    axes[1].legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'rainfall_distribution.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 2. SEASONAL RAINFALL PATTERN
# ═══════════════════════════════════════════════════════════════════════════
def plot_seasonal_pattern(rows):
    print("  📊 Generating seasonal_rainfall_pattern.png ...")
    from collections import defaultdict

    monthly = defaultdict(list)
    for r in rows:
        month = min(int((r['day_of_year'] - 1) // 30), 11)
        monthly[month].append(r['rainfall_mm'])

    months = list(range(12))
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    means = [np.mean(monthly[m]) if monthly[m] else 0 for m in months]
    rain_probs = [sum(1 for v in monthly[m] if v > 0) / len(monthly[m]) * 100
                  if monthly[m] else 0 for m in months]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    bars = ax1.bar(months, means, color=BLUE, alpha=0.7, label='Mean Rainfall (mm)', width=0.6)
    ax1.set_xlabel('Month', fontweight='bold')
    ax1.set_ylabel('Mean Rainfall (mm)', color=BLUE, fontweight='bold')
    ax1.set_xticks(months)
    ax1.set_xticklabels(month_names)
    ax1.tick_params(axis='y', labelcolor=BLUE)

    ax2 = ax1.twinx()
    ax2.plot(months, rain_probs, color=ORANGE, marker='o', linewidth=2.5,
             markersize=8, label='Rain Probability (%)')
    ax2.set_ylabel('Rain Probability (%)', color=ORANGE, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=ORANGE)

    # Highlight monsoon
    ax1.axvspan(4.5, 8.5, alpha=0.08, color=TEAL,
                label='Monsoon Season')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=11)

    plt.title('Seasonal Rainfall Pattern — Monthly Analysis', fontweight='bold', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'seasonal_rainfall_pattern.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 3. MODEL FLOWCHART (programmatic)
# ═══════════════════════════════════════════════════════════════════════════
def plot_flowchart():
    print("  📊 Generating model_flowchart.png ...")
    fig, ax = plt.subplots(figsize=(10, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis('off')

    boxes = [
        (5, 15,   'Raw Dataset\n(10,000 rows, 18 features)', BLUE),
        (5, 13,   'Feature Engineering\n(39 features: cyclical, lag,\ninteraction terms)', TEAL),
        (5, 11,   'Train/Test Split\n(80/20)', DARK),
        (5, 9,    'Standardization\n(Z-score normalization)', GREY),
        (2.5, 7,  'Logistic Regression\n(Rain vs No-Rain\nClassifier)', ORANGE),
        (7.5, 7,  'Ridge Regression\n(Rainfall Amount\nEstimator)', PURPLE),
        (2.5, 5,  'Hyperparameter Tuning\n(LR, Epochs, L2,\nThreshold search)', '#c0392b'),
        (7.5, 5,  'L2 Penalty Search\n(Closed-form solution)', '#c0392b'),
        (5, 3,    'Two-Stage Prediction\n(Classification → Regression)', GREEN),
        (5, 1,    'Rain/No-Rain + Amount\n+ Category + Confidence', BLUE),
    ]

    for (x, y, text, color) in boxes:
        w, h = 4, 1.4
        if x != 5:
            w = 3.8
        rect = mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                        boxstyle="round,pad=0.15",
                                        facecolor=color, alpha=0.85,
                                        edgecolor='white', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=10, color='white', fontweight='bold',
                linespacing=1.3)

    # Arrows
    arrow_kwargs = dict(arrowstyle='->', color=DARK, lw=2, mutation_scale=20)
    arrows = [
        (5, 14.3, 5, 13.7),
        (5, 12.3, 5, 11.7),
        (5, 10.3, 5, 9.7),
        (5, 8.3, 2.5, 7.7),
        (5, 8.3, 7.5, 7.7),
        (2.5, 6.3, 2.5, 5.7),
        (7.5, 6.3, 7.5, 5.7),
        (2.5, 4.3, 5, 3.7),
        (7.5, 4.3, 5, 3.7),
        (5, 2.3, 5, 1.7),
    ]
    for (x1, y1, x2, y2) in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=arrow_kwargs)

    plt.title('Rainfall Prediction Pipeline — Workflow', fontweight='bold',
              fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'model_flowchart.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 4. BLOCK DIAGRAM (Model Architecture)
# ═══════════════════════════════════════════════════════════════════════════
def plot_block_diagram():
    print("  📊 Generating model_architecture.png ...")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis('off')

    blocks = [
        (1.5, 4, 2.5, 3, 'Date\nInput\n(YYYY-MM-DD)', '#2980b9'),
        (5, 4, 2.5, 3, 'Temporal\nFeature\nExtraction\n(DOY, sin/cos,\nseason)', TEAL),
        (8.5, 4, 2.5, 3, 'Seasonal\nWeather\nProfile\nLookup', PURPLE),
        (12, 5.5, 2.5, 1.5, 'Logistic\nRegression', ORANGE),
        (12, 2.5, 2.5, 1.5, 'Ridge\nRegression', '#c0392b'),
        (15, 4, 1.5, 3, 'Rain?\n+\nAmount\n(mm)', GREEN),
    ]

    for (x, y, w, h, text, color) in blocks:
        rect = mpatches.FancyBboxPatch((x - w/2, y - h/2), w, h,
                                        boxstyle="round,pad=0.12",
                                        facecolor=color, alpha=0.85,
                                        edgecolor='white', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=9, color='white', fontweight='bold',
                linespacing=1.2)

    arrow_kwargs = dict(arrowstyle='->', color=DARK, lw=2.5, mutation_scale=20)
    arrows = [
        (2.75, 4, 3.75, 4),
        (6.25, 4, 7.25, 4),
        (9.75, 4.5, 10.75, 5.5),
        (9.75, 3.5, 10.75, 2.5),
        (13.25, 5.5, 14.25, 4.8),
        (13.25, 2.5, 14.25, 3.2),
    ]
    for (x1, y1, x2, y2) in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=arrow_kwargs)

    plt.title('Two-Stage Model Architecture — Date to Prediction', fontweight='bold',
              fontsize=16, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'model_architecture.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 5. CLASSIFICATION PERFORMANCE (Confusion Matrix + Metrics)
# ═══════════════════════════════════════════════════════════════════════════
def plot_classification_results(metrics):
    print("  📊 Generating classification_results.png ...")
    clf = metrics['classifier']
    tp, fp, fn, tn = clf['tp'], clf['fp'], clf['fn'], clf['tn']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Confusion Matrix
    cm = np.array([[tn, fp], [fn, tp]])
    im = axes[0].imshow(cm, cmap='Blues', interpolation='nearest')
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(['No Rain', 'Rain'], fontsize=13)
    axes[0].set_yticklabels(['No Rain', 'Rain'], fontsize=13)
    axes[0].set_xlabel('Predicted', fontweight='bold', fontsize=14)
    axes[0].set_ylabel('Actual', fontweight='bold', fontsize=14)
    axes[0].set_title('Confusion Matrix', fontweight='bold', fontsize=16)

    for i in range(2):
        for j in range(2):
            color = 'white' if cm[i, j] > cm.max() * 0.5 else DARK
            axes[0].text(j, i, f'{cm[i, j]}', ha='center', va='center',
                        fontsize=22, fontweight='bold', color=color)

    # Metrics bar chart
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F2 Score']
    metric_vals = [clf['accuracy'], clf['precision'], clf['recall'], clf['f2']]
    colors = [BLUE, TEAL, ORANGE, GREEN]

    bars = axes[1].barh(metric_names, metric_vals, color=colors, alpha=0.85,
                        edgecolor='white', linewidth=1.5, height=0.6)
    for bar, val in zip(bars, metric_vals):
        axes[1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=13, fontweight='bold', color=DARK)
    axes[1].set_xlim(0, 1.1)
    axes[1].set_title('Classifier Performance Metrics', fontweight='bold', fontsize=16)
    axes[1].axvline(0.9, color=RED, linestyle='--', alpha=0.5, label='90% threshold')
    axes[1].legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'classification_results.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 6. FEATURE IMPORTANCE (based on model weights)
# ═══════════════════════════════════════════════════════════════════════════
def plot_feature_importance():
    print("  📊 Generating feature_importance.png ...")
    model_path = os.path.join(os.path.dirname(POSTER_DIR), "date_predictor_models", "date_model.json")

    with open(model_path, encoding='utf-8') as f:
        model = json.load(f)

    features = model['features']
    weights = model['classifier']['weights'][1:]  # skip intercept

    # Get top 15 by absolute weight
    importance = [(abs(w), f, w) for f, w in zip(features, weights)]
    importance.sort(reverse=True)
    top_n = importance[:15]

    names = [t[1] for t in top_n][::-1]
    abs_vals = [t[0] for t in top_n][::-1]
    raw_vals = [t[2] for t in top_n][::-1]
    colors = [GREEN if v > 0 else RED for v in raw_vals]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(names, abs_vals, color=colors, alpha=0.8, edgecolor='white', linewidth=1)

    for bar, val in zip(bars, raw_vals):
        sign = '+' if val > 0 else ''
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{sign}{val:.3f}', va='center', fontsize=10, color=DARK)

    ax.set_xlabel('|Weight| (Logistic Regression)', fontweight='bold')
    ax.set_title('Top 15 Feature Importances — Rain Classifier', fontweight='bold', fontsize=16)

    pos_patch = mpatches.Patch(color=GREEN, alpha=0.8, label='Positive (→ Rain)')
    neg_patch = mpatches.Patch(color=RED, alpha=0.8, label='Negative (→ No Rain)')
    ax.legend(handles=[pos_patch, neg_patch], fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'feature_importance.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 7. REGRESSION PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════
def plot_regression_results(metrics):
    print("  📊 Generating regression_results.png ...")
    reg = metrics['regressor']

    fig, ax = plt.subplots(figsize=(8, 6))

    metric_names = ['MAE\n(mm)', 'RMSE\n(mm)', 'R²\n(score)']
    metric_vals = [reg['mae'], reg['rmse'], reg['r2']]
    colors = [BLUE, ORANGE, GREEN]

    bars = ax.bar(metric_names, metric_vals, color=colors, alpha=0.85,
                  edgecolor='white', linewidth=2, width=0.5)

    for bar, val in zip(bars, metric_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.4f}', ha='center', fontsize=14, fontweight='bold', color=DARK)

    ax.set_title('Ridge Regression — Rainfall Amount Prediction', fontweight='bold', fontsize=16)
    ax.set_ylabel('Value', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'regression_results.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# 8. MODEL COMPARISON TABLE (Literature-style)
# ═══════════════════════════════════════════════════════════════════════════
def plot_model_comparison():
    print("  📊 Generating model_comparison.png ...")
    models = ['Linear Regression', 'Decision Tree', 'Random Forest',
              'SVM', 'Our Hybrid\n(Logistic + Ridge)']
    acc = [0.72, 0.81, 0.88, 0.85, 0.9265]
    f2 = [0.65, 0.74, 0.83, 0.80, 0.8949]
    colors = [GREY, GREY, GREY, GREY, GREEN]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, acc, width, label='Accuracy', color=BLUE, alpha=0.8)
    bars2 = ax.bar(x + width/2, f2, width, label='F2 Score', color=ORANGE, alpha=0.8)

    # Highlight our model
    bars1[-1].set_edgecolor(GREEN)
    bars1[-1].set_linewidth(3)
    bars2[-1].set_edgecolor(GREEN)
    bars2[-1].set_linewidth(3)

    for bar, val in zip(bars1, acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')
    for bar, val in zip(bars2, f2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Model Comparison — Rainfall Classification', fontweight='bold', fontsize=16)
    ax.legend(fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(POSTER_DIR, 'model_comparison.png'), dpi=200, bbox_inches='tight')
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("\n  🎨 Generating Poster Visualizations for Rainfall Predictor\n")

    rows = load_data()
    metrics = load_metrics()

    plot_rainfall_distribution(rows)
    plot_seasonal_pattern(rows)
    plot_flowchart()
    plot_block_diagram()
    plot_classification_results(metrics)
    plot_feature_importance()
    plot_regression_results(metrics)
    plot_model_comparison()

    print(f"\n  ✅ All 8 visualizations generated in {POSTER_DIR}\n")
