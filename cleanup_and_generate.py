#!/usr/bin/env python3
"""Delete old poster images and generate new ones."""
import os
import sys

POSTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'YESWANTH S POSTER CODE ')

# Files to delete
OLD_FILES = [
    'BLOCK.png', 'ENERGY.png', 'FLOWCHART.png', 'RESULT.jpeg',
    'energy_risk_score_ranking.png', 'household_anomaly_comparison.png',
    'reconstruction_error_distribution.png', 'shap_feature_importance.png',
]

print("=== Deleting old poster images ===")
for f in OLD_FILES:
    path = os.path.join(POSTER_DIR, f)
    if os.path.exists(path):
        os.remove(path)
        print(f"  Deleted: {f}")
    else:
        print(f"  Not found (skip): {f}")

print("\n=== Remaining files in poster dir ===")
for f in sorted(os.listdir(POSTER_DIR)):
    print(f"  {f}")

print("\nDone with cleanup!")
