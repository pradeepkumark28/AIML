#!/usr/bin/env python3
"""
Setup Poster: Copy generated images and delete old ones.
Run this directly: python3 /home/pradeep/AIML/setup_poster.py
"""
import os
import shutil

POSTER_DIR = "/home/pradeep/AIML/YESWANTH S POSTER CODE "
IMG_DIR = "/home/pradeep/.gemini/antigravity/brain/63dcf29d-761f-44f7-b39a-3b96c4f298f6"

# Old images to delete
OLD_FILES = [
    "BLOCK.png", "ENERGY.png", "FLOWCHART.png", "RESULT.jpeg",
    "energy_risk_score_ranking.png", "household_anomaly_comparison.png",
    "reconstruction_error_distribution.png", "shap_feature_importance.png",
]

# New images to copy (source_filename -> destination_filename)
NEW_IMAGES = {
    "rainfall_distribution_1776438355928.png":   "rainfall_distribution.png",
    "seasonal_rainfall_1776438373472.png":        "seasonal_rainfall_pattern.png",
    "model_flowchart_1776438387796.png":          "model_flowchart.png",
    "model_architecture_1776438429968.png":       "model_architecture.png",
    "classification_results_1776438449734.png":   "classification_results.png",
    "feature_importance_1776438465925.png":       "feature_importance.png",
    "regression_results_1776438517701.png":       "regression_results.png",
    "model_comparison_1776438531732.png":         "model_comparison.png",
}

print("=" * 50)
print("  POSTER IMAGE SETUP")
print("=" * 50)

# Step 1: Delete old images
print("\n--- Deleting old images ---")
for f in OLD_FILES:
    path = os.path.join(POSTER_DIR, f)
    if os.path.exists(path):
        os.remove(path)
        print(f"  ✅ Deleted: {f}")
    else:
        print(f"  ⏭  Not found (skip): {f}")

# Step 2: Copy new images
print("\n--- Copying new images ---")
for src_name, dst_name in NEW_IMAGES.items():
    src = os.path.join(IMG_DIR, src_name)
    dst = os.path.join(POSTER_DIR, dst_name)
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"  ✅ Copied: {dst_name}")
    else:
        print(f"  ❌ Source not found: {src_name}")

# Step 3: List remaining files
print("\n--- Files in poster directory ---")
for f in sorted(os.listdir(POSTER_DIR)):
    size = os.path.getsize(os.path.join(POSTER_DIR, f))
    print(f"  📄 {f:50s} ({size:>10,} bytes)")

print("\n" + "=" * 50)
print("  DONE! Poster is ready.")
print("=" * 50)
