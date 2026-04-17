#!/bin/bash
# Setup script: Copy new images to poster dir and delete old ones

POSTER_DIR="/home/pradeep/AIML/YESWANTH S POSTER CODE "
IMG_DIR="/home/pradeep/.gemini/antigravity/brain/63dcf29d-761f-44f7-b39a-3b96c4f298f6"

echo "=== Deleting old poster images ==="
rm -f "$POSTER_DIR/BLOCK.png"
rm -f "$POSTER_DIR/ENERGY.png"
rm -f "$POSTER_DIR/FLOWCHART.png"
rm -f "$POSTER_DIR/RESULT.jpeg"
rm -f "$POSTER_DIR/energy_risk_score_ranking.png"
rm -f "$POSTER_DIR/household_anomaly_comparison.png"
rm -f "$POSTER_DIR/reconstruction_error_distribution.png"
rm -f "$POSTER_DIR/shap_feature_importance.png"
echo "  Old images deleted."

echo ""
echo "=== Copying new poster images ==="
cp "$IMG_DIR/rainfall_distribution_1776438355928.png"   "$POSTER_DIR/rainfall_distribution.png"
cp "$IMG_DIR/seasonal_rainfall_1776438373472.png"       "$POSTER_DIR/seasonal_rainfall_pattern.png"
cp "$IMG_DIR/model_flowchart_1776438387796.png"         "$POSTER_DIR/model_flowchart.png"
cp "$IMG_DIR/model_architecture_1776438429968.png"      "$POSTER_DIR/model_architecture.png"
cp "$IMG_DIR/classification_results_1776438449734.png"  "$POSTER_DIR/classification_results.png"
cp "$IMG_DIR/feature_importance_1776438465925.png"       "$POSTER_DIR/feature_importance.png"
cp "$IMG_DIR/regression_results_1776438517701.png"      "$POSTER_DIR/regression_results.png"
cp "$IMG_DIR/model_comparison_1776438531732.png"        "$POSTER_DIR/model_comparison.png"
echo "  New images copied."

echo ""
echo "=== Files now in poster directory ==="
ls -la "$POSTER_DIR"

echo ""
echo "=== DONE! ==="
