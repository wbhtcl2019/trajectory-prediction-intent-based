#!/bin/bash
# 完整流程：Step 2c → Step 2e Cross-Attention

echo "=============================================="
echo "Full Pipeline: Step 2c → Step 2e Cross-Attention"
echo "=============================================="

# Step 1: 训练 Step 2c (Grid+Intent)
echo ""
echo "[Step 1] Training Step 2c (Grid+Intent Encoder)..."
python step2c_user_level_split.py --level 15 --use_intent

if [ $? -ne 0 ]; then
    echo "❌ Step 2c training failed!"
    exit 1
fi

echo "✓ Step 2c training completed!"

# Step 2: 重命名模型
echo ""
echo "[Step 2] Renaming model file..."
cp best_model_level15_intent.pt best_model_step2c.pt

if [ ! -f best_model_step2c.pt ]; then
    echo "❌ Model file not found!"
    exit 1
fi

echo "✓ Model renamed to best_model_step2c.pt"

# Step 3: 训练 Step 2e Cross-Attention
echo ""
echo "[Step 3] Training Step 2e Cross-Attention..."
python step2e_crossattn.py --pretrained_model best_model_step2c.pt --lr 0.0001 --epochs 15

if [ $? -ne 0 ]; then
    echo "❌ Step 2e training failed!"
    exit 1
fi

echo ""
echo "=============================================="
echo "✓ Full pipeline completed successfully!"
echo "=============================================="
echo ""
echo "Generated files:"
echo "  - best_model_step2c.pt (Step 2c weights)"
echo "  - best_model_step2e_crossattn.pt (Step 2e weights)"
echo "  - results_step2e_crossattn.json (Test results)"
