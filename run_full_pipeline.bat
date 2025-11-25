@echo off
REM 完整流程：Step 2c → Step 2e Cross-Attention (Windows 版本)

echo ==============================================
echo Full Pipeline: Step 2c → Step 2e Cross-Attention
echo ==============================================

REM Step 1: 训练 Step 2c (Grid+Intent)
echo.
echo [Step 1] Training Step 2c (Grid+Intent Encoder)...
python step2c_user_level_split.py --level 15 --use_intent

if %errorlevel% neq 0 (
    echo ❌ Step 2c training failed!
    exit /b 1
)

echo ✓ Step 2c training completed!

REM Step 2: 重命名模型
echo.
echo [Step 2] Renaming model file...
copy best_model_level15_intent.pt best_model_step2c.pt

if not exist best_model_step2c.pt (
    echo ❌ Model file not found!
    exit /b 1
)

echo ✓ Model renamed to best_model_step2c.pt

REM Step 3: 训练 Step 2e Cross-Attention
echo.
echo [Step 3] Training Step 2e Cross-Attention...
python step2e_crossattn.py --pretrained_model best_model_step2c.pt --lr 0.0001 --epochs 15

if %errorlevel% neq 0 (
    echo ❌ Step 2e training failed!
    exit /b 1
)

echo.
echo ==============================================
echo ✓ Full pipeline completed successfully!
echo ==============================================
echo.
echo Generated files:
echo   - best_model_step2c.pt (Step 2c weights)
echo   - best_model_step2e_crossattn.pt (Step 2e weights)
echo   - results_step2e_crossattn.json (Test results)

pause
