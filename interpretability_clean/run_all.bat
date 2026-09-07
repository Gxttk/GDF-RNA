@echo off
REM GDF-RNA Clean 可解释性分析 - Windows 版
REM 用法: 双击运行，或在 cmd/PowerShell 中执行 run_all.bat

cd /d "%~dp0"
cd ..

echo ========================================
echo   GDF-RNA Clean Interpretability
echo ========================================

echo.
echo [1/5] Gradient Contribution (Fig 4)...
python interpretability_clean/01_gradient_contribution.py
if errorlevel 1 goto error

echo.
echo [2/5] DeepLIFT Attribution (Fig 5/S2/S3)...
python interpretability_clean/02_deeplift_attribution.py
if errorlevel 1 goto error

echo.
echo [3/5] ISM Mutagenesis (Fig 5)...
python interpretability_clean/03_ism_mutagenesis.py
if errorlevel 1 goto error

echo.
echo [4/5] 5-Fold ROC Curves (Fig S1)...
python interpretability_clean/04_5fold_roc_curves.py
if errorlevel 1 goto error

echo.
echo [5/5] Perturbation Robustness (Fig S6)...
python interpretability_clean/05_perturbation_robustness.py
if errorlevel 1 goto error

echo.
echo ========================================
echo   All done! Output in interpretability_output/
echo ========================================
pause
exit /b 0

:error
echo.
echo ========================================
echo   ERROR! Script stopped.
echo ========================================
pause
exit /b 1
