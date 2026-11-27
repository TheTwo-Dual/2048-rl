@echo off
chcp 65001 >nul
title 2048 AI - C++ 多核训练中 (请勿关闭此窗口)
echo 正在启动 C++ OpenMP 极速训练引擎...
echo 模型会自动保存在 models 文件夹中。
echo.
.venv\Scripts\python.exe train_cpp.py
pause