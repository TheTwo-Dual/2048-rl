@echo off
chcp 65001 >nul
title 2048 AI - 自动游玩
echo 正在加载模型并启动游戏...
.venv\Scripts\python.exe play_visual.py
pause