@echo off
chcp 65001 >nul
title 打包 2048 AI
.venv\Scripts\python.exe -m pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\pyinstaller.exe --noconfirm --onedir --windowed ^
  --name "2048AI" ^
  --add-binary "core.cp312-win_amd64.pyd;." ^
  --add-binary "C:\Windows\System32\vcomp140.dll;." ^
  --add-data "models;models" ^
  --hidden-import=pygame ^
  --hidden-import=numpy ^
  main.py
echo 打包完成！
pause