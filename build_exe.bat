@echo off
chcp 65001 >nul
title 打包 2048 AI
setlocal

if not exist models mkdir models

.venv\Scripts\python.exe -m pip install pyinstaller -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe setup.py build_ext --inplace
if errorlevel 1 goto :error

.venv\Scripts\pyinstaller.exe --noconfirm --onedir --windowed ^
  --name "2048AI" ^
  --add-data "models;models" ^
  --hidden-import=pygame ^
  --hidden-import=numpy ^
  --hidden-import=numba ^
  main.py
if errorlevel 1 goto :error

echo 打包完成！
pause
exit /b 0

:error
echo 打包失败，请检查上面的错误信息。
pause
exit /b 1
