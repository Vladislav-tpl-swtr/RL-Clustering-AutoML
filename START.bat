@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set "PY=.venv\Scripts\python.exe"
if exist ".venv\ready-v1" if exist "%PY%" goto menu
py -3.11 -m venv .venv
if errorlevel 1 goto missing
"%PY%" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
"%PY%" -c "import torch, sklearn, optuna, plotly, pandas"
if errorlevel 1 goto fail
echo OK > ".venv\ready-v1"
:menu
echo.
echo RL-Clustering-AutoML
echo 1. Быстрая проверка Moons + DBSCAN
echo 2. Пилотная серия
echo 3. Основная серия или её продолжение
echo 4. Полный перебор на синтетических данных
echo 5. Расширенный эксперимент DBSCAN
echo 6. Обновить основной отчёт
echo 7. UCI HAR — пилот двух сеток
echo 8. UCI HAR — основная серия двух сеток
echo 9. Перенос опыта для DBSCAN
echo 0. Выход
choice /c 1234567890 /n /m "Выберите пункт "
if errorlevel 10 exit /b
if errorlevel 9 goto transfer
if errorlevel 8 goto harfull
if errorlevel 7 goto harpilot
if errorlevel 6 goto report
if errorlevel 5 set "MODE=extended"
if errorlevel 4 if not errorlevel 5 set "MODE=exhaustive"
if errorlevel 3 if not errorlevel 4 set "MODE=full"
if errorlevel 2 if not errorlevel 3 set "MODE=pilot"
if errorlevel 1 if not errorlevel 2 set "MODE=debug"
goto profile
:transfer
set "MODE=transfer"
goto profile
:harfull
set "MODE=har"
goto profile
:harpilot
set "MODE=har_pilot"
:profile
set "N=2"
if "%MODE%"=="debug" goto run
choice /c 24 /n /m "Профиль на всю серию. 2 — экономичный, 4 — производительный "
if errorlevel 2 set "N=4"
:run
"%PY%" main.py --mode %MODE% --workers %N%
if errorlevel 1 goto fail
goto menu
:report
"%PY%" main.py --mode full --report
if errorlevel 1 goto fail
goto menu
:missing
echo Установите Python 3.11 x64 с Python Launcher и повторите запуск.
:fail
echo Ошибка. Сохраните текст выше для диагностики.
pause
exit /b 1
