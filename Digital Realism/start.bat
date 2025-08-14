@echo off
title NietzscheAI — Обучение и запуск
chcp 65001 >nul

REM === Определяем директорию проекта ===
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"

REM === Активируем или создаем виртуальное окружение ===
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo [OK] Виртуальное окружение активировано.
) else (
    echo [INFO] Виртуальное окружение не найдено — создаю...
    python -m venv venv
    call venv\Scripts\activate.bat
)

REM === Устанавливаем зависимости ===
if exist "requirements.txt" (
    echo [INFO] Устанавливаю зависимости...
    pip install --upgrade pip
    pip install -r requirements.txt
) else (
    echo [WARN] Файл requirements.txt не найден — пропускаю установку зависимостей.
)

REM === Запускаем обучение ===
echo [INFO] Запуск обучения модели...
python training\train.py
if errorlevel 1 (
    echo [ERROR] Ошибка при обучении. Проверьте логи выше.
    pause
    exit /b
)

REM === Запуск Streamlit приложения ===
echo [INFO] Запуск чата...
streamlit run app\main.py

pause
