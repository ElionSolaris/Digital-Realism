@echo off
title Digital Realism Dataset Generator
echo ===============================
echo   Генерация датасета Цифровой реализм
echo ===============================

REM Проверка Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Python не установлен. Установите Python 3.10+ и повторите запуск.
    pause
    exit /b
)

REM Активация виртуального окружения
if not exist venv (
    echo [ERROR] Виртуальное окружение не найдено. Сначала запустите start.bat для установки.
    pause
    exit /b
)
call venv\Scripts\activate

REM Удаляем старый датасет, если есть
if exist data\dataset.jsonl (
    echo Удаляю старый датасет...
    del data\dataset.jsonl
)

REM Запускаем генерацию нового датасета
python training/prepare_dataset.py

echo ===============================
echo   Датасет сгенерирован!
echo ===============================
pause
