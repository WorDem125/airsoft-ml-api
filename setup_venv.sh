#!/bin/bash
# Настройка виртуального окружения для обучения и разработки на Mac M1.
# Запустить один раз: bash setup_venv.sh

set -e

VENV_DIR=".venv"

echo "Создание виртуального окружения..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

echo "Обновление pip..."
pip install --upgrade pip

echo "Установка зависимостей для обучения (torch с MPS для M1)..."
pip install -r requirements-train.txt

echo ""
echo "Готово! Активация: source .venv/bin/activate"
echo ""
echo "Следующие шаги:"
echo "  1. Сгенерировать API ключ:  python scripts/generate_api_key.py"
echo "  2. Создать .env:            cp .env.example .env  (вставить ключ)"
echo "  3. Обучить модель фото:     python -m training.train_image"
echo "  4. Обучить текстовую:       python -m training.train_text"
echo "  5. Запустить API локально:  uvicorn src.api.main:app --reload"
echo "  6. Собрать Docker образ:    docker compose build"
echo "  7. Запустить Docker:        docker compose up"
