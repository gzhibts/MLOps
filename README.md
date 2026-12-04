# MLOps
HSE MLOps course homeworks

Ноутбук `01_read_data.ipynb` загружает CSV из S3. Если S3 недоступен, можно передать путь к локальной копии файла.
Ноутбук `01_training.ipynb` содержит код с базовым EDA и обучением модели
Ноуткук `02_pipeline.ipynb` содержит код создания пайплайна обучения и сохранения model.pkl - файла обученной модели

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Источник данных

Основной источник: `s3://<bucket>/<key>`.
Для получения данных в проект необходимо добавить файл с ключами secretkeys.py

## Запуск

VS Code (как альтернатива можно воспользоваться Google Colab)
