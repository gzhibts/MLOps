# MLOps
HSE MLOps course homeworks

Ноутбук `analysis.ipynb` загружает CSV из S3. Если S3 недоступен, можно передать путь к локальной копии файла.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Источник данных

Основной источник: `s3://<bucket>/<key>`.

## Запуск

VS Code (как альтернатива можно воспользоваться Google Colab)
