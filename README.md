# MLOps
HSE MLOps course homeworks

## Описание проекта

Проект посвящён прогнозированию стоимости аренды недвижимости Airbnb в Лондоне.

- `01_read_data.ipynb` — загрузка CSV из S3.
  Если S3 недоступен, можно передать путь к локальной копии файла.
- `01_training.ipynb` — базовый EDA, обучение и сравнение моделей.
- `02_pipeline.ipynb` — создание Pipeline обучения и сохранение
  обученной модели в `model.pkl`.
- `train.py` — автоматизированное обучение и оценка модели.
- `app.py` — FastAPI-приложение для получения предсказаний.
- `airbnb_common.py` — общие параметры обучения и инференса.
- `custom_transformers.py` — кастомные трансформеры Pipeline.
- `03_mlflow.ipynb` - ноутбук с примером MLFlow
- папка `tests\` сожержит файлы с тестами

## Установка

Для локальной работы с проектом:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Для запуска в контейнерах необходимы Docker и Docker Compose.

## Источник данных

Основной источник: `s3://<bucket>/<key>`.

Для работы с ноутбуками необходимо добавить файл `secretkeys.py` с ключами доступа к S3.

Для запуска обучения через Docker необходимо создать файл `.env` на основе `.env.example`:

```bash
cp .env.example .env
```

В файле `.env` необходимо указать параметры подключения к S3 и действующие ключи доступа.

Файлы с ключами не включаются в Git и Docker-образы.

## Обучение и инференс в Docker

В проекте реализованы два сервиса:

- `train` — загружает данные из S3, выполняет предобработку, подбор гиперпараметров, обучение и оценку модели.
- `api` — загружает готовый Pipeline и предоставляет HTTP API для получения предсказаний без повторного обучения.

Для каждого сервиса используется отдельный Dockerfile:

- `Dockerfile` — образ для обучения;
- `Dockerfile.api` — образ для инференса.

Оба сервиса используют общий именованный Docker volume `model_artifacts`, подключённый к директории `/artifacts`.

В volume сохраняются:

- `model.pkl` — обученный Pipeline;
- `X_test.csv` — исходные признаки тестовой выборки;
- `y_test.csv` — целевые значения тестовой выборки.

## Запуск

Ноутбуки можно запускать в VS Code или Google Colab при соответствующей настройке окружения.

Для запуска обучения и API из корневой директории проекта:

```bash
docker compose up --build
```

Сервис `api` запускается только после успешного завершения `train` благодаря условию `service_completed_successfully`.

При старте API модель загружается в память через `lifespan`.
Повторное обучение внутри API не выполняется.

Для запуска тестов нужно выполнить команду в директории проекта

```bash
pip install -r requirements.txt
pytest
```

## Проверка работы сервисов

```bash
docker compose ps -a
```

Ожидаемые статусы:

- `train` — Exited (0);
- `api` — Up (healthy).


## API

Доступные endpoints:

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/health` | Проверка доступности API и загрузки модели |
| GET | `/model` | Информация о модели |
| POST | `/predict` | Предсказание стоимости одного объекта |
| POST | `/predict-batch` | Предсказание стоимости нескольких объектов |

Для валидации входных и выходных данных используются
Pydantic-схемы.

### Проверка API

Проверка доступности сервиса:

```bash
curl http://localhost:8000/health
```

Получение информации о модели:

```bash
curl http://localhost:8000/model
```

Одиночный прогноз:

```bash
curl http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```

Пакетный прогноз:

```bash
curl http://localhost:8000/predict-batch \
  -H "Content-Type: application/json" \
  --data-binary @batch.json
```

Примеры входных данных находятся в файлах `request.json` и `batch.json`.

## Повторное обучение

Для повторного обучения модели необходимо остановить систему и запустить её заново:

```bash
docker compose down
docker compose up -d --build
```

При повторном обучении артефакты в volume перезаписываются.
API загружает обновлённую модель после завершения обучения.

## Запуск API без повторного обучения

Если в volume уже находится обученная модель, можно запустить
только сервис API:

```bash
docker compose up -d --no-deps api
```

## Остановка

```bash
docker compose down
```

Контейнеры удаляются, но именованный volume с моделью и Docker-образы сохраняются.

Для удаления контейнеров вместе с volume:

```bash
docker compose down --volumes
```

## GitHub Actions 

В проекте настроена автоматическая проверка тестов с использованием GitHub Actions.
Workflow запускается:
- при push в основную ветку main;
- при создании и обновлении pull request;
- вручную через вкладку Actions.