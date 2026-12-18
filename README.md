# RecSys HW2

Домашнее задание 2 по рекомендательным системам: i2i-кандидаты, фильтр релевантности, модель аттрактивности и персональное ранжирование.

Автор: **Feodor Frontov**

## Запуск локально

Данные не входят в репозиторий. Укажите путь к архиву и запустите ноутбук из каталога `hw2`:

```bash
cd hw2
export ZEN_ARCHIVE=/Users/f.frontov/Downloads/zen_dataset.tar.gz
export ZEN_MAX_USERS=1000
export ZEN_I2I_K=30
jupyter notebook experiments.ipynb
```

Для быстрой проверки без Jupyter:

```bash
PYTHONPATH=. python -m models.cli_smoke "$ZEN_ARCHIVE" --users 20 --neighbors 10
```

`ZEN_MAX_USERS` задаёт воспроизводимую подвыборку по исходному порядку пользователей. Конфигурация 1000 пользователей и 30 соседей занимает около 10 минут на текущем компьютере.

## Состав решения

- `hw2/experiments.ipynb` — последовательный эксперимент с EDA, протоколом разбиения, i2i через TF-IDF KNN, фильтром релевантности, аттрактивностью и итоговыми метриками;
- `hw2/models/data.py` — потоковое чтение `tar.gz`, `user_ratings.gz`, `item_meta.gz` и `item_counts.csv`;
- `hw2/models/recommender.py` — генерация i2i, модели релевантности и аттрактивности, baseline и метрики;
- `hw2/DATA.md` — описание источника, формата и правил воспроизводимой выборки.

Датасет, кеши и веса моделей исключены из Git.

Расширенный smoke-тест без запуска Jupyter:

```bash
PYTHONPATH=. python -m hw2.models.cli_smoke "$ZEN_ARCHIVE" --users 1000 --neighbors 30
```
