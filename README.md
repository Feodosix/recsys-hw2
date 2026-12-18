# RecSys HW2

Домашнее задание 2 по рекомендательным системам: i2i-кандидаты, фильтр релевантности, модель аттрактивности и персональное ранжирование.

Автор: **Feodor Frontov**

## Запуск локально

Данные не входят в репозиторий. Укажите путь к архиву и запустите ноутбук из каталога `hw2`:

```bash
cd hw2
export ZEN_ARCHIVE=/Users/f.frontov/Downloads/zen_dataset.tar.gz
export ZEN_MAX_USERS=200
jupyter notebook experiments.ipynb
```

Для быстрой проверки без Jupyter:

```bash
PYTHONPATH=. python -m models.cli_smoke "$ZEN_ARCHIVE" --users 20 --neighbors 10
```

`ZEN_MAX_USERS` задаёт воспроизводимую подвыборку по исходному порядку пользователей. Для полного запуска его можно увеличить после проверки ресурсов.

## Состав решения

- `hw2/experiments.ipynb` — последовательный эксперимент с EDA, протоколом разбиения, i2i через TF-IDF KNN, фильтром релевантности, аттрактивностью и итоговыми метриками;
- `hw2/models/data.py` — потоковое чтение `tar.gz`, `user_ratings.gz`, `item_meta.gz` и `item_counts.csv`;
- `hw2/models/recommender.py` — генерация i2i, модели релевантности и аттрактивности, baseline и метрики;
- `hw2/DATA.md` — описание источника, формата и правил воспроизводимой выборки.

Датасет, кеши и веса моделей исключены из Git.
