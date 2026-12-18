# Данные

Источник: локальный архив `zen_dataset.tar.gz` из задания Дзена.

Ожидаемый путь при локальном запуске:

```text
/Users/f.frontov/Downloads/zen_dataset.tar.gz
```

В архиве находятся:

- `zen_dataset/user_ratings.gz` — CSV с колонками `userId`, `trainRatings`, `testRatings`; значения рейтингов равны `0` или `1`;
- `zen_dataset/item_meta.gz` — CSV с колонками `itemId`, `title`, `content`;
- `zen_dataset/item_counts.csv` — частоты объектов.

Архив и извлечённые данные не коммитятся в Git. Ноутбук использует воспроизводимое разбиение и фиксированный seed.
