# Отчёт по TIGER

## Репорт

После подготовки MovieLens проверены популярность и готовый BERT4Rec, обучены RQ-VAE и Transformer. Затем на одних весах сравнивались лучи 10 и 50. Более широкий луч не улучшил качество и увеличил время оценки.

В каталоге 1682 фильма, но только 1571 различающийся вектор признаков. У 199 фильмов признаки совпадают хотя бы с одним другим, максимальная группа содержит 6 фильмов. Поэтому дополнительный токен необходим даже без ошибок квантования.

## Запуски и результаты

Python 3.12.3, PyTorch 2.7.1+cpu, CPU Intel Core i3-1115G4, два потока, seed=42 для TIGER. Seed и число эпох предоставленного BERT4Rec неизвестны, его веса не переобучались.

Числовые результаты округлены до сотых. Точные значения сохранены в results/*.json и использованы для сравнения до округления. Обучение выполнено один раз и включает токенизатор и восемь эпох Transformer. Время оценки не включает загрузку модели.

| Выборка | Модель | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 | Обучение, мин | Оценка, с |
|---|---|---:|---:|---:|---:|---:|---:|
| val | Популярность | 0.02 | 0.01 | 0.03 | 0.02 | 0.00 | 0.00 |
| val | BERT4Rec | 0.05 | 0.03 | 0.10 | 0.05 | готовые веса | 1.14 |
| val | TIGER, луч 10 | 0.04 | 0.02 | 0.06 | 0.03 | 21.53 | 3.93 |
| val | TIGER, луч 50 | 0.04 | 0.02 | 0.06 | 0.03 | те же веса | 8.16 |
| test | BERT4Rec | 0.04 | 0.02 | 0.07 | 0.03 | готовые веса | 0.83 |
| test | TIGER, луч 10 | 0.02 | 0.02 | 0.05 | 0.02 | те же веса | 4.11 |

По исходным JSON TIGER уступил BERT4Rec по всем четырём тестовым метрикам, хотя после округления часть значений совпадает. Метрики @5 рассчитаны по первым пяти позициям той же десятки, что используется для @10.

Подготовка описана в README.md. После ошибки TLS архив MovieLens скачан отдельно и проверен по SHA-256. Команды экспериментов приведены ниже.

```bash
python run.py --model baseline --split val --output results/baseline_val.json
python run.py --model bert4rec --split val --output results/bert4rec_val.json --predictions results/bert4rec_val_predictions.json
python run.py --model tiger --split val --seed 42 --epochs 8 --beam-size 10 --threads 2 --save-checkpoint checkpoints/tiger.pt --output results/tiger_beam10_val.json --predictions results/tiger_beam10_val_predictions.json
python run.py --model tiger --split val --load-checkpoint checkpoints/tiger.pt --beam-size 50 --threads 2 --output results/tiger_beam50_val.json --predictions results/tiger_beam50_val_predictions.json
python select_config.py
python run.py --model bert4rec --split test --threads 2 --output results/bert4rec_test.json --predictions results/bert4rec_test_predictions.json
python run.py --model tiger --split test --load-checkpoint checkpoints/tiger_selected.pt --threads 2 --output results/tiger_test.json --predictions results/tiger_test_predictions.json
```

## Токенизатор

RQ-VAE имеет три словаря по 16 векторов размерности 32, использованы все элементы каждого словаря. Обучение включает 30 эпох непрерывного автоэнкодера, k-means с 25 итерациями для инициализации словарей и 80 эпох RQ-VAE. Оптимизатор Adam с learning_rate=1e-3, batch_size=256. Коэффициент commitment loss равен 0.25, финальная MSE восстановления равна 0.04.

Получено 1169 базовых кодов. Код делят 867 фильмов, или 51.55% каталога. Внутри группы последний токен присвоен по возрастанию числового item_id, начиная с нуля. Полные коды уникальны и имеют четыре токена, словарь последней позиции содержит 8 токенов. Вероятности нормализуются по всему словарю позиции до выбора допустимых продолжений.

## Выбор параметров

Менялся только beam_size. Луч 10 выбран по максимальной NDCG@10 из исходных JSON. После округления до сотых различие в таблице не видно. Выбор записан в results/selection.json до вычисления тестовых метрик.

Transformer обучен 8 эпох с seed=42, hidden=64, heads=4, encoder_layers=2, decoder_layers=1, feedforward=128, dropout=0.10, max_history=50, batch_size=256. AdamW использует learning_rate=1e-3, weight_decay=0.01 и ограничение нормы градиента 1.00.

За эпоху используются все 97 171 непустых обучающих префикса, длинные истории ограничены последними 50 фильмами. Семантические токены внутри фильма суммируются. Энкодер обрабатывает историю, декодер с причинной маской и teacher forcing предсказывает полный код. Потеря является суммой cross-entropy по четырём позициям. Все рейтинги учтены без порога по звёздам.

Проверен один seed, доверительные интервалы не оценивались. Лучевой поиск приближённый, настройки не повторяют все параметры статьи.

## Пример запроса

В конце истории пользователь оценил фильмы 260, 264 и 358. Следующим был фильм 294, который BERT4Rec поставил на восьмое место, а TIGER не включил в десятку. Полный код целевого фильма [10, 9, 1, 0].

Правильный префикс оставался в луче только на первом шаге, где [10] занимал второе место. На втором шаге [10, 9] был отсечён, поэтому целевой фильм уже не мог попасть в выдачу. Выдачи обеих моделей и полная траектория луча сохранены в results/query_analysis.json.

```bash
python analyze_query.py --query-index 3 --output results/query_analysis.json
```
