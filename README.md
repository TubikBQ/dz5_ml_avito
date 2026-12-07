TIGER для MovieLens 100K

Реализованы RQ-VAE, уникальные коды фильмов, Transformer encoder-decoder и поиск по префиксному дереву каталога. fit и recommend используют переданные данные. Поддерживается пустая история, фильмы из истории остаются кандидатами.

Проверено на Python 3.12.3, PyTorch 2.7.1+cpu и pytest 8.4.1, CPU с двумя потоками. Python 3.11 отдельно не запускался. Установка и подготовка из корня проекта выполняются так.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python -m pytest -q
```

MovieLens и предоставленные веса BERT4Rec не включены в комплект. prepare.py скачивает MovieLens с GroupLens и проверяет SHA-256. При ошибке сертификатов передайте скачанный вручную архив через python prepare.py --zip PATH_TO_ML_100K_ZIP. BERT4Rec восстанавливается из стартера командой python restore_baseline.py --starter PATH_TO_STARTER_ZIP с проверкой SHA-256. PATH_TO_ML_100K_ZIP и PATH_TO_STARTER_ZIP замените путями к своим архивам.

RQ-VAE использует три словаря по 16 векторов размерности 32, 30 эпох предварительного обучения и 80 эпох квантованного автоэнкодера. Transformer имеет hidden=64, heads=4, два слоя энкодера и один декодера, feedforward=128, dropout=0.10, окно 50 фильмов. Обучение использует batch_size=256, AdamW с learning_rate=1e-3 и weight_decay=0.01, seed=42 и восемь эпох.

```bash
python run.py --model tiger --split val --seed 42 --epochs 8 --beam-size 10 --threads 2 --save-checkpoint checkpoints/tiger.pt --output results/tiger_beam10_val.json --predictions results/tiger_beam10_val_predictions.json
```

На валидации сравнивались лучи 10 и 50 при одинаковых весах. По NDCG@10 выбран луч 10. Полные команды сравнения с популярностью и BERT4Rec, выбор конфигурации, четыре метрики и разбор запроса приведены в REPORT.md. Исходные значения и времена сохранены в results/.

Готовые выбранные веса находятся в checkpoints/tiger_selected.pt и содержат токенизатор, коды фильмов и Transformer. Оценка этих весов на тесте выполняется так.

```bash
python run.py --model tiger --split test --load-checkpoint checkpoints/tiger_selected.pt --threads 2 --output results/tiger_test.json --predictions results/tiger_test_predictions.json
```

На тесте Recall@10 у TIGER равен 0.05, у BERT4Rec 0.07. TIGER уступил по всем четырём метрикам. Результаты округлены до сотых, сравнение выполнено по точным JSON. Метрики @5 рассчитаны по первым пяти позициям той же десятки, что используется для @10.

Для предсказаний MovieLens и веса BERT4Rec не нужны. Команды возвращают десять разных item_id из каталога.

```bash
python predict.py --history '[1,2,3]' --k 10
python predict.py --history '[]' --k 10
```

Семантические токены внутри фильма суммируются, энкодер обрабатывает порядок фильмов, декодер предсказывает четыре токена по очереди. Нормализация идёт по всему словарю позиции. Лучевой поиск приближённый. Проверен один seed, доверительные интервалы не оценивались.

Данные собраны GroupLens, условия и источник указаны в DATA.md. Работа не подразумевает одобрения авторов данных. [Статья про TIGER](https://proceedings.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf)
