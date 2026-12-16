# Дообучение OpenVLA на записях роборуки

Команды выполняются из корня проекта на Linux-сервере. Понадобятся Python 3.10, одна A100 и доступ к базовой модели при первом запуске. Ниже приведён вариант для драйвера с поддержкой CUDA 12.1.

```bash
cd /home/a-shangin/vla/OpenVla
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r src/requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())"
```

## Сравнение трёх датасетов на nabo

Скопируйте обновлённый `src/` в `/home/a-shangin/vla/OpenVla`. Для запуска всей серии из существующего окружения:

```bash
cd /home/a-shangin/vla/OpenVla
tmux new-session -d -s vla-study 'CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u src/study.py all'
```

Для наблюдения выполните `tmux attach -t vla-study`. Отсоединение — Ctrl+B, затем D. Можно выполнять этапы по отдельности: `.venv/bin/python src/study.py prepare`, затем `train` и `evaluate`. Флаг `--experiment paired-both` ограничивает команду одним опытом. Повторный запуск использует готовые источники, индексы и завершённые прогоны, а прерванное обучение продолжается с последнего сохранённого checkpoint.

| Опыт | Обучающие эпизоды | Тест |
|---|---|---|
| old-wrist | Старые записи рыбы, D405 | Старые отложенные эпизоды и D405 из теста paired-both |
| paired-both | Новые записи рыбы, D405 и D435 | Новые отложенные эпизоды |
| paired-wrist | Те же примеры, нижняя панель пустая | Те же новые тестовые кадры |
| holdout-pig | Рыба и кукуруза | Свинья |
| holdout-corn | Рыба и свинья | Кукуруза |
| holdout-fish | Свинья и кукуруза | Рыба и отдельный тест на знакомой кукурузе |
| all-objects | Все три объекта | Новые эпизоды каждого объекта |

Источники относительно `/home/a-shangin/vla/data_vla` — `fish_anton_artem`, `fish_2_cam/fish_2_cam` и подпапки `fish`, `hru`, `kukuruz` в `fish_2_cam_more_things`. В каждом источнике разбиение примерно 80/10/10 по целым пригодным эпизодам, с seed 42. Каждому источнику нужны минимум три пригодных эпизода. Модель holdout получает train и val только знакомых объектов. Тестовые эпизоды каждого объекта зафиксированы и совпадают с соответствующей частью теста all-objects. В инструкцию входит название нужного объекта. Квантили действий для токенизации и медиана бейзлайна вычисляются заново по train конкретного опыта.

Основное время кадра задаёт D405 на захвате. Для пары берётся последний кадр обзорной D435 с временем не позже основного и отставанием до 40 мс по Global Time. В индекс пишутся обе временные метки. Обе картинки передаются OpenVLA как один RGB-кадр 224×224 с двумя панелями, D405 сверху и D435 снизу. Пропорции видов сохраняются. В paired-wrist верхняя панель имеет тот же размер. Для old-wrist используется обычный полноразмерный вход с одной камеры. Метка содержит движение шести суставов за 100 мс и последующее положение захвата.

Каждая модель начинает с одной и той же базовой OpenVLA, обучается три эпохи с LoRA rank 16, learning rate 0,0002 и эффективным batch size 16. Для каждого опыта:

- `data/study-source-*/images/` — JPEG каждого источника. Индексы опытов ссылаются на общие файлы кадров.
- `results/study-splits-<опыт>/` — индексы, состав выборок, схема входа и статистики train.
- `runs/study-<опыт>/checkpoint-<шаг>/` — веса адаптера и состояние Trainer после каждой эпохи. `adapter/` содержит итоговый адаптер.
- `results/study-<опыт>/metrics.csv` и `plots/loss.png` — loss на обучающих батчах и полных val и test после каждой эпохи. Test используется для запрошенной кривой. Эпоха для оценки действий выбирается автоматически по минимуму val loss.
- `results/study-<опыт>/eval_test*_checkpoint-*.json` — MAE модели и медианного прогноза по осям и объектам. Соседние CSV содержат покадровые ошибки движения. `results/study/comparison.csv` — сводка всей серии.

В сводке `joint_gain_pct = 100 × (1 − MAE модели / MAE медианы)` по шести суставам. Положительное число означает улучшение. Ошибка захвата приводится отдельно в исходных единицах. Для оценки вклада второго вида сравните paired-wrist и paired-both на одинаковых кадрах. Для сравнения сборов используйте дополнительно строку old-wrist / test_paired. Сравнение holdout и all-objects проводится по строкам одного объекта и одним тестовым эпизодам. Метрики характеризуют точность имитации демонстраций за один шаг.

## Опыт с рыбой и тарелкой с крестиком

На `nabo` из `/home/a-shangin/vla/OpenVla` используйте команды ниже. Обёртка читает сырой каталог `/home/a-shangin/vla/esparragos/Manipulator/Dataset/fish_anton_artem` и использует существующее окружение `.venv`.

```bash
.venv/bin/python -m pip install -r src/requirements.txt
bash src/fish.sh inspect
bash src/fish.sh prepare
CUDA_VISIBLE_DEVICES=0 bash src/fish.sh train
CUDA_VISIBLE_DEVICES=0 bash src/fish.sh val
CUDA_VISIBLE_DEVICES=0 bash src/fish.sh test
```

Для D405 кадры сохраняются в `data/fish-d405-100ms/images/`, индексы выборок и статистика — в `results/fish-d405-100ms/`. Вывод каждой команды `fish.sh` дописывается в `results/fish-d405-1epoch/<этап>.log`. В этом же каталоге находятся CSV метрик и JSON отчётов, а графики сохраняются в подкаталоге `plots/`. Веса и checkpoint находятся в `runs/fish-d405-1epoch/`. Для просмотра хода обучения используйте `tail -f results/fish-d405-1epoch/train.log`.

`inspect` проверяет количество строк телеметрии, строки CSV камеры и наличие bag. Во время `prepare` проверяется фактическая синхронизация. Для трёх выборок требуется минимум три пригодных эпизода. Инструкция для каждого примера — `pick up the fish from its plate and place it on the plate marked with a cross`. Выберите камеру, с которой видны рыба и метка. По умолчанию используется D405. Для D435 выполните `export CAMERA=d435` до всех команд. Две камеры образуют отдельные варианты датасета и прогона.

Доли train/val/test примерно 80/10/10 по целым сессиям. Файлы `sessions_by_split.json` и `skipped_sessions.json` рядом с индексами показывают состав выборок и пропуски. Квантили действий и медианный прогноз вычисляются по train. Первый прогон обучает новый адаптер базовой OpenVLA одну эпоху. Val используется для сравнения вариантов; команду test запускайте для выбранной модели. Итоговый файл `results/fish-d405-1epoch/eval_test_all.json` содержит MAE действий на тестовых записях. Успешность переноса в симуляции оценивается отдельным экспериментом.

## 1. Подготовить записи и инструкции

На сервере с A100 каталог `ArtemDzaga` должен быть доступен для чтения. Подготовленный датасет и результаты обучения записываются в рабочую директорию `/home/a-shangin/vla/OpenVla`.

Единица демонстрации — папка с одной непрерывной задачей. Подготовьте файл `tasks.json` в UTF-8. Ключ — имя папки, значение — проверенное по записи описание цели на английском. Пример структуры, в котором нужно заменить текст:

```json
{
  "session_20261127_120319": "<describe the demonstrated task>"
}
```

Добавьте запись для каждой сессии. Если все демонстрации относятся к одной задаче, вместо `--instructions tasks.json` можно передать `--instruction "текст задачи на английском"`.

```bash
cd /home/a-shangin/vla/OpenVla
RAW="/home/a-shangin/vla/esparragos/public/datasets/Manipulators/Record-Arm/raw-capture/recordings/ArtemDzaga"
DATA="$PWD/data/arm-d405-100ms"
RUN="$PWD/runs/arm-openvla"
REPORT="$PWD/results/arm-openvla"
python src/prepare.py --data-root "$RAW" --instructions tasks.json --out "$DATA"
```

Конвертер находит сессии рекурсивно. Для каждой сессии он связывает сообщение изображения D405 с метаданными через время сообщения в SQLite, а с CSV камеры — через номер кадра. Затем декодирует YUYV и сохраняет цветной JPEG. Для сопоставления с рукой используется `sensor_ts_us` камеры в домене Global Time. Время внутри bag относительное. Предполагается, что Global Time камеры и часы телеметрии приведены к общей эпохе.

Для кадра в момент `t` метка содержит:

- Шесть разностей `q(t + H) - q(t)` в порядке j1…j6. Исходные миллиградусы переводятся в радианы.
- Абсолютное показание `grip_pos(t + H)` в единицах регистратора. Преобразование в команду конкретного контроллера зависит от его интерфейса.

По умолчанию `H = 100 мс`. Каждый кадр получает своё окно, поэтому окна соседних кадров могут перекрываться. Для каждого сустава используется общая метка времени `joints_ts_ns`, для захвата — `gripper_ts_ns`. Скрипт берёт последнее доступное измерение на момент запроса с максимальным возрастом 20 мс. Кадры с устаревшими измерениями или выходом за конец телеметрии пропускаются. Параметры задаются через `--horizon-ms` и `--max-age-ms`. Цель обучения описывает наблюдаемое изменение конфигурации руки. Если контроллер принимает декартовы команды, понадобится преобразование на стороне управления или другие целевые метки.

Кадры появятся в `$DATA/images/`. Индексы выборок, описание действия `schema.json` и квантили `dataset_statistics.json` сохраняются в `results/arm-d405-100ms/`. Проверьте несколько JPEG и соответствующие строки индекса. По умолчанию около 10% **сессий** откладываются для валидации. Для единственной сессии вся запись идёт в обучение. Квантили 1% и 99% вычисляются отдельно для каждой из семи координат по обучающей части.

## 2. Проверить один шаг на GPU

```bash
CUDA_VISIBLE_DEVICES=0 python src/train.py --data "$DATA" --out "${RUN}-smoke" \
    --batch-size 1 --accumulation 1 --max-steps 1
```

При первом запуске Transformers загружает закреплённую ревизию openvla/openvla-7b. Для изолированного сервера заранее перенесите полный снимок модели, включая файлы процессора, токенизатора и Python-код, и укажите `--model /path/to/openvla-7b`. Ожидаемые результаты короткой проверки — конечный loss и сохранённый каталог `adapter/`.

## 3. Запустить обучение

```bash
CUDA_VISIBLE_DEVICES=0 python src/train.py --data "$DATA" --out "$RUN" \
    --batch-size 2 --accumulation 8 --epochs 5 --logging-steps 1
```

Модель видит один RGB-кадр и текстовую задачу. Каждая координата действия нормируется по обучающим квантилям, ограничивается диапазоном от −1 до 1 и кодируется токеном OpenVLA. Функция потерь учитывает семь токенов действия и EOS. Обучаются LoRA-адаптеры ранга 16 с bf16 на одной GPU. Параметры примера дают эффективный батч 16. Если память закончится, можно задать `--batch-size 1 --accumulation 16`.

При наличии отложенных сессий Trainer выводит validation loss в конце каждой эпохи. Это ошибка предсказания токенов на демонстрациях. Успешность выполнения задачи на роботе требует отдельной оценки. В конце каждой эпохи сохраняется отдельный checkpoint. Для продолжения повторите команду обучения с тем же датасетом и добавьте `--resume "$RUN/checkpoint-N"`, указав фактический номер шага.

### Логи для отчёта

Trainer дописывает в `$REPORT/metrics.csv` строку после первого шага оптимизатора, далее на каждом кратном `--logging-steps` шаге (по умолчанию 10). Колонка `loss` содержит среднюю обучающую кросс-энтропию за интервал. Чтобы видеть каждое обновление весов, добавьте `--logging-steps 1`. Колонки `step`, `epoch`, `learning_rate` и `grad_norm` позволяют сопоставить изменения loss с ходом обучения. Если есть валидационные сессии, в конце эпохи добавляется отдельная строка с `eval_loss`.

Смотреть метрики на сервере можно командой `tail -f "$REPORT/metrics.csv"`. При сохранении checkpoint и завершении обучения обновляется график `$REPORT/plots/loss.png`. В `$REPORT/run_config.json` записаны параметры запуска, модель, GPU и число примеров. При продолжении обучения CSV восстанавливается из истории выбранного checkpoint, затем дополняется новыми шагами. Для отчёта используйте эти три файла.

## 4. Использовать результат

Итоговые веса LoRA находятся в `$RUN/adapter/`. Рядом лежат схема действий и статистики для восстановления исходных единиц. Следующий фрагмент выполняет офлайн-предсказание для одного кадра. Запускайте его из окружения обучения, указав свой путь к адаптеру, кадру и фактическую задачу.

```python
import json
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

adapter = Path("/home/a-shangin/vla/OpenVla/runs/arm-openvla/adapter")
source = "openvla/openvla-7b"
options = dict(trust_remote_code=True, revision="47a0ec7fc4ec123775a391911046cf33cf9ed83f")
processor = AutoProcessor.from_pretrained(source, **options)
base = AutoModelForVision2Seq.from_pretrained(source, torch_dtype=torch.bfloat16, **options)
model = PeftModel.from_pretrained(base, adapter).merge_and_unload().to("cuda").eval()
model.norm_stats.update(json.loads((adapter / "dataset_statistics.json").read_text()))

task = "<describe the demonstrated task>"
prompt = f"In: What action should the robot take to {task.strip().lower()}?\nOut:"
with Image.open("/path/to/frame.jpg") as image:
    inputs = processor(prompt, image.convert("RGB"), return_tensors="pt").to("cuda", torch.bfloat16)
with torch.inference_mode():
    action = model.predict_action(**inputs, unnorm_key="real_arm", do_sample=False)
print(action)
```

Сопоставьте первые шесть значений с приращениями суставов в строке отложенной демонстрации, седьмое — с показанием захвата. Соблюдайте тот же горизонт при интерпретации предсказаний. Если для обучения использовался локальный снимок, загрузите тот же снимок и процессор.

Формат промпта и кодирование действий соответствуют базовой модели. [OpenVLA](https://github.com/openvla/openvla) · [Реализация декодирования действий](https://huggingface.co/openvla/openvla-7b/blob/main/modeling_prismatic.py)
