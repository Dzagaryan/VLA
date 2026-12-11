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
python src/prepare.py --data-root "$RAW" --instructions tasks.json --out "$DATA"
```

Конвертер находит сессии рекурсивно. Для каждой сессии он связывает сообщение изображения D405 с метаданными через время сообщения в SQLite, а с CSV камеры — через номер кадра. Затем декодирует YUYV и сохраняет цветной JPEG. Для сопоставления с рукой используется `sensor_ts_us` камеры в домене Global Time. Время внутри bag относительное. Предполагается, что Global Time камеры и часы телеметрии приведены к общей эпохе.

Для кадра в момент `t` метка содержит:

- Шесть разностей `q(t + H) - q(t)` в порядке j1…j6. Исходные миллиградусы переводятся в радианы.
- Абсолютное показание `grip_pos(t + H)` в единицах регистратора. Преобразование в команду конкретного контроллера зависит от его интерфейса.

По умолчанию `H = 100 мс`. Каждый кадр получает своё окно, поэтому окна соседних кадров могут перекрываться. Для каждого сустава используется общая метка времени `joints_ts_ns`, для захвата — `gripper_ts_ns`. Скрипт берёт последнее доступное измерение на момент запроса с максимальным возрастом 20 мс. Кадры с устаревшими измерениями или выходом за конец телеметрии пропускаются. Параметры задаются через `--horizon-ms` и `--max-age-ms`. Цель обучения описывает наблюдаемое изменение конфигурации руки. Если контроллер принимает декартовы команды, понадобится преобразование на стороне управления или другие целевые метки.

В каталоге подготовки появятся `images/`, индексы `train.jsonl` и `val.jsonl`, описание действия `schema.json` и квантили `dataset_statistics.json`. Проверьте несколько JPEG и соответствующие строки индекса. По умолчанию около 10% **сессий** откладываются для валидации. Для единственной сессии вся запись идёт в обучение. Квантили 1% и 99% вычисляются отдельно для каждой из семи координат по обучающей части.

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

При наличии отложенных сессий Trainer выводит `eval_loss` в конце каждой эпохи. Это ошибка предсказания токенов на демонстрациях. Успешность выполнения задачи на роботе требует отдельной оценки. В конце каждой эпохи сохраняется checkpoint, остаются два последних. Для продолжения повторите команду обучения с тем же датасетом и добавьте `--resume "$RUN/checkpoint-N"`, указав фактический номер шага.

### Логи для отчёта

Trainer дописывает в `$RUN/metrics.csv` строку после первого шага оптимизатора, далее на каждом кратном `--logging-steps` шаге (по умолчанию 10). Колонка `loss` содержит среднюю обучающую кросс-энтропию за интервал. Чтобы видеть каждое обновление весов, добавьте `--logging-steps 1`. Колонки `step`, `epoch`, `learning_rate` и `grad_norm` позволяют сопоставить изменения loss с ходом обучения. Если есть валидационные сессии, в конце эпохи добавляется отдельная строка с `eval_loss`.

Смотреть метрики на сервере можно командой `tail -f "$RUN/metrics.csv"`. При сохранении checkpoint и завершении обучения обновляется график `$RUN/loss.png`. В `$RUN/run_config.json` записаны параметры запуска, модель, GPU и число примеров. При продолжении обучения CSV восстанавливается из истории выбранного checkpoint, затем дополняется новыми шагами. Для отчёта используйте эти три файла.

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
