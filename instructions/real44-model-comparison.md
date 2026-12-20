# Две модели real44 для SO-101

Среда, права на устройства, локальный патч камеры и различия веток:
[`robot-runtime-setup.md`](robot-runtime-setup.md).

Скачаны с `khoruzhaia_vi@aicenteritl.cogmodel.mipt`, каталог
`/home/khoruzhaia_vi/so101-course/outputs/training/`.

| Модель | Локальные веса | Конфиг запуска |
| --- | --- | --- |
| real44_sim_finetune_v1 | `outputs/real44_sim_finetune_v1/checkpoints/001000/pretrained_model` | `configs/smolvla_real44_sim_finetune_v1.yaml` |
| real44_trimmed_smolvla_base_aug_v2 | `outputs/real44_trimmed_smolvla_base_aug_v2/checkpoints/002000/pretrained_model` | `configs/smolvla_real44_trimmed_smolvla_base_aug_v2.yaml` |

Для второй модели отчёт `evidence/checkpoint_selection.json` выбирает шаг 1500,
но на сервере оставлен только шаг 2000, на который указывает `checkpoints/last`.
Скачан доступный шаг 2000. Для первой модели сохранён и выбран шаг 1000.

В обеих папках сохранены исходные конфиги, статистика нормализации и материалы
обучения `evidence/`. Источник, шаг и SHA-256 весов записаны в
`outputs/<модель>/deployment/download_manifest.json`.

Обе модели используют две реальные камеры: front → camera1, wrist → camera2.
Служебное объявление camera3 в конфиге SmolVLA не означает третью физическую
камеру: `empty_cameras=0`, третья камера отсутствует и в обучающих батчах.
Действия — абсолютные цели шести суставов в URDF radians, 20 Гц.
Профиль координат взят из real44 trimmed checkpoint и совпадает с прежним SR
по масштабам, смещениям и калибровке руки. Для sim finetune он унаследован от
этого исходного real44 checkpoint; серверный контракт сохранён без изменений.

Оба конфига используют рабочие настройки камер и локальный VLM/tokenizer из
`configs/smolvla_SR.yaml`. Режим по умолчанию — `dry_run`. Текущая физическая
сцена, home и камеры в ходе скачивания не проверялись; запусков на роботе не было.

## Что адаптировано в runtime

- Поддержка SmolVLA через фабрику политик и сохранённые pre/postprocessor.
- Камеры `front` и `wrist` переименовываются согласно checkpoint; сохраняются
  RGB uint8 и пропорции исходного изображения. SmolVLA выполняет resize/padding.
- VLM и токенизатор переопределяются локальным `policy.vlm_path`, чтобы не
  обращаться к серверному пути `/app/models/vlm`.
- Координаты драйвера переводятся в URDF radians и обратно через один профиль;
  калибровка и границы gripper проверяются до запуска.
- Прогрев модели отделён от измеряемого inference; ограничение overrun
  считает последовательные превышения, а не сумму единичных задержек за весь прогон.
- Первое действие ограничивается от измеренной позы. `scaled` масштабирует
  приращение к цели, ограничивая окончательный шаг.
- У моделей отдельные конфиги и каталоги логов. Исходные веса и нормализация
  серверных checkpoint не изменены.

## Получение весов после клонирования

Нужны SSH-доступ к серверу и `rsync`. При необходимости настройте
`SSH_AUTH_SOCK` в своём сеансе; путь агента этой рабочей машины не переносим.
Команды выполняются из корня репозитория:

```bash
mkdir -p outputs/real44_sim_finetune_v1 outputs/real44_trimmed_smolvla_base_aug_v2
rsync -az --partial --exclude training_state/ \
  khoruzhaia_vi@aicenteritl.cogmodel.mipt:/home/khoruzhaia_vi/so101-course/outputs/training/real44_sim_finetune_v1/ \
  outputs/real44_sim_finetune_v1/
rsync -az --partial --exclude training_state/ \
  khoruzhaia_vi@aicenteritl.cogmodel.mipt:/home/khoruzhaia_vi/so101-course/outputs/training/real44_trimmed_smolvla_base_aug_v2/ \
  outputs/real44_trimmed_smolvla_base_aug_v2/

sha256sum --check <<'SHA256'
5dd3137dfac82d5ccb313308d69021b02ff2efd7628374686ffc9d14494eb92d  outputs/real44_sim_finetune_v1/checkpoints/001000/pretrained_model/model.safetensors
ea83e1099373fdd1a95990d0d5f8d0460960436eba34676a65a6ad3e2b61c0f7  outputs/real44_trimmed_smolvla_base_aug_v2/checkpoints/002000/pretrained_model/model.safetensors
SHA256

mkdir -p outputs/real44_sim_finetune_v1/deployment outputs/real44_trimmed_smolvla_base_aug_v2/deployment
cp outputs/real44_trimmed_smolvla_base_aug_v2/checkpoints/002000/pretrained_model/so101_real_coordinate_profile.json \
  outputs/real44_sim_finetune_v1/deployment/so101_real_coordinate_profile.json
cp outputs/real44_trimmed_smolvla_base_aug_v2/checkpoints/002000/pretrained_model/so101_real_coordinate_profile.json \
  outputs/real44_trimmed_smolvla_base_aug_v2/deployment/so101_real_coordinate_profile.json
```

Эти SHA-256 относятся к скачанным версиям от 20 декабря 2026 года. Если на сервере
чекпоинт перезаписан, несовпадение нужно выяснить перед использованием новых весов.

В обоих YAML обновите `policy.vlm_path` на локальный каталог
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` с конфигом и токенизатором. В этом
стенде используется snapshot `4cde9d208e19519c36917aa170fffc7e381aa0ad` в HF-кэше.
Пути к домашней папке в сохранённых конфигурациях зависят от машины.

## Проверка модели без отправки действий политики

```bash
./.venv/bin/python control_robot.py \
  --config configs/smolvla_real44_sim_finetune_v1.yaml \
  --mode dry_run --max-steps 40
```

```bash
./.venv/bin/python control_robot.py \
  --config configs/smolvla_real44_trimmed_smolvla_base_aug_v2.yaml \
  --mode dry_run --max-steps 40
```

`dry_run` здесь запускает штатную инициализацию контроллера; это не отдельный
режим чтения шины и не команда освобождения моторов.

## Короткий физический прогон после проверки сцены и home

```bash
DISPLAY=:2 ./.venv/bin/python control_robot.py \
  --config configs/smolvla_real44_sim_finetune_v1.yaml \
  --mode scaled --action-scale 0.2 --max-steps 20 --i-understand-risk
```

```bash
DISPLAY=:2 ./.venv/bin/python control_robot.py \
  --config configs/smolvla_real44_trimmed_smolvla_base_aug_v2.yaml \
  --mode scaled --action-scale 0.2 --max-steps 20 --i-understand-risk
```

Ввод `CONFIRM` разрешает выполнение. Пробел — программная остановка.
Файлы прогонов сохраняются отдельно в `logs/real44_sim_finetune_v1` и
`logs/real44_trimmed_smolvla_base_aug_v2`. Освобождение моторов, добавленное
в `collect_planner.py`, относится к сборщику; `control_robot.py` использует
свой существующий порядок завершения.
