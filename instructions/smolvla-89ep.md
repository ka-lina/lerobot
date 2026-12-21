# SmolVLA: 89 эпизодов, шаг 10000

Конфиг: `configs/smolvla_89ep_010000.yaml`. Запускать из корня
`lerobot-workspace`. Веса читаются из соседнего репозитория
`../multimodal-vla-course/so101-pick-place/runs/smolvla-89ep-20261221-022229/checkpoints/010000/pretrained_model`.

У модели два изображения: `front` → `camera1`, `left_wrist` → `camera2`.
RGB передаётся в диапазоне 0–1 с сохранением пропорций. Частота датасета
и управления — 10 Гц. Горизонт модели — 50; в конфиге исполняется по 10
целей между прогнозами. Локальный VLM находится в `so101-pick-place/data/vlm`.

Экспортёр курса сохраняет state и action как `radians * scale + offset`.
`policy.coordinate_adapter` указывает на локальный
`outputs/smolvla_89ep_010000/deployment/policy_adapter.json`, полученный из
`runs/lerobot-demos-three-parts/course_provenance.json`.
Это дополнительная граница между радианами URDF и единицами датасета:
прямое преобразование выполняется перед нормировкой state,
обратное — после денормировки action, до ограничителей движения.
Аппаратный профиль `robot.coordinate_profile` применяется отдельно.
Порядок суставов читается из `policy.dataset_meta_path` и сверяется с адаптером.
Веса и их нормировка остаются исходными.

Начальная поза взята из последней части обучающего набора; гриппер открыт
в координате модели 0.8. Профиль калибровки руки проверяется при подключении.

```bash
DISPLAY=:2 ./.venv/bin/python control_robot.py \
  --config configs/smolvla_89ep_010000.yaml \
  --mode scaled --action-scale 0.2 --max-steps 100 --i-understand-risk
```

Программа запросит подтверждение запуска. Пробел — программная остановка.
Видео и Parquet сохраняются в `logs/smolvla_89ep_010000`.
Физический запуск нового чекпоинта при подготовке конфига не выполнялся.

## Медленный возврат в home

`--auto-home` допускает начальное отклонение до 1,0 рад для каждого из пяти
суставов руки и до 0,9 рад для гриппера. Скорость остаётся 0,2 от настроенных
лимитов. Начальная и целевая позы должны быть внутри joint limits.
Линейный путь суставов не проверяется на столкновения: перед подтверждением
проверьте свободный путь всей руки.

```bash
DISPLAY=:2 ./.venv/bin/python control_robot.py \
  --config configs/smolvla_89ep_010000.yaml \
  --mode dry_run --auto-home --check-only
```

Здесь `auto-home` физически перемещает руку; `check-only` затем завершает запуск
после стартовых проверок, без исполнения действий политики. Для другого
предела используйте `--auto-home-max-displacement` и
`--auto-home-max-gripper-displacement` (в радианах URDF).
