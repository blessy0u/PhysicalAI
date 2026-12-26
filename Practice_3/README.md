# Практика 3 — Отчёт

## Практика 3 – урок 3. Автоматический сбор и визуализация эпизода

С помощью скрипта `collect_data.py` и предварительно обученной RL-политики был автоматически собран один успешный эпизод и сохранён в файл `dataset/demo/episode_0000.npz`.

**Команда сбора:**

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 1 \
  --save_dir dataset/demo \
  --only_success \
  --format npz
```

**Результаты сбора:**
- Время выполнения — 3 с;
- Количество попыток — 1;
- Успешность — 100%;
- Длина эпизода — 28 шагов.

Был создан скрипт `visualize_episode.py` для загрузки, проверки и визуализации данных эпизода:

```python
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = np.load("dataset/demo/episode_0000.npz")
images = data["obs"]
actions = data["actions"]

print("images.shape:", images.shape)
print("actions.shape:", actions.shape)
print("Тип данных изображений:", images.dtype)
print("Успешность эпизода:", data["success"])
print("Эпизод корректен:", data["success"] == 1 and images.ndim == 4)

steps = [0, 10, 20, len(images) - 1]
fig, axes = plt.subplots(1, len(steps), figsize=(16, 5))

for ax, step in zip(axes, steps):
    ax.imshow(images[step])
    ax.set_title(f"Step {step}")
    ax.set_xticks([])
    ax.set_yticks([])
    action = actions[step]
    print(f"\nШаг {step}:")
    print(np.round(action, 4))
    first = ", ".join(f"{v:.3f}" for v in action[:4])
    second = ", ".join(f"{v:.3f}" for v in action[4:])
    ax.set_xlabel(f"[{first},\n{second}]", fontsize=10)

plt.tight_layout()
plt.savefig("episode_frames.png", dpi=150)
plt.close()
print("\nИзображение сохранено: episode_frames.png")
```

**Вывод скрипта:**

```
images.shape: (28, 84, 84, 3)
actions.shape: (28, 8)
Тип данных изображений: uint8
Успешность эпизода: 1
Эпизод корректен: True

Шаг 0:
[ 1.     -1.      1.     -1.      0.1252  0.275   1.      1.    ]

Шаг 10:
[-0.0724 -0.6697  0.177  -0.999  -0.1366  0.8976 -0.1033  1.    ]

Шаг 20:
[ 0.1927  0.8413  0.0639  0.9996 -0.0876 -1.      0.1592 -1.    ]

Шаг 27:
[ 0.2377 -0.6565 -0.9961 -0.327  -0.6962 -0.4713 -0.9997 -1.    ]

Изображение сохранено: episode_frames.png
```

В результате работы скрипта получено изображение `episode_frames.png`, содержащее четыре кадра с соответствующими векторами действий.

**Анализ кадров:**

| Кадр | Действие робота | Состояние гриппера |
|---|---|---|
| Step 0 | Начальное положение, куб вдалеке | 1 — открыт |
| Step 10 | Робот приближается к кубу | 1 — открыт |
| Step 20 | Робот захватывает куб | -1 — закрыт |
| Step 27 | Робот переносит куб к целевой зоне | -1 — закрыт |

---

## Практика 3 – урок 4. Подготовка к автоматическому сбору датасета

В файле `collect_data.py` был дополнен класс `LeRobotWriter` для записи данных в формате LeRobotDataset v3.0. Реализованы два участка TODO.

### 1. Описание схемы данных `features`

```python
features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["joint_1", "joint_2", "joint_3",
                  "joint_4", "joint_5", "joint_6",
                  "joint_7", "gripper"],
    },
    "action": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["action_1", "action_2", "action_3",
                  "action_4", "action_5", "action_6",
                  "action_7", "gripper_action"],
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (84, 84, 3),
        "names": ["height", "width", "channels"],
    },
}
```

| Канал | Тип данных | Размерность | Назначение |
|---|---|---|---|
| `observation.state` | `float32` | `(8,)` | Состояние суставов и гриппера |
| `action` | `float32` | `(8,)` | Управляющие сигналы робота |
| `observation.images.front` | `video` | `(84, 84, 3)` | Изображения с камеры |

### 2. Формирование словаря `frame`

```python
frame = {
    "observation.state": state.astype(np.float32),
    "action": action.astype(np.float32),
    "observation.images.front": obs.astype(np.uint8),
    "task": "pick and place cube",
}
```

### Тестирование

```bash
pytest tests/test_lerobot_writer.py
```

Результат: **2 passed**. Подтверждена корректность структуры датасета, типов данных и сохранения видео в формате MP4.

### Тестовый сбор пяти эпизодов

```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 5 \
  --save_dir dataset/test_5 \
  --seed 42 \
  --format lerobot \
  --only_success
```

**Результаты:** 5 эпизодов, 5 попыток, SR 100%, 241 кадр, средняя длина 48,2 шага.

Проверка через API LeRobot: `total_episodes: 5`, `total_frames: 241`, `fps: 20`, `observation.images.front`: `(3, 84, 84)`, `action`: `(8,)`.

### Автоматический сбор датасетов

**train_1k:**
```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 1000 \
  --save_dir dataset/train_1k \
  --seed 42 \
  --format lerobot \
  --only_success
```

**eval:**
```bash
python3 collect_data.py \
  --checkpoint checkpoints/rl_expert.pt \
  --num_episodes 200 \
  --save_dir dataset/eval \
  --seed 100 \
  --format lerobot \
  --only_success
```

**train_10k** — готовый датасет из материалов курса.

### Итоговые датасеты

| Датасет | Seed | Эпизоды | Кадры | FPS |
|---|---|---|---|---|
| `test_5` | 42 | 5 | 241 | 20 |
| `train_1k` | 42 | 1 000 | 45 415 | 20 |
| `eval` | 100 | 200 | 9 630 | 20 |
| `train_10k` | 43 | 10 000 | 456 149 | 20 |

Для датасетов используются разные seed — разные начальные конфигурации среды. `eval` не участвует в обучении и предназначен для оценки обобщающей способности модели и выявления переобучения.

**Возникшие трудности.** При масштабном сборе `train_1k` сбор занял **5930 с (~98,8 мин)** из-за кодирования видео ffmpeg и записи на диск. Для `eval` — **1351 с (~22,5 мин)**.

---

## Практика 3 – урок 5. Обучение BC-модели

### Реализация `train_step`

```python
def train_step(model, optimizer, obs_batch, action_batch):
    optimizer.zero_grad()
    prediction = model(obs_batch)
    loss = (prediction - action_batch).square().mean()
    loss.backward()
    optimizer.step()
    return loss.item()
```

### Проверка

```bash
pytest tests/test_train_step.py
```

Результат: **2 passed**.

### Обучение BC-модели на `train_1k`

```bash
python3 train_bc.py \
  --train_dir dataset/train_1k \
  --eval_dir dataset/eval \
  --exp_name bc_1k \
  --epochs 100 \
  --batch_size 64 \
  --lr 1e-4
```

Параметры: 100 эпох, batch 64, lr 0.0001, 45 415 обучающих шагов, 9 630 проверочных шагов.

### Анализ результатов обучения

| Показатель | `bc_1k` |
|---|---|
| Train Loss (100-я эпоха) | 0.0018 |
| Eval Loss (100-я эпоха) | 0.0350 |
| Best Eval Loss | 0.0342 |
| Номер лучшей эпохи | 94 |

### Сравнение `bc_1k` и `bc_10k`

| Показатель | `bc_1k` | `bc_10k` |
|---|---|---|
| Train Loss (100-я эпоха) | 0.0018 | 0.0017 |
| Eval Loss (100-я эпоха) | 0.0350 | 0.0182 |
| Best Eval Loss | 0.0342 | 0.0181 |
| Номер лучшей эпохи | 94 | 97 |

Несмотря на практически одинаковые значения обучающей ошибки, проверочная ошибка модели `bc_10k` **на 47,9% ниже**, чем у `bc_1k`. У обеих моделей наблюдается снижение train и eval loss. Выраженных признаков переобучения не обнаружено, при этом у `bc_1k` больший разрыв между train и eval.

---

## Практика 3 – урок 6. Rollout-оценка BC-моделей

### Реализация цикла closed-loop инференса

```python
def run_episode_bc(env, policy, device, seed):
    obs = env.reset(seed=seed)
    for step in range(env.episode_length):
        obs_tensor = (
            torch.from_numpy(obs)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            .div(255.0)
        )
        with torch.no_grad():
            action = policy(obs_tensor).squeeze(0).cpu().numpy()
        obs, success, done = env.step(action)
        if done:
            return success, step + 1
    return False, env.episode_length
```

### Проверка

```bash
pytest tests/test_inference_loop.py
```

Результат: **3 passed**.

### Запуск инференса

Для BC-моделей использовались чекпоинты `best.pt` (минимальный eval loss). Для каждой модели — 50 эпизодов, `seed = 999`.

```bash
python3 inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint logs/bc_10k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

### Сводная таблица результатов

| Модель | Вход | Объём данных | Лучший eval loss | Финальный eval loss | SR (50 ep) | Типичные ошибки |
|---|---|---|---|---|---|---|
| `bc_1k` | Image 84×84 | 1000 эпизодов | 0.0342 | 0.0350 | **32/50 (64%)** | `cube dropped after lift` (чаще всего), `cube not lifted` |
| `bc_10k` | Image 84×84 | 10 000 эпизодов | 0.0181 | 0.0182 | **44/50 (88%)** | `cube dropped after lift`, `target not reached` |
| RL expert | Privileged state | N/A (RL) | N/A | N/A | **48/50 (96%)** | `cube dropped after lift`, `cube not lifted` |

### Анализ неуспешных эпизодов

| Тип ошибки | `bc_1k` | `bc_10k` | RL expert |
|---|---|---|---|
| Cube not lifted | 2 | 0 | 1 |
| Cube dropped after lift | 15 | 4 | 1 |
| Target not reached | 0 | 2 | 0 |
| Всего неуспешных | 18 | 6 | 2 |

Основная ошибка `bc_1k` — падение куба после подъёма (`cube dropped after lift`). `bc_10k` значительно лучше удерживает объект, но в отдельных эпизодах не достигает цели. RL-эксперт допустил только 2 ошибки (`cube dropped after lift` и `cube not lifted`).

### Ответы на вопросы

1. **Во сколько раз увеличился объём данных? Во сколько раз изменился SR? Пропорционален ли рост?**
   Объём данных увеличился в **10 раз** (1000 → 10 000), SR — с **64% до 88%**, то есть в **1,375 раза**. Рост непропорционален: зависимость логарифмическая, первые тысячи дают наибольший прирост, дальше — меньше.

2. **У какой модели лучший eval loss ниже? Совпадает ли динамика eval loss с результатами SR?**
   У `bc_10k` лучший eval loss ниже (0.0181 против 0.0342), и SR выше (88% против 64%). Результаты согласуются, гипотеза подтвердилась.

3. **Почему RL-эксперт показывает более высокий результат и почему сравнивать его с BC напрямую некорректно?**
   RL-эксперт получает privileged state (точные координаты куба, скорости суставов), BC-модели — только изображения 84×84. Модели работают в условиях разной сложности; разрыв SR — стоимость перехода от privileged state к визуальному наблюдению.

4. **Какой метрике доверять при выборе модели для реального робота?**
   Следует ориентироваться на **SR**, поскольку он отражает успешность выполнения задачи в среде, тогда как eval loss не учитывает накопление ошибок при самостоятельном управлении (compounding error, distribution shift).

### Вывод

В ходе работы реализован и протестирован цикл инференса BC-моделей. Проведена оценка трёх моделей в одинаковых начальных условиях (`seed = 999`). Увеличение обучающего датасета в 10 раз повысило Success Rate с **64% до 88%**, приблизив результат BC-модели к результату RL-эксперта (**96%**). Гипотеза о связи меньшего eval loss с более высоким SR подтвердилась. Установлено, что для итоговой оценки качества модели необходимо проводить инференс в среде, а не ориентироваться только на eval loss.