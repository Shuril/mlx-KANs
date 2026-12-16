# Демонстрации `mlx-KANs`

Набор наглядных скриптов, показывающих возможности библиотеки `mlx-KANs` на Apple Silicon и её сравнение с похожими библиотеками (`pykan`, `efficient-kan`, наивный MLX, стандартный MLP).

Все графики сохраняются в `examples/outputs/`.

| Скрипт | Что демонстрирует | Графики |
|---|---|---|
| [`quickstart.py`](quickstart.py) | Минимальный сквозной пример: обучение, `extend_grid`, `suggest_symbolic`, `BakedLUT`, `KATBlock`, `KANConv2d` | - |
| [`demo_01_basis_gallery.py`](demo_01_basis_gallery.py) | Сравнение 9 семейств базисных функций (`BSpline`, `FastKAN`, `FasterKAN`, `ReLU-KAN`, `Cheby`, `Legendre`, `Fourier`, `WavKAN`, `GR-KAN/KAT`) на сложной 1D-функции + визуализация выученных одномерных активаций $\phi_{i,j}(x)$ | `demo_01_basis_gallery.png`, `demo_01_learned_edges.png` |
| [`demo_02_symbolic_and_grid.py`](demo_02_symbolic_and_grid.py) | Поэтапное уточнение сетки $G=4 \to 8 \to 16$ (C fp64 Cholesky), символьный подбор формул (`suggest_symbolic`), точность запекания `BakedLUT` и сравнение задержек `Metal GPU` vs `CPU/AMX` vs `BakedLUT` для батчей $B=1\dots128$ | `demo_02_coarse_to_fine_lut.png` |
| [`demo_03_architectures_showcase.py`](demo_03_architectures_showcase.py) | Классификация 2D-спиралей (`BSplineKAN`, `FourierKAN`, `MultKAN` vs `MLP`), прогноз временного ряда (`KANGRU` и `KATBlock`) и проверка `KANConv2d` | `demo_03_architectures.png` |
| [`demo_04_comparison_benchmark.py`](demo_04_comparison_benchmark.py) | Честный бенчмарк против `pykan` (CPU/MPS), `efficient-kan` (CPU/MPS), наивного pure-MLX и базового MLP: задержка слоя (Forward, Forward+Backward) и сквозное обучение | `demo_04_library_comparison.png`, `benchmark_results.json` |
| [`realtime_studio.py`](realtime_studio.py) | **Real-Time Web Studio** (`http://127.0.0.1:8765`): 3 живых демо в браузере (1D гонка KAN vs MLP + живые рёбра + кнопка `extend_grid`, 2D-границы решений на спиралях/кольцах/шахматке, Live Speedometer Metal vs AMX vs LUT vs MLP) | *(интерактивно в браузере)* |
| [`realtime_cli_race.py`](realtime_cli_race.py) | **Real-Time CLI Race** (`rich.live`): живая гонка `BSplineKAN` (с `extend_grid`), `FastKAN`, `LegendreKAN` vs `MLP` прямо в терминале со sparkline-графиками и живым ASCII-срезом | *(интерактивно в терминале)* |

## Запуск

```bash
# Интерактивные real-time демо
python3 examples/realtime_studio.py
python3 examples/realtime_cli_race.py

# Офлайн-демо с сохранением графиков
python3 examples/demo_01_basis_gallery.py
python3 examples/demo_02_symbolic_and_grid.py
python3 examples/demo_03_architectures_showcase.py
python3 examples/demo_04_comparison_benchmark.py
```
