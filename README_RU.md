# mlx-KANs

[English](README.md) | **Русский**

Пакет `mlx-KANs` реализует сети Колмогорова–Арнольда (KAN) для Apple Silicon на базе MLX с кастомными Metal-кернелами и расширением на C/Accelerate. В него входят 14 семейств базисных функций KAN и составные модули для обучения и инференса на macOS. В C-части также есть функции для уточнения B-сплайн сеток в `float64`, подбора простых символьных кривых и инференса на CPU через Accelerate.

## Требования

- macOS на Apple Silicon (M1–M4) с установленными Xcode Command Line Tools (`clang`, Metal, Accelerate)
- Python 3.10+, `mlx >= 0.20.0`, `numpy >= 1.24.0`

## Установка

```bash
pip install mlx-KANs
# или через uv
uv add mlx-KANs
```

Из исходников:

```bash
git clone https://github.com/Shuril/mlx-KANs.git
cd mlx-KANs
pip install --no-build-isolation -e .
```

Опциональная сборка отдельной динамической C-библиотеки (`libmlx_kans.dylib`):

```bash
make
```

## Поддерживаемые варианты KAN и модули

Все слои наследуются от `mlx.nn.Module` и поддерживают обучение через автодифференцирование MLX (`mlx.nn.value_and_grad`, `mlx.optimizers`) с использованием кастомных Metal-кернелов для прямого и обратного (VJP) проходов.

| Семейство | Классы | Ключ `variant` (`KANLinear` / `KAN`) | Особенности |
|---|---|---|---|
| B-Spline | `BSplineKANLayer` | `"bspline"` | Разреженный Cox–de Boor ($G \ge 1$, $k \in [1, 15]$), `update_grid`, `extend_grid` |
| Gaussian RBF | `FastKANLayer` | `"fast"`, `"rbf"` | Фиксированные или обучаемые центры/масштабы, общая или per-input сетка, опциональный LayerNorm |
| RSWAF | `FasterKANLayer` | `"faster"`, `"rswaf"` | Базис $\mathrm{sech}^2((x - c) / h)$ |
| ReLU-KAN | `ReLUKANLayer` | `"relu"` | Квадратичный ReLU-базис с компактным носителем |
| Чебышёв | `ChebyKANLayer` | `"cheby1"`, `"cheby2"` | Полиномы 1-го рода $T_n(\tanh x)$ и 2-го рода $U_n(\tanh x)$ |
| Якоби / Лежандр / Гегенбауэр | `JacobiKANLayer`, `LegendreKANLayer`, `GegenbauerKANLayer` | `"jacobi"`, `"legendre"`, `"gegenbauer"` | Трёхчленная рекурсия на $\tanh(x)$ ($\alpha, \beta > -1$; Гегенбауэр $\lambda > -0.5, \lambda \neq 0$) |
| Эрмит | `HermiteKANLayer` | `"hermite_prob"`, `"hermite_phys"` | Неограниченная область, опциональная нормировка $1/\sqrt{n!}$ / $1/\sqrt{2^n n!}$ |
| Лагерр | `LaguerreKANLayer` | `"laguerre"` | $L_n^{(\alpha)}(\mathrm{softplus}(x))$ с опциональным демпфированием $e^{-z/2}$ |
| Бернштейн | `BernsteinKANLayer` | `"bernstein"` | Алгоритм де Кастельжо на $\sigma(x)$ |
| Фурье | `FourierKANLayer` | `"fourier"` | Гармоники $\cos(kx), \sin(kx)$ для $k = 1 \dots G$ через рекуррентный поворот |
| Вейвлеты | `WavKANLayer` | `"wav"` | Обучаемые $(\mu, s)$ на ребро: `mexican_hat`, `morlet`, `dog`, `shannon` |
| Групповые рациональные (KAT) | `RationalActivation`, `GRKANLayer` | `"rational"`, `"kat"` | Безопасная Паде-аппроксимация $P_g(x) / (1 + \lvert S_g(x) \rvert)$ |
| Мультипликативные (KAN 2.0) | `MultKANLayer` | - | Аддитивные и мультипликативные узлы поверх любого `KANLinear` |
| Свёртки | `KANConv1d`, `KANConv2d` | - | NLC / NHWC Metal `im2col` и gather-реализация `col2im` VJP |
| Трансформер и рекуррентные | `KATFFN`, `KANAttention`, `KATBlock`, `KANGRUCell`, `KANGRU` | - | Блоки для последовательностей и внимания |
| Контейнеры и LUT-инференс | `KAN`, `BakedLUTKANLayer`, `BakedKAN` | - | Многослойная сеть и опциональное запекание рёбер в таблицу (линейная или кубическая Catmull-Rom интерполяция) |

## Использование

### Обучение и уточнение сетки

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_kans import KAN

model = KAN([2, 8, 1], variant="bspline", grid_size=4, spline_order=3)
x = mx.random.uniform(-1.0, 1.0, shape=(256, 2))
y = mx.sin(3.14159 * x[:, 0:1]) + 0.5 * (x[:, 1:2] ** 2)

opt = optim.AdamW(learning_rate=2e-2)
loss_and_grad = nn.value_and_grad(
    model,
    lambda m, a, b: mx.mean((m(a) - b) ** 2) + 1e-4 * m.regularization_loss(),
)

for _ in range(150):
    loss, grads = loss_and_grad(model, x, y)
    opt.update(model, grads)
    mx.eval(model.parameters(), opt.state)

# Опционально: увеличить разрешение B-сплайн сетки с сохранением выученной функции
model.extend_grid(new_grid_size=10, x=x)

# Опционально: подобрать простые аналитические функции к выученному ребру (на C)
fits = model.layers[0].suggest_symbolic(in_idx=0, out_idx=0, x_range=(-1.0, 1.0), top_k=3)
```

### Бэкенды и таблицы поиска (LUT)

По умолчанию (`backend="auto"`) слои работают на Metal GPU (`float32`, `float16` или `bfloat16`) и при обучении, и при инференсе. На малых батчах накладные расходы на запуск Metal могут превышать сами вычисления — в таком случае быстрее вызвать `layer.forward_amx(x)`, `model.forward_amx(x)` или задать `backend="amx"`, чтобы выполнить `float32`-инференс на CPU через ARM64 NEON и Apple Accelerate. После обучения аддитивную модель также можно перевести в набор одномерных таблиц поиска (по одной на ребро) с помощью `model.compile_for_inference(lut_size=256, calibration_x=x, interp="cubic", backend="metal" | "amx")` с линейной или кубической интерполяцией Catmull-Rom.

```python
# Инференс на CPU / Accelerate
y_cpu = model.forward_amx(x)

# Инференс через запечённый LUT (Metal или NEON)
baked = model.compile_for_inference(lut_size=256, calibration_x=x, interp="linear")
y_baked = baked(x)
```

### C API

Заголовочный файл [include/mlx_kans.h](include/mlx_kans.h) предоставляет C11-интерфейс для расчёта B-сплайнов, адаптации сетки и Cholesky-солвера, подбора символических функций, NEON-оценки важности рёбер, CPU/Accelerate проходов и прямых Objective-C обёрток над Metal.

## Тестирование

```bash
pytest tests/
python3 examples/quickstart.py
```

## Ограничения

Metal-код работает только на macOS с Apple Silicon. В CI на Linux собирается и тестируется только часть на C11/CPU (без Metal и Accelerate). Бэкенд `amx` и методы `forward_amx()` поддерживают только `float32`-инференс без расчёта градиентов, поэтому при обучении оставляйте `backend="auto"`.

В полиномиальных слоях KAN поддерживаются степени до `32`, но на больших входах и высоких степенях (особенно у ненормированных полиномов Эрмита и Лагерра) возможно переполнение.

Методы `compile_for_inference()` и `bake_lut()` работают только для слоёв, которые суммируют одномерные функции на рёбрах (то есть не для `MultKANLayer`), а значения за пределами `[x_min, x_max]` обрезаются. Функция `suggest_symbolic()` просто перебирает 16 элементарных функций по сетке и подходит для быстрой проверки.

## Цитирование

```bibtex
@software{mlx_kans2026,
  title  = {mlx-KANs: Kolmogorov-Arnold Networks for Apple Silicon with MLX, Metal, and C},
  author = {Alferov, Alexander},
  year   = {2026},
  url    = {https://github.com/Shuril/mlx-KANs}
}
```

Если вы используете конкретный вариант KAN, пожалуйста, цитируйте его оригинальную статью из списка ниже.

## Источники и благодарности

В библиотеке реализованы архитектуры, формулировки и алгоритмы из следующих статей и проектов:

- **KAN (B-Spline KAN)**: Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou, and M. Tegmark, *"KAN: Kolmogorov-Arnold Networks"*, [arXiv:2404.19756](https://arxiv.org/abs/2404.19756), 2024.
- **KAN 2.0 и MultKAN**: Z. Liu, P. Ma, Y. Wang, W. Matusik, and M. Tegmark, *"KAN 2.0: Kolmogorov-Arnold Networks Meet Science"*, [arXiv:2408.10205](https://arxiv.org/abs/2408.10205), 2024.
- **FastKAN (Gaussian RBF)**: Z. Li, *"Kolmogorov-Arnold Networks are Radial Basis Function Networks"*, [arXiv:2405.06721](https://arxiv.org/abs/2405.06721), 2024.
- **FasterKAN (RSWAF)**: A. Delis, *FasterKAN*, [github.com/AthanasiosDelis/faster-kan](https://github.com/AthanasiosDelis/faster-kan), 2024.
- **ReLU-KAN**: Q. Qiu, T. Zhu, H. Gong, L. Chen, and H. Ning, *"ReLU-KAN: New Kolmogorov-Arnold Networks that Only Need Matrix Addition, Dot Multiplication, and ReLU"*, [arXiv:2406.02075](https://arxiv.org/abs/2406.02075), 2024.
- **ChebyKAN**: Sidharth SS, Keerthana AR, Gokul R, and Anas KP, *"Chebyshev Polynomial-Based Kolmogorov-Arnold Networks: An Efficient Architecture for Nonlinear Function Approximation"*, [arXiv:2405.07200](https://arxiv.org/abs/2405.07200), 2024.
- **Jacobi / Ортогональные полиномиальные KAN**: A. A. Aghaei, *"fKAN: Fractional Kolmogorov-Arnold Networks with Trainable Jacobi Basis Functions"*, [arXiv:2406.07456](https://arxiv.org/abs/2406.07456), 2024.
- **FourierKAN**: J. Xu et al., *"FourierKAN-GCF: Fourier Kolmogorov-Arnold Network — An Effective and Efficient Feature Transformation for Graph Collaborative Filtering"*, [arXiv:2406.01034](https://arxiv.org/abs/2406.01034), 2024.
- **Wav-KAN**: Z. Bozorgasl and H. Chen, *"Wav-KAN: Wavelet Kolmogorov-Arnold Networks"*, [arXiv:2405.12832](https://arxiv.org/abs/2405.12832), 2024.
- **Kolmogorov-Arnold Transformer (KAT / GR-KAN)**: X. Yang and X. Wang, *"Kolmogorov-Arnold Transformer"*, ICLR 2025, [arXiv:2409.10594](https://arxiv.org/abs/2409.10594).
- **Convolutional KAN**: A. D. Bodner, A. S. Tepsich, J. N. Spolski, and S. Pourteau, *"Convolutional Kolmogorov-Arnold Networks"*, [arXiv:2406.13155](https://arxiv.org/abs/2406.13155), 2024.
- **efficient-kan**: Blealtan, *efficient-kan*, [github.com/Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan), 2024.
- **MLX**: Apple Machine Learning Research, *MLX: An array framework for Apple silicon*, [github.com/ml-explore/mlx](https://github.com/ml-explore/mlx).
- **Алгоритмы B-сплайнов**: L. Piegl and W. Tiller, *The NURBS Book* (2nd ed.), Springer, 1997 (вычисление интервалов, базиса и производных по Коксу–де Буру).

## Лицензия

MIT (см. [LICENSE](LICENSE)).
