# 32-Bit Integer Addition Model in C (`add`)

A minimal, zero-dependency machine learning demo written in pure ISO C11. Instead of computing `a + b` directly, this program trains a single-neuron linear model (`add_model_t`) from scratch with batch gradient descent until it learns exact addition over 32-bit signed integers.

## Architecture

`add_model_t` is the simplest possible feedforward neural network: a **single-layer, single-neuron linear network** with two integer inputs (`a`, `b`), one bias term, no hidden layer, and an identity activation function (`f(z) = z`).

```mermaid
flowchart LR
    subgraph Input["Input Layer (int32_t)"]
        A["a (int32_t)"]
        B["b (int32_t)"]
        ONE["1 (bias input)"]
    end

    subgraph Neuron["Linear Neuron (IEEE-754 double)"]
        SUM["Σ  w1·a + w2·b + bias<br/>Identity activation: f(z) = z"]
    end

    subgraph Output["Output Stage"]
        RND["llround(pred)"]
        YHAT["y_hat (int32_t)<br/>Exact sum a + b"]
    end

    A -->|"w1 → 1.0"| SUM
    B -->|"w2 → 1.0"| SUM
    ONE -.->|"bias → 0.0"| SUM
    SUM -->|"pred (double)"| RND
    RND --> YHAT
```

### Why Linear Activation and `double` Precision?
- **Exact generalization outside the training range**: Bounded or piecewise activations (ReLU, sigmoid, tanh) would saturate or drift outside the small training grid `[-5, 5]`. A linear hypothesis space contains the exact global solution `f(a, b) = 1·a + 1·b + 0`, so it generalizes cleanly to any magnitude.
- **Exact 32-bit integer representation**: IEEE-754 `double` provides a 53-bit significand, which represents every 32-bit signed integer (`-2,147,483,648` to `2,147,483,647`) without rounding error prior to summation. Rounding the final prediction via `llround(3M)` yields exact integer sums across the entire non-overflowing `int32_t` domain.

## Mathematical Formulation & Training Dynamics

`add_model_train()` initializes `w1`, `w2`, and `bias` pseudo-randomly in `[-1.0, 1.0]` (`srand(42)`) and runs **500 epochs** of batch gradient descent (`lr = 0.04`) over all `N = 121` integer pairs in the centered grid `[-5, 5] × [-5, 5]`:

```text
L(w1, w2, bias) = (1 / N) * sum_{a=-5}^{5} sum_{b=-5}^{5} (w1*a + w2*b + bias - (a + b))^2

dL/dw1   = (2 / N) * sum( err * a )
dL/dw2   = (2 / N) * sum( err * b )
dL/dbias = (2 / N) * sum( err )

theta <- theta - lr * grad(L)
```

Because the grid is symmetric around zero, `a`, `b`, and `1` are mutually orthogonal, giving a diagonal Hessian with eigenvalues `2·E[a²] = 20` (for `w1`, `w2`) and `2·E[1] = 2` (for `bias`). With `lr = 0.04`:
- `w1` and `w2` shrink their error by a factor of `1 - 0.04 × 20 = 0.20` each epoch, converging to `1.0` within ~10 epochs.
- `bias` shrinks its error by a factor of `1 - 0.04 × 2 = 0.92` each epoch, decaying smoothly to `0.0` down to the IEEE-754 `double` floor.

### Exact Training Checkpoints (`seed = 42`, `lr = 0.04`)

| Epoch | `w1` | `w2` | `bias` | Training MSE |
| ---: | ---: | ---: | ---: | ---: |
| 0 (Init) | `-0.933060` | `-0.340072` | `0.381271` | `5.547050e+01` |
| 1 | `0.613388` | `0.731986` | `0.350770` | `2.336045e+00` |
| 10 | `0.999999802055` | `0.999999862777` | `0.165619897814` | `2.742995e-02` |
| 50 | `1.000000000000` | `1.000000000000` | `0.005896925026` | `3.477372e-05` |
| 100 | `1.000000000000` | `1.000000000000` | `0.000091204648` | `8.318288e-09` |
| 200 | `1.000000000000` | `1.000000000000` | `0.000000021817` | `4.759917e-16` |
| 350 | `1.000000000000` | `1.000000000000` | `0.000000000000` | `6.518839e-27` |
| 500 (Final) | `1.000000000000` | `1.000000000000` | `0.000000000000` | `2.281273e-34` |

## Project Files

| File | Description |
| :--- | :--- |
| `model.h` | Public `add_model_t` struct (24 bytes on the stack) and API declarations (`add_model_train`, `add_model_predict`). |
| `model.c` | Zero-allocation batch gradient descent trainer and `int32_t` inference function. |
| `main.c` | Minimal CLI driver supporting single-shot command-line arguments and interactive `stdin` pairs. |
| `test_model.c` | Automated unit tests covering zero, negative, large-magnitude, and 32-bit boundary sums. |
| `Makefile` | Build, test, and clean targets (`gcc -Wall -Wextra -Werror -O2 -std=c11 -lm`). |

## Build, Run & Test

From inside the `add/` directory:

```bash
# Build the CLI binary
make

# Build and run the unit test suite
make test

# Remove compiled binaries
make clean
```

### Usage

**Single-shot mode** (pass two 32-bit integers as arguments):

```bash
./add_model 12 7
# 19
```

**Interactive mode** (run with no arguments and enter pairs of integers, `Ctrl+D` to quit):

```bash
./add_model
# Trained weights: w1=1.000000, w2=1.000000, bias=0.000000
# Enter two integers (Ctrl+D to quit):
3 4
# 3 + 4 = 7
-10 25
# -10 + 25 = 15
```

## Verification Test Cases

`make test` verifies exact integer equality on the following cases in `test_model.c`:

| Test Category | Input `(a, b)` | Expected |
| :--- | :--- | ---: |
| Zero identity | `(0, 0)` | `0` |
| Small positive | `(2, 3)` | `5` |
| Mixed sign | `(-7, 4)` | `-3` |
| Both negative | `(-100, -250)` | `-350` |
| Large magnitude (OOD) | `(1000000, 2345678)` | `3345678` |
| Billion scale (OOD) | `(1000000000, 1000000000)` | `2000000000` |
| Upper 32-bit boundary | `(INT32_MAX, -1)` | `2147483646` |
| Lower 32-bit boundary | `(INT32_MIN, 1)` | `-2147483647` |

> **Note on integer overflow:** As with standard signed C arithmetic, `add_model_predict` assumes the mathematical sum `a + b` fits within `[INT32_MIN, INT32_MAX]`.
