"""Project 01 - Python + Math Foundation Lab
=========================================
Covers:
  1. Python basics (functions, dicts, list comprehension)
  2. OOP (Vector, Matrix)
  3. Error handling + File I/O (calculator history in JSON)
  4. Linear algebra (vector ops, dot product, norm, matrix multiply)
  5. Calculus (numerical derivative, gradient descent)
  6. Probability (Bayes theorem, law of large numbers)
  7. Statistics (mean, median, variance, std, normal pdf)

Run:
  python main.py                -> full demo
  python main.py --interactive  -> interactive calculator
"""

import argparse
import json
import math
import random
from pathlib import Path

HISTORY_FILE = Path(__file__).with_name("history.json")


# ============================================================
# 1. PYTHON BASICS
# ============================================================
def greet(name: str = "Learner") -> str:
    return f"Hello {name}! Welcome to the AI Roadmap."


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b


def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b


OPERATORS = {"+": add, "-": subtract, "*": multiply, "/": divide}


def calculate(op: str, a: float, b: float) -> float:
    """Apply an operator with proper error handling."""
    if op not in OPERATORS:
        raise ValueError(f"Unknown operator: {op!r} (use + - * /)")
    return OPERATORS[op](a, b)


def save_history(record: dict) -> list:
    """Append a record to history.json (file I/O + JSON)."""
    history = []
    if HISTORY_FILE.exists():
        try:
            history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = []
    history.append(record)
    HISTORY_FILE.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


# ============================================================
# 2. OOP + 4. LINEAR ALGEBRA
# ============================================================
class Vector:
    """A small vector class to learn OOP + linear algebra together."""

    def __init__(self, values):
        self.values = [float(v) for v in values]

    def __len__(self):
        return len(self.values)

    def __add__(self, other: "Vector") -> "Vector":
        if len(self) != len(other):
            raise ValueError("Vectors must have the same length")
        # list comprehension: Pythonic way to build a new list
        return Vector([a + b for a, b in zip(self.values, other.values)])

    def __sub__(self, other: "Vector") -> "Vector":
        if len(self) != len(other):
            raise ValueError("Vectors must have the same length")
        return Vector([a - b for a, b in zip(self.values, other.values)])

    def __mul__(self, scalar: float) -> "Vector":
        return Vector([v * scalar for v in self.values])

    def dot(self, other: "Vector") -> float:
        """Dot product = sum of element-wise products."""
        if len(self) != len(other):
            raise ValueError("Vectors must have the same length")
        return sum(a * b for a, b in zip(self.values, other.values))

    def norm(self) -> float:
        """L2 norm = length of the vector."""
        return math.sqrt(self.dot(self))

    def normalize(self) -> "Vector":
        n = self.norm()
        if n == 0:
            raise ValueError("Cannot normalize a zero vector")
        return Vector([v / n for v in self.values])

    def __repr__(self):
        return f"Vector({self.values})"


class Matrix:
    """Matrix with manual multiplication (no NumPy, so you see the loops)."""

    def __init__(self, rows):
        self.rows = [[float(v) for v in row] for row in rows]
        if self.rows:
            width = len(self.rows[0])
            if any(len(r) != width for r in self.rows):
                raise ValueError("All rows must have the same length")

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def transpose(self) -> "Matrix":
        cols = list(zip(*self.rows))
        return Matrix([list(c) for c in cols])

    def __matmul__(self, other: "Matrix") -> "Matrix":
        r1, c1 = self.shape
        r2, c2 = other.shape
        if c1 != r2:
            raise ValueError(f"Cannot multiply {self.shape} @ {other.shape}")
        result = [[0.0] * c2 for _ in range(r1)]
        for i in range(r1):
            for j in range(c2):
                total = 0.0
                for k in range(c1):
                    total += self.rows[i][k] * other.rows[k][j]
                result[i][j] = total
        return Matrix(result)

    def __repr__(self):
        rows = "\n  ".join(str(r) for r in self.rows)
        return f"Matrix(shape={self.shape}):\n  {rows}"


# ============================================================
# 5. CALCULUS
# ============================================================
def numerical_derivative(f, x: float, h: float = 1e-6) -> float:
    """Central difference derivative: (f(x+h) - f(x-h)) / 2h."""
    return (f(x + h) - f(x - h)) / (2 * h)


def gradient_descent(f, df, start: float, lr: float = 0.1, steps: int = 60):
    """1D gradient descent: x <- x - lr * f'(x)."""
    x = start
    history = [x]
    for _ in range(steps):
        x = x - lr * df(x)
        history.append(x)
    return x, history


def gradient_descent_2d(f, grad_f, start=(0.0, 0.0), lr: float = 0.1, steps: int = 60):
    """2D gradient descent using partial derivatives."""
    x, y = start
    for _ in range(steps):
        gx, gy = grad_f(x, y)
        x -= lr * gx
        y -= lr * gy
    return x, y, f(x, y)


# ============================================================
# 6. PROBABILITY
# ============================================================
def bayes(prior: float, likelihood: float, evidence: float) -> float:
    """P(A|B) = P(B|A) * P(A) / P(B)."""
    if evidence == 0:
        raise ValueError("Evidence cannot be zero")
    return likelihood * prior / evidence


def simulate_coin_flips(n_flips: int, seed: int = 0):
    """Law of large numbers: as n grows, observed fraction -> true probability (0.5)."""
    rng = random.Random(seed)
    heads = 0
    checkpoints = []
    for i in range(1, n_flips + 1):
        if rng.random() < 0.5:
            heads += 1
        if i in (10, 100, 1000, n_flips):
            checkpoints.append((i, heads / i))
    return checkpoints


# ============================================================
# 7. STATISTICS
# ============================================================
def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2


def variance(xs, sample: bool = True):
    m = mean(xs)
    denom = (len(xs) - 1) if sample else len(xs)
    return sum((x - m) ** 2 for x in xs) / denom


def std(xs, sample: bool = True):
    return math.sqrt(variance(xs, sample))


def normal_pdf(x, mu=0.0, sigma=1.0):
    """Probability density of the normal distribution."""
    return (1 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * ((x - mu) / sigma) ** 2)


# ============================================================
# DEMO
# ============================================================
def section(title: str):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def run_demo():
    section("1. PYTHON BASICS + ERROR HANDLING")
    print(greet("Future AI Engineer"))
    print("5 + 3 =", calculate("+", 5, 3))
    print("5 / 0 ->", end=" ")
    try:
        calculate("/", 5, 0)
    except ZeroDivisionError as exc:
        print(f"caught error -> {exc}")
    try:
        calculate("^", 2, 3)
    except ValueError as exc:
        print(f"caught error -> {exc}")
    records = save_history({"demo": True, "note": "full demo run"})
    print(f"history.json now has {len(records)} record(s): {HISTORY_FILE.name}")

    section("2. OOP + LINEAR ALGEBRA")
    v1 = Vector([1, 2, 3])
    v2 = Vector([4, 5, 6])
    print("v1 =", v1, " v2 =", v2)
    print("v1 + v2 =", v1 + v2)
    print("v1 . v2 (dot) =", v1.dot(v2))
    print("||v1|| (norm) =", round(v1.norm(), 4))
    print("normalized v1 =", Vector([round(x, 4) for x in v1.normalize().values]))
    print("v1 is orthogonal to v2? dot == 0 ->", v1.dot(v2) == 0)

    A = Matrix([[1, 2], [3, 4]])
    B = Matrix([[5, 6], [7, 8]])
    print("A @ B =")
    print(A @ B)
    print("A^T =", A.transpose().rows)

    section("3. CALCULUS: DERIVATIVE + GRADIENT DESCENT")
    f = lambda x: x ** 2 - 6 * x + 5          # minimum at x = 3
    df = lambda x: 2 * x - 6
    print("f(x) = x^2 - 6x + 5  (true minimum at x = 3)")
    print("numerical f'(1) =", round(numerical_derivative(f, 1), 4), " exact =", df(1))
    print("numerical f'(5) =", round(numerical_derivative(f, 5), 4), " exact =", df(5))
    x_best, history = gradient_descent(f, df, start=0.0, lr=0.1, steps=60)
    print("gradient descent start=0.0 -> x =", round(x_best, 4), " f(x) =", round(f(x_best), 4))
    print("first 5 x values:", [round(v, 3) for v in history[:5]])

    # 2D example: f(x, y) = x^2 + 2y^2 -> minimum at (0, 0)
    f2 = lambda x, y: x ** 2 + 2 * y ** 2
    grad2 = lambda x, y: (2 * x, 4 * y)
    bx, by, bval = gradient_descent_2d(f2, grad2, start=(4.0, -3.0), lr=0.1, steps=60)
    print("2D gradient descent start=(4, -3) ->",
          f"x={bx:.4f}, y={by:.4f}, f={bval:.4f}")

    section("4. PROBABILITY: BAYES + LAW OF LARGE NUMBERS")
    p_spam = 0.30
    p_free_given_spam = 0.80
    p_free_given_ham = 0.10
    p_ham = 1 - p_spam
    p_free = p_free_given_spam * p_spam + p_free_given_ham * p_ham
    p_spam_given_free = bayes(p_spam, p_free_given_spam, p_free)
    print("Bayes spam filter: P(spam)=0.30, P('free'|spam)=0.80, P('free'|ham)=0.10")
    print("P('free') =", round(p_free, 4))
    print("P(spam | 'free') =", round(p_spam_given_free * 100, 2), "%")
    print("Coin flip simulation (true p = 0.5):")
    for flips, fraction in simulate_coin_flips(2000, seed=42):
        print(f"  after {flips:4d} flips -> heads fraction = {fraction:.4f}")

    section("5. STATISTICS")
    data = [12, 15, 14, 10, 18, 20, 15, 16, 13, 17]
    print("data =", data)
    print("mean   =", round(mean(data), 4))
    print("median =", median(data))
    print("variance (sample) =", round(variance(data), 4))
    print("std (sample)      =", round(std(data), 4))
    print("normal_pdf(0, 0, 1) =", round(normal_pdf(0), 4))
    print("normal_pdf(1, 0, 1) =", round(normal_pdf(1), 4))
    print("\nDone. Next: Project 02 - Data Science.")
    return history


def interactive_calculator():
    print("Interactive calculator. Example: 12 * 4   (type q to quit)")
    while True:
        try:
            text = input("calc> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"q", "quit", "exit"}:
            break
        parts = text.split()
        if len(parts) != 3:
            print("Format: number operator number  (e.g. 12 * 4)")
            continue
        a, op, b = parts
        try:
            result = calculate(op, float(a), float(b))
            print(f"= {result}")
            save_history({"expression": f"{a} {op} {b}", "result": result})
        except (ValueError, ZeroDivisionError) as exc:
            print(f"Error: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Project 01 - Python + Math Foundation Lab")
    parser.add_argument("--interactive", action="store_true", help="run interactive calculator")
    args = parser.parse_args()
    if args.interactive:
        interactive_calculator()
    else:
        run_demo()


if __name__ == "__main__":
    main()
