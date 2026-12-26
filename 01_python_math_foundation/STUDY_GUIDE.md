# Project 01 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Python + Math Foundation (Start here. Tick each box only after you can explain it + code it from memory.)

> Companions: `README.md` (project), `REFERENCES.md` (repos/courses), `main.py` (code for every item below).

---

## 1. CONCEPT MAP
```
Python
 ├── Basics: types, operators, control flow, functions, collections, comprehensions
 ├── Intermediate: OOP, exceptions, files/JSON, modules, generators, decorators, typing
 └── Engineering: virtual env, pip, pathlib, argparse, Git, Big-O basics
Math for AI
 ├── Linear Algebra: vectors, matrices, dot, matmul, norms, span, rank, inverse, eig, SVD
 ├── Calculus: derivative, partial, gradient, chain rule, Jacobian/Hessian, gradient descent
 ├── Probability: events, conditional, Bayes, random variables, distributions, LLN, CLT
 └── Statistics: mean/median/variance/std, z-score, percentiles, sampling, correlation, hypothesis testing
```

---

## 2. PYTHON - CONCEPTS

### 2.1 Basics
| Concept | What to know | Example |
|---|---|---|
| Types | int, float, str, bool, None; mutable (list, dict, set) vs immutable (int, str, tuple) | `type(3.14)` |
| Operators | `+ - * / // % **`, comparison, `and or not`, `in`, `is` (identity vs `==` equality) | `7 // 2 == 3` |
| Strings | indexing, slicing `s[::-1]`, f-strings `f"{x:.2f}"`, `.split()`, `.join()`, `.strip()` | `"a,b".split(",")` |
| Collections | list (ordered), tuple (immutable), dict (key→value, O(1) lookup), set (unique) | `{"a": 1}` |
| Comprehensions | `[x*x for x in xs if x > 0]`, dict/set comprehension | faster + Pythonic |
| Functions | default args, `*args`, `**kwargs`, keyword-only args, lambda, closures | `def f(*args, **kw)` |
| Iteration | `for`, `while`, `enumerate`, `zip`, `range`, `break/continue/else` | `for i, v in enumerate(xs)` |
| Built-ins | `map`, `filter`, `sorted(key=...)`, `sum`, `min/max`, `any/all`, `len`, `range` | `sorted(xs, key=abs)` |

### 2.2 Intermediate
- **OOP:** class, `__init__`, `self`, instance vs class attributes, methods, inheritance, `@staticmethod`/`@classmethod`/`@property`, dunder methods (`__repr__`, `__add__`, `__len__`, `__matmul__`), dataclasses.
- **Exceptions:** `try / except / else / finally`, `raise`, custom exception classes; never swallow errors silently.
- **Files:** `open(..., encoding="utf-8")`, `with` context manager, `pathlib.Path.read_text/write_text`, JSON `json.load/dump`, CSV.
- **Modules:** `import`, `from x import y`, `if __name__ == "__main__":`, packages (`__init__.py`), `argparse` CLI.
- **Generators/iterators:** `yield`, lazy evaluation, `next()`, memory efficiency.
- **Decorators:** function that wraps a function (`@timer`, `@lru_cache`); understand closures first.
- **Typing:** `def f(x: int) -> str:`, `list[int]`, `Optional`, `|`.
- **Virtual environments:** `python -m venv .venv`, activate, `pip install -r requirements.txt`, `pip freeze`.
- **Big-O basics:** O(1) dict lookup, O(n) list scan, O(n log n) sort, O(n²) nested loop, O(2ⁿ) naive recursion.

### 2.3 Python gotchas you MUST know
1. Mutable default argument: `def f(x=[])` is shared across calls -> use `None`.
2. `is` compares identity, `==` compares value.
3. Shallow vs deep copy (`list.copy()`, `copy.deepcopy`).
4. Floating point: `0.1 + 0.2 != 0.3`; use `math.isclose`.
5. Loop variable late binding in closures (`lambda` in loops).
6. `dict` preserves insertion order (3.7+); `set` is unordered.

---

## 3. LINEAR ALGEBRA - CONCEPTS & ALGORITHMS

| Concept | Key idea / formula | Why it matters in AI |
|---|---|---|
| Scalar / vector / matrix / tensor | rank 0/1/2/n arrays; `shape` | all data is tensors (batch × features) |
| Vector ops | add, scalar multiply, elementwise | feature scaling, embeddings |
| **Dot product** | `a·b = Σ aᵢbᵢ = ‖a‖‖b‖cosθ` | neuron = weighted sum, attention scores |
| L1 norm | `‖x‖₁ = Σ|xᵢ|` | Lasso regularization, sparse |
| L2 norm | `‖x‖₂ = √(Σxᵢ²)` | Euclidean length, Ridge, normalization |
| L∞ norm | `max|xᵢ|` | max-error metrics |
| Normalization | `x / ‖x‖` -> unit vector | cosine similarity, embedding search |
| Cosine similarity | `(a·b)/(‖a‖‖b‖)` | RAG retrieval, recommendations |
| Orthogonality | `a·b = 0` | independent directions, PCA components |
| **Matrix multiply** | `C[i,j] = Σₖ A[i,k]B[k,j]`; cost O(n³) naive | linear layers, batch processing |
| Transpose | `Aᵀ[i,j] = A[j,i]`; `(AB)ᵀ = BᵀAᵀ` | backprop, attention `QKᵀ` |
| Identity / inverse | `AI = A`, `AA⁻¹ = I`; only square full-rank | solving linear systems, least squares |
| Determinant / rank / independence | det ≠ 0 ⇔ invertible; rank = independent rows/cols | multicollinearity, feature redundancy |
| Span / basis | set of vectors reachable by linear combinations | embeddings live in a vector space |
| **Eigen** | `Av = λv` (direction unchanged) | PCA, covariance structure, stability |
| **SVD** | `A = UΣVᵀ` works for any matrix | PCA, low-rank approximation, LoRA idea |
| Symmetric / orthogonal / positive definite | `A = Aᵀ`; `QᵀQ = I`; `xᵀAx > 0` | covariance, Hessian, kernels |
| Broadcasting (NumPy) | shapes align from the right (`(n,1)+(1,m)`) | vectorized code without loops |

**Practice:** implement `Vector.dot`, `Matrix.__matmul__` in `main.py` by hand; then do the same with NumPy and compare speed.

---

## 4. CALCULUS - CONCEPTS & ALGORITHMS

| Concept | Key idea / formula |
|---|---|
| Derivative | `f'(x) = lim(h→0) [f(x+h)−f(x)]/h` = slope = rate of change |
| Numerical derivative | central difference `(f(x+h)−f(x−h)) / 2h` |
| Partial derivative | derivative wrt one variable, others fixed |
| **Gradient** | vector of partial derivatives `∇f`; points to steepest ascent |
| Chain rule | `d/dx f(g(x)) = f'(g(x))·g'(x)` -> core of backprop |
| Jacobian / Hessian | matrix of first / second derivatives (J: vector-valued fn; H: curvature) |
| Critical points | `∇f = 0`: minima, maxima, saddle points |
| Convexity | any local min is global min; useful for optimization guarantees |
| **Gradient descent** | `x ← x − η∇f(x)`; η = learning rate |
| Learning rate effects | too small = slow; too large = diverge/oscillate |
| Batch / SGD / mini-batch | use all / one / a batch of samples per update |
| Momentum | `v ← βv + ∇f; x ← x − ηv` smooths updates |
| Adam | per-parameter adaptive steps (see Project 04) |
| Numerical gradient check | compares analytic gradient with finite differences |

**Algorithms to implement:** numerical derivative; 1D & 2D gradient descent; gradient-check utility.

---

## 5. PROBABILITY - CONCEPTS

| Concept | Formula / note |
|---|---|
| Sample space, event | set of outcomes / subset |
| Probability axioms | `0 ≤ P(A) ≤ 1`, `P(Ω) = 1`, union of disjoint adds |
| Complement | `P(not A) = 1 − P(A)` |
| Independent events | `P(A∩B) = P(A)P(B)` |
| Conditional probability | `P(A|B) = P(A∩B)/P(B)` |
| Multiplication rule | `P(A∩B) = P(A|B)P(B)` |
| Law of total probability | `P(B) = Σ P(B|Aᵢ)P(Aᵢ)` |
| **Bayes theorem** | `P(A|B) = P(B|A)P(A) / P(B)`; prior → posterior |
| Random variable | function mapping outcomes -> numbers; discrete (PMF) / continuous (PDF) |
| Expectation | `E[X] = Σ x P(x)` or `∫ x f(x) dx` |
| Variance / std | `Var(X) = E[(X−E[X])²]`, `σ = √Var` |
| Covariance / correlation | `Cov(X,Y) = E[(X−μx)(Y−μy)]`; correlation normalizes to [−1,1] |
| Bernoulli / Binomial | one trial p / n trials, k successes `C(n,k)pᵏ(1−p)ⁿ⁻ᵏ` |
| Categorical / Multinomial | K outcomes, softmax output |
| Uniform / Normal | flat density / `N(μ, σ²)` bell curve (68-95-99.7 rule) |
| Poisson / Exponential | counts per interval / waiting time |
| Beta | conjugate prior for Bernoulli (used in Thompson sampling) |
| Law of Large Numbers | sample mean -> true mean as n grows |
| Central Limit Theorem | sum/mean of many i.i.d. vars ≈ Normal |
| Entropy | `H = −Σ p log p` (uncertainty) |
| Cross-entropy / KL | `CE(p,q) = −Σ p log q`; `KL(p‖q) = CE − H` (classification loss) |

**Practice:** spam-filter Bayes example, coin-flip LLN simulation, `normal_pdf` in `main.py`.

---

## 6. STATISTICS - CONCEPTS & TECHNIQUES

| Concept | Note / formula |
|---|---|
| Mean / median / mode | sensitive to outliers / robust / most frequent |
| Variance (sample) | `Σ(x−x̄)²/(n−1)`; population divides by n |
| Std / standard error | `σ` spread; `SE = s/√n` spread of sample mean |
| Percentiles / IQR | `IQR = Q3 − Q1`; outlier rule: `< Q1−1.5IQR` or `> Q3+1.5IQR` |
| Z-score | `z = (x−μ)/σ`; standardization; \|z\|>3 outlier hint |
| Skewness / kurtosis | asymmetry / tail heaviness of distribution |
| Normalization vs standardization | scale to [0,1] vs mean 0 std 1 |
| Population vs sample | whole group vs subset |
| Sampling bias | non-representative data -> wrong conclusions |
| Correlation (Pearson/Spearman) | linear / monotonic relation; **correlation ≠ causation** |
| Hypothesis testing | H₀ vs H₁, test statistic, p-value, significance α |
| t-test / chi-square | compare means / categorical association (concept) |
| Confidence interval | plausible range for a population parameter |

---

## 7. ALGORITHM / TECHNIQUE SHEET (what to be able to code)
| Technique | Input -> output | Complexity |
|---|---|---|
| Vector dot / norm / normalize | two vectors -> number / vector | O(d) |
| Matrix multiply (manual + NumPy) | `(m,n)@(n,p)` -> `(m,p)` | O(mnp) |
| Numerical derivative | f, x -> slope | O(1) calls |
| Gradient descent 1D/2D | f, ∇f, start, lr -> minimum | O(steps) |
| Bayes update | prior, likelihood, evidence -> posterior | O(1) |
| Monte Carlo simulation | random trials -> estimate | O(n) |
| Descriptive stats | list -> mean/median/var/std | O(n log n) sort |
| JSON history store (file I/O) | append record to `history.json` | O(1) append |

---

## 8. COMMON MISTAKES
1. Forgetting to normalize vectors before cosine similarity.
2. Using `h` too large/small in numerical derivative.
3. Learning rate too high -> gradient descent diverges.
4. Confusing population (`/n`) and sample (`/(n−1)`) variance.
5. Multiplying matrices with mismatched inner dimensions.
6. Treating correlation as causation.
7. Using `eval()` for calculator input (unsafe).

---

## 9. SELF-TEST (answer without looking)
1. Why is `a·b = ‖a‖‖b‖cosθ`? What does dot=0 mean?
2. Compute the gradient of `f(x,y) = x² + 2y²`.
3. Derive Bayes theorem from `P(A∩B) = P(A|B)P(B)`.
4. When does sample variance use n−1?
5. What does a z-score of +2 mean?
6. Why does `def f(x=[])` cause bugs?
7. What is the time complexity of matrix multiplication and of dict lookup?
8. Give an AI example where L2 normalization is used.

## 10. MASTERY CHECKLIST
- [ ] I can write Python OOP + exceptions + file I/O without help
- [ ] I can implement vector/matrix ops manually and with NumPy
- [ ] I can derive and code gradient descent for 1D and 2D functions
- [ ] I can explain Bayes theorem with a real example
- [ ] I can compute mean/median/variance/std/z-score by hand
- [ ] I can explain distributions (Bernoulli, Binomial, Normal, Poisson) and where they are used
- [ ] I can explain why variance uses n−1, and what LLN/CLT say
- [ ] I can do all "Your Turn" tasks in `main.py`
