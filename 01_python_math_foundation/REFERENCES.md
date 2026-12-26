# Project 01 - REFERENCES: Concept-by-Concept (Python + Math Foundation)

> **இந்த file-ஐ எப்படி use பண்றது:**
> `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே **verified reference link** கொடுத்திருக்கேன்.
> 1. Study Guide-ல ஒரு concept படிங்க -> 2. இங்கே அந்த row-ல இருக்கிற link-ஐ திறந்து படிங்க / code run பண்ணுங்க -> 3. `main.py`-ல அதே concept-ஐ நீங்களே code பண்ணுங்க -> 4. Study Guide checklist-ல tick பண்ணுங்க.
> Study Guide-ல இருக்கிற numbering (2, 3, 4, 5, 6) இங்கேயும் அதே order-ல இருக்கு.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Python Basics & Intermediate (Study Guide section 2)

| Concept / Technique | GitHub project / code | Docs / tutorial / video |
|---|---|---|
| Types, operators, strings, collections, comprehensions, iteration, built-ins | [Asabeneh/30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python), [Pierian-Data/Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | [Official Python Tutorial](https://docs.python.org/3/tutorial/), [Real Python](https://realpython.com) |
| Functions: default args, `*args`/`**kwargs`, lambda, closures | [Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp), [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | [Python Tutorial - Functions](https://docs.python.org/3/tutorial/) |
| Generators, iterators, decorators, `map`/`filter` | [Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | [Functional Programming HOWTO](https://docs.python.org/3/howto/functional.html) |
| OOP: classes, `self`, inheritance, dunder methods, `@property`, dataclasses | [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python), [Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | [Python Tutorial - Classes](https://docs.python.org/3/tutorial/), [Real Python](https://realpython.com) |
| Exceptions: `try/except/else/finally`, `raise`, custom exceptions | [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | [Python Tutorial - Errors and Exceptions](https://docs.python.org/3/tutorial/) |
| Files: `open`, `with`, `pathlib`, JSON `load/dump` | [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | [json](https://docs.python.org/3/library/json.html), [pathlib](https://docs.python.org/3/library/pathlib.html), [Real Python](https://realpython.com) |
| Modules, `__main__`, packages, `venv`, `pip`, `argparse` | [Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | [Python Tutorial - Modules / Virtual Environments](https://docs.python.org/3/tutorial/) |
| Typing annotations | [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | [Python Tutorial](https://docs.python.org/3/tutorial/), [Real Python](https://realpython.com) |
| Big-O basics | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (prerequisite lessons) | [Big-O Cheat Sheet](https://www.bigocheatsheet.com) |
| Python gotchas (mutable defaults, `is` vs `==`, shallow/deep copy, float `0.1+0.2`) | [Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | [Real Python](https://realpython.com) |
| Practice: Python + ML code style | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [Kaggle Learn - Intro to Programming](https://www.kaggle.com/learn/intro-to-programming) |

### 1.2 Linear Algebra (Study Guide section 3)

| Concept / Algorithm | GitHub project / code | Docs / tutorial / video |
|---|---|---|
| Scalar / vector / matrix / tensor, `shape`, array creation, indexing | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy: Absolute Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html), [3Blue1Brown - Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) |
| Dot product, L1/L2/L∞ norms, normalization, cosine similarity, orthogonality | [fastai/numerical-linear-algebra](https://github.com/fastai/numerical-linear-algebra), [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io) | [NumPy linalg routines](https://numpy.org/doc/stable/reference/routines.linalg.html), [3Blue1Brown - Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra) |
| Matrix multiply, transpose, identity, inverse, determinant, rank, span/basis | [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io), [fastai/numerical-linear-algebra](https://github.com/fastai/numerical-linear-algebra) | [Khan Academy - Linear Algebra](https://www.khanacademy.org/math/linear-algebra), [NumPy linalg](https://numpy.org/doc/stable/reference/routines.linalg.html) |
| Eigenvalues/eigenvectors, SVD, symmetric/orthogonal/positive definite matrices | [fastai/numerical-linear-algebra](https://github.com/fastai/numerical-linear-algebra), [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io) | [3Blue1Brown - Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), [NumPy linalg](https://numpy.org/doc/stable/reference/routines.linalg.html) |
| Broadcasting (NumPy) | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy Broadcasting Guide](https://numpy.org/doc/stable/user/basics.broadcasting.html) |

### 1.3 Calculus & Optimization (Study Guide section 4)

| Concept / Algorithm | GitHub project / code | Docs / tutorial / video |
|---|---|---|
| Derivative, numerical (central-difference) derivative | [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io) | [3Blue1Brown - Calculus](https://www.3blue1brown.com/topics/calculus) |
| Partial derivative, gradient, Jacobian, Hessian, critical points, convexity | [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io), [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [3Blue1Brown - Calculus](https://www.3blue1brown.com/topics/calculus), [Dive into Deep Learning](https://d2l.ai) |
| Chain rule (bridge to backpropagation) | [karpathy/micrograd](https://github.com/karpathy/micrograd) | [3Blue1Brown - Neural Networks](https://www.3blue1brown.com/topics/neural-networks), [PyTorch Autograd docs](https://pytorch.org/docs/stable/autograd.html) |
| Gradient descent, learning rate effects, batch / SGD / mini-batch | [karpathy/micrograd](https://github.com/karpathy/micrograd), [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [3Blue1Brown - Neural Networks](https://www.3blue1brown.com/topics/neural-networks), [Dive into Deep Learning](https://d2l.ai) |
| Momentum, Adam, gradient checking | [ageron/handson-ml3](https://github.com/ageron/handson-ml3), [karpathy/micrograd](https://github.com/karpathy/micrograd) | [PyTorch Optim docs](https://pytorch.org/docs/stable/optim.html), [TensorFlow Playground](https://playground.tensorflow.org) |

### 1.4 Probability (Study Guide section 5)

| Concept / Algorithm | GitHub project / code | Docs / tutorial / video |
|---|---|---|
| Sample space, axioms, complement, independence, conditional probability, total probability, **Bayes theorem** | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [Seeing Theory (visual probability)](https://seeing-theory.brown.edu), [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability) |
| Random variables, expectation, variance, covariance, correlation | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability), [SciPy Stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html) |
| Distributions: Bernoulli, Binomial, Categorical, Uniform, Normal, Poisson, Exponential, Beta | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [SciPy Stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html), [Seeing Theory](https://seeing-theory.brown.edu) |
| Law of Large Numbers, Central Limit Theorem (Monte Carlo simulation) | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [Seeing Theory](https://seeing-theory.brown.edu), [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability) |
| Entropy, cross-entropy, KL divergence | [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io) | [Deep Learning Book](https://www.deeplearningbook.org), [Dive into Deep Learning](https://d2l.ai) |

### 1.5 Statistics (Study Guide section 6)

| Concept / Technique | GitHub project / code | Docs / tutorial / video |
|---|---|---|
| Mean, median, mode, variance (n vs n-1), std, standard error, percentiles, IQR, z-score, skewness/kurtosis | [ProbML/pyprobml](https://github.com/ProbML/pyprobml), [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [SciPy Stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html), [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability) |
| Normalization vs standardization | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | [scikit-learn - Preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html) |
| Sampling bias, correlation (Pearson/Spearman), correlation != causation | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [Seeing Theory](https://seeing-theory.brown.edu), [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability) |
| Hypothesis testing, p-value, t-test, chi-square, confidence intervals | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [SciPy Stats reference](https://docs.scipy.org/doc/scipy/reference/stats.html), [Khan Academy - Statistics & Probability](https://www.khanacademy.org/math/statistics-probability) |

### 1.6 Algorithm / Technique Sheet (Study Guide section 7) - what to code yourself

| Technique (in `main.py`) | Reference implementation | Docs |
|---|---|---|
| Vector dot / norm / normalize, matrix multiply (manual + NumPy) | [fastai/numerical-linear-algebra](https://github.com/fastai/numerical-linear-algebra), [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | [NumPy linalg](https://numpy.org/doc/stable/reference/routines.linalg.html) |
| Numerical derivative, gradient descent 1D/2D, gradient check | [karpathy/micrograd](https://github.com/karpathy/micrograd) | [3Blue1Brown - Calculus](https://www.3blue1brown.com/topics/calculus), [PyTorch Autograd](https://pytorch.org/docs/stable/autograd.html) |
| Bayes update, Monte Carlo simulation, descriptive stats | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | [SciPy Stats](https://docs.scipy.org/doc/scipy/reference/stats.html), [Seeing Theory](https://seeing-theory.brown.edu) |
| JSON history store (file I/O), safe calculator (no `eval`) | [30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | [json](https://docs.python.org/3/library/json.html), [pathlib](https://docs.python.org/3/library/pathlib.html) |

> **Common mistakes & Self-test** (Study Guide sections 8-9): answer them first, then check your understanding against the docs above. If you cannot explain a mistake, open the linked reference for that concept again.

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [Asabeneh/30-Days-Of-Python](https://github.com/Asabeneh/30-Days-Of-Python) | Python basics -> OOP -> files, day by day |
| Beginner | [Pierian-Data/Complete-Python-3-Bootcamp](https://github.com/Pierian-Data/Complete-Python-3-Bootcamp) | Jupyter notebooks: basics, OOP, errors |
| Beginner | [microsoft/ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) | ML prerequisites + high-level AI picture |
| Beginner | [karpathy/micrograd](https://github.com/karpathy/micrograd) | ~150-line autograd: math (derivatives) -> real code |
| Intermediate | [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | Ch.1-2: end-to-end ML with NumPy/sklearn math |
| Intermediate | [jakevdp/PythonDataScienceHandbook](https://github.com/jakevdp/PythonDataScienceHandbook) | NumPy arrays, vectorization, pandas (bridge to Project 02) |
| Advanced | [fastai/numerical-linear-algebra](https://github.com/fastai/numerical-linear-algebra) | Vectors, matrices, SVD, PCA in notebooks |
| Advanced | [mml-book/mml-book.github.io](https://github.com/mml-book/mml-book.github.io) | Free *Mathematics for Machine Learning* book + notebooks |
| Advanced | [ProbML/pyprobml](https://github.com/ProbML/pyprobml) | Probabilistic ML: distributions, Bayes, statistics |

---

## 3. OTHER SOURCES

- **3Blue1Brown** - Linear Algebra: https://www.3blue1brown.com/topics/linear-algebra | Calculus: https://www.3blue1brown.com/topics/calculus | Neural Networks: https://www.3blue1brown.com/topics/neural-networks
- **Khan Academy** - Linear Algebra: https://www.khanacademy.org/math/linear-algebra | Statistics & Probability: https://www.khanacademy.org/math/statistics-probability
- **Seeing Theory** - visual probability & statistics: https://seeing-theory.brown.edu
- **TensorFlow Playground** - tune a tiny neural net in the browser: https://playground.tensorflow.org
- **Big-O Cheat Sheet**: https://www.bigocheatsheet.com
- **Kaggle Learn** - Intro to Programming: https://www.kaggle.com/learn/intro-to-programming
- **Python docs** - https://docs.python.org/3/tutorial/ | **Real Python** - https://realpython.com
- **SciPy stats** - https://docs.scipy.org/doc/scipy/reference/stats.html | **NumPy** - https://numpy.org/doc/stable/user/absolute_beginners.html
- **Deep Learning Book** (free HTML) - https://www.deeplearningbook.org | **Dive into Deep Learning** - https://d2l.ai
- **YouTube** - 3Blue1Brown: https://www.youtube.com/@3blue1brown | StatQuest: https://www.youtube.com/@statquest | Andrej Karpathy: https://www.youtube.com/@AndrejKarpathy

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. How classes are structured (`__init__`, methods, `__repr__`, dunder operators).
2. How errors are raised/caught with clear messages.
3. Manual loops vs NumPy vectorization (and the speed difference).
4. How gradient descent behaves with different learning rates (diverge vs converge).
5. How formulas from the book map 1:1 to code lines.

## 5. FIND MORE YOURSELF
- GitHub search: `python oop exercises`, `linear algebra numpy tutorial`, `gradient descent from scratch python`, `bayes theorem python example`
- Kaggle Learn tracks: https://www.kaggle.com/learn
