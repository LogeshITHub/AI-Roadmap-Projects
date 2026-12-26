# Project 01 - Python + Math Foundation Lab

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Build a CLI "Smart Calculator & Math Lab" that covers *every* foundation concept you need before AI.

## Concepts covered
- **Python basics:** variables, types, functions, conditionals, loops, lists/dicts, list comprehension
- **OOP:** classes, methods, `__init__`, operator overloading (`__add__`, `__matmul__`)
- **Error handling:** `try/except`, raising custom errors (divide by zero, bad operator)
- **File I/O:** JSON read/write to store calculator history
- **Strings & formatting:** f-strings, `argparse` CLI
- **Linear algebra:** vectors, vector add, dot product, L2 norm, matrix multiply (implemented manually)
- **Calculus:** numerical derivative, partial derivatives, gradient descent (1D and 2D)
- **Probability:** basic probability, complement, Bayes theorem (spam filter example), law of large numbers (simulation)
- **Statistics:** mean, median, variance, standard deviation, normal distribution PDF

## Files
- `main.py` - the whole project (standard library only, no pip installs needed)
- `requirements.txt` - empty (stdlib only)

## How to run
```powershell
python main.py                 # full guided demo of every concept
python main.py --interactive   # interactive calculator + matrix multiply
```

## What you will see
Sections printed one by one: Python basics -> Linear algebra -> Calculus -> Probability -> Statistics,
with the results of each calculation, ending with `history.json` being created.

## Your Turn (do these after running)
1. Add `power` and `modulo` operators to the calculator.
2. Add `__sub__` and `__mul__` to the `Vector` class.
3. Change gradient descent learning rate to `1.0` and see what happens (watch it diverge!).
4. Add median + mode + z-score to the statistics section.
5. Add a `--stats <file>` option that reads `history.json` and prints how many calculations you made.

## Interview questions to answer
- Why do we normalize vectors? What does a dot product measure?
- What is the difference between derivative and gradient?
- What does Bayes theorem tell us in a spam filter?
