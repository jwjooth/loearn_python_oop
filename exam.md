# Python OOP for Machine Learning — Task Sheet

**Series:** Object-Oriented Programming × ML  
**Format:** HackerRank-style (unambiguous I/O, clear constraints)  
**Stack:** Pure Python only (no NumPy, pandas, scikit-learn) unless stated

---

## 🟢 EASY — 5 Tasks

---

### E-1 — Vector Class with Operator Overloading

**Background:** Before building any ML model, you need a reliable vector abstraction.

**Task:** Implement a class `Vector` in a file `vector.py`.

**Requirements:**
```
class Vector:
    def __init__(self, data: list[float])
    def __add__(self, other: Vector) -> Vector      # element-wise
    def __sub__(self, other: Vector) -> Vector      # element-wise
    def __mul__(self, scalar: float) -> Vector      # scalar multiply
    def __len__(self) -> int
    def __str__(self) -> str                        # "Vector([1.0, 2.0, 3.0])"
    def dot(self, other: Vector) -> float
    def magnitude(self) -> float                    # Euclidean norm
    def normalize(self) -> Vector                   # unit vector
```

**Constraints:**
- `__add__` and `__sub__` must raise `ValueError("Vector lengths must match")` if sizes differ
- `normalize()` must raise `ValueError("Cannot normalize a zero vector")` if magnitude is 0
- All values stored and returned as `float`

**Example — exact expected output:**
```python
a = Vector([1.0, 2.0, 3.0])
b = Vector([4.0, 5.0, 6.0])

print(a + b)          # Vector([5.0, 7.0, 9.0])
print(a.dot(b))       # 32.0
print(len(a))         # 3
print(round(a.magnitude(), 4))   # 3.7417
print(a * 2)          # Vector([2.0, 4.0, 6.0])
```

---

### E-2 — ModelConfig with Property Validation

**Background:** Hyperparameter validation prevents silent bugs during training.

**Task:** Implement a class `ModelConfig` in `model_config.py`.

**Requirements:**
```
class ModelConfig:
    def __init__(self, learning_rate: float, epochs: int, batch_size: int)

    # All three must be @property with getter + setter
    learning_rate  -> float   # must be in range (0.0, 1.0] exclusive-inclusive
    epochs         -> int     # must be >= 1
    batch_size     -> int     # must be a power of 2: 1, 2, 4, 8, 16, 32, ...

    def summary(self) -> str  # returns formatted string, does NOT print
```

**Constraints:**
- Invalid setter call must raise `ValueError` with this exact message format:
  - `"learning_rate must be in (0.0, 1.0], got 0.0"`
  - `"epochs must be >= 1, got 0"`
  - `"batch_size must be a power of 2, got 6"`
- `summary()` returns (not prints) this exact format:
  ```
  ModelConfig(learning_rate=0.01, epochs=50, batch_size=32)
  ```

**Example — exact expected output:**
```python
cfg = ModelConfig(0.01, 50, 32)
print(cfg.summary())
# ModelConfig(learning_rate=0.01, epochs=50, batch_size=32)

cfg.batch_size = 6
# ValueError: batch_size must be a power of 2, got 6
```

---

### E-3 — Layer Inheritance

**Background:** Neural network layers share a common interface but have different behaviors.

**Task:** Implement in `layers.py`:

```
BaseLayer      (abstract — cannot be instantiated)
├── DenseLayer
└── DropoutLayer
```

**Requirements:**
```
class BaseLayer:
    def __init__(self, name: str)
    def forward(self, x: list) -> list     # raises NotImplementedError
    def __str__(self) -> str               # "DenseLayer(name='fc1')"

class DenseLayer(BaseLayer):
    def __init__(self, name: str, in_features: int, out_features: int)
    def forward(self, x: list) -> list     # returns list of zeros, length = out_features
    def param_count(self) -> int           # in_features * out_features + out_features

class DropoutLayer(BaseLayer):
    def __init__(self, name: str, rate: float)   # rate in [0.0, 1.0]
    def forward(self, x: list) -> list            # returns x unchanged (inference mode)
```

**Constraints:**
- Instantiating `BaseLayer` directly must raise `TypeError`
- `DropoutLayer.__init__` must raise `ValueError("rate must be in [0.0, 1.0]")` if rate is out of range
- `__str__` format: `"DenseLayer(name='fc1', in=128, out=64)"` and `"DropoutLayer(name='drop1', rate=0.5)"`

**Example — exact expected output:**
```python
d = DenseLayer("fc1", 128, 64)
print(d)              # DenseLayer(name='fc1', in=128, out=64)
print(d.param_count()) # 8256
print(d.forward([0]*128))  # [0.0, 0.0, ..., 0.0]  <- 64 zeros

dp = DropoutLayer("drop1", 0.5)
print(dp)             # DropoutLayer(name='drop1', rate=0.5)
```

---

### E-4 — LabelEncoder

**Background:** Converting string labels to integers is one of the most common preprocessing steps.

**Task:** Implement a class `LabelEncoder` in `label_encoder.py`.

**Requirements:**
```
class LabelEncoder:
    def fit(self, labels: list[str]) -> LabelEncoder
        # builds mapping: sorted unique labels -> 0, 1, 2, ...
        # returns self (for method chaining)

    def transform(self, labels: list[str]) -> list[int]
        # raises RuntimeError("LabelEncoder is not fitted yet") if fit not called
        # raises ValueError(f"Unknown label: '{label}'") for unseen labels

    def inverse_transform(self, encoded: list[int]) -> list[str]
        # raises RuntimeError if not fitted
        # raises ValueError(f"Unknown encoded value: {val}") for out-of-range int

    def classes_(self) -> list[str]
        # returns sorted list of known labels; raises RuntimeError if not fitted
```

**Example — exact expected output:**
```python
le = LabelEncoder()
le.fit(["cat", "dog", "bird"])

print(le.classes_())                          # ['bird', 'cat', 'dog']
print(le.transform(["dog", "bird", "cat"]))  # [2, 0, 1]
print(le.inverse_transform([2, 0, 1]))       # ['dog', 'bird', 'cat']

le2 = LabelEncoder()
le2.transform(["cat"])
# RuntimeError: LabelEncoder is not fitted yet
```

---

### E-5 — ConfusionMatrix

**Background:** Evaluating a classifier requires computing TP, TN, FP, FN correctly.

**Task:** Implement a class `ConfusionMatrix` in `confusion_matrix.py` for **binary classification** (labels are `0` and `1`).

**Requirements:**
```
class ConfusionMatrix:
    def __init__(self, y_true: list[int], y_pred: list[int])
        # raises ValueError if lists have different lengths
        # raises ValueError if any value is not 0 or 1

    # Read-only properties (no setter):
    tp: int
    tn: int
    fp: int
    fn: int
    precision: float   # tp / (tp + fp); return 0.0 if denominator is 0
    recall: float      # tp / (tp + fn); return 0.0 if denominator is 0
    f1_score: float    # 2 * precision * recall / (precision + recall); return 0.0 if 0
    accuracy: float    # (tp + tn) / total

    def __str__(self) -> str   # formatted table shown below
    def __add__(self, other: ConfusionMatrix) -> ConfusionMatrix
```

**`__str__` exact format:**
```
            Pred 0   Pred 1
Actual 0  [  TN=2    FP=1  ]
Actual 1  [  FN=1    TP=3  ]
```

**Example — exact expected output:**
```python
cm = ConfusionMatrix([1,0,1,1,0,1], [1,1,1,0,0,1])
print(cm.tp, cm.tn, cm.fp, cm.fn)  # 3 1 1 1
print(round(cm.precision, 4))       # 0.75
print(round(cm.recall, 4))          # 0.75
print(round(cm.accuracy, 4))        # 0.6667
print(cm)
#             Pred 0   Pred 1
# Actual 0  [  TN=1    FP=1  ]
# Actual 1  [  FN=1    TP=3  ]
```

---

## 🟡 MEDIUM — 5 Tasks

---

### M-1 — MinMaxScaler with State Management

**Background:** A scaler that has been fit on training data must not be re-fit on test data — state management is critical.

**Task:** Implement `MinMaxScaler` in `scaler.py`.

**Requirements:**
```
class MinMaxScaler:
    def fit(self, data: list[float]) -> MinMaxScaler
        # stores min and max; raises ValueError if data is empty
        # returns self

    def transform(self, data: list[float]) -> list[float]
        # raises RuntimeError("Scaler is not fitted") if fit not called
        # raises ValueError if max == min (constant feature)
        # formula: (x - min) / (max - min)

    def fit_transform(self, data: list[float]) -> list[float]

    def inverse_transform(self, data: list[float]) -> list[float]
        # raises RuntimeError if not fitted
        # formula: x * (max - min) + min

    @property
    def data_min_(self) -> float   # raises RuntimeError if not fitted
    @property
    def data_max_(self) -> float   # raises RuntimeError if not fitted
```

**Constraints:**
- All returned float values must be actual `float` type
- `fit` called twice must **overwrite** the previous fit without error

**Example — exact expected output:**
```python
scaler = MinMaxScaler()
data = [2.0, 4.0, 6.0, 8.0, 10.0]

scaled = scaler.fit_transform(data)
print(scaled)          # [0.0, 0.25, 0.5, 0.75, 1.0]
print(scaler.data_min_)  # 2.0
print(scaler.data_max_)  # 10.0

original = scaler.inverse_transform(scaled)
print(original)        # [2.0, 4.0, 6.0, 8.0, 10.0]

scaler2 = MinMaxScaler()
scaler2.transform([1.0])
# RuntimeError: Scaler is not fitted
```

---

### M-2 — KNN Classifier from Scratch

**Background:** KNN is the simplest non-parametric classifier. Getting distance calculation and majority vote right requires careful implementation.

**Task:** Implement `KNNClassifier` in `knn.py`.

**Requirements:**
```
class KNNClassifier:
    def __init__(self, k: int = 3)
        # raises ValueError("k must be >= 1") if k < 1

    def fit(self, X: list[list[float]], y: list[int]) -> KNNClassifier
        # raises ValueError if X and y have different lengths
        # raises ValueError if X is empty
        # returns self

    def predict(self, X: list[list[float]]) -> list[int]
        # raises RuntimeError("Model is not fitted") if fit not called
        # for each test point: find k nearest neighbors using Euclidean distance
        # return majority vote; tie-break: choose the smaller label

    def score(self, X: list[list[float]], y: list[int]) -> float
        # returns accuracy as float in [0.0, 1.0]

    @staticmethod
    def euclidean(a: list[float], b: list[float]) -> float
```

**Constraints:**
- Do NOT use any external library
- Tie-breaking rule is exact: smallest label wins

**Example — exact expected output:**
```python
X_train = [[1,1],[2,2],[3,3],[6,6],[7,7],[8,8]]
y_train = [0, 0, 0, 1, 1, 1]

knn = KNNClassifier(k=3)
knn.fit(X_train, y_train)

print(knn.predict([[2,2],[7,7]]))          # [0, 1]
print(knn.score([[2,2],[7,7]], [0, 1]))    # 1.0
print(knn.score([[2,2],[7,7]], [1, 0]))    # 0.0
```

---

### M-3 — Decorator Suite for ML Utilities

**Background:** Decorators allow you to add cross-cutting concerns (timing, validation, caching) without polluting core logic.

**Task:** Implement three decorators in `decorators.py`.

**Requirements:**

**`@timer`**
- Prints execution time **after** the function runs
- Exact print format: `"[timer] {func_name} took {ms:.2f}ms"`
- Does not alter the return value

**`@validate_numeric_list`**
- Validates that the **first positional argument** of the decorated function is a non-empty `list` where every element is `int` or `float`
- Raises `TypeError("First argument must be a non-empty list of numbers")` if invalid

**`@memoize`**
- Caches results keyed by the function's positional arguments (assume all args are hashable)
- Cache is stored per-function in a closure (not a global dict)
- Does NOT print anything

**Constraints:**
- All decorators must preserve the original function's `__name__` and `__doc__` (use `functools.wraps`)
- Decorators must be stackable in any order

**Example — exact expected output:**
```python
from decorators import timer, validate_numeric_list, memoize

@validate_numeric_list
@timer
def list_mean(data: list) -> float:
    return sum(data) / len(data)

print(list_mean([1, 2, 3, 4, 5]))
# [timer] list_mean took X.XXms
# 3.0

list_mean([])
# TypeError: First argument must be a non-empty list of numbers

@memoize
def slow_square(n):
    return n * n

slow_square(10)   # computed
slow_square(10)   # returned from cache (no recomputation)
```

---

### M-4 — Pipeline Chain

**Background:** scikit-learn's Pipeline chains transformers sequentially. Build a simplified version.

**Task:** Implement in `pipeline.py`:

```
BaseTransformer   (abstract)
├── StandardScaler
├── Binarizer
Pipeline
```

**Requirements:**
```
class BaseTransformer:   # ABC
    def fit(self, X: list[float]) -> BaseTransformer    # abstract; returns self
    def transform(self, X: list[float]) -> list[float]  # abstract
    def fit_transform(self, X: list[float]) -> list[float]
        # default implementation: calls fit then transform

class StandardScaler(BaseTransformer):
    # fit: stores mean and std
    # transform: (x - mean) / std
    # raises ValueError("std is zero, cannot scale") if std == 0

class Binarizer(BaseTransformer):
    def __init__(self, threshold: float = 0.0)
    # transform: 1.0 if x > threshold else 0.0
    # fit does nothing (stateless)

class Pipeline:
    def __init__(self, steps: list[tuple[str, BaseTransformer]])
        # steps: list of (name, transformer) tuples
        # raises ValueError if any name is duplicated
        # raises TypeError if any transformer does not extend BaseTransformer

    def fit(self, X: list[float]) -> Pipeline
    def transform(self, X: list[float]) -> list[float]
    def fit_transform(self, X: list[float]) -> list[float]
    def __getitem__(self, name: str) -> BaseTransformer
        # access a step by name
```

**Example — exact expected output:**
```python
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("binarizer", Binarizer(threshold=0.0)),
])

data = [2.0, 4.0, 6.0, 8.0, 10.0]
result = pipe.fit_transform(data)
print(result)    # [0.0, 0.0, 0.0, 1.0, 1.0]

print(type(pipe["scaler"]))  # <class 'StandardScaler'>
```

---

### M-5 — Custom Exception Hierarchy for ML Validation

**Background:** Specific exceptions make debugging pipelines much faster than generic `Exception`.

**Task:** Implement the exception hierarchy and a `DataValidator` class in `ml_exceptions.py`.

**Exception hierarchy (must inherit correctly):**
```
MLException(Exception)
├── DataException(MLException)
│   ├── EmptyDatasetError(DataException)
│   └── ShapeMismatchError(DataException)
└── ModelException(MLException)
    ├── NotFittedError(ModelException)
    └── ConvergenceError(ModelException)
```

**Each exception's `__str__` must return exactly:**
- `EmptyDatasetError`: `"Dataset is empty"`
- `ShapeMismatchError(expected, actual)`: `"Shape mismatch: expected {expected}, got {actual}"`
- `NotFittedError(model_name)`: `"'{model_name}' is not fitted yet. Call fit() first."`
- `ConvergenceError(iterations, tolerance)`: `"Failed to converge after {iterations} iterations (tolerance={tolerance})"`

**`DataValidator` class:**
```
class DataValidator:
    @staticmethod
    def check_not_empty(data: list) -> None
        # raises EmptyDatasetError if data is empty

    @staticmethod
    def check_same_length(X: list, y: list) -> None
        # raises ShapeMismatchError(len(X), len(y)) if lengths differ

    @staticmethod
    def check_all_numeric(data: list) -> None
        # raises TypeError("All elements must be int or float") if any element is not
```

**Example — exact expected output:**
```python
try:
    DataValidator.check_not_empty([])
except EmptyDatasetError as e:
    print(e)    # Dataset is empty

try:
    DataValidator.check_same_length([1,2,3], [1,2])
except ShapeMismatchError as e:
    print(e)    # Shape mismatch: expected 3, got 2

try:
    raise NotFittedError("KNNClassifier")
except ModelException as e:
    print(e)    # 'KNNClassifier' is not fitted yet. Call fit() first.

# All MLException subclasses must be catchable as MLException:
try:
    raise ConvergenceError(1000, 1e-6)
except MLException as e:
    print(e)    # Failed to converge after 1000 iterations (tolerance=1e-06)
```

---

## 🔴 HARD — 5 Tasks

---

### H-1 — K-Fold Cross Validator

**Background:** Cross-validation is the standard way to get an unbiased estimate of model performance.

**Task:** Implement `KFoldCV` in `kfold.py`.

**Requirements:**
```
class KFoldCV:
    def __init__(self, k: int = 5, shuffle: bool = False, seed: int = None)
        # raises ValueError("k must be >= 2") if k < 2

    def split(self, X: list, y: list) -> list[tuple[list, list, list, list]]
        # raises ValueError if len(X) != len(y)
        # raises ValueError if len(X) < k
        # returns list of k tuples: (X_train, X_val, y_train, y_val)
        # each fold: exactly one of the k equal-ish chunks is used as val set
        # if shuffle=True and seed is not None, use random.seed(seed) before shuffling

    def cross_val_score(
        self,
        model,           # any object with fit(X,y) and score(X,y) methods
        X: list,
        y: list
    ) -> dict
        # trains and evaluates model on each fold
        # returns:
        # {
        #   "scores": [float, ...],       # score for each fold
        #   "mean": float,
        #   "std": float
        # }
```

**Constraints:**
- Fold sizes: if `len(X)` is not divisible by `k`, distribute remainder to the **first** folds (each gets 1 extra)
- `cross_val_score` must call `fit` on a **fresh copy** of the model for each fold — use `copy.deepcopy(model)`
- `std` is **population std** (divide by `n`, not `n-1`)

**Example — exact expected output:**
```python
from kfold import KFoldCV

class DummyModel:
    def fit(self, X, y): self.val = y[0]
    def score(self, X, y): return 1.0 if all(yi == self.val for yi in y) else 0.0

cv = KFoldCV(k=3, shuffle=False)
folds = cv.split([1,2,3,4,5,6], [0,0,1,1,0,0])

print(len(folds))           # 3
print(len(folds[0][0]))     # 4  (train size)
print(len(folds[0][1]))     # 2  (val size)
```

---

### H-2 — Descriptor-Based Hyperparameter System

**Background:** Python descriptors let you enforce constraints at attribute assignment time, keeping model classes clean.

**Task:** Implement descriptors and two model classes in `descriptors.py`.

**Implement these descriptor classes:**
```
IntDescriptor(min_val=None, max_val=None)
FloatDescriptor(min_val=None, max_val=None)
ChoiceDescriptor(choices: list)
```

**Each descriptor must implement:** `__set_name__`, `__get__`, `__set__`

**Error messages must be exact:**
- `IntDescriptor`: `"'{attr}' must be an int in [{min_val}, {max_val}], got {value}"`  
  (omit the range part if both `min_val` and `max_val` are `None`)
- `FloatDescriptor`: `"'{attr}' must be a float in [{min_val}, {max_val}], got {value}"`
- `ChoiceDescriptor`: `"'{attr}' must be one of {choices}, got '{value}'"`

**Implement these two model classes using descriptors:**
```python
class KNNConfig:
    k         = IntDescriptor(min_val=1, max_val=100)
    metric    = ChoiceDescriptor(choices=["euclidean", "manhattan", "cosine"])

    def __init__(self, k: int = 5, metric: str = "euclidean"):
        self.k = k
        self.metric = metric

class SGDConfig:
    learning_rate = FloatDescriptor(min_val=1e-6, max_val=1.0)
    epochs        = IntDescriptor(min_val=1, max_val=10000)

    def __init__(self, learning_rate: float = 0.01, epochs: int = 100):
        self.learning_rate = learning_rate
        self.epochs = epochs
```

**Example — exact expected output:**
```python
cfg = KNNConfig(k=5, metric="euclidean")
print(cfg.k)       # 5
print(cfg.metric)  # euclidean

cfg.k = 0
# ValueError: 'k' must be an int in [1, 100], got 0

cfg.metric = "hamming"
# ValueError: 'metric' must be one of ['euclidean', 'manhattan', 'cosine'], got 'hamming'

sgd = SGDConfig(learning_rate=0.01, epochs=100)
sgd.learning_rate = 2.0
# ValueError: 'learning_rate' must be a float in [1e-06, 1.0], got 2.0
```

---

### H-3 — Batch Iterator with Augmentation

**Background:** Memory-efficient training requires iterating through data in batches, not loading everything at once.

**Task:** Implement in `batch_iter.py`:

**Requirements:**
```
class BatchIterator:
    def __init__(
        self,
        X: list,
        y: list,
        batch_size: int,
        shuffle: bool = False,
        seed: int = None
    )
    # raises ValueError if len(X) != len(y)
    # raises ValueError("batch_size must be >= 1") if batch_size < 1

    def __iter__(self) -> BatchIterator
    def __next__(self) -> tuple[list, list]   # (batch_X, batch_y)
        # raises StopIteration when all batches are exhausted

    def __len__(self) -> int
        # total number of batches (ceil division)

    def reset(self) -> None
        # resets iterator to beginning (re-shuffles if shuffle=True)


class AugmentedBatchIterator(BatchIterator):
    def __init__(self, X, y, batch_size, augmenters: list[callable], **kwargs)
    # augmenters: list of functions, each takes (X_batch: list) -> list
    # each augmenter is applied in order to X before yielding

    def __next__(self) -> tuple[list, list]
        # applies all augmenters to X_batch before returning
```

**Example — exact expected output:**
```python
X = list(range(10))
y = list(range(10))

it = BatchIterator(X, y, batch_size=3, shuffle=False)
print(len(it))   # 4

batches = list(it)
print(batches[0])   # ([0, 1, 2], [0, 1, 2])
print(batches[1])   # ([3, 4, 5], [3, 4, 5])
print(batches[-1])  # ([9], [9])   <- last batch may be smaller

it.reset()
print(next(it))  # ([0, 1, 2], [0, 1, 2])

def double(batch_X):
    return [x * 2 for x in batch_X]

aug = AugmentedBatchIterator(X, y, batch_size=3, augmenters=[double], shuffle=False)
print(next(aug))  # ([0, 2, 4], [0, 1, 2])
```

---

### H-4 — Decision Tree Node and Gini Split

**Background:** The core of a decision tree is finding the best split — the feature and threshold that most reduces impurity.

**Task:** Implement in `decision_tree.py`:

**Requirements:**
```
class TreeNode:
    def __init__(
        self,
        feature_index: int = None,
        threshold: float = None,
        left: TreeNode = None,
        right: TreeNode = None,
        value: int = None      # set for leaf nodes (majority class)
    )

    @property
    def is_leaf(self) -> bool   # True if value is not None

class DecisionTreeClassifier:
    def __init__(self, max_depth: int = None, min_samples_split: int = 2)
        # max_depth=None means unlimited

    def fit(self, X: list[list[float]], y: list[int]) -> DecisionTreeClassifier
        # raises ValueError if X is empty
        # raises ValueError if len(X) != len(y)
        # builds tree recursively using Gini impurity
        # returns self

    def predict(self, X: list[list[float]]) -> list[int]
        # raises RuntimeError("Model is not fitted") if fit not called

    def score(self, X: list[list[float]], y: list[int]) -> float
        # accuracy

    @staticmethod
    def gini_impurity(y: list[int]) -> float
        # formula: 1 - sum(p_i^2) for each class proportion p_i

    @staticmethod
    def best_split(X: list[list[float]], y: list[int]) -> tuple[int, float]
        # returns (best_feature_index, best_threshold)
        # try all unique values as thresholds for each feature
        # pick split that maximally reduces weighted Gini impurity
        # returns (None, None) if no split improves impurity
```

**Constraints:**
- Leaf node = when: all samples same class, OR `len(samples) < min_samples_split`, OR depth == `max_depth`
- Leaf `value` = majority class (tie-break: smaller label)
- No external libraries

**Example — exact expected output:**
```python
# XOR-like dataset
X = [[0,0],[0,1],[1,0],[1,1],[0,0],[0,1],[1,0],[1,1]]
y = [0,   1,   1,   0,   0,   1,   1,   0  ]

dt = DecisionTreeClassifier(max_depth=3)
dt.fit(X, y)

print(dt.predict([[0,0], [0,1], [1,0], [1,1]]))   # [0, 1, 1, 0]
print(dt.score(X, y))                               # 1.0

print(round(DecisionTreeClassifier.gini_impurity([0,0,1,1]), 4))  # 0.5
print(round(DecisionTreeClassifier.gini_impurity([0,0,0,1]), 4))  # 0.375
```

---

### H-5 — GridSearchCV

**Background:** Hyperparameter tuning by exhaustive search over a parameter grid, evaluated with cross-validation, is the backbone of model selection.

**Task:** Implement `GridSearchCV` in `grid_search.py`.

**Requirements:**
```
class GridSearchCV:
    def __init__(
        self,
        estimator,          # any object with fit(X,y) and score(X,y)
        param_grid: dict,   # {"param_name": [val1, val2, ...], ...}
        cv: int = 5,
        scoring: str = "accuracy"   # only "accuracy" needs to be supported
    )
    # raises ValueError("cv must be >= 2") if cv < 2
    # raises ValueError if param_grid is empty

    def fit(self, X: list, y: list) -> GridSearchCV
        # generates all param combinations using itertools.product
        # for each combination:
        #   1. clone estimator using copy.deepcopy
        #   2. set params via setattr
        #   3. run cv-fold cross-validation (stratified not required)
        #   4. compute mean CV score
        # stores all results
        # returns self

    @property
    def best_params_(self) -> dict
        # raises RuntimeError("Call fit() first") if not fitted

    @property
    def best_score_(self) -> float
        # raises RuntimeError("Call fit() first") if not fitted

    @property
    def cv_results_(self) -> list[dict]
        # returns list of {"params": dict, "mean_score": float, "scores": list[float]}
        # sorted by mean_score descending
        # raises RuntimeError("Call fit() first") if not fitted
```

**Constraints:**
- Must use `itertools.product` to generate combinations
- Must use `copy.deepcopy` to clone estimator
- Tie in `best_score_`: return the **first** combination that achieved that score (in iteration order)

**Example — exact expected output:**
```python
from grid_search import GridSearchCV
from knn import KNNClassifier   # from M-2

X = [[i] for i in range(20)]
y = [0]*10 + [1]*10

gs = GridSearchCV(
    estimator=KNNClassifier(),
    param_grid={"k": [1, 3, 5]},
    cv=3
)
gs.fit(X, y)

print(gs.best_params_)   # {"k": <some int>}
print(gs.best_score_)    # float between 0 and 1
print(len(gs.cv_results_))  # 3  (one per k value)

# each entry has these keys:
entry = gs.cv_results_[0]
print(set(entry.keys()))  # {'params', 'mean_score', 'scores'}
```

---

## 📊 Scoring

| Level | Tasks | Points each | Total |
|-------|-------|-------------|-------|
| Easy | 5 | 10 | 50 |
| Medium | 5 | 20 | 100 |
| Hard | 5 | 30 | 150 |
| **Total** | **15** | | **300** |

**Grade:**

| Score | Grade |
|-------|-------|
| ≥ 270 | A |
| 240 – 269 | B |
| 210 – 239 | C |
| < 210 | D |

**Minimum to pass:** All 5 Easy tasks + any 3 Medium tasks = 110 points

---

## 📁 Submission Structure

```
NIM_Name/
    E1_vector.py
    E2_model_config.py
    E3_layers.py
    E4_label_encoder.py
    E5_confusion_matrix.py
    M1_scaler.py
    M2_knn.py
    M3_decorators.py
    M4_pipeline.py
    M5_ml_exceptions.py
    H1_kfold.py
    H2_descriptors.py
    H3_batch_iter.py
    H4_decision_tree.py
    H5_grid_search.py
    README.md
```

**Every file must run without error:** `python E1_vector.py` ✅

---

*Each task has an exact expected output — if your output doesn't match character-for-character, it's wrong. No partial credit for close-enough.* 🎯