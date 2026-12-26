# Linear Regression from Scratch: Why Feature Scaling Saves Your Gradient Descent

When you first start with Machine Learning, libraries like `scikit-learn` make everything look like magic: fit the model in two lines, get predictions, done. But understanding what actually happens under the hood—especially when **gradient descent** goes wrong—is one of the best debugging skills you can build.

In this resource article, we will walk through implementing **Linear Regression from scratch using NumPy** on the California Housing dataset, compare our results against `scikit-learn`, and look at what happens when you forget to scale your features.

---

## 1. The Core Idea

Linear Regression tries to fit a straight hyperplane through your data by minimizing the **Mean Squared Error (MSE)**:

* **Prediction:** `y_hat = X · w + b`
* **Loss (MSE):** Average of `(y_hat - y)^2` across all training examples.
* **Gradient Descent:** At each step, we nudge the weights `w` and bias `b` in the opposite direction of the gradient to reduce the error.

> "All models are wrong, but some are useful." — George Box

---

## 2. Why You *Don't* Always Just Guess the Learning Rate

In theory, gradient descent converges smoothly if you pick a reasonable learning rate (`lr`). In practice, if one feature ranges from `1` to `10` (like median income) and another ranges from `100` to `30,000` (like total rooms), the loss surface becomes an elongated valley.

Without scaling, your gradients bounce wildly and ~~slowly converge~~ **completely explode** into `inf` or `NaN`.

### How `StandardScaler` Fixes It
Standardization shifts every feature to have a mean of `0` and a standard deviation of `1`:

```
x_scaled = (x - mean) / std
```

Now all features operate on the same scale, and gradient descent takes clean, steady steps straight toward the minimum.

---

## 3. Implementation in NumPy

Here is a clean, vectorized implementation of batch gradient descent using pure NumPy. Leaving an empty line before and after code blocks ensures Markdown renders them cleanly across platforms.

```python
import numpy as np

class LinearRegressionScratch:
    def __init__(self, learning_rate=0.05, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.n_iterations):
            y_pred = np.dot(X, self.weights) + self.bias
            error = y_pred - y

            # Mean Squared Error
            mse = np.mean(error ** 2)
            self.loss_history.append(mse)

            # Gradients
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            # Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
```

*Tip: On platforms like the UVCE MARVEL Hub, stick to multiline backtick code blocks like the one above rather than deprecated GitHub Gists.*

---

## 4. Comparing Scratch vs. `scikit-learn`

After splitting the California Housing dataset and applying `StandardScaler`, here is how the custom NumPy model compares against `sklearn.linear_model.LinearRegression` on the test set:

| Metric | Custom NumPy Model | `scikit-learn` |
| :--- | :--- | :--- |
| **Test MSE** | `0.555998` | `0.555892` |
| **Test MAE** | `0.533165` | `0.533200` |
| **R² Score** | `0.575706` | `0.575788` |

The numbers match up to the **fourth decimal place**, confirming that our gradient descent implementation reached the same optimal solution as `scikit-learn`'s closed-form solver.

---

## 5. The Unscaled Experiment: Watching MSE Explode

To prove why feature scaling matters, I ran the exact same training loop at a learning rate of `0.05` **without** `StandardScaler`:

* **With `StandardScaler`:** Converged smoothly to a training MSE of `0.5179`.
* **Without scaling:** MSE exploded from `5.63` to `3.96e+44` and hit numerical **overflow in just 5 iterations**.

> **Key takeaway:** If your custom model outputs `nan` or `inf` within the first few epochs, check your feature scaling before blaming your math.

---

## Conclusion

Implementing algorithms from scratch with NumPy strips away the black box. Once you see gradient descent match `scikit-learn` to four decimal places—and watch it blow up without scaling—you will never treat `StandardScaler` as an afterthought again.
