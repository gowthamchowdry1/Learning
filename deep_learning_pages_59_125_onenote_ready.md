# Deep Learning — Neural Networks, Neurons & Activation Functions

*Source: Pages 59–60, 115–118, 122–124*

## 1. Architecture of a Neural Network

* **Input Layer:** Receives raw features. One input node per feature (e.g., 3 features = 3 input nodes).
* **Hidden Layers:** Compute weighted sums of inputs, add a bias, and pass the result through a non-linear activation function. Deeper networks learn more complex hierarchical relationships.
* **Output Layer:**
  * **Regression:** 1 node with linear (or no) activation.
  * **Binary Classification:** 1 node with **Sigmoid** activation ($[0, 1]$ probability).
  * **Multi-Label Classification:** 1 node per label with **Sigmoid** activation.
  * **Multi-Class Classification:** 1 node per class with **Softmax** activation (outputs sum to $1.0$).

## 2. Anatomy of a Single Neuron & Perceptron

* **Weighted Sum:** $z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$
* **Activation Output:** $\hat{y} = \varphi(z)$
* **Perceptron (1957):** Uses a hard **Binary Step Function** ($0$ or $1$). Limited strictly to linearly separable binary classification (fails on XOR) and cannot train via gradient descent because the derivative of a step function is $0$ everywhere (and undefined at $0$).
* **Stacking Neurons:**
  * **Parallel Stacking:** Multiple neurons in the same layer process the same inputs simultaneously to produce multiple outputs.
  * **Sequential Stacking:** Outputs of Layer $L$ feed forward into Layer $L+1$ (Feedforward / Fully Connected Network).

## 3. Activation Functions & Derivatives

Activation functions introduce **non-linearity** and must be **differentiable** so backpropagation can compute gradients via the chain rule.

| Activation Function | Formula $f(x)$ | Derivative $f'(x)$ | Output Range | Primary Use & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Linear / Identity** | $f(x) = x$ | $1$ | $(-\infty, +\infty)$ | Regression output layer |
| **Binary Step** | $0$ if $x < 0$; $1$ if $x \ge 0$ | $0$ ($x \ne 0$) | $\{0, 1\}$ | Legacy perceptron only; zero gradient blocks backprop |
| **Sigmoid (Logistic)** | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $f(x)(1 - f(x))$ | $(0, 1)$ | Binary classification output; prone to vanishing gradients in deep layers |
| **Tanh** | $\tanh(x) = \frac{2}{1 + e^{-2x}} - 1$ | $1 - f(x)^2$ | $(-1, 1)$ | Zero-centered; converges faster than sigmoid in hidden layers |
| **ReLU** | $\max(0, x)$ | $0$ if $x < 0$; $1$ if $x \ge 0$ | $[0, +\infty)$ | Default hidden-layer activation; fast, avoids vanishing gradient for $x > 0$ |
| **Leaky ReLU** | $\alpha x$ if $x < 0$; $x$ if $x \ge 0$ | $\alpha$ if $x < 0$; $1$ if $x \ge 0$ | $(-\infty, +\infty)$ | Fixes the "Dying ReLU" problem for negative inputs |
| **ELU** | $\alpha(e^x - 1)$ if $x < 0$; $x$ if $x \ge 0$ | $f(x) + \alpha$ if $x < 0$; $1$ if $x \ge 0$ | $(-\alpha, +\infty)$ | Smooth negative slope |
| **Softplus** | $\ln(1 + e^x)$ | $\frac{1}{1 + e^{-x}}$ | $(0, +\infty)$ | Smooth approximation of ReLU |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | Jacobian matrix | $(0, 1)$, $\sum = 1$ | Multi-class classification output layer |

---

# Deep Learning — Loss Functions, Information Theory & Loss Landscape

*Source: Pages 60–67, 119–120*

## 1. Loss Function vs. Cost Function

* **Loss Function:** Measures error on a single training example.
* **Cost Function:** Measures average loss across the entire training dataset or mini-batch.
* **Maximum Likelihood Link:** Minimizing Cross-Entropy Loss is mathematically equivalent to Maximizing Likelihood Estimation (MLE) of the true class probabilities.

## 2. Common Loss Functions

1. **Mean Squared Error (MSE):** Best for standard regression; heavily penalizes large errors.
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
2. **Mean Absolute Error (MAE):** Best for regression with outliers; weights all absolute residuals linearly.
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
3. **Binary Cross-Entropy (Log Loss):** Used with Sigmoid output for binary classification.
   $$\text{BCE} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$
4. **Categorical Cross-Entropy:** Used with Softmax output for multi-class classification (one-hot targets).
   $$\text{CCE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{M} y_{ij} \log(p_{ij})$$
5. **Hinge Loss:** Penalizes misclassifications and predictions inside margin $1$; used primarily in SVMs.
   $$L(y, f(x)) = \max(0, 1 - y \cdot f(x))$$

```python
import numpy as np

def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mean_absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def binary_cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))
```

## 3. Information Theory & Loss Landscape

* **Information of an Event:** $I(E) = -\log_2 P(E)$ (rare events carry more bits of information).
* **Shannon Entropy:** $H(X) = -\sum p(x) \log_2 p(x)$ (measures average uncertainty/randomness).
* **Cross-Entropy:** $H(P, Q) = -\sum_{x} P(x) \log Q(x)$ (asymmetric distance between true distribution $P$ and predicted distribution $Q$).
* **Loss Landscape:**
  * **Global Minimum:** Lowest possible loss across the entire parameter surface.
  * **Local Minimum & Saddle Points:** Valleys or flat regions that can trap naive optimizers; modern adaptive optimizers and momentum help escape them.

---

# Deep Learning — Gradient Descent, Backpropagation & FNN Implementation

*Source: Pages 67–82, 119–122*

## 1. Gradient Descent & Learning Rate ($\alpha$)

* **Gradient ($\nabla E$):** Vector of partial derivatives pointing in the direction of steepest ascent of the error surface.
* **Update Rule:** Move in the opposite direction (downhill) scaled by learning rate $\alpha$:
  $$w_{\text{new}} = w_{\text{old}} - \alpha \frac{\partial E}{\partial w}, \qquad b_{\text{new}} = b_{\text{old}} - \alpha \frac{\partial E}{\partial b}$$
* **Learning Rate Effects:**
  * **Too High:** Overshoots the valley, bounces wildly, or diverges.
  * **Too Small:** Tiny steps, slow convergence, higher risk of getting stuck in shallow local minima.
  * **How to Choose:** Grid/Random search ($10^{-5}$ to $10^{-1}$), Learning Rate Finder, or adaptive optimizers (Adam, RMSProp).

## 2. Backpropagation (Chain Rule)

1. **Forward Pass:** Compute weighted sums $z$ and activations $\hat{y} = f(w^T x + b)$ from input to output.
2. **Error Calculation:** Compute loss $E = \text{Loss}(y, \hat{y})$.
3. **Backward Pass:** Propagate error backward from output layer to input layer using the calculus chain rule:
   $$\frac{\partial E}{\partial w_i} = \frac{\partial E}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w_i}$$
4. **Weight Update:** Adjust weights and biases via gradient descent across **Epochs** (1 epoch = 1 full pass over the entire training dataset; iterations per epoch = $\text{total samples} / \text{batch size}$).

## 3. Feedforward Neural Network from Scratch (NumPy — XOR)

```python
import numpy as np

class MyNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.5):
        self.learning_rate = learning_rate
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _sigmoid_derivative(self, a):
        return a * (1 - a)

    def _forward_pass(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.y_hat = self._sigmoid(self.z2)
        return self.y_hat

    def _backward_pass(self, X, y, y_hat):
        output_error = y_hat - y
        output_delta = output_error * self._sigmoid_derivative(y_hat)

        hidden_error = np.dot(output_delta, self.W2.T)
        hidden_delta = hidden_error * self._sigmoid_derivative(self.a1)

        self.dW2 = np.dot(self.a1.T, output_delta)
        self.db2 = np.sum(output_delta, axis=0, keepdims=True)
        self.dW1 = np.dot(X.T, hidden_delta)
        self.db1 = np.sum(hidden_delta, axis=0, keepdims=True)

    def _update_weights(self):
        self.W2 -= self.learning_rate * self.dW2
        self.b2 -= self.learning_rate * self.db2
        self.W1 -= self.learning_rate * self.dW1
        self.b1 -= self.learning_rate * self.db1

    def fit(self, X, y, epochs=10000):
        loss_history = []
        for i in range(epochs):
            y_hat = self._forward_pass(X)
            loss = np.mean((y - y_hat) ** 2)
            loss_history.append(loss)
            self._backward_pass(X, y, y_hat)
            self._update_weights()
        return loss_history

    def predict(self, X):
        return self._forward_pass(X)

X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_train = np.array([[0], [1], [1], [0]])

nn = MyNeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
nn.fit(X_train, y_train, epochs=10000)
print(nn.predict(X_train).round(4))
```

## 4. Implementing the Same Network in Keras

```python
from tensorflow import keras
import numpy as np

X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_train = np.array([[0], [1], [1], [0]])

model = keras.Sequential([
    keras.layers.Dense(4, activation='relu', input_shape=(2,)),
    keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=1000, verbose=0)
print(model.predict(X_train).round(4))
```

---

# Deep Learning — Validation, Regularization, Gradients & Optimizers

*Source: Pages 83–114, 124–125*

## 1. Data Splitting & Cross-Validation

* **Train / Validation / Test Split:** Typically `60–80%` Train, `10–20%` Validation (hyperparameter tuning & early stopping), `10–20%` Test (final unbiased evaluation).
* **K-Fold CV:** Splits data into $K$ equal folds; trains $K$ times using $K-1$ folds and averages validation metrics.
* **Stratified K-Fold CV:** Preserves exact class ratios inside every fold (essential for imbalanced classification).
* **Time-Series CV:** Preserves chronological order using **Expanding Window** or **Rolling Window** splits to prevent future data leakage.

## 2. Diagnosing Overfitting & Regularization Techniques

* **Learning Curves:** If training loss drops while validation loss rises, the network is overfitting—apply **Early Stopping**.
* **L1 Regularization (Lasso):** Adds $\lambda \sum |w_j|$ penalty; encourages sparse weights (feature selection).
* **L2 Regularization (Ridge):** Adds $\lambda \sum w_j^2$ penalty; keeps weights small and smooth.
* **Dropout:** Randomly zeroes out a fraction (`dropout_rate`, e.g., `0.5`) of neurons during each training forward pass and scales active outputs by $\frac{1}{1 - \text{dropout\_rate}}$; disabled during inference. Prevents neuron co-adaptation.

## 3. Vanishing & Exploding Gradients

* **Vanishing Gradients:** Multiplying many small derivatives ($< 1$, such as Sigmoid/Tanh) shrinks early-layer gradients toward $0$, stalling learning.
* **Exploding Gradients:** Multiplying large weights/gradients ($> 1$) causes exponential gradient growth and unstable updates.
* **Solutions:** Use **ReLU / Leaky ReLU**, proper weight initialization (Xavier/He), **Batch Normalization**, **Gradient Clipping** (for exploding gradients), and **Residual Connections** (ResNets).

## 4. Optimization Algorithms & Batch Normalization

| Optimizer / Technique | Mechanism | Strengths & Weaknesses |
| :--- | :--- | :--- |
| **Batch Gradient Descent (BGD)** | Computes gradient over 100% of training rows per step | Stable convergence, but slow and memory-heavy on large datasets |
| **Stochastic Gradient Descent (SGD)** | Updates weights after every single sample | Fast updates, escapes shallow local minima, but noisy loss curve |
| **Mini-Batch Gradient Descent** | Updates weights on batches of `32`, `64`, or `128` samples | Standard deep learning approach; balances speed and stability |
| **Momentum** | Accumulates exponentially weighted velocity $v_t = \beta v_{t-1} + \nabla L(\theta_t)$ | Accelerates across flat/consistent slopes and rolls past shallow local minima |
| **Adagrad** | Scales learning rate inversely by cumulative sum of squared gradients | Great for sparse features, but learning rate can decay too close to zero |
| **RMSProp** | Uses moving average of squared gradients instead of cumulative sum | Fixes Adagrad's diminishing learning rate |
| **Adam** | Combines **Momentum** (1st moment) + **RMSProp** (2nd moment) | Best default optimizer; fast convergence with minimal tuning |
| **Batch Normalization** | Normalizes layer inputs ($\mu=0, \sigma=1$) per mini-batch | Reduces internal covariate shift, enables higher learning rates, acts as regularizer |

## 5. Frameworks & Specialized Architectures Overview

* **Frameworks:** **Keras** (high-level multi-backend API for rapid prototyping), **TensorFlow** (Google, static graphs & enterprise deployment via TF Serving/Lite), **PyTorch** (Meta, dynamic define-by-run graphs & research standard).
* **Architectures:**
  * **ANN / MLP:** Tabular data and general classification/regression.
  * **CNN (Convolutional Neural Networks):** Grid/spatial data (images, video).
  * **RNN / LSTM / GRU & Transformers:** Sequential data (text/NLP, speech, time-series forecasting).
  * **GANs (Generative Adversarial Networks):** Generator vs. Discriminator for synthetic data generation.

## 6. Typical MLP Hyperparameter Reference

| Hyperparameter | Binary Classification | Multi-Label Classification | Multi-Class Classification | Regression |
| :--- | :--- | :--- | :--- | :--- |
| **Input Neurons** | 1 per feature | 1 per feature | 1 per feature | 1 per feature |
| **Hidden Layers** | 1–5 (typical) | 1–5 (typical) | 1–5 (typical) | 1–5 (typical) |
| **Hidden Activation** | ReLU | ReLU | ReLU | ReLU |
| **Output Neurons** | 1 | 1 per label | 1 per class | 1 per target |
| **Output Activation** | Sigmoid (Logistic) | Sigmoid (Logistic) | Softmax | Linear (None) |
| **Loss Function** | Binary Cross-Entropy | Binary Cross-Entropy | Categorical Cross-Entropy | MSE / MAE |