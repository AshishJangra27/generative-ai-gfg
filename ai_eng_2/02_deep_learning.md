# Introduction to Deep Learning: From Perceptrons to Trained Neural Networks

**Deep learning** is a subfield of machine learning that builds and trains **multi-layer artificial neural networks** to learn hierarchical representations directly from data. Instead of relying on hand-crafted rules or manual feature engineering alone, deep models learn layered abstractions—turning raw inputs (pixels, audio waveforms, text tokens, sensor signals, or tabular features) into predictions, classifications, or generated outputs.

---

## Table of Contents

1. [Biological Neuron vs. Artificial Neuron (Perceptron)](#1-biological-neuron-vs-artificial-neuron-perceptron)
2. [Mathematical Formulation of a Perceptron](#2-mathematical-formulation-of-a-perceptron)
3. [Why Move from a Single Perceptron to Proper Neural Networks?](#3-why-move-from-a-single-perceptron-to-proper-neural-networks)
4. [How Neural Networks Train (End-to-End Learning Loop)](#4-how-neural-networks-train-end-to-end-learning-loop)
5. [Optimization, Generalization, and Practical Training Concepts](#5-optimization-generalization-and-practical-training-concepts)
6. [Essential Terminology: Weights, Biases, Parameters, and Hyperparameters](#6-essential-terminology-weights-biases-parameters-and-hyperparameters)

---

## 1. Biological Neuron vs. Artificial Neuron (Perceptron)

Early artificial neuron models—most famously Frank Rosenblatt's **perceptron** (1958)—were inspired by how biological neurons process signals in the nervous system. While real biological neurons are far more chemically and electrically complex than any mathematical equation, the analogy clarifies the core design of an artificial unit.

| Biological Feature | Biological Role | Artificial Neuron / Perceptron Equivalent | Mathematical / Functional Role |
| :--- | :--- | :--- | :--- |
| **Dendrites & Synapses** | Receive incoming electrochemical signals from other neurons; synaptic strength regulates influence. | **Inputs ($x_1, x_2, \dots, x_n$) & Weights ($w_1, w_2, \dots, w_n$)** | Numerical features or activations from prior layers; each input $x_i$ is multiplied by its weight $w_i$. |
| **Cell Body (Soma)** | Sums excitatory (positive) and inhibitory (negative) incoming signals over time/space. | **Weighted Sum + Bias ($z$)** | Computes $z = \sum_{i=1}^{n} w_i x_i + b$, combining scaled inputs with a learnable offset. |
| **Axon Hillock & Threshold** | Triggers a spike (action potential) only when membrane potential crosses a threshold. | **Activation Function ($\sigma$ or $f$)** | Maps pre-activation $z$ to an output activation $a = f(z)$ (e.g., step, ReLU, sigmoid, tanh). |
| **Axon & Terminals** | Transmits the output signal along the axon to downstream neurons. | **Output ($a$ or $\hat{y}$)** | Passed forward as an input to neurons in the next layer or used as a final prediction. |
| **Synaptic Plasticity** | Synapses strengthen or weaken with experience and learning. | **Training / Weight Updates** | Iteratively adjusts weights and biases to minimize prediction error across training data. |

### Key Differences to Keep in Mind
* **Biological neurons** communicate via discrete spikes (action potentials) over time, use neurotransmitters and neuromodulators, and operate under strict physical/metabolic constraints.
* **Standard artificial neurons** typically pass continuous floating-point numbers layer by layer in synchronized matrix operations optimized for GPUs/TPUs. They are *inspired* by neuroscience, not exact biological simulations.

---

## 2. Mathematical Formulation of a Perceptron

A single perceptron takes an input vector $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$, a corresponding weight vector $\mathbf{w} = [w_1, w_2, \dots, w_n]^T$, and a scalar bias $b$.

### Step 1: Linear Combination (Pre-Activation)
$$z = \mathbf{w} \cdot \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b$$

### Step 2: Activation Function
In the classical perceptron, the activation is a **step function**:

$$\hat{y} = \begin{cases} 1 & \text{if } z \ge 0 \\ 0 & \text{if } z < 0 \end{cases}$$

### Geometric Meaning: A Decision Boundary
* In **2D** ($x_1, x_2$), the equation $w_1 x_1 + w_2 x_2 + b = 0$ defines a **straight line**. Everything on one side produces $z \ge 0$ (class `1`), and everything on the other side produces $z < 0$ (class `0`).
* In **3D**, it defines a **plane**.
* In **$n$ dimensions**, it defines a **hyperplane** dividing the input space into two half-spaces.

Because a single perceptron only ever produces a single flat decision boundary, it can only solve **linearly separable** problems.

---

## 3. Why Move from a Single Perceptron to Proper Neural Networks?

### The Limitation of a Single Perceptron (`XOR`)
A single perceptron can learn logic gates like `AND` and `OR` because a single straight line can separate `0` outputs from `1` outputs. However, it **cannot** learn the **XOR (exclusive OR)** function:

| Input $x_1$ | Input $x_2$ | XOR Output $y$ |
| :---: | :---: | :---: |
| `0` | `0` | `0` |
| `0` | `1` | `1` |
| `1` | `0` | `1` |
| `1` | `1` | `0` |

On a 2D plot, `(0, 0)` and `(1, 1)` output `0`, while `(0, 1)` and `(1, 0)` output `1`. No single straight line can separate the two `1`s from the two `0`s.

### How Multi-Layer Neural Networks Solve This
A **Multi-Layer Perceptron (MLP)**—or feedforward neural network—organizes artificial neurons into:
1. **An Input Layer:** Receives raw features (not learnable neurons themselves; just passes values in).
2. **One or More Hidden Layers:** Intermediate layers of neurons where each neuron connects to outputs from the previous layer (in a dense/fully connected layer).
3. **An Output Layer:** Produces final predictions (e.g., 1 neuron for binary/regression output, or $K$ neurons for $K$-class classification).

#### Why Non-Linearity Is Essential
If every layer only performed a linear transformation ($z = Wx + b$) with no non-linear activation function in between, then stacking multiple layers would collapse mathematically into a single linear transformation:

$$W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2) = W_{\text{eff}} x + b_{\text{eff}}$$

Adding **non-linear activation functions**—such as **ReLU** ($\max(0, z)$), **GELU**, **Sigmoid** ($\frac{1}{1 + e^{-z}}$), or **Tanh**—lets the network bend, fold, and combine feature spaces across layers.

#### Hierarchical Feature Learning
As data moves through deeper layers, representations become progressively more abstract and task-relevant:
* **Shallow / early layers:** Capture local, low-level patterns (edges, brightness gradients, basic n-grams, local correlations).
* **Middle layers:** Compose low-level patterns into structural parts or motifs (corners, textures, syllables/phrases, feature interactions).
* **Deep layers:** Combine parts into high-level concepts and decision boundaries (objects, sentiment/intent, complex regimes).

---

## 4. How Neural Networks Train (End-to-End Learning Loop)

At initialization, a neural network's weights are set to small random numbers (and biases typically to `0` or small constants). Its initial predictions are essentially noise. **Training** systematically adjusts those parameters to reduce prediction error across examples.

### Step 1: Forward Pass
An input batch passes layer by layer from input to output:
* Each layer computes linear pre-activations: $\mathbf{z}^{(l)} = \mathbf{W}^{(l)} \mathbf{a}^{(l-1)} + \mathbf{b}^{(l)}$
* Each hidden layer applies a non-linear activation: $\mathbf{a}^{(l)} = \sigma^{(l)}(\mathbf{z}^{(l)})$
* The output layer produces prediction $\hat{\mathbf{y}}$ (for example, probabilities via softmax/sigmoid or continuous values for regression).

### Step 2: Loss Function (Measuring Error)
A **loss function** $\mathcal{L}(\hat{y}, y)$ quantifies how wrong the model's prediction $\hat{y}$ is compared to the ground-truth target $y$:
* **Mean Squared Error (MSE):** Common for regression (continuous numeric targets):
  $$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$
* **Cross-Entropy Loss:** Common for classification (discrete class labels or probability distributions), strongly penalizing confident wrong predictions.

### Step 3: Backpropagation (Computing Gradients)
To improve the model, we need to know how changing each individual weight $w$ or bias $b$ changes the final loss $\mathcal{L}$—that is, the partial derivatives $\frac{\partial \mathcal{L}}{\partial w}$ and $\frac{\partial \mathcal{L}}{\partial b}$ (collectively called **gradients**).

**Backpropagation** computes these gradients efficiently using the **chain rule of calculus**, starting at the loss/output layer and propagating error signals backward through each layer to the inputs:

$$\frac{\partial \mathcal{L}}{\partial w^{(l)}} = \frac{\partial \mathcal{L}}{\partial \mathbf{z}^{(l)}} \cdot \frac{\partial \mathbf{z}^{(l)}}{\partial w^{(l)}}$$

Because intermediate derivatives are reused across layers, backpropagation avoids redundant calculations and computes gradients for millions or billions of parameters in a single backward sweep.

### Step 4: Gradient Descent (Updating Parameters)
Once gradients are computed, an **optimizer** updates each parameter in the direction opposite to the gradient (since the gradient points in the direction of steepest *increase* in loss):

$$w \leftarrow w - \eta \frac{\partial \mathcal{L}}{\partial w}$$

$$b \leftarrow b - \eta \frac{\partial \mathcal{L}}{\partial b}$$

Here, $\eta$ (eta) is the **learning rate**, which controls step size.

### Step 5: Batches, Iterations, and Epochs
* **Batch / Mini-Batch:** Instead of updating after 1 single example (noisy gradients) or waiting for the entire dataset at once (slow, memory-heavy), training usually processes **mini-batches** (e.g., 32, 64, 128, or 1,024 examples) at a time.
* **Step / Iteration:** One forward pass + loss + backward pass + parameter update on one batch.
* **Epoch:** One complete pass through the entire training dataset. A model typically trains across many epochs.

---

## 5. Optimization, Generalization, and Practical Training Concepts

Training a neural network well involves more than just moving downhill on the training loss:

* **Learning Rate ($\eta$):**
  * *Too small:* Training is sluggish and can stall or get stuck in poor regions.
  * *Too large:* Updates overshoot minima, causing loss to oscillate or diverge (`NaN`).
* **Modern Optimizers (e.g., Adam, AdamW):** Plain stochastic gradient descent (SGD) can struggle with ravines, noisy gradients, or varying parameter scales. Optimizers like **Adam / AdamW** maintain running averages of gradients (momentum) and squared gradients (adaptive per-parameter scaling) to stabilize and speed up convergence.
* **Generalization vs. Overfitting:**
  * A model's real job is to perform well on **unseen data** (validation and test sets), not just memorize training examples.
  * **Underfitting:** The model is too simple or under-trained to capture the underlying pattern (high training error and high validation error).
  * **Overfitting:** The model memorizes noise or quirks specific to the training set (very low training error, but validation error stalls or rises).
* **Regularization & Data Practices:** Techniques such as train/validation/test splits, **weight decay** (penalizing overly large weights), **dropout** (randomly zeroing activations during training so neurons don't over-rely on co-adapted paths), data augmentation, and early stopping help improve generalization.

---

## 6. Essential Terminology: Weights, Biases, Parameters, and Hyperparameters

Clear terminology prevents confusion when reading papers, model cards, or training logs:

### Weights ($\mathbf{W}$)
* **What they are:** Learnable numerical multipliers attached to connections between inputs/neurons.
* **What they do:** Control how strongly an input or upstream activation influences a downstream neuron.
  * Positive weight $\rightarrow$ excitatory / reinforcing influence.
  * Negative weight $\rightarrow$ inhibitory / inverting influence.
  * Near-zero weight $\rightarrow$ weak or negligible influence.

### Biases ($b$)
* **What they are:** Learnable additive offset terms added to the weighted sum before applying the activation function.
* **What they do:** Shift the activation boundary or threshold so a neuron can activate even when all inputs are zero, or require stronger combined input before activating. In geometry, bias lets a line or hyperplane shift away from the origin.

### Model Parameters
* **What they are:** All internal variables learned automatically from data during training.
* **What they include:** Primarily **weights** and **biases** (plus learnable scale/shift parameters in normalization layers where present).
* **Why parameter count matters:** When a model is described as having **10M**, **7B**, or **70B parameters**, that refers to the total number of learnable scalar values stored in its weights, biases, and related layers—which directly affects memory footprint, compute cost, and representational capacity.

### Hyperparameters (Crucial Contrast)
* **What they are:** Configuration choices set *before* or *outside* the parameter-learning loop—not learned directly via gradient descent on loss.
* **Examples:** Number of layers, hidden dimension size, activation function choice, learning rate, batch size, number of epochs, and weight decay strength.

### Worked Example: Counting Parameters in a Dense Network

Suppose we build a fully connected (dense) network with:
* **Input layer:** $4$ features
* **Hidden layer 1:** $8$ neurons
* **Hidden layer 2:** $6$ neurons
* **Output layer:** $3$ neurons (e.g., 3 classes)

For a dense layer mapping from $m$ inputs to $k$ neurons:
* **Weights:** $m \times k$
* **Biases:** $k$ (one per output neuron in that layer)
* **Layer parameters:** $(m \times k) + k$

Calculating each layer:
1. **Input ($4$) $\rightarrow$ Hidden 1 ($8$):** $(4 \times 8) + 8 = 32 + 8 = \mathbf{40}$ parameters
2. **Hidden 1 ($8$) $\rightarrow$ Hidden 2 ($6$):** $(8 \times 6) + 6 = 48 + 6 = \mathbf{54}$ parameters
3. **Hidden 2 ($6$) $\rightarrow$ Output ($3$):** $(6 \times 3) + 3 = 18 + 3 = \mathbf{21}$ parameters

**Total Trainable Parameters:** $40 + 54 + 21 = \mathbf{115}$ parameters.
