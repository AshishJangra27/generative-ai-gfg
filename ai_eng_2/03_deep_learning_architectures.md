# History of Deep Learning and Core Architectures: CNNs, RNNs, LSTMs, GRUs, and Bidirectional Networks

**Deep learning** grew from early neuron models and hand-crafted feature pipelines into specialized neural architectures designed for the shape of the data. Spatial grid data (like images) led to **Convolutional Neural Networks (CNNs)**, while ordered sequence data (like text, speech, and time series) led to **Recurrent Neural Networks (RNNs)**, **Long Short-Term Memory (LSTMs)**, **Gated Recurrent Units (GRUs)**, and **Bidirectional** architectures—before attention and Transformers reshaped modern sequence modeling.

---

## Table of Contents

1. [Brief History of Deep Learning](#1-brief-history-of-deep-learning)
2. [Convolutional Neural Networks (CNNs) for Images](#2-convolutional-neural-networks-cnns-for-images)
3. [Recurrent Neural Networks (RNNs) for Sequences & NLP](#3-recurrent-neural-networks-rnns-for-sequences--nlp)
4. [LSTM (Long Short-Term Memory)](#4-lstm-long-short-term-memory)
5. [GRU (Gated Recurrent Unit)](#5-gru-gated-recurrent-unit)
6. [Bidirectional Networks (BiRNN, BiLSTM, BiGRU)](#6-bidirectional-networks-birnn-bilstm-bigru)
7. [Architecture Comparison Summary](#7-architecture-comparison-summary)

---

## 1. Brief History of Deep Learning

Deep learning's modern rise happened in stages as ideas, data, and compute caught up with one another:

* **1943–1969 (Early Neurons & Perceptron Limits):** McCulloch and Pitts modeled a binary logic neuron (1943), and Frank Rosenblatt introduced the **Perceptron** (1958). In 1969, Minsky and Papert highlighted that a single-layer perceptron cannot solve non-linearly separable problems like `XOR`, cooling enthusiasm for neural networks for a time.
* **1970s–1980s (Backpropagation & Early Sequence/Vision Foundations):** Werbos, Rumelhart, Hinton, and Williams popularized **backpropagation** for training multi-layer networks (1986). Around this period, early recurrent models (such as Elman and Jordan networks) emerged for sequences, and LeCun's **LeNet** later demonstrated convolutional networks on handwritten digits.
* **1990s–2000s ("AI Winter" for Deep Nets & Classical ML Dominance):** Training deep networks was difficult due to **vanishing/exploding gradients**, limited labeled datasets, and modest compute. **LSTM** was introduced in 1997 to combat long-range gradient decay in sequences, while Support Vector Machines (SVMs) and ensemble methods dominated many benchmarks.
* **2012 (The AlexNet Turning Point):** **AlexNet** won the ImageNet visual recognition challenge by a wide margin using a deep CNN, ReLU activations, dropout, and GPU training—proving that deep learning could scale dramatically with big datasets and parallel GPUs.
* **2014–2017 (Sequence & Generative Expansion):** Sequence-to-sequence (seq2seq) encoder-decoders, attention mechanisms, **GRU** (2014), Residual Networks (**ResNet**, 2015, enabling much deeper CNNs via skip connections), and **GANs** (2014) pushed vision and NLP forward rapidly.
* **2017–Present (Transformers & Foundation Models):** The **Transformer** architecture (2017) replaced recurrence with self-attention for parallel sequence modeling, paving the way for large pre-trained language, vision, multimodal, and reasoning models—while CNNs, LSTMs, and GRUs remain practical for edge devices, streaming signals, audio/time-series, and latency- or memory-constrained workloads.

---

## 2. Convolutional Neural Networks (CNNs) for Images

Flattening a high-resolution image (for example, $224 \times 224 \times 3 = 150,528$ values) into a standard fully connected layer destroys spatial neighborhood structure and creates millions of parameters in the very first layer. **CNNs** preserve 2D/3D spatial structure using three core ideas:

### Core Building Blocks of a CNN
1. **Convolutional Layer (Filters / Kernels):**
   * A small window (kernel, such as $3 \times 3$) slides across the image/feature map, computing a dot product (weighted sum) at each position to produce a **feature map**.
   * **Local connectivity:** Each output unit looks at a small local patch rather than the whole image.
   * **Weight sharing:** The *same* filter weights are reused across every spatial location—dramatically reducing parameters and giving **translation equivariance** (a feature like a horizontal edge or eye detector can be found anywhere in the frame).
   * Multiple filters per layer learn different detectors (edges, colors, textures, curves).
2. **Non-Linear Activation (e.g., ReLU):**
   * Applied element-wise to feature maps so the network can model non-linear visual patterns.
3. **Pooling Layer (e.g., Max Pooling or Average Pooling):**
   * Downsamples spatial dimensions (for example, taking the maximum in each $2 \times 2$ block), reducing computation, expanding the effective receptive field of later layers, and providing modest **translation invariance** to small shifts.
4. **Flattening + Dense / Classification Head (or Task Head):**
   * After stacked conv + activation + pooling blocks extract high-level visual features, layers map them to class logits (classification), bounding boxes/masks (object detection/segmentation), or embeddings.

### Hierarchical Visual Representation
* **Early conv layers:** Edges, color blobs, Gabor-like textures.
* **Middle conv layers:** Corners, patterns, wheels, eyes, fur textures.
* **Deep conv layers:** Whole objects, faces, scenes, and semantic parts.

---

## 3. Recurrent Neural Networks (RNNs) for Sequences & NLP

Unlike tabular data or fixed images, **Natural Language Processing (NLP)** and time series are **sequences** where order matters (*"Dog bites man"* vs. *"Man bites dog"*).

### How a Standard RNN Works
A vanilla **RNN** processes a sequence one step at a time ($t = 1, 2, \dots, T$). At each time step $t$, it takes the current input $\mathbf{x}_t$ (such as a word or token embedding) and the **hidden state** $\mathbf{h}_{t-1}$ from the previous step:

$$\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b}_h)$$

$$\hat{\mathbf{y}}_t = \text{output\_layer}(\mathbf{h}_t)$$

* **Hidden state ($\mathbf{h}_t$):** Acts as the network's short-term memory summarizing information seen so far up to step $t$.
* **Parameter sharing across time:** The same weight matrices ($\mathbf{W}_{xh}$, $\mathbf{W}_{hh}$, $\mathbf{b}_h$) are applied at every time step, allowing the model to handle variable-length sequences.

### The Main Problem with Vanilla RNNs: Vanishing & Exploding Gradients
During **Backpropagation Through Time (BPTT)**, error gradients are multiplied repeatedly across many time steps by recurrent weight matrices and derivative terms (such as $\tanh'(z) \le 1$).
* **Vanishing gradients:** Gradients shrink exponentially toward zero over long sequences, meaning early words in a long sentence barely update earlier weights—so vanilla RNNs struggle with **long-range dependencies** (for example, matching a plural subject at the start of a long paragraph to a verb much later).
* **Exploding gradients:** Gradients grow exponentially, causing unstable updates or `NaN` values (often mitigated with **gradient clipping**).

---

## 4. LSTM (Long Short-Term Memory)

Introduced by Hochreiter and Schmidhuber (1997), the **LSTM** addresses the vanishing gradient problem by introducing a dedicated **cell state** ($\mathbf{c}_t$)—a "conveyor belt" running across time steps with minimal linear modification—alongside **three gates** implemented via sigmoid ($\sigma \in [0, 1]$) and $\tanh$ layers:

1. **Forget Gate ($\mathbf{f}_t$):** Decides what information to discard from the previous cell state $\mathbf{c}_{t-1}$ (values near `0` erase; values near `1` retain):
   $$\mathbf{f}_t = \sigma(\mathbf{W}_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f)$$
2. **Input Gate ($\mathbf{i}_t$) & Candidate Cell State ($\tilde{\mathbf{c}}_t$):** Decides what new information to store in the cell state:
   $$\mathbf{i}_t = \sigma(\mathbf{W}_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i)$$
   $$\tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c)$$
3. **Cell State Update ($\mathbf{c}_t$):** Combines retained old memory and filtered new memory:
   $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
   *(where $\odot$ denotes element-wise multiplication)*
4. **Output Gate ($\mathbf{o}_t$) & Hidden State ($\mathbf{h}_t$):** Controls what part of the cell state is exposed as the current hidden state:
   $$\mathbf{o}_t = \sigma(\mathbf{W}_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o)$$
   $$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

### Why LSTMs Helped NLP
Because additive updates along $\mathbf{c}_t$ allow gradients to flow more smoothly across many steps without decaying as rapidly, LSTMs can preserve relevant context across longer spans than vanilla RNNs. The trade-off is **higher parameter count and compute cost** (four gating/candidate projections per step versus one in a vanilla RNN).

---

## 5. GRU (Gated Recurrent Unit)

Introduced by Cho et al. (2014), the **GRU** simplifies the LSTM design while keeping gated memory control:

* **Merges cell state and hidden state** into a single hidden state $\mathbf{h}_t$.
* Uses **two gates** instead of three:
  1. **Reset Gate ($\mathbf{r}_t$):** Controls how much past hidden state is ignored when proposing a candidate state (closer to `0` lets the unit drop irrelevant past context).
  2. **Update Gate ($\mathbf{z}_t$):** Acts like a combined forget-and-input gate, controlling how much of $\mathbf{h}_{t-1}$ carries forward versus how much candidate update $\tilde{\mathbf{h}}_t$ blends in:
     $$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

### LSTM vs. GRU
* **GRUs** have fewer parameters and fewer matrix operations per step than LSTMs, often training slightly faster or performing comparably on medium-length sequences and smaller datasets.
* **LSTMs** retain an explicit separate cell state and can sometimes have an edge on very long or complex sequence dependencies, though empirical results depend on the dataset and task.

---

## 6. Bidirectional Networks (BiRNN, BiLSTM, BiGRU)

Standard left-to-right (forward) recurrent layers only see **past** tokens ($x_1, \dots, x_t$) when predicting at step $t$. In many NLP tasks—such as **sentiment analysis, named entity recognition (NER), part-of-speech tagging, or extractive question answering**—words *after* position $t$ also clarify meaning.

### Classic Ambiguity Example
* *"I went to the **bank** to deposit cash."* (Context after "bank" points to a financial institution.)
* *"I sat on the river **bank** to fish."* (Context after "bank" points to shoreline.)

### How Bidirectional Recurrence Works
A **Bidirectional** layer runs **two** recurrent layers in parallel over the same sequence:
1. **Forward layer ($\overrightarrow{\mathbf{h}}_t$):** Reads left-to-right ($t = 1 \rightarrow T$).
2. **Backward layer ($\overleftarrow{\mathbf{h}}_t$):** Reads right-to-left ($t = T \rightarrow 1$).

At each token position $t$, their representations are combined—most commonly by **concatenation**:

$$\mathbf{h}_t^{\text{bi}} = [\overrightarrow{\mathbf{h}}_t \,;\, \overleftarrow{\mathbf{h}}_t]$$

### Crucial Caveat: When NOT to Use Bidirectional Layers
Because backward processing requires seeing the **entire sequence** up to the end, bidirectional layers are **not causal** (they leak future tokens). Therefore, they are unsuitable for **causal autoregressive text generation** (predicting the next token without peeking ahead) or strict **real-time streaming** where future inputs have not arrived yet.

---

## 7. Architecture Comparison Summary

| Architecture | Best Suited For | Key Mechanism | Main Strength | Key Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **CNN** | Images, spatial grids, 1D/2D signal maps | Local kernels, weight sharing, pooling | Exploits spatial locality; parameter-efficient for vision | Less natural for long-range global context without deep stacks or attention |
| **Vanilla RNN** | Short sequences, educational/simple temporal tasks | Recurrent hidden state loop $\mathbf{h}_t$ | Simple, compact recurrent cell | Vanishing/exploding gradients on long sequences; sequential step bottleneck |
| **LSTM** | Longer sequences, speech, time series, legacy/compact NLP | Cell state conveyor + forget, input, output gates | Better long-range gradient flow than vanilla RNN | More parameters/compute per step; still sequential across time |
| **GRU** | Sequence modeling with tighter compute/data budgets | Reset gate + update gate; unified hidden state | Fewer parameters than LSTM; often faster training | Slightly simpler gating than LSTM; still sequential across time |
| **Bidirectional (BiRNN / BiLSTM / BiGRU)** | Non-causal sequence understanding (NER, tagging, classification) | Forward + backward passes combined per step | Uses both past and future context at every position | Requires full sequence in advance (cannot do causal next-token generation) |
