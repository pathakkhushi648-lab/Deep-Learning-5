# Deep Learning PR 5 – Sentiment Analysis Using RNN, LSTM, Stacked LSTM and GRU

A Deep Learning practical project completed as **PR 5 – Deep Learning** at **Red & White Skill Education**.

This project develops a text-classification pipeline to predict whether an IMDB movie review expresses a positive or negative sentiment. It compares five deep learning models: ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Details](#project-details)
3. [Objectives](#objectives)
4. [Dataset](#dataset)
5. [Technology Stack](#technology-stack)
6. [Project Workflow](#project-workflow)
7. [Text Preprocessing](#text-preprocessing)
8. [Model Architectures](#model-architectures)
9. [RNN Types Demonstrated](#rnn-types-demonstrated)
10. [Training Configuration](#training-configuration)
11. [Evaluation Metrics](#evaluation-metrics)
12. [BPTT and Gradient Analysis](#bptt-and-gradient-analysis)
13. [Experiments and Visualizations](#experiments-and-visualizations)
14. [Model Comparison and Results](#model-comparison-and-results)
15. [Sentiment Prediction](#sentiment-prediction)
16. [How to Run the Project](#how-to-run-the-project)
17. [Repository Structure](#repository-structure)
18. [Video Demonstration](#video-demonstration)
19. [Key Learnings](#key-learnings)
20. [Limitations](#limitations)
21. [Future Improvements](#future-improvements)
22. [Author](#author)

---

## 1. Project Overview

Sentiment Analysis is a Natural Language Processing (NLP) task used to identify the emotional polarity of text.

In this project, the input is a movie review, and the output is classified into two categories:

- **Positive (1):** The review expresses a positive opinion.
- **Negative (0):** The review expresses a negative opinion.

Text is sequential, meaning that word order and context can change the meaning of a sentence.

For example:

- "The movie was good."
- "The movie was not good."

Recurrent Neural Networks process sequences while carrying information from earlier time steps. This project explores how SimpleRNN, LSTM, and GRU handle sequential data and compares their performance with an ANN baseline.

## 2. Project Details

| Item | Description |
|---|---|
| Institute | Red & White Skill Education |
| Subject | Deep Learning |
| Practical | PR 5 |
| Project | Sentiment Analysis |
| Task | Binary Text Classification |
| Dataset | IMDB Dataset of 50K Movie Reviews |
| Framework | TensorFlow / Keras |
| Environment | Google Colab / Jupyter Notebook |
| Notebook | DL_PR5.ipynb |

## 3. Objectives

1. Load and explore the IMDB movie-review dataset.
2. Clean text, remove duplicate reviews, tokenize words, and pad sequences.
3. Understand sequential data and compare ANN with RNN.
4. Implement a manual RNN forward pass using NumPy and Keras.
5. Build and evaluate SimpleRNN, LSTM, Stacked LSTM, and GRU models.
6. Understand Backpropagation Through Time (BPTT).
7. Study vanishing and exploding gradients.
8. Compare model performance, parameters, and training time.
9. Create a reusable `predict_sentiment(text)` function.
10. Visualize and document the experimental results.

## 4. Dataset

This project uses the **IMDB Dataset of 50K Movie Reviews**.

- Dataset: IMDB Dataset of 50K Movie Reviews
- File name: `IMDB Dataset.csv`
- Total reviews: 50,000
- Positive reviews: 25,000
- Negative reviews: 25,000
- Columns:
  - `review`: Movie-review text.
  - `sentiment`: Positive or negative.

### Target Encoding

| Sentiment | Encoded Label |
|---|---:|
| Negative | 0 |
| Positive | 1 |

The dataset is divided into training and testing sets using an 80:20 stratified split. The tokenizer is fitted on training text only to avoid information leakage.

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| TensorFlow / Keras | Deep learning and model training |
| NumPy | Numerical operations |
| Pandas | Data loading and preprocessing |
| Scikit-learn | Data splitting and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Kaggle | Dataset source |
| Git & GitHub | Version control and project hosting |

## 6. Project Workflow

```mermaid
flowchart TD
    A[IMDB Dataset] --> B[Load and Inspect Data]
    B --> C[Remove Duplicates]
    C --> D[Clean Text]
    D --> E[Encode Sentiment]
    E --> F[Train-Test Split]
    F --> G[Tokenization]
    G --> H[Sequence Conversion]
    H --> I[Padding and Truncation]
    I --> J[ANN Model]
    I --> K[SimpleRNN Model]
    I --> L[LSTM Model]
    I --> M[Stacked LSTM Model]
    I --> N[GRU Model]
    J --> O[Model Evaluation]
    K --> O
    L --> O
    M --> O
    N --> O
    O --> P[Visualization and Comparison]
    O --> Q[Sentiment Prediction]
```

## 7. Text Preprocessing

The following preprocessing steps are applied:

1. Load and inspect the dataset using Pandas.
2. Check missing values and duplicate reviews.
3. Remove duplicate records.
4. Convert text into lowercase.
5. Remove HTML tags and unnecessary characters.
6. Preserve negation words such as `not` and `no`.
7. Analyze review lengths.
8. Encode sentiment labels into numerical values.
9. Split the dataset into training and testing sets.
10. Apply tokenization and convert text into sequences.
11. Apply padding and truncation.

**Tokenizer Configuration:**

```python
Tokenizer(num_words=10000, oov_token="<OOV>")
```

**Padding:**

```python
pad_sequences(
    sequences,
    maxlen=MAXLEN,
    padding="pre",
    truncating="pre"
)
```

Selected MAXLEN: **[Add your actual value]**

## 8. Model Architectures

Five deep learning models are implemented and compared.

### 8.1 ANN Baseline

The Artificial Neural Network (ANN) is used as a baseline model. It processes the flattened embedding representation without recurrently carrying information across time steps.

**Architecture:**

```text
Embedding(10000, 32)
        ↓
Flatten
        ↓
Dense(64, ReLU)
        ↓
Dense(1, Sigmoid)
```

### 8.2 SimpleRNN

SimpleRNN processes input sequences one time step at a time and maintains a hidden state.

**Architecture:**

```text
Embedding(10000, 32)
        ↓
SimpleRNN(64)
        ↓
Dense(1, Sigmoid)
```

### 8.3 LSTM

Long Short-Term Memory (LSTM) is designed to learn long-term dependencies using gates and a cell state.

**Main Components:**

- Forget Gate
- Input Gate
- Candidate Cell State
- Cell State
- Output Gate

**Architecture:**

```text
Embedding(10000, 32)
        ↓
LSTM(64)
        ↓
Dense(1, Sigmoid)
```

### 8.4 Stacked LSTM

Stacked LSTM uses two LSTM layers. The first layer returns the complete sequence, which is processed by the second LSTM layer.

**Architecture:**

```text
Embedding(10000, 32)
        ↓
LSTM(64, return_sequences=True)
        ↓
LSTM(32)
        ↓
Dense(1, Sigmoid)
```

### 8.5 GRU

Gated Recurrent Unit (GRU) is a recurrent architecture that uses two main gates.

**Main Components:**

- Update Gate
- Reset Gate
- Candidate Hidden State
- Hidden State

**Architecture:**

```text
Embedding(10000, 32)
        ↓
GRU(64)
        ↓
Dense(1, Sigmoid)
```

### Architecture Comparison

| Model | Main Architecture |
|---|---|
| ANN | Embedding → Flatten → Dense → Output |
| SimpleRNN | Embedding → SimpleRNN → Output |
| LSTM | Embedding → LSTM → Output |
| Stacked LSTM | Embedding → LSTM → LSTM → Output |
| GRU | Embedding → GRU → Output |

## 9. RNN Types Demonstrated

| RNN Type | Input and Output | Example |
|---|---|---|
| One-to-One | One input → One output | Basic classification |
| One-to-Many | One input → Sequence of outputs | Image captioning |
| Many-to-One | Sequence of inputs → One output | Sentiment analysis |
| Many-to-Many | Sequence of inputs → Sequence of outputs | Machine translation |

This project uses the **Many-to-One** architecture because a complete movie review is mapped to one sentiment label.

## 10. Training Configuration

| Setting | Configuration |
|---|---|
| Vocabulary Size | 10,000 |
| Embedding Dimension | 32 |
| Recurrent Units | 64 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Binary Crossentropy |
| Batch Size | 64 |
| Maximum Epochs | Up to 15 |
| Validation Split | 0.1 |
| Early Stopping | Yes |
| Patience | 3 |
| Output Activation | Sigmoid |

The notebook also includes LSTM and GRU experiments with 32, 64, and 128 hidden units.

## 11. Evaluation Metrics

The models are evaluated using the following metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted positive reviews are actually positive.
- **Recall:** Measures how many actual positive reviews are correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the model's ability to distinguish between two classes.
- **Confusion Matrix:** Displays correct and incorrect predictions.
- **Training Time:** Measures the computational time required for training.
- **Parameter Count:** Measures the number of trainable and non-trainable parameters.

## 12. BPTT and Gradient Analysis

Backpropagation Through Time (BPTT) is the training method used for recurrent neural networks. It unrolls the network across time steps and propagates gradients backward through the sequence.

### Vanishing Gradients

Vanishing gradients occur when gradients become very small during backpropagation. This makes it difficult for a basic RNN to learn long-term dependencies.

### Exploding Gradients

Exploding gradients occur when gradients become excessively large and make training unstable.

Gradient clipping is demonstrated using:

```python
clipnorm=1.0
```

### Gradient Flow Experiment

The project uses `tf.GradientTape` to calculate gradient norms for SimpleRNN, LSTM, and GRU.

The generated graph helps compare gradient flow across different time steps.

## 13. Experiments and Visualizations

The project includes visualizations to understand the dataset, training process, and model performance.

### Review Length Distribution

![Review Length Distribution](plots/length_distribution.png)

### Manual RNN Forward Pass Heatmap

![RNN Forward Heatmap](plots/rnn_forward_heatmap.png)

### Gradient Norm Comparison

![Gradient Norms](plots/gradient_norms_all_cells.png)

### Training and Validation Curves

![Training Curves](plots/training_curves_rnn_lstm_gru.png)

### ROC Curves

![ROC Curves](plots/roc_curves.png)

### Model Results

![Model Results](plots/results_table.png)

### Accuracy by Review Length

![Accuracy by Review Length](plots/accuracy_by_length.png)

*Ensure that each referenced image exists in the `plots/` folder. Remove any image reference for a plot that has not been generated.*

## 14. Model Comparison and Results

The following table should be completed using the actual evaluation results from the notebook.

| Model | Parameters | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| ANN | Add result | Add result | Add result | Add result | Add result | Add result |
| SimpleRNN | Add result | Add result | Add result | Add result | Add result | Add result |
| LSTM | Add result | Add result | Add result | Add result | Add result | Add result |
| Stacked LSTM | Add result | Add result | Add result | Add result | Add result | Add result |
| GRU | Add result | Add result | Add result | Add result | Add result | Add result |

**Best Performing Model:** [Add actual model name]

**Observed Test Accuracy:** [Add actual accuracy]

**Model Recommendation:** Select the model based on the actual test accuracy, F1-score, ROC-AUC, training time, parameter count, and long-review performance.

## 15. Sentiment Prediction

The project includes a reusable function:

```python
predict_sentiment(text)
```

This function cleans the input text, converts it into a sequence, applies padding, and predicts whether the review is positive or negative.

**Example:**

```python
predict_sentiment(
    "This movie was wonderful and the performances were excellent."
)

predict_sentiment(
    "The story was boring and I did not enjoy this movie."
)
```

The function returns the predicted sentiment and its probability.

## 16. How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/Deep-Learning-PR5-Sentiment-Analysis.git
```

### Step 2: Open the Project Folder

```bash
cd Deep-Learning-PR5-Sentiment-Analysis
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download `IMDB Dataset.csv` from Kaggle and upload it to Google Colab or place it in the location expected by the notebook.

### Step 5: Open the Notebook

Open `DL_PR5.ipynb` using Google Colab or Jupyter Notebook.

### Step 6: Run the Notebook

Run all cells in order to execute:

- Dataset loading and preprocessing
- Model building
- Model training
- Model evaluation
- Visualization
- Sentiment prediction

## 17. Repository Structure

```text
Deep-Learning-PR5-Sentiment-Analysis/
│
├── DL_PR5.ipynb
├── DL_PR5.html
├── README.md
├── requirements.txt
├── .gitignore
│
└── plots/
    ├── length_distribution.png
    ├── rnn_forward_heatmap.png
    ├── gradient_norms_all_cells.png
    ├── training_curves_rnn_lstm_gru.png
    ├── roc_curves.png
    ├── results_table.png
    └── accuracy_by_length.png
```

**Note:** The dataset CSV does not need to be uploaded to GitHub. Include the dataset source and download instructions instead.

## 18. Video Demonstration

The project demonstration video should be approximately 5–10 minutes long.

The video should explain:

- Project introduction and dataset
- Text preprocessing
- ANN vs RNN
- SimpleRNN, LSTM, Stacked LSTM, and GRU
- BPTT and gradient problems
- Model comparison and visualizations
- Sentiment prediction using custom reviews

**Video Link:** [Add your Google Drive or YouTube link]

## 19. Key Learnings

- Understanding Natural Language Processing and sentiment analysis.
- Learning how text tokenization and padding work.
- Understanding RNN architecture and hidden states.
- Learning Backpropagation Through Time.
- Understanding vanishing and exploding gradients.
- Learning LSTM gates and cell-state functionality.
- Understanding GRU update and reset gates.
- Evaluating deep learning models using classification metrics.
- Comparing different recurrent neural network architectures.

## 20. Limitations

- Pretrained GloVe, Word2Vec, and BERT embeddings are not used.
- The project does not implement Bidirectional RNNs, Attention, or Transformers.
- Sarcasm and complex contextual meanings can be difficult to classify.
- Predictions depend on the training dataset and preprocessing choices.
- A single train-test split may not represent every review source.

## 21. Future Improvements

- Test the model on additional review datasets.
- Improve error analysis.
- Experiment with different vocabulary sizes and sequence lengths.
- Explore Bidirectional LSTM and GRU.
- Compare recurrent models with pretrained language models.
- Improve performance using additional NLP techniques.

---

## Author

**Swarna Pathak**

Deep Learning PR 5  
Red & White Skill Education

**Project:** Sentiment Analysis Using RNN, LSTM, Stacked LSTM and GRU
