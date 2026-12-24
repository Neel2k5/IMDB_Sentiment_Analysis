# IMDB Sentiment Analysis: SimpleRNN vs. LSTM vs. Encoder-Only Transformer

## What We Will Do
In this experiment, we build, train, and compare three sequence models from scratch in Keras for binary sentiment classification: a many-to-one SimpleRNN baseline, an LSTM network, and a custom Encoder-Only Transformer placed inside a sequential pipeline. Each model trains for 15 epochs with a 32-dimensional embedding space, binary crossentropy loss, and the Adam optimizer, followed by individual and side-by-side accuracy and loss plots to compare learning speed, peak accuracy, and overfitting.

## About the Dataset (IMDB)
The experiment uses the Keras IMDB movie review dataset, containing 25,000 training reviews and 25,000 test reviews (391 steps per epoch at batch size 64). Each input review is a fixed-length sequence of integer word indices padded or truncated to the maximum sequence length. Each target label is a single binary value (`0` for negative, `1` for positive), so positional encoding applies only to the input word sequences and not to the labels.

## Learning Outcomes
- **Sentiment analysis and NLP workflow:** Preparing tokenized movie reviews, pairing variable-length text with binary labels, and evaluating generalization on held-out reviews.
- **Word and positional embeddings:** Turning integer word IDs into dense 32-dimensional vectors, plus adding learned position embeddings when attention replaces recurrence.
- **Comparing sequence architectures:** Seeing how step-by-step recurrence (SimpleRNN and LSTM) differs from parallel self-attention in memory behavior, training speed, and overfitting.
- **Pooling and overfitting control:** Collapsing sequence outputs into one review prediction before the final sigmoid layer, and using dropout and early stopping to keep embedding memorization in check.

## Models Tested

### 1. Many-to-One SimpleRNN
The SimpleRNN processes each review one word embedding at a time, updating a single hidden state at every step. Because it uses a many-to-one layout, it passes only the final hidden state after the last token to the binary output layer rather than emitting a prediction at every word. That design is simple and fast to set up, though earlier words in a long review tend to fade as later steps overwrite the hidden state.

### 2. LSTM
The LSTM also reads the review sequentially step by step, but adds internal memory cells and gates that control what information to keep, update, or forget across the sequence. That gated memory helps hold onto earlier sentiment cues and negation (such as phrases that flip a positive word later or earlier in the sentence), reaching around `0.85` accuracy on the IMDB split.

### 3. Encoder-Only Transformer
Instead of stepping through tokens one by one, the Encoder-Only Transformer adds learned positional embeddings to the 32-dimensional word embeddings and runs bidirectional multi-head self-attention (`use_causal_mask=False`) so every word can attend to both earlier and later words in parallel. Residual connections with layer normalization, a feed-forward projection (`vector_dim` to `vector_dim * 4` and back to `vector_dim`), dropout, and global average pooling produce one review vector for the final sigmoid output. Parallel matrix operations make each epoch much faster than recurrence, peaking at `0.8764` validation accuracy (`0.2990` validation loss) on Epoch 2 before overfitting to `0.8356` by Epoch 15 without restoring the best weights.

## Training Plots

### 1. SimpleRNN Training History
**SimpleRNN Training History — IMDB Sentiment Analysis**  
*Train vs. Validation Accuracy and Binary Crossentropy Loss over 15 Epochs*

![SimpleRNN Training History](rnn_plot.png)

### 2. LSTM Training History
**LSTM Training History — IMDB Sentiment Analysis**  
*Train vs. Validation Accuracy and Binary Crossentropy Loss over 15 Epochs*

![LSTM Training History](lstm_plot.png)

### 3. Encoder-Only Transformer Training History
**Encoder-Only Transformer Training History — IMDB Sentiment Analysis**  
*Train vs. Validation Accuracy and Binary Crossentropy Loss over 15 Epochs (Peaks at Epoch 2: 0.8764 Validation Accuracy, 0.2990 Validation Loss)*

![Encoder-Only Transformer Training History](transformer_plot.png)

### 4. Combined Model Comparison
**IMDB Sentiment Analysis: SimpleRNN vs. LSTM vs. Encoder-Only Transformer**  
*Side-by-Side Accuracy and Binary Crossentropy Loss (Solid = Train, Dashed = Validation)*

![Combined Model Comparison](collective_plot.png)
