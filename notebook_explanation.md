# Notebook Explanation: Building an LLM from Scratch

This document provides a cell-by-cell explanation of the `Main.ipynb` notebook.

## 1. Importing Libraries

**Cell Type:** Code
**Content:** Imports necessary libraries like `os`, `urllib`, `tiktoken`, `torch`, `matplotlib`, `tensorflow`, `tqdm`, `numpy`, `json`, `requests`.
**Explanation:** This cell sets up the environment. Key libraries include:

- `tiktoken`: For tokenizing text (specifically for GPT-2).
- `torch`: PyTorch, the deep learning framework used for building the model.
- `torch.utils.data`: For managing datasets and data loaders.

## 2. Loading Data

**Cell Type:** Markdown & Code
**Content:** Reads "the-verdict.txt".
**Explanation:** The notebook uses a short story, "The Verdict" by Edith Wharton, as the training dataset. It reads the text file into a variable `raw_text`.

## 3. Encoding and Embedding Data

**Cell Type:** Markdown & Code
**Content:** Initializes the GPT-2 tokenizer.
**Explanation:**

- `tokenizer = tiktoken.get_encoding("gpt2")`: Loads the pre-trained BPE (Byte Pair Encoding) tokenizer used by GPT-2.

## 4. Sample Encoding

**Cell Type:** Code
**Content:** Encodes a sample sentence.
**Explanation:** Demonstrates how the tokenizer converts text into a list of integers (tokens).

- `tokenizer.encode(...)`: Converts the string into token IDs.

## 5. Sample Decoding

**Cell Type:** Code
**Content:** Decodes the tokens back to text.
**Explanation:** Verifies that the tokenization is reversible.

- `tokenizer.decode(...)`: Converts the list of token IDs back to the original string.

## 6. Encoding the Book

**Cell Type:** Code
**Content:** Encodes the entire `raw_text`.
**Explanation:** Converts the entire book content into a sequence of tokens (`enc_text`). It also prints the total number of tokens (5145).

## 7. Generating Next Token (Example)

**Cell Type:** Code
**Content:** Loop showing context and desired next token.
**Explanation:** Illustrates the language modeling task: given a context (sequence of tokens), predict the next token. It prints pairs of `context` -> `target`.

## 8. Dataset Class (GPTDatasetV1)

**Cell Type:** Code
**Content:** Defines `GPTDatasetV1` class.
**Explanation:**

- This class inherits from `torch.utils.data.Dataset`.
- `__init__`: Tokenizes the text and creates sliding windows of `max_length`.
- `input_chunk`: The sequence of tokens used as input.
- `target_chunk`: The sequence shifted by one token (the "next token" for each position in the input).
- `__getitem__`: Returns an input-target pair as PyTorch tensors.

## 9. DataLoader Function

**Cell Type:** Code
**Content:** Defines `create_dataloader_v1`.
**Explanation:** Helper function to create a PyTorch `DataLoader`.

- It handles batching, shuffling, and dropping the last incomplete batch.

## 10. Testing DataLoader

**Cell Type:** Code
**Content:** Creates a dataloader with batch size 8 and context size 4.
**Explanation:**

- `next(iter(dataloader))`: Fetches the first batch.
- Prints the input tensor and the target tensor.
- You can see that `target` is just `input` shifted by one position.

## 11. Token Embeddings

**Cell Type:** Code
**Content:** Initializes an embedding layer.
**Explanation:**

- `vocab_size = 50257`: GPT-2 vocabulary size.
- `output_dim = 256`: Size of the embedding vector for each token.
- `torch.nn.Embedding`: Creates a lookup table that maps token IDs to dense vectors.

## 12. Position Embeddings

**Cell Type:** Code
**Content:** Initializes position embedding layer.
**Explanation:**

- GPT-2 uses absolute position embeddings.
- `pos_embedding_layer`: Maps each position index (0 to `max_length-1`) to a vector.
- `input_embeddings = token_embeddings + pos_embeddings`: The final input representation is the sum of token and position embeddings.

## 13. Self-Attention (Concept)

**Cell Type:** Markdown & Code
**Content:** Manual implementation of self-attention scores.
**Explanation:**

- Uses a small example input tensor.
- Calculates **Attention Scores** by computing the dot product between every pair of input vectors (`inputs @ inputs.T`).
- This measures similarity between tokens.

## 14. Attention Weights

**Cell Type:** Code
**Content:** Applies softmax to scores.
**Explanation:**

- `torch.softmax(attn_scores, dim=-1)`: Normalizes the scores so they sum to 1 for each row.
- These are the actual "weights" determining how much focus to put on each other token.

## 15. Context Vectors

**Cell Type:** Code
**Content:** Computes context vectors.
**Explanation:**

- `all_context_vecs = attn_weights @ inputs`: Weighted sum of input vectors.
- Each token's new representation is a blend of all other tokens, weighted by attention.

## 16. Trainable Self-Attention

**Cell Type:** Markdown & Code
**Content:** Introduction to Query, Key, Value matrices.
**Explanation:**

- Introduces `W_query`, `W_key`, `W_value` matrices.
- These project the input into different spaces for the attention mechanism.
- `query = x @ W_query`, `key = x @ W_key`, `value = x @ W_value`.

## 17. Computing Attention Scores

**Cell Type:** Code
**Content:** Computes `keys` and `values`.
**Explanation:**

- Projects the input `inputs` using `W_key` and `W_value` matrices.

## 18. Unnormalized Attention Score (Single)

**Cell Type:** Code
**Content:** Computes dot product for one query-key pair.
**Explanation:**

- Calculates the raw score for a specific query and key.

## 19. Unnormalized Attention Scores (All)

**Cell Type:** Code
**Content:** Computes scores for all keys against one query.
**Explanation:**

- `attn_scores_2 = query_2 @ keys.T`: Efficiently computes scores for the 2nd token against all other tokens.

## 20. Normalized Attention Weights

**Cell Type:** Code
**Content:** Normalizes scores.
**Explanation:**

- `attn_scores_2 / d_k**0.5`: Scales scores by the square root of the key dimension. This prevents gradients from vanishing/exploding.
- `torch.softmax`: Converts scores to probabilities.

## 21. Context Vector (Single)

**Cell Type:** Code
**Content:** Computes context vector for one query.
**Explanation:**

- `context_vec_2 = attn_weights_2 @ values`: Weighted sum of value vectors.

## 22. SelfAttention_v1 Class

**Cell Type:** Code
**Content:** Defines `SelfAttention_v1` class.
**Explanation:**

- Encapsulates the manual steps into a PyTorch module.
- Uses `nn.Parameter` for weights.
- `forward` method computes keys, queries, values, scores, weights, and finally the context vector.

## 23. SelfAttention_v2 Class

**Cell Type:** Code
**Content:** Defines `SelfAttention_v2` class.
**Explanation:**

- Improves `v1` by using `nn.Linear` layers instead of `nn.Parameter`.
- `nn.Linear` handles initialization better and is more idiomatic in PyTorch.
- `bias=qkv_bias`: Option to include or exclude bias terms.

## 24. Causal Attention (Masking)

**Cell Type:** Markdown & Code
**Content:** Explains and implements masking.
**Explanation:**

- **Goal:** Prevent the model from "cheating" by looking at future tokens.
- **Method:** Mask out attention scores for future tokens (upper triangular part of the matrix).

## 25. Simple Masking (Tril)

**Cell Type:** Code
**Content:** Creates a lower triangular mask.
**Explanation:**

- `torch.tril`: Creates a matrix with 1s on and below the diagonal, and 0s above.

## 26. Applying Simple Mask

**Cell Type:** Code
**Content:** Multiplies weights by mask.
**Explanation:**

- Zeroes out future attention weights.
- **Issue:** Rows no longer sum to 1.

## 27. Renormalizing

**Cell Type:** Code
**Content:** Renormalizes masked weights.
**Explanation:**

- Divides by row sums to ensure they sum to 1 again.

## 28. Efficient Masking (Masked Fill)

**Cell Type:** Code
**Content:** Masks scores with negative infinity.
**Explanation:**

- Instead of zeroing weights _after_ softmax, we set scores to `-inf` _before_ softmax.
- `masked_fill(mask.bool(), -torch.inf)`: Sets upper triangular values to negative infinity.
- Softmax of `-inf` is 0, so this naturally results in zero attention weights for future tokens without needing renormalization.

## 29. Dropout

**Cell Type:** Code
**Content:** Applies dropout to attention weights.
**Explanation:**

- `nn.Dropout(0.5)`: Randomly zeroes out elements to prevent overfitting.
- Applied after softmax.

## 30. CausalAttention Class

**Cell Type:** Code
**Content:** Defines `CausalAttention` class.
**Explanation:**

- Combines everything: Linear projections, Causal Masking (using `register_buffer`), Softmax, and Dropout.
- Supports batch processing (`b, num_tokens, d_in = x.shape`).

## 31. Multi-Head Attention Wrapper

**Cell Type:** Code
**Content:** Defines `MultiHeadAttentionWrapper`.
**Explanation:**

- Stacks multiple `CausalAttention` instances (`heads`) in a `nn.ModuleList`.
- `forward`: Concatenates the outputs of all heads.
- This allows the model to attend to different parts of the input simultaneously.

## 32. Multi-Head Attention (Efficient)

**Cell Type:** Code
**Content:** Starts defining `MultiHeadAttention`.
**Explanation:**

- Instead of creating separate layers for each head, it projects input into a larger dimension and then splits it.
- This is computationally more efficient.
- `keys.view(b, num_tokens, self.num_heads, self.head_dim)`: Reshapes the output to separate heads.
- `transpose(1, 2)`: Moves the head dimension to the second position for parallel computation.
- `attn_scores`: Computes dot products for all heads in parallel.
- `out_proj`: Final linear projection to combine head outputs.

## 33. GPT Configuration

**Cell Type:** Code
**Content:** Defines `GPT_CONFIG_124M`.
**Explanation:**

- Dictionary containing hyperparameters for the 124M parameter GPT-2 model.
- `vocab_size`: 50257
- `context_length`: 1024
- `emb_dim`: 768
- `n_heads`: 12
- `n_layers`: 12

## 34. Dummy GPT Model

**Cell Type:** Code
**Content:** Defines `DummyGPTModel`.
**Explanation:**

- A skeletal structure of the GPT model to illustrate the overall architecture.
- Includes Embeddings, Dropout, Transformer Blocks (placeholder), LayerNorm (placeholder), and Output Head.

## 35. Layer Normalization

**Cell Type:** Code
**Content:** Defines `LayerNorm` class.
**Explanation:**

- Implements Layer Normalization manually.
- Centers data to mean 0 and variance 1.
- Adds learnable `scale` and `shift` parameters.
- `eps`: Small epsilon to prevent division by zero.

## 36. GELU Activation

**Cell Type:** Code
**Content:** Defines `GELU` class.
**Explanation:**

- Implements the Gaussian Error Linear Unit activation function.
- Uses the approximation formula used in the original GPT-2 paper.
- Smoother than ReLU, often leading to better performance in Transformers.

## 37. Feed Forward Network

**Cell Type:** Code
**Content:** Defines `FeedForward` class.
**Explanation:**

- A simple two-layer MLP (Multi-Layer Perceptron).
- Expands dimension by 4x (768 -> 3072) and then projects back.
- Uses GELU activation in between.

## 38. Shortcut Connections (Residuals)

**Cell Type:** Markdown & Code
**Content:** Explains and demonstrates shortcut connections.
**Explanation:**

- Shows how adding the input to the output of a layer (`x + layer(x)`) helps gradients flow during backpropagation.
- Compares gradients with and without shortcuts to prove the point.

## 39. Transformer Block

**Cell Type:** Code
**Content:** Defines `TransformerBlock` class.
**Explanation:**

- The core building block of the Transformer.
- Combines:
  1. LayerNorm 1 -> Multi-Head Attention -> Dropout -> Residual Add
  2. LayerNorm 2 -> FeedForward -> Dropout -> Residual Add
- Note: This implementation uses "Pre-LayerNorm" (norm before the sub-layer), which is standard for GPT-2/3.

## 40. GPT Model Class (Start)

**Cell Type:** Code
**Content:** Starts defining `GPTModel`.
**Explanation:**

- Begins the final assembly of the full GPT model using the components defined above.

## 41. GPT Model Class (Full)

**Cell Type:** Code
**Content:** Completes `GPTModel` class.
**Explanation:**

- `__init__`: Initializes Embeddings (Token + Positional), Dropout, Transformer Blocks (Sequential), Final LayerNorm, and Output Head.
- `forward`:
  1. Embeds tokens and positions.
  2. Adds them and applies dropout.
  3. Passes through transformer blocks.
  4. Applies final normalization.
  5. Projects to vocabulary size (logits).

## 42. Testing GPT Model

**Cell Type:** Code
**Content:** Instantiates and runs the model.
**Explanation:**

- Creates a `GPTModel` with `GPT_CONFIG_124M`.
- Runs a sample batch.
- **Output:** Logits of shape `(batch_size, num_tokens, vocab_size)`.

## 43. Parameter Count

**Cell Type:** Code
**Content:** Counts parameters.
**Explanation:**

- Calculates total trainable parameters.
- Result: ~163M. This is more than 124M because we didn't use weight tying (sharing weights between embedding and output layer).

## 44. Weight Tying Explanation

**Cell Type:** Markdown & Code
**Content:** Explains weight tying.
**Explanation:**

- GPT-2 originally shared weights between input embeddings and output projection.
- If we subtract the output head parameters, we get ~124M, matching the paper.

## 45. Text Generation (Simple)

**Cell Type:** Code
**Content:** Defines `generate_text_simple`.
**Explanation:**

- Implements **Greedy Decoding**: Always picks the token with the highest probability.
- Loop:
  1. Get logits for current context.
  2. Take the last token's logits.
  3. Apply softmax to get probabilities.
  4. `argmax` to get the next token ID.
  5. Append to context and repeat.

## 46. Testing Text Generation

**Cell Type:** Code
**Content:** Generates text with the untrained model.
**Explanation:**

- Generates gibberish because weights are random.
- Proves the pipeline works mechanically.

## 47. Loss Function (Cross Entropy)

**Cell Type:** Markdown & Code
**Content:** Explains Cross Entropy Loss.
**Explanation:**

- We need a metric to train the model.
- **Goal:** Maximize probability of the correct next token.
- Equivalent to minimizing the negative log probability (Cross Entropy).

## 48. Manual Loss Calculation

**Cell Type:** Code
**Content:** Calculates loss step-by-step.
**Explanation:**

- Gets logits for inputs.
- Softmax -> Probabilities.
- Selects probabilities corresponding to target tokens.
- Takes log.
- Computes negative mean.
- Result: ~10.8 (high loss).

## 49. PyTorch Cross Entropy

**Cell Type:** Code
**Content:** Prepares for `torch.nn.functional.cross_entropy`.
**Explanation:**

- Flattens logits to `(batch * sequence_length, vocab_size)`.
- Flattens targets to `(batch * sequence_length)`.
- This format is required by PyTorch's loss function.

## 50. Calculating Loss

**Cell Type:** Code
**Content:** Computes loss using PyTorch.
**Explanation:**

- `torch.nn.functional.cross_entropy(logits_flat, targets_flat)`: Efficiently computes the loss.

## 51. Perplexity

**Cell Type:** Code
**Content:** Calculates perplexity.
**Explanation:**

- `perplexity = torch.exp(loss)`.
- Interpretable metric: "How many words is the model confused between?"
- Lower is better.

## 52. Data Preparation

**Cell Type:** Code
**Content:** Reloads text data.
**Explanation:**

- Reads the full text again.
- Prints character and token counts.

## 53. Data Splitting

**Cell Type:** Code
**Content:** Splits data into Train and Validation sets.
**Explanation:**

- 90% Training, 10% Validation.
- Creates DataLoaders for both.

## 54. Loss Calculation Functions

**Cell Type:** Code
**Content:** Defines `calc_loss_batch` and `calc_loss_loader`.
**Explanation:**

- `calc_loss_batch`: Computes loss for a single batch. Moves data to device (GPU/CPU).
- `calc_loss_loader`: Computes average loss over a dataloader (or a subset of batches).

## 55. Initial Loss

**Cell Type:** Code
**Content:** Calculates loss before training.
**Explanation:**

- Checks initial loss on train and val sets.
- Should be high (~10.9).

## 56. Training Loop

**Cell Type:** Code
**Content:** Defines `train_model_simple`.
**Explanation:**

- **Main Loop:** Iterates through epochs.
- **Batch Loop:**
  1. `optimizer.zero_grad()`: Clear gradients.
  2. `loss.backward()`: Compute gradients.
  3. `optimizer.step()`: Update weights.
- **Evaluation:** Periodically checks train/val loss and generates sample text to monitor progress.

## 57. Running Training

**Cell Type:** Code
**Content:** Executes training.
**Explanation:**

- Uses `AdamW` optimizer.
- Trains for 10 epochs.
- Prints loss and generated text samples.
- **Observation:** Loss decreases, text becomes more coherent (though repetitive due to small dataset).

## 58. Plotting Loss

**Cell Type:** Code
**Content:** Plots training and validation loss.
**Explanation:**

- Visualizes the learning curve.
- Shows overfitting (train loss goes down, val loss might plateau or go up).

## 59. Decoding Strategies: Temperature

**Cell Type:** Markdown & Code
**Content:** Explains Temperature Scaling.
**Explanation:**

- **Temperature > 1:** More random/diverse (flattens distribution).
- **Temperature < 1:** More confident/repetitive (sharpens distribution).
- **Temperature = 1:** Standard Softmax.

## 60. Top-k Sampling

**Cell Type:** Markdown & Code
**Content:** Explains and implements Top-k sampling.
**Explanation:**

- **Goal:** Reduce probability of nonsensical tokens by only sampling from the top `k` most likely options.
- **Implementation:**
  1. `torch.topk`: Selects top k values.
  2. `torch.where`: Sets all other values to `-inf`.
  3. `torch.softmax`: Renormalizes the distribution.

## 61. Advanced Generation Function

**Cell Type:** Code
**Content:** Defines `generate` function.
**Explanation:**

- Combines all strategies:
  - **Temperature Scaling**: Divides logits by temperature.
  - **Top-k Sampling**: Filters logits before softmax.
  - **EOS Token**: Stops generation if `eos_id` is produced.
- Uses `torch.multinomial` for sampling (instead of `argmax`).

## 62. Testing Advanced Generation

**Cell Type:** Code
**Content:** Generates text with temperature and top-k.
**Explanation:**

- Demonstrates the new function with `temperature=1.4` and `top_k=25`.

## 63. Saving Model Weights

**Cell Type:** Markdown & Code
**Content:** Saves model state.
**Explanation:**

- `torch.save(model.state_dict(), "model.pth")`: Saves the learned parameters to a file.

## 64. Loading Model Weights

**Cell Type:** Markdown & Code
**Content:** Loads model state.
**Explanation:**

- Creates a new `GPTModel` instance.
- `model.load_state_dict(torch.load(...))`: Loads the saved parameters.
- `model.eval()`: Sets model to evaluation mode (disables dropout).

## 65. Saving Optimizer State

**Cell Type:** Markdown & Code
**Content:** Saves model + optimizer.
**Explanation:**

- Crucial for resuming training later.
- Saves a dictionary containing both `model_state_dict` and `optimizer_state_dict`.

## 66. Loading Pretrained Weights (OpenAI)

**Cell Type:** Markdown & Code
**Content:** Setup for loading original GPT-2 weights.
**Explanation:**

- OpenAI released weights in TensorFlow format.
- We need to download them and convert/load them into our PyTorch model.

## 67. Downloading Weights

**Cell Type:** Code
**Content:** Defines `download_file` and `download_and_load_gpt2`.
**Explanation:**

- Downloads model files (checkpoint, hparams, encoder, etc.) from OpenAI's public server.
- Uses `tqdm` for progress bars.

## 68. Loading TF Checkpoint

**Cell Type:** Code
**Content:** Defines `load_gpt2_params_from_tf_ckpt`.
**Explanation:**

- Uses `tensorflow` to read the checkpoint variables.
- Organizes them into a nested dictionary structure matching the model layers.

## 69. Executing Download

**Cell Type:** Code
**Content:** Runs the download/load function.
**Explanation:**

- Downloads the "124M" model (GPT-2 Small).
- Prints the settings (hparams).

## 70. Inspecting Weights

**Cell Type:** Code
**Content:** Prints weight shapes.
**Explanation:**

- Verifies that weights are loaded and have the expected dimensions (e.g., `wte` is 50257x768).

## 71. Initializing Model for Pretrained Weights

**Cell Type:** Code
**Content:** Creates a new `GPTModel` with correct config.
**Explanation:**

- **Important:** Sets `qkv_bias=True` because the original GPT-2 used biases in attention projections (even though they aren't strictly necessary).
- Updates config with "124M" specific settings.

## 72. Assigning Weights

**Cell Type:** Code
**Content:** Defines `assign` and `load_weights_into_gpt`.
**Explanation:**

- **Crucial Step:** Maps the TensorFlow variables to PyTorch parameters.
- **Transposing:** TensorFlow's `Conv1D` weights are often transposed compared to PyTorch's `Linear` layers. The code handles this with `.T`.
- Iterates through all blocks and assigns Attention (q, k, v, proj), FeedForward (fc, proj), and LayerNorm weights.

## 73. Verifying Pretrained Model

**Cell Type:** Code
**Content:** Generates text with the pretrained model.
**Explanation:**

- Uses the `generate` function with the loaded model.
- **Result:** The model generates coherent, grammatically correct English text ("Every effort moves you toward finding an ideal new way...").
- This confirms that the weights were loaded correctly and the architecture implementation matches GPT-2.
