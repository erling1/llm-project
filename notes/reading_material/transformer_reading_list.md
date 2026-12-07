# Reading material: from one attention head to a full GPT

Reading for each step left after the single causal self-attention `Head`, in build order.
Each step has a matching panel in the [Excalidraw drawing](https://app.excalidraw.com/s/30je1wOlVQw/8uw2y4BgMX4).

## 1. Residual connection

`h = h + sublayer(h)`. Each sublayer adds to `h` instead of replacing it, so the token's own vector and its gradients pass straight through.

- He et al., *Deep Residual Learning for Image Recognition*: https://arxiv.org/abs/1512.03385
- Karpathy, *Let's build GPT: from scratch, in code, spelled out* (YouTube), the residual part is around 1:26:00

Drawing: 3c++ step 3

## 2. Multi-head attention

`n_heads` Heads, each `d_head = d_model / n_heads` wide. Concatenate them back to `(B, T, d_model)`, then a projection `(d_model, d_model)` mixes the heads.

- Vaswani et al., *Attention Is All You Need*, section 3.2: https://arxiv.org/abs/1706.03762
- Jay Alammar, *The Illustrated Transformer*: https://jalammar.github.io/illustrated-transformer/

Drawing: 3b++

## 3. MLP (feed-forward)

`Linear(d_model, 4·d_model) → GELU → Linear(4·d_model, d_model)`, on each token on its own.

- Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories*: https://arxiv.org/abs/2012.14913
- Hendrycks & Gimpel, *Gaussian Error Linear Units (GELUs)*: https://arxiv.org/abs/1606.08415

Drawing: 3c+

## 4. LayerNorm (pre-norm)

For each token's row, `(x − mean) / std`, then the learned `γ` and `β`. It goes before attention and before the MLP.

- Ba et al., *Layer Normalization*: https://arxiv.org/abs/1607.06450
- Xiong et al., *On Layer Normalization in the Transformer Architecture* (why pre-norm): https://arxiv.org/abs/2002.04745

Drawing: 3c++ steps 1–2

## 5. Block × N and a final LayerNorm

A `Block` holds two residual lines (attention, then MLP). Stack `N` of them, then `ln_f` before `head`.

- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), section 2.3: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Karpathy, nanoGPT `model.py` (the whole model in about 300 lines): https://github.com/karpathy/nanoGPT/blob/master/model.py

Drawing: 3c++ steps 4–5

## 6. Training: validation loss and dropout

Hold back 10% of the tokens, measure the loss on them with a forward pass only, and add dropout only if the validation loss starts rising.

- Karpathy, *A Recipe for Training Neural Networks*: https://karpathy.github.io/2019/04/25/recipe/
- Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*: https://jmlr.org/papers/v15/srivastava14a.html

Drawing: 3e

## MLX reference

`nn.LayerNorm`, `nn.gelu`, `nn.Dropout`, `mx.concatenate` and the rest: https://ml-explore.github.io/mlx/build/html/python/nn.html
