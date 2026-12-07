import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import urllib.request
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    from llm_project.tokenizer import BPETokenizer

    return BPETokenizer, mx, nn, optim, urllib


@app.cell
def _(urllib):
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    corpus = urllib.request.urlopen(url).read().decode("utf-8")
    print(len(corpus), len(corpus.split()))
    return (corpus,)


@app.cell
def _(BPETokenizer, corpus):
    tokenizer = BPETokenizer(num_merges=200)
    tokenizer.train(corpus)
    return (tokenizer,)


@app.cell
def _(corpus, tokenizer):
    tokens = tokenizer.encode(corpus)
    return (tokens,)


@app.cell
def _(tokens):
    tokens


@app.cell
def _(mx, nn, tokens):
    data = mx.array(tokens)

    """
    Write a batch function that takes B and max_seq_length:
       - Pick B random start positions i in the data, from 0 to len(data) - max_seq_length - 1.
       - For each start, x is data[i : i + max_seq_length] and y is data[i + 1 : i + max_seq_length + 1].
       - Stack them, so x and y both have shape (B, T).
    """


    def batches(data, B, max_seq_length):
        x_lists = []
        y_list = []

        for _ in range(B):
            idx = mx.random.randint(0, len(data) - max_seq_length - 1).item()

            x_lists.append(data[idx : idx + max_seq_length])
            y_list.append(data[idx + 1 : idx + max_seq_length + 1])

        return mx.stack(x_lists), mx.stack(y_list)


    ## The tokenizer sets the vocab size, which is fed into the GPT class

    class Head(nn.Module):
        def __init__(self, d_model, d_head):
            super().__init__()

            self.W_q = nn.Linear(d_model, d_head, bias=False)
            self.W_k = nn.Linear(d_model, d_head, bias=False)
            self.W_v = nn.Linear(d_model, d_head, bias=False)

        def __call__(self, h):
            T = h.shape[1]

            q = self.W_q(h)
            k = self.W_k(h)
            v = self.W_v(h)

            # q @ k^T
            scores = q @ k.transpose(0,2,1) / (q.shape[2] ** 0.5)

            mask = mx.triu(mx.ones((T, T)), k=1)

            # nulling out future values
            scores = mx.where(mask == 1, -mx.inf, scores)

            weights = mx.softmax(scores, axis=-1)

            return weights @ v 

    class MLP(nn.Module):
        def __init__(self, d_model):
            super().__init__()

            self.fc1 = nn.Linear(d_model, 4 * d_model)
            self.fc2 = nn.Linear(4 * d_model, d_model)
        

        def __call__(self, h):

            return self.fc2(nn.gelu(self.fc1(h)))

    class Block(nn.Module):
        def __init__(self, d_model, n_heads):
            super().__init__()

            d_head = d_model // n_heads
            self.heads_out = [Head(d_model, d_head) for _ in range(n_heads)]
            self.proj = nn.Linear(d_model, d_model)
            self.mlp = MLP(d_model)
            self.ln1 = nn.LayerNorm(d_model)
            self.ln2 = nn.LayerNorm(d_model)

        def __call__(self, h):
            # (B, T, d_model) in -> (B, T, d_model) out
            x = self.ln1(h)
            attention = mx.concatenate([out(x) for out in self.heads_out], axis=-1)
            projection = self.proj(attention)
            h = h + projection

            h = h + self.mlp(self.ln2(h))
            return h

    class GPT(nn.Module):
        def __init__(self, vocab_size, max_seq_length, d_model=128, d_heads=32, N=4):
            super().__init__()

            self.vocab_size = vocab_size
            self.d_model = d_model
            self.max_seq_length = max_seq_length
            self.emb_tok = nn.Embedding(vocab_size, d_model)
            self.emb_pos = nn.Embedding(max_seq_length, d_model) # isnt 

            self.n_heads = d_model // d_heads
            self.blocks = [Block(d_model, self.n_heads) for _ in range(N)]
            self.ln_f = nn.LayerNorm(d_model)

            self.head = nn.Linear(d_model, vocab_size)

        def __call__(self, x):
            pos = mx.arange(x.shape[1])
            h = self.emb_tok(x) + self.emb_pos(pos)

            for block in self.blocks:
                h = block(h)

            return self.head(self.ln_f(h))

    return GPT, batches, data


@app.cell
def _(GPT, nn, optim, tokenizer):

    vocab_size = len(tokenizer.id_to_token)
    max_seq_lenght = 128
    d_model = 128

    model = GPT(vocab_size = vocab_size, max_seq_length = max_seq_lenght, d_model = d_model )
    optimizer = optim.AdamW(learning_rate=3e-4)

    def loss_fn(model, x, y):
        logits = model(x)                                   # (B, T, vocab_size)
        return nn.losses.cross_entropy(logits, y).mean()

    return d_model, loss_fn, max_seq_lenght, model, optimizer


@app.cell
def _(batches, data, loss_fn, max_seq_lenght, model, mx, nn, optimizer):
    B = 32

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    for step in range(1000):
        x, y = batches(train_data, B, max_seq_lenght)
        loss, grads = loss_and_grad(model, x, y)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)

        if step % 100 == 0:
            print(step, loss.item())


if __name__ == "__main__":
    app.run()
