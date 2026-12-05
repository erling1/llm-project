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
def _(d_model, mx, nn, tokens, vocab_size):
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
        def __init__(self):
            super().__init__()

            self.W_q = nn.Linear(d_model, vocab_size)
            self.W_k = nn.Linear(d_model, vocab_size)
            self.W_w = nn.Linear(d_model, vocab_size)

        def __call__(self, h):

            self.W_q(h)
            self.W_k(h)
            self.W_w(h)

    class GPT(nn.Module):
        def __init__(self, vocab_size, max_seq_length, d_model=128):
            super().__init__()

            self.vocab_size = vocab_size
            self.d_model = d_model
            self.max_seq_length = max_seq_length

            self.emb_tok = nn.Embedding(vocab_size, d_model)
            self.emb_pos = nn.Embedding(max_seq_length, d_model) # isnt 
            self.head = nn.Linear(d_model, vocab_size)

        def __call__(self, x):
            pos = mx.arange(x.shape[1])
            h = self.emb_tok(x) + self.emb_pos(pos)
            return self.head(h)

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

    return d_model, loss_fn, max_seq_lenght, model, optimizer, vocab_size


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
