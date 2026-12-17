"""The encoder-decoder transformer of this course in plain NumPy: the code of notebooks 01-14 in one file.

Every box has `forward` and `backward`. `backward` takes the gradient of the loss with respect to the box's
output, stores the gradient of each parameter W as dW, and returns the gradient for the box's input.
Notebook 13 checks that this file and the notebooks' own code agree.
"""
from datetime import date, timedelta

import numpy as np

# ---------------------------------------------------------------- data (notebooks 01 and 02)
MONTHS = "January February March April May June July August September October November December".split()
PAD, BOS, EOS = 0, 1, 2
VOCAB = ["<pad>", "<bos>", "<eos>"] + sorted(set("".join(MONTHS)) | set("0123456789 ,-/"))
ID = {ch: i for i, ch in enumerate(VOCAB)}


def write_date(d, style):
    month = MONTHS[d.month - 1]
    return [f"{d.day} {month[:3]} {d.year}", f"{month} {d.day}, {d.year}",
            f"{d.day} {month} {d.year}", f"{d.day:02d}/{d.month:02d}/{d.year}"][style]


def make_dates(n=7500, seed=0):
    """n different dates between 1950 and 2049, each in one random style: [(input text, target text), ...]"""
    rng = np.random.default_rng(seed)
    days = rng.choice(36500, n, replace=False)
    dates = [date(1950, 1, 1) + timedelta(int(k)) for k in days]
    return [(write_date(d, rng.integers(4)), d.isoformat()) for d in dates]


def encode(text):
    return [ID[ch] for ch in text]


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def pad_batch(texts):
    X = np.full((len(texts), max(map(len, texts))), PAD)
    for i, text in enumerate(texts):
        X[i, :len(text)] = encode(text)
    return X


def make_batch(pairs):
    """[(text, target), ...] -> encoder input (B, S), decoder input (B, 11), target (B, 11)"""
    both = np.array([[BOS] + encode(target) + [EOS] for _, target in pairs])
    return pad_batch([text for text, _ in pairs]), both[:, :-1], both[:, 1:]


# ---------------------------------------------------------------- attention (notebooks 05-07 and 12)
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def attention(Q, K, V, mask=None):
    """mask: True where reading is allowed. Its shape must fit the weights (..., T, S)."""
    scores = Q @ K.swapaxes(-1, -2) / K.shape[-1] ** 0.5
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    A = softmax(scores)
    return A @ V, A


def attention_backward(dout, Q, K, V, A):
    dV = A.swapaxes(-1, -2) @ dout
    dA = dout @ V.swapaxes(-1, -2)
    dscores = A * (dA - (A * dA).sum(axis=-1, keepdims=True)) / K.shape[-1] ** 0.5
    return dscores @ K, dscores.swapaxes(-1, -2) @ Q, dV


def split_heads(X, h):
    return X.reshape(*X.shape[:-1], h, X.shape[-1] // h).swapaxes(-3, -2)


def join_heads(X):
    X = X.swapaxes(-3, -2)
    return X.reshape(*X.shape[:-2], -1)


def weight_gradient(x, dout):
    """For out = x @ W: the gradient of W, added up over all tokens of all sequences."""
    return x.reshape(-1, x.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])


class MultiHeadAttention:
    def __init__(self, d_model, h, rng):
        assert d_model % h == 0, "d_model must be divisible by the number of heads"
        self.h = h
        self.W_Q, self.W_K, self.W_V, self.W_O = rng.normal(0, d_model ** -0.5, (4, d_model, d_model))

    def forward(self, x, memory, mask=None):
        Q = split_heads(x @ self.W_Q, self.h)
        K = split_heads(memory @ self.W_K, self.h)
        V = split_heads(memory @ self.W_V, self.h)
        out, self.A = attention(Q, K, V, mask)
        joined = join_heads(out)
        self.cache = x, memory, Q, K, V, joined
        return joined @ self.W_O

    def backward(self, dout):
        """Returns two gradients: for x (who asked) and for memory (who was read)."""
        x, memory, Q, K, V, joined = self.cache
        self.dW_O = weight_gradient(joined, dout)
        dheads = split_heads(dout @ self.W_O.T, self.h)
        dQ, dK, dV = (join_heads(g) for g in attention_backward(dheads, Q, K, V, self.A))
        self.dW_Q, self.dW_K, self.dW_V = weight_gradient(x, dQ), weight_gradient(memory, dK), weight_gradient(memory, dV)
        return dQ @ self.W_Q.T, dK @ self.W_K.T + dV @ self.W_V.T


# ---------------------------------------------------------------- the other boxes (notebooks 02, 03, 09, 11 and 13)
class Embedding:
    def __init__(self, vocab_size, d_model, rng):
        self.E = rng.normal(0, d_model ** -0.5, (vocab_size, d_model))

    def forward(self, ids):
        self.ids = ids
        return self.E[ids] * self.E.shape[1] ** 0.5

    def backward(self, dout):
        self.dE = np.zeros_like(self.E)
        np.add.at(self.dE, self.ids, dout * self.E.shape[1] ** 0.5)


def positional_encoding(length, d_model):
    angle = np.arange(length)[:, None] / 10000 ** (np.arange(0, d_model, 2) / d_model)
    P = np.zeros((length, d_model))
    P[:, 0::2], P[:, 1::2] = np.sin(angle), np.cos(angle)
    return P


class LayerNorm:
    def __init__(self, d_model):
        self.gamma, self.beta = np.ones(d_model), np.zeros(d_model)

    def forward(self, x):
        centred = x - x.mean(axis=-1, keepdims=True)
        self.std = np.sqrt((centred ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        self.n = centred / self.std
        return self.gamma * self.n + self.beta

    def backward(self, dout):
        self.dgamma = (dout * self.n).reshape(-1, dout.shape[-1]).sum(axis=0)
        self.dbeta = dout.reshape(-1, dout.shape[-1]).sum(axis=0)
        dn = dout * self.gamma
        return (dn - dn.mean(axis=-1, keepdims=True) - self.n * (dn * self.n).mean(axis=-1, keepdims=True)) / self.std


class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W, self.b = rng.normal(0, (2 / (n_in + n_out)) ** 0.5, (n_in, n_out)), np.zeros(n_out)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW, self.db = weight_gradient(self.x, dout), dout.reshape(-1, dout.shape[-1]).sum(axis=0)
        return dout @ self.W.T


class FeedForward:
    def __init__(self, d_model, d_ff, rng):
        self.linear1, self.linear2 = Linear(d_model, d_ff, rng), Linear(d_ff, d_model, rng)

    def forward(self, x):
        self.z = self.linear1.forward(x)
        return self.linear2.forward(np.maximum(0, self.z))

    def backward(self, dout):
        return self.linear1.backward(self.linear2.backward(dout) * (self.z > 0))


# ---------------------------------------------------------------- layers and model (notebooks 10, 11 and 13)
class EncoderLayer:
    def __init__(self, d_model, h, d_ff, rng):
        self.attention, self.norm1 = MultiHeadAttention(d_model, h, rng), LayerNorm(d_model)
        self.feed_forward, self.norm2 = FeedForward(d_model, d_ff, rng), LayerNorm(d_model)

    def forward(self, x, padding_mask=None):
        x = self.norm1.forward(x + self.attention.forward(x, x, padding_mask))
        x = self.norm2.forward(x + self.feed_forward.forward(x))
        return x

    def backward(self, g):
        g = self.norm2.backward(g)
        g = g + self.feed_forward.backward(g)
        g = self.norm1.backward(g)
        dx, dmemory = self.attention.backward(g)
        return g + dx + dmemory


class DecoderLayer:
    def __init__(self, d_model, h, d_ff, rng):
        self.self_attention, self.norm1 = MultiHeadAttention(d_model, h, rng), LayerNorm(d_model)
        self.cross_attention, self.norm2 = MultiHeadAttention(d_model, h, rng), LayerNorm(d_model)
        self.feed_forward, self.norm3 = FeedForward(d_model, d_ff, rng), LayerNorm(d_model)

    def forward(self, y, memory, causal_mask=None, padding_mask=None):
        y = self.norm1.forward(y + self.self_attention.forward(y, y, causal_mask))
        y = self.norm2.forward(y + self.cross_attention.forward(y, memory, padding_mask))
        y = self.norm3.forward(y + self.feed_forward.forward(y))
        return y

    def backward(self, g):
        """Returns the gradient for y, and the one that goes back to the encoder."""
        g = self.norm3.backward(g)
        g = g + self.feed_forward.backward(g)
        g = self.norm2.backward(g)
        dy, dmemory = self.cross_attention.backward(g)
        g = self.norm1.backward(g + dy)
        dy, dy_read = self.self_attention.backward(g)
        return g + dy + dy_read, dmemory


class Transformer:
    def __init__(self, vocab_size=43, d_model=32, h=4, d_ff=128, n_layers=1, seed=0):
        rng = np.random.default_rng(seed)
        self.embed_in, self.embed_out = Embedding(vocab_size, d_model, rng), Embedding(vocab_size, d_model, rng)
        self.encoder = [EncoderLayer(d_model, h, d_ff, rng) for _ in range(n_layers)]
        self.decoder = [DecoderLayer(d_model, h, d_ff, rng) for _ in range(n_layers)]
        self.linear = Linear(d_model, vocab_size, rng)

    def encode(self, X):
        """Input ids (B, S) -> memory (B, S, d_model) and the padding mask (B, 1, 1, S)"""
        padding_mask = (X != PAD)[:, None, None, :]
        x = self.embed_in.forward(X)
        x = x + positional_encoding(X.shape[1], x.shape[-1]).astype(x.dtype)
        for layer in self.encoder:
            x = layer.forward(x, padding_mask)
        return x, padding_mask

    def decode(self, Y, memory, padding_mask):
        """Ids written so far (B, T) -> scores for the next character at every position (B, T, vocab)"""
        causal_mask = np.tril(np.ones((Y.shape[1], Y.shape[1]), dtype=bool))
        y = self.embed_out.forward(Y)
        y = y + positional_encoding(Y.shape[1], y.shape[-1]).astype(y.dtype)
        for layer in self.decoder:
            y = layer.forward(y, memory, causal_mask, padding_mask)
        return self.linear.forward(y)

    def forward(self, X, Y):
        return self.decode(Y, *self.encode(X))

    def backward(self, dlogits):
        g = self.linear.backward(dlogits)
        dmemory = 0
        for layer in reversed(self.decoder):
            g, dm = layer.backward(g)
            dmemory = dmemory + dm
        self.embed_out.backward(g)
        g = dmemory
        for layer in reversed(self.encoder):
            g = layer.backward(g)
        self.embed_in.backward(g)


def parameters(thing, path=""):
    """Every parameter of a model: (name, box that owns it, attribute). Its gradient is the attribute "d" + name."""
    for name, value in list(vars(thing).items()):
        if name in ("W_Q", "W_K", "W_V", "W_O", "W", "b", "E", "gamma", "beta"):
            yield path + name, thing, name
        elif isinstance(value, list):
            for k, item in enumerate(value):
                yield from parameters(item, f"{path}{name}{k}.")
        elif hasattr(value, "__dict__"):
            yield from parameters(value, f"{path}{name}.")


# ---------------------------------------------------------------- training and use (notebooks 11, 13, 14 and 15)
def loss_and_gradient(logits, target):
    """Average cross-entropy, and its gradient with respect to the logits."""
    P = softmax(logits)
    right = np.take_along_axis(P, target[..., None], axis=-1)
    dlogits = P.copy()
    np.put_along_axis(dlogits, target[..., None], right - 1, axis=-1)
    return -np.log(right + 1e-12).mean(), dlogits / target.size


class Adam:
    def __init__(self, model, beta1=0.9, beta2=0.999):
        self.model, self.beta1, self.beta2, self.t = model, beta1, beta2, 0
        self.m, self.v = {}, {}

    def step(self, lr):
        self.t += 1
        for name, box, key in parameters(self.model):
            W, g = getattr(box, key), getattr(box, "d" + key)
            m = self.m[name] = self.beta1 * self.m.get(name, 0) + (1 - self.beta1) * g
            v = self.v[name] = self.beta2 * self.v.get(name, 0) + (1 - self.beta2) * g * g
            W -= lr * (m / (1 - self.beta1 ** self.t)) / (np.sqrt(v / (1 - self.beta2 ** self.t)) + 1e-8)


def learning_rate(step, steps, peak=3e-3, warmup=200):
    """Up in a straight line, then down along half a cosine wave to zero."""
    if step <= warmup:
        return peak * step / warmup
    return float(peak * 0.5 * (1 + np.cos(np.pi * (step - warmup) / (steps - warmup))))


def train(model, pairs, steps=1500, batch_size=64, seed=0, peak=3e-3, every=None, watch=None):
    """Train with Adam. Calls watch(step, loss) after every `every` steps. Returns the loss of each step."""
    rng, optimizer, losses = np.random.default_rng(seed), Adam(model), []
    for _, box, key in parameters(model):                             # 32-bit numbers: faster, and exact enough
        setattr(box, key, getattr(box, key).astype(np.float32))
    for step in range(1, steps + 1):
        X, Y_in, Y_out = make_batch([pairs[i] for i in rng.integers(0, len(pairs), batch_size)])
        loss, dlogits = loss_and_gradient(model.forward(X, Y_in), Y_out)
        losses.append(float(loss))
        model.backward(dlogits)
        optimizer.step(learning_rate(step, steps, peak))
        if watch and step % every == 0:                               # after the update: watch may run the model itself
            watch(step, losses[-1])
    return losses


def greedy(model, texts, steps=11):
    """Write one character at a time, always the most probable one."""
    memory, padding_mask = model.encode(pad_batch(texts))             # the encoder runs once
    Y = np.full((len(texts), 1), BOS)
    for _ in range(steps):
        scores = model.decode(Y, memory, padding_mask)
        Y = np.concatenate([Y, scores[:, -1].argmax(-1)[:, None]], axis=1)
    return [decode(row[1:]).split("<eos>")[0] for row in Y]


def exact_match(model, pairs):
    """Share of dates that are completely right."""
    return np.mean([p == t for p, (_, t) in zip(greedy(model, [x for x, _ in pairs]), pairs)])
