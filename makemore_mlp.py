"""MLP character-level language model (makemore part 2).

Follows Bengio et al. 2003, "A Neural Probabilistic Language Model":
each character gets a learned embedding, the embeddings of the previous
`block_size` characters are concatenated, passed through a tanh hidden
layer, and a softmax output predicts the next character.
"""

import random

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# ---- hyperparameters --------------------------------------------------------
block_size = 3      # how many previous characters the model sees
n_embd = 10         # size of each character embedding
n_hidden = 200      # neurons in the hidden layer
batch_size = 32
max_steps = 200_000

# ---- data -------------------------------------------------------------------
words = open('names.txt', 'r').read().splitlines()

chars = sorted(set(''.join(words)))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi['.'] = 0                      # '.' marks the start and end of a name
itos = {i: s for s, i in stoi.items()}
vocab_size = len(itos)             # 27


def build_dataset(words):
    """Turn names into (context, next character) pairs."""
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


# 80% train, 10% validation (dev), 10% test
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])

# ---- model parameters -------------------------------------------------------
g = torch.Generator().manual_seed(2147483647)
C = torch.randn((vocab_size, n_embd), generator=g)                 # embedding table
W1 = torch.randn((block_size * n_embd, n_hidden), generator=g)
b1 = torch.randn(n_hidden, generator=g)
W2 = torch.randn((n_hidden, vocab_size), generator=g)
b2 = torch.randn(vocab_size, generator=g)
parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True
print('parameters:', sum(p.nelement() for p in parameters))


def forward(X):
    emb = C[X]                                           # (N, block_size, n_embd)
    h = torch.tanh(emb.view(-1, block_size * n_embd) @ W1 + b1)
    return h @ W2 + b2                                   # logits (N, vocab_size)


# ---- training ---------------------------------------------------------------
lossi = []
for i in range(max_steps):
    # minibatch
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=g)
    loss = F.cross_entropy(forward(Xtr[ix]), Ytr[ix])

    # backward
    for p in parameters:
        p.grad = None
    loss.backward()

    # update, with a step decay of the learning rate halfway through
    lr = 0.1 if i < max_steps // 2 else 0.01
    for p in parameters:
        p.data += -lr * p.grad

    lossi.append(loss.log10().item())
    if i % 20_000 == 0:
        print(f'step {i:6d}  loss {loss.item():.4f}')

plt.plot(lossi)
plt.xlabel('step')
plt.ylabel('log10 minibatch loss')
plt.title('Training loss')
plt.savefig('loss.png', dpi=120, bbox_inches='tight')

# ---- evaluation -------------------------------------------------------------
@torch.no_grad()
def split_loss(X, Y):
    return F.cross_entropy(forward(X), Y).item()


print(f'train loss {split_loss(Xtr, Ytr):.4f}')
print(f'dev   loss {split_loss(Xdev, Ydev):.4f}')
print(f'test  loss {split_loss(Xte, Yte):.4f}')

# ---- sampling -----------------------------------------------------------------
g = torch.Generator().manual_seed(2147483647 + 10)
with torch.no_grad():
    for _ in range(20):
        out = []
        context = [0] * block_size
        while True:
            logits = forward(torch.tensor([context]))
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            out.append(ix)
            if ix == 0:
                break
        print(''.join(itos[i] for i in out))
