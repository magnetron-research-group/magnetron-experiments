from magnetron import Tensor, DType, nn, optim, no_grad

import matplotlib
matplotlib.use("QtAgg")
from matplotlib import pyplot as plt

batch_size = 32
block_size = 8
epochs = 5000
eval_iter = 100
lr = 1e-3

with open('/home/mario/Desktop/magnetron-sdr-radio-transcriber/transcription/2026-12-05.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {c:i for i,c in enumerate(chars)}
itos = {i:c for i,c in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = Tensor(encode(text), dtype=DType.i64)
n = int(data.numel*0.9)
train_data = data[:n]
val_data = data[n:]

def batch(split: str) -> tuple[Tensor, Tensor]:
    assert split in ('train', 'val')
    dat = train_data if split == 'train' else val_data
    ix = Tensor.uniform((batch_size,), low=0, high=len(dat)-block_size, dtype=DType.i64)
    x = Tensor.stack([dat[i:i+block_size] for i in ix])
    y = Tensor.stack([dat[i+1:i+block_size+1] for i in ix])
    return x,y

class LM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, vocab_size)


    def forward(self, idx: Tensor, targets: Tensor|None=None) -> tuple[Tensor, Tensor|None]:
        logits = self.tok_emb(idx)
        if targets is None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = nn.CrossEntropyLoss()(logits, targets.one_hot(vocab_size))
        return logits, loss

    def gen(self, idx: Tensor, max_toks: int) -> Tensor:
        for _ in range(max_toks):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = logits.softmax(dim=-1)
            idx_next = probs.multinomial(num_samples=1)
            idx = Tensor.cat([idx, idx_next], dim=1)
        return idx

model = LM()
optim = optim.AdamW(model.parameters(), lr=lr)

@no_grad()
def estimate_loss() -> dict[str, float]:
    out = {}
    model.eval()
    for split in ('train', 'val'):
        losses = Tensor.zeros(eval_iter)
        for k in range(eval_iter):
            x,y = batch(split)
            logits, loss = model(x,y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

train_losses: list[float] = []
val_losses: list[float] = []

for step in range(epochs):
    if step % eval_iter == 0:
        losses = estimate_loss()
        tl = losses["train"].item()
        tv = losses["val"].item()
        print(f'Step {step}: train loss = {tl}, val loss = {tv}')
        train_losses.append(tl)
        val_losses.append(tv)
    xb,yb = batch('train')
    logits, loss = model(xb,yb)
    optim.zero_grad()
    loss.backward()
    optim.step()

ctx = Tensor.zeros(1,1, dtype=DType.i64)
print(decode(model.gen(ctx, max_toks=100)[0].tolist()))

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.plot(range(0, len(train_losses) * eval_iter, eval_iter), train_losses, label="Train")
ax.plot(range(0, len(train_losses) * eval_iter, eval_iter), val_losses, label="Validation")
ax.set(xlabel="Training step", ylabel="Cross-entropy loss")
ax.grid(alpha=0.25)
ax.legend(frameon=False)
plt.show()
