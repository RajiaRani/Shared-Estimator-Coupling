import torch
import analyze_real as A


class ReLUSAE(torch.nn.Module):
    def __init__(self, d, m, k):
        super().__init__()
        self.enc = torch.nn.Linear(d, m)
        self.dec = torch.nn.Linear(m, d, bias=False)

    def encode(self, x):
        return torch.relu(self.enc(x))

    def forward(self, x):
        return self.dec(self.encode(x))


def train_sae_relu(H, m, k, steps, lr, seed, device, l1=1e-2):
    torch.manual_seed(seed)
    X = torch.tensor(H, dtype=torch.float32, device=device)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    sae = ReLUSAE(X.shape[1], m, k).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = Xn.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (min(1024, n),), device=device)
        xb = Xn[idx]
        z = sae.encode(xb)
        loss = ((sae.dec(z) - xb) ** 2).mean() + l1 * z.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return sae, (mu, sd)


A.train_sae = train_sae_relu

if __name__ == "__main__":
    A.main()
