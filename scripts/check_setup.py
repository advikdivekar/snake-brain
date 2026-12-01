"""Phase 0: check that the lab equipment works.

Run with:  uv run python scripts/check_setup.py
"""

import torch

# 1. Which "brain hardware" do we have?
#    MPS = Metal Performance Shaders = the GPU inside your M3 chip.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"PyTorch {torch.__version__}, using device: {device}")

# 2. A tensor is just a grid of numbers. This one is 3 rows x 4 columns.
x = torch.randn(3, 4, device=device)
print("A random tensor of shape", tuple(x.shape))

# 3. The smallest possible "learning" experiment.
#    Hidden rule: y = 3*x + 2. The model starts knowing nothing (w=0, b=0)
#    and has to discover the rule only from examples.
xs = torch.linspace(-1, 1, 100, device=device)
ys = 3 * xs + 2

w = torch.zeros(1, device=device, requires_grad=True)  # requires_grad = "track how to blame me"
b = torch.zeros(1, device=device, requires_grad=True)
optimizer = torch.optim.SGD([w, b], lr=0.1)

for step in range(200):
    prediction = w * xs + b
    loss = ((prediction - ys) ** 2).mean()  # how wrong are we, on average?
    optimizer.zero_grad()  # forget last step's blame
    loss.backward()        # work out how much w and b each contributed to the error
    optimizer.step()       # nudge w and b a little in the direction that reduces error
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.4f}  w={w.item():.2f}  b={b.item():.2f}")

print(f"Learned rule: y = {w.item():.2f}*x + {b.item():.2f}   (true rule: y = 3x + 2)")

# 4. Is TransformerLens (our "brain-scanner" library) installed?
import transformer_lens

print("TransformerLens is ready:", transformer_lens.__name__)
