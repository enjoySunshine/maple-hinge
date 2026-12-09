import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

left = Tensor([[1.0, 2.0], [3.0, 4.0]])
right = Tensor([[5.0, 6.0], [7.0, 8.0]])
thin = Tensor([[1.0, 0.0, 2.0]])
tall = Tensor([[3.0], [4.0]])
wide_l = Tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
wide_r = Tensor([[1.0, 0.0, 1.0]])

show("原乘", left @ right)
attempt("全积", lambda: left.kron(right))
attempt("反积", lambda: right.kron(left))
attempt("窄积", lambda: thin.kron(tall))
attempt("列积", lambda: nn.KhatriRao()(left, right))
attempt("窄列", lambda: nn.KhatriRao()(wide_l, wide_r))

def graded():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    a.kron(b).sum().backward()
    return a.grad

try:
    show("记号", graded())
except Exception as exc:
    traceback.print_exc()
    print("记号", type(exc).__name__, exc)
