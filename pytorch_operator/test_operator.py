"""Lectures 30 and 31: add a backward pass, and test it. A wrong gradient gives no error message."""
import glob
import torch

torch.ops.load_library((glob.glob("my_ops*.so") + glob.glob("my_ops*.pyd"))[0])
square = torch.ops.my_ops.fast_square


class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return square(x)

    @staticmethod
    def backward(ctx, grad):
        return 2 * ctx.saved_tensors[0] * grad


class WrongSquare(Square):
    @staticmethod
    def backward(ctx, grad):
        return 3 * ctx.saved_tensors[0] * grad  # wrong: it should be 2


x = torch.randn(1000)
print("PASS" if torch.equal(square(x), x * x) else "FAIL", " forward")
x = torch.randn(5, dtype=torch.double, requires_grad=True)     # gradcheck needs double precision
print("PASS" if torch.autograd.gradcheck(Square.apply, x) else "FAIL", " backward")
found = not torch.autograd.gradcheck(WrongSquare.apply, x, raise_exception=False)
print("PASS" if found else "FAIL", " gradcheck finds the wrong backward pass")
