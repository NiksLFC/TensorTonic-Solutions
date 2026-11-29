import torch

def tensor_op(x: torch.Tensor, y: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the operation result as a float32 tensor.
    """
    ans = None
    
    if op == "add":
        ans = torch.add(x, y)
    elif op == "multiply":
        ans = torch.mul(x, y)
    elif op == "matmul":
        ans = x@y
    elif op == "power":
        ans = torch.pow(x, y)
    elif op == "max":
        ans = torch.maximum(x, y)

    return ans
    
