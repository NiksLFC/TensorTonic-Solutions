import torch

def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask = None,
) -> torch.Tensor:
    """
    Returns a float32 attention tensor with shape (batch, query length, value width).
    """
    bmm1 = query@key.transpose(2, 1) / torch.sqrt(torch.tensor(query.shape[-1]))
    if mask is not None:
        masked_bmm1 = torch.where(mask, float('-inf'), bmm1)
    else:
        masked_bmm1 = bmm1
    max_values = torch.max(masked_bmm1, dim=-1, keepdims=True).values
    shifted_bmm1 = masked_bmm1-max_values
    exp_shifted_bmm1 = torch.exp(shifted_bmm1)
    exp_shifted_bmm1_red = torch.sum(exp_shifted_bmm1, dim=-1, keepdims=True)
    softmax = exp_shifted_bmm1/exp_shifted_bmm1_red
    return softmax@value
    
    
