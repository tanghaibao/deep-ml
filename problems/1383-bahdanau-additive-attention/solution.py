import numpy as np

def softmax(e):
    e -= e.max(axis=-1, keepdims=True)
    ep = np.exp(e)
    return ep / ep.sum(axis=-1, keepdims=True)

def additive_attention(query, keys, W_q, W_k, v):
    """
    query: (d_q,), keys: (n, d_k), W_q: (d_a, d_q), W_k: (d_a, d_k), v: (d_a,)
    Returns (weights (n,), context (d_k,)).
    """
    # Your code here
    q_proj = W_q @ query  # (d_a,)
    k_proj = keys @ W_k.T # (n, d_a)
    hidden = np.tanh(q_proj + k_proj) # (n, d_a)
    e = hidden @ v # (n,)
    weights = softmax(e) # (n,)
    context = weights @ keys # 
    return weights, context
