import torch
import torch.nn.functional as functional


def sdpa_attention(q, k, v, heads):
    """UniRig's [batch, tokens, heads, channels] attention through PyTorch."""
    result = functional.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return result.transpose(1, 2)


def sdpa_attention_flat(q, k, v, heads):
    query = q.reshape(q.shape[0], q.shape[1], heads, q.shape[2] // heads)
    key = k.reshape(k.shape[0], k.shape[1], heads, k.shape[2] // heads)
    value = v.reshape(v.shape[0], v.shape[1], heads, v.shape[2] // heads)
    result = sdpa_attention(query, key, value, heads)
    return result.reshape(result.shape[0], result.shape[1], -1)


def sdpa_varlen(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
    """Attend independent serialized patches without a global T×T mask.

    Equal adjacent patch sizes batch together, with at most64 patches and
    65,536 query/key tokens per call. Storage grows with the existing packed
    tensors; no allocation squares the full character's vertex count.
    """
    query_offsets = [int(value) for value in cu_seqlens_q.detach().cpu().tolist()]
    key_offsets = [int(value) for value in cu_seqlens_kv.detach().cpu().tolist()]
    if (len(query_offsets) != len(key_offsets) or len(query_offsets) < 2 or
            query_offsets[0] != 0 or key_offsets[0] != 0 or
            query_offsets[-1] != q.shape[0] or key_offsets[-1] != k.shape[0] or k.shape[0] != v.shape[0]):
        raise ValueError("UniRig packed attention offsets do not match its tensors.")
    output = torch.empty((q.shape[0], q.shape[1], v.shape[2]), dtype=q.dtype, device=q.device)
    index = 0
    while index < len(query_offsets) - 1:
        query_length = query_offsets[index+1] - query_offsets[index]
        key_length = key_offsets[index+1] - key_offsets[index]
        if query_length <= 0 or key_length <= 0:
            raise ValueError("UniRig packed attention requires nonempty patches.")
        end = index + 1
        maximum_batch = min(64, max(1, 65536 // max(query_length, key_length)))
        while (end < len(query_offsets)-1 and end-index < maximum_batch and
               query_offsets[end+1]-query_offsets[end] == query_length and
               key_offsets[end+1]-key_offsets[end] == key_length):
            end += 1
        batch = end - index
        query = q[query_offsets[index]:query_offsets[end]].reshape(batch, query_length, q.shape[1], q.shape[2])
        key = k[key_offsets[index]:key_offsets[end]].reshape(batch, key_length, k.shape[1], k.shape[2])
        value = v[key_offsets[index]:key_offsets[end]].reshape(batch, key_length, v.shape[1], v.shape[2])
        result = sdpa_attention(query, key, value, q.shape[1])
        output[query_offsets[index]:query_offsets[end]] = result.reshape(-1, q.shape[1], v.shape[2])
        index = end
    return output
