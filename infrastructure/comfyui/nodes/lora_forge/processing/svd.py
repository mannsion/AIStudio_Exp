import torch


def svd_basis(b, a, scale=1.0):
    """SVD basis of scale * b @ a without forming the (out, in) product.

    b is (out, r) and a is (r, in). Returns u (out, m), s (m,) and v (in, m) with
    scale * b @ a == u @ diag(s) @ v.T, singular values descending and the columns of
    u and v orthonormal: QR of b and of a.T, then the SVD of the small core.
    """
    b = b.to(torch.float32)
    a = a.to(torch.float32)
    qb, rb = torch.linalg.qr(b)
    qa, ra = torch.linalg.qr(a.T)
    core = scale * (rb @ ra.T)
    uc, s, vh = torch.linalg.svd(core, full_matrices=False)
    return qb @ uc, s, qa @ vh.T
