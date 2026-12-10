"""Differentiable least squares over log focals (mode Z, design doc 3.5).

    min_x  sum_t w_t (x_t - a_t)^2 + sum_(i,j) w_ij (x_j - x_i - l_ij)^2
    (D_w + L_w) x = D_w a + B^T W_e l,     sigma_t^2 = [(D_w + L_w)^-1]_tt

Batched with padding: padded frames get a unit diagonal, zero right-hand side and no edges; padded edges get zero
weight. Edge (i, j) means frame j shows a view magnified by exp(l_ij) relative to frame i, so x_j - x_i = l_ij.
"""
import torch


def solve_lsq(a, w, edges, l, we, frame_mask=None, edge_mask=None, eps=1e-6):
    """a, w [B,T]; edges long [B,E,2]; l, we [B,E]. Returns x [B,T], var [B,T]."""
    B, T = a.shape
    if frame_mask is None:
        frame_mask = torch.ones_like(a, dtype=torch.bool)
    if edge_mask is None:
        edge_mask = torch.ones_like(l, dtype=torch.bool)
    w = torch.where(frame_mask, w, torch.zeros_like(w))
    we = torch.where(edge_mask, we, torch.zeros_like(we))
    A = torch.diag_embed(w + (~frame_mask).to(a.dtype)) + eps * torch.eye(T, dtype=a.dtype, device=a.device)
    rhs = w * a
    if edges.shape[1]:
        i, j = edges[..., 0], edges[..., 1]
        Bi = torch.zeros(B, edges.shape[1], T, dtype=a.dtype, device=a.device)
        Bi.scatter_(2, j[..., None], 1.0)
        Bi.scatter_add_(2, i[..., None], -torch.ones_like(l)[..., None])
        A = A + Bi.transpose(1, 2) @ (we[..., None] * Bi)
        rhs = rhs + (Bi.transpose(1, 2) @ (we * l)[..., None])[..., 0]
    x = torch.linalg.solve(A, rhs[..., None])[..., 0]
    var = torch.diagonal(torch.linalg.inv(A), dim1=-2, dim2=-1)
    return x, var
