import torch
import torch.nn.functional as F


def to_6d(matrix):
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)


def from_6d(value):
    a, b = value.float().split(3, dim=-1)
    first = F.normalize(a, dim=-1)
    e1 = torch.zeros_like(first)
    e1[..., 0] = 1
    first = torch.where(a.norm(dim=-1, keepdim=True) > 1e-6, first, e1)
    residual = b - (first * b).sum(-1, keepdim=True) * first
    axis = F.one_hot(first.abs().argmin(-1), 3).to(first)
    fallback = axis - (first * axis).sum(-1, keepdim=True) * first
    second = F.normalize(torch.where(residual.norm(dim=-1, keepdim=True) > 1e-6, residual, fallback), dim=-1)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), dim=-2)


def quat_to_matrix(q):
    w, x, y, z = F.normalize(q.float(), dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(r):
    a,b,c,d,e,f,g,h,i = r.float().flatten(-2).unbind(-1)
    rad = torch.stack((1+a+e+i, 1+a-e-i, 1-a+e-i, 1-a-e+i), -1)
    candidates = torch.stack((torch.stack((rad[...,0], h-f, c-g, d-b), -1),
                              torch.stack((h-f, rad[...,1], b+d, c+g), -1),
                              torch.stack((c-g, b+d, rad[...,2], f+h), -1),
                              torch.stack((d-b, c+g, f+h, rad[...,3]), -1)), -2)
    index = rad.argmax(-1)[...,None,None].expand(*r.shape[:-2], 1, 4)
    q = F.normalize(candidates.gather(-2, index).squeeze(-2), dim=-1)
    return torch.where(q[..., :1] >= 0, q, -q)


def axis_to_matrix(axis):
    norm = axis.float().norm(dim=-1, keepdim=True)
    half = norm / 2
    q = torch.cat((half.cos(), axis.float() * torch.sinc(half / torch.pi) / 2), -1)
    return quat_to_matrix(q)


def matrix_to_axis(r):
    q = matrix_to_quat(r)
    sine = q[...,1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(sine, q[..., :1])
    return q[...,1:] * torch.where(sine > 1e-7, angle / sine.clamp_min(1e-7), 2.0)


def geodesic(a, b):
    # Keep products in FP32 even when called inside mixed precision.
    with torch.autocast(a.device.type, enabled=False):
        r = a.float().transpose(-1, -2) @ b.float()
        x = torch.stack((r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0],
                         r[..., 1, 0]-r[..., 0, 1]), -1)
        return torch.atan2(x.norm(dim=-1) / 2, (r.diagonal(dim1=-2, dim2=-1).sum(-1)-1) / 2)


def project(matrix):
    u, _, vh = torch.linalg.svd(matrix.float())
    correction = torch.ones_like(u[..., 0, :])
    correction[..., -1] = torch.linalg.det(u @ vh)
    return (u * correction.unsqueeze(-2)) @ vh


def relative_frame(acc, ori, reference):
    inverse = reference.transpose(-1, -2)
    return (inverse[..., None, :, :] @ acc[..., None]).squeeze(-1), inverse[..., None, :, :] @ ori
