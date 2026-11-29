# -*- coding: utf-8 -*-
"""m01 A2: thay the toi thieu cho k2 (khong cai k2) — chi cac ham Swoosh ma scaling.py cua VietASR goi; torch thuan, co autograd.
SwooshL(x) = log(1 + e^(x-4)) - 0,08 x - 0,035 ; SwooshR(x) = log(1 + e^(x-1)) - 0,08 x - 0,313261687 (dinh nghia trong scaling.py)."""
import torch
import torch.nn.functional as F


def swoosh_l(x):
    return F.softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return F.softplus(x - 1.0) - 0.08 * x - 0.313261687


swoosh_l_forward, swoosh_r_forward = swoosh_l, swoosh_r


def swoosh_l_forward_and_deriv(x):
    return swoosh_l(x), torch.sigmoid(x - 4.0) - 0.08


def swoosh_r_forward_and_deriv(x):
    return swoosh_r(x), torch.sigmoid(x - 1.0) - 0.08
