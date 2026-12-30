"""CIFAR-style ResNet (depth 6n+2) with interchangeable normalization layers.

Used by train.py. ``make_norm`` builds one normalization layer; ``ResNet`` accepts
either a single norm kind or a per-site plan (layout, BN fraction) so that
normalization frequency and residual structure can be varied.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGES = ((16, 1), (32, 2), (64, 2))


class NoNorm(nn.Identity):
    """Identity subclass so diagnostics can still recognize the site."""


class LN2d(nn.Module):
    """Channels-first LayerNorm: normalizes over C at every pixel (ConvNeXt style)."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2], self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


def _per_channel(p):
    """Reshape a 1-D parameter for broadcasting over NCHW; scalars pass through."""
    return p.view(1, -1, 1, 1) if p.dim() == 1 else p


class DyT(nn.Module):
    """Dynamic Tanh: gamma * tanh(alpha * (x - m)) + beta, with optional shift m.

    With ``center`` the per-channel batch mean is subtracted first (BatchNorm's mean
    step without variance scaling); eval mode uses the ``running_mean`` buffer.
    With ``center_mode="group"`` each sample is centered by the mean over its channel
    group and spatial positions (GroupNorm-style, batch-independent, no running buffer).
    """

    def __init__(self, channels, alpha0=0.5, alpha_per_channel=False, shift=False,
                 center=False, center_mode="batch", groups=8):
        super().__init__()
        self.center = center
        self.center_mode = center_mode
        self.groups = max(d for d in range(1, min(groups, channels) + 1) if channels % d == 0)
        self.momentum = 0.1
        if center and center_mode == "batch":
            self.register_buffer("running_mean", torch.zeros(channels))
        self.alpha = nn.Parameter(torch.full((channels,) if alpha_per_channel else (), alpha0))
        self.m = nn.Parameter(torch.zeros(channels)) if shift else None
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def centered(self, x, update=False):
        """Subtract the per-channel mean; ``update`` refreshes running_mean in train mode."""
        if not self.center:
            return x
        if self.center_mode == "group":
            n, c, h, w = x.shape
            xg = x.reshape(n, self.groups, -1)
            return (xg - xg.mean(dim=2, keepdim=True)).reshape(n, c, h, w)
        if not self.training:
            return x - self.running_mean.view(1, -1, 1, 1).to(x.dtype)
        mean = x.mean(dim=(0, 2, 3))
        if update:
            with torch.no_grad():
                self.running_mean.lerp_(mean.detach().float(), self.momentum)
        return x - mean.view(1, -1, 1, 1)

    def pre(self, x, update=False):
        """Return the tanh argument."""
        x = self.centered(x, update)
        if self.m is not None:
            x = x - _per_channel(self.m)
        return _per_channel(self.alpha) * x

    def forward(self, x):
        return _per_channel(self.gamma) * torch.tanh(self.pre(x, self.training)) + _per_channel(self.beta)

    def sat(self, x):
        """Fraction of activations with |tanh| above 0.95 (on the centered input; no buffer update)."""
        return (torch.tanh(self.pre(x)).abs() > 0.95).float().mean().item()


class DerF(nn.Module):
    """Dynamic erf: gamma * erf(alpha * x + s) + beta, with scalar shift s."""

    def __init__(self, channels, alpha0=0.5, alpha_per_channel=False):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((channels,) if alpha_per_channel else (), alpha0))
        self.s = nn.Parameter(torch.zeros(()))
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def pre(self, x):
        """Return the erf argument."""
        return _per_channel(self.alpha) * x + self.s

    def forward(self, x):
        return _per_channel(self.gamma) * torch.erf(self.pre(x)) + _per_channel(self.beta)

    def sat(self, x):
        """Fraction of activations with |erf| above 0.95."""
        return (torch.erf(self.pre(x)).abs() > 0.95).float().mean().item()


NORM_TYPES = (nn.BatchNorm2d, nn.GroupNorm, LN2d, DyT, DerF, NoNorm)


def make_norm(kind, channels, groups=8, alpha0=0.5, alpha_per_channel=False, shift=False, center=False,
              center_mode="batch", **_):
    """Build a normalization layer: bn, gn, ln, dyt, derf or none."""
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        divisor = max(d for d in range(1, min(groups, channels) + 1) if channels % d == 0)
        return nn.GroupNorm(divisor, channels)
    if kind == "ln":
        return LN2d(channels)
    if kind == "dyt":
        return DyT(channels, alpha0, alpha_per_channel, shift, center, center_mode, groups)
    if kind == "derf":
        return DerF(channels, alpha0, alpha_per_channel)
    if kind == "none":
        return NoNorm()
    raise ValueError(kind)


def site_roles(depth, arch="resnet"):
    """Return the role of every normalization site in construction order.

    Roles: 'stem', 'n1' (after the first conv of a block), 'n2' (after the second
    conv) and 'sc' (projection shortcut, present only in the residual architecture).
    """
    blocks = (depth - 2) // 6
    roles, cin = ["stem"], STAGES[0][0]
    for cout, stride in STAGES:
        for i in range(blocks):
            roles += ["n1", "n2"]
            if arch == "resnet" and ((stride if i == 0 else 1) != 1 or cin != cout):
                roles.append("sc")
            cin = cout
    return roles


def num_norm_sites(depth, arch="resnet"):
    return len(site_roles(depth, arch))


LAYOUT_ROLES = {"all": None, "n1_only": {"n1"}, "n2_only": {"n2", "sc"}}


def plan_norms(norm, roles, layout="all", bn_frac=0.0):
    """Assign a norm kind to every site.

    The layout keeps ``norm`` only at the selected roles (others become identity).
    ``bn_frac`` then turns an evenly spaced fraction of the remaining active sites
    into BatchNorm, which keeps the placement deterministic.
    """
    allowed = LAYOUT_ROLES[layout]
    kinds = [norm if allowed is None or r in allowed else "none" for r in roles]
    active = [i for i, k in enumerate(kinds) if k != "none"]
    count = round(bn_frac * len(active))
    for j in range(count):
        kinds[active[int((j + 0.5) * len(active) / count)]] = "bn"
    return kinds


class WSConv2d(nn.Conv2d):
    """Conv2d with scaled Weight Standardization (as in NF-ResNets) in the forward pass.

    Per output channel: w_hat = gain * (w - mean) * rsqrt(var * fan_in + eps), with a fixed
    gain of sqrt(2) and fan_in = in_channels / groups * kh * kw. The effective per-element
    std is therefore sqrt(2 / fan_in), which matches the Kaiming fan_in initialization.
    The statistics are computed in float32; eps keeps the denominator well defined.
    The stored weight stays unstandardized, so raw norms in wnorm.csv are not comparable
    between WS and non-WS runs.
    """

    GAIN = math.sqrt(2.0)
    EPS = 1e-4

    def forward(self, x):
        w = self.weight.float()
        fan_in = w[0].numel()
        mean = w.mean(dim=(1, 2, 3), keepdim=True)
        var = w.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        w = ((w - mean) * torch.rsqrt(var * fan_in + self.EPS) * self.GAIN).to(x.dtype)
        return self._conv_forward(x, w, self.bias)


class Block(nn.Module):
    """Two 3x3 convs with optional identity/projection skip and optional ReZero scale."""

    def __init__(self, cin, cout, stride, make, skip=True, rezero=False, conv=nn.Conv2d):
        super().__init__()
        self.skip = skip
        self.c1 = conv(cin, cout, 3, stride, 1, bias=False)
        self.n1 = make(cout)
        self.c2 = conv(cout, cout, 3, 1, 1, bias=False)
        self.n2 = make(cout)
        self.sc = None
        if skip and (stride != 1 or cin != cout):
            self.sc = nn.Sequential(conv(cin, cout, 1, stride, bias=False), make(cout))
        self.scale = nn.Parameter(torch.zeros(())) if rezero else None

    def forward(self, x):
        out = F.relu(self.n1(self.c1(x)))
        out = self.n2(self.c2(out))
        if not self.skip:
            return F.relu(out)
        if self.scale is not None:
            out = self.scale * out
        return F.relu(out + (x if self.sc is None else self.sc(x)))


class ResNet(nn.Module):
    """CIFAR-style ResNet with 3 stages (16/32/64 channels) and depth 6n+2.

    ``norm`` is a single kind or an explicit list with one entry per site.
    ``stem_stride=2`` halves 64x64 inputs so later stages match CIFAR sizes.
    ``arch='plain'`` removes all skip connections; ``res_scale='rezero'`` multiplies
    each residual branch by a learnable scalar initialized to zero.
    ``stem_norm`` overrides only the stem site: 'bn', 'identity' or 'same' (follow ``norm``).
    ``ws`` standardizes the weights of every conv (not the fc) in the forward pass.
    """

    def __init__(self, depth=20, num_classes=10, norm="bn", stem_stride=1, layout="all",
                 bn_frac=0.0, arch="resnet", res_scale="none", stem_norm="same", ws=False, **norm_kw):
        super().__init__()
        assert (depth - 2) % 6 == 0
        assert not (arch == "plain" and res_scale != "none"), "rezero needs skip connections"
        roles = site_roles(depth, arch)
        if isinstance(norm, (list, tuple)):
            kinds = list(norm)
        else:
            kinds = plan_norms(norm, roles, layout, bn_frac)
        if stem_norm != "same":
            kinds[0] = "bn" if stem_norm == "bn" else "none"
        assert len(kinds) == len(roles)
        self.norm_kinds = kinds
        sites = iter(kinds)

        def make(channels):
            return make_norm(next(sites), channels, **norm_kw)

        conv = WSConv2d if ws else nn.Conv2d
        self.conv = conv(3, 16, 3, stem_stride, 1, bias=False)
        self.norm = make(16)
        layers, cin = [], 16
        for cout, stride in STAGES:
            for i in range((depth - 2) // 6):
                layers.append(Block(cin, cout, stride if i == 0 else 1, make,
                                    arch == "resnet", res_scale == "rezero", conv))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = F.relu(self.norm(self.conv(x)))
        x = self.layers(x)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))
