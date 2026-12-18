"""UltraLight VM-UNet model (copied from ultralight-vm-unet.ipynb)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F

GROUPS = 4   # number of channel slices in the PVM layer


def scan(a, b):
    """Computes h[t] = a[t] * h[t-1] + b[t] for every step t (this is Mamba's "memory").
    Instead of walking step by step (slow), we combine in rounds: each step is combined
    with the one 1 step before, then 2 steps before, then 4... so it finishes in log2(T) rounds.
    Shape: (batch, T, channels, state)"""
    T, step = a.shape[1], 1
    while step < T:
        old_b = F.pad(b, (0, 0, 0, 0, step, 0))[:, :T]               # b shifted by `step` positions
        old_a = F.pad(a, (0, 0, 0, 0, step, 0), value=1)[:, :T]      # a shifted (empty slots = 1)
        b = b + a * old_b
        a = a * old_a
        step *= 2
    return b


class SimpleMamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d_inner = expand * d_model
        self.dt_rank, self.d_state = math.ceil(d_model / 16), d_state

        self.in_proj  = nn.Linear(d_model, 2 * d_inner, bias=False)   # produces x and z
        self.conv     = nn.Conv1d(d_inner, d_inner, d_conv, padding=d_conv - 1, groups=d_inner)
        self.x_proj   = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)  # produces dt, B, C
        self.dt_proj  = nn.Linear(self.dt_rank, d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        # Starting values (like the original code): small dt, and negative A so the memory slowly forgets
        dt = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_proj.bias.data = dt + torch.log(-torch.expm1(-dt))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x):                                   # x: (batch, T, d_model)
        T = x.shape[1]
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = F.silu(self.conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2))   # conv looks at neighbours
        dt, B, C = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                   # step size (always positive)
        A = -torch.exp(self.A_log)

        a = torch.exp(dt.unsqueeze(-1) * A)                 # how much of the past we keep
        b = dt.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)   # how much of the current input we add
        h = scan(a, b)                                      # the memory
        y = (h * C.unsqueeze(2)).sum(-1) + x * self.D       # read from the memory
        return self.out_proj(y * F.silu(z))


class PVMLayer(nn.Module):
    """Parallel Vision Mamba: split the channels into GROUPS slices and run the SAME Mamba on all slices together."""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.norm = nn.LayerNorm(in_c)
        self.mamba = SimpleMamba(in_c // GROUPS)            # one shared Mamba = fewer parameters
        self.proj = nn.Linear(in_c, out_c)
        self.skip_scale = nn.Parameter(torch.ones(1))       # learns how much of the input to add back

    def forward(self, x):                                   # x: (B, C, H, W)
        B, C, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))         # image becomes a sequence: (B, H*W, C)
        p = torch.cat(x.chunk(GROUPS, dim=2), dim=0)        # move the slices into the batch dimension
        p = self.mamba(p) + self.skip_scale * p
        x = torch.cat(p.chunk(GROUPS, dim=0), dim=2)        # put the slices back together
        x = self.proj(self.norm(x))
        return x.transpose(1, 2).reshape(B, -1, H, W)


class Bridge(nn.Module):
    """Makes the skip connections smarter: spatial attention (where is it important?) then channel attention (which channel is important?)."""
    def __init__(self, chans):                              # chans = [8, 16, 24, 32, 48]
        super().__init__()
        self.spatial = nn.ModuleList([nn.Conv2d(2, 1, 7, padding=3, bias=False) for _ in chans])
        self.mix = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        self.channel = nn.ModuleList([nn.Linear(sum(chans), c) for c in chans])

    def forward(self, feats):
        outs = []
        for f, conv in zip(feats, self.spatial):            # spatial attention
            s = torch.cat([f.max(1, keepdim=True)[0], f.mean(1, keepdim=True)], dim=1)
            outs.append(f * torch.sigmoid(conv(s)) + f)
        pooled = torch.cat([o.mean((2, 3)) for o in outs], dim=1)    # one summary number per channel
        att = self.mix(pooled.unsqueeze(1)).squeeze(1)
        return [o * torch.sigmoid(lin(att))[:, :, None, None] + o   # channel attention
                for o, lin in zip(outs, self.channel)]


class UltraLightVMUNet(nn.Module):
    def __init__(self, c=(8, 16, 24, 32, 48, 64)):
        super().__init__()
        # Encoder: 3 normal convolutions, then 3 PVM layers
        self.enc1 = nn.Conv2d(3, c[0], 3, padding=1)
        self.enc2 = nn.Conv2d(c[0], c[1], 3, padding=1)
        self.enc3 = nn.Conv2d(c[1], c[2], 3, padding=1)
        self.enc4 = PVMLayer(c[2], c[3])
        self.enc5 = PVMLayer(c[3], c[4])
        self.enc6 = PVMLayer(c[4], c[5])
        self.bridge = Bridge(c[:5])
        # Decoder: 3 PVM layers, then 2 convolutions
        self.dec1 = PVMLayer(c[5], c[4])
        self.dec2 = PVMLayer(c[4], c[3])
        self.dec3 = PVMLayer(c[3], c[2])
        self.dec4 = nn.Conv2d(c[2], c[1], 3, padding=1)
        self.dec5 = nn.Conv2d(c[1], c[0], 3, padding=1)
        self.final = nn.Conv2d(c[0], 1, 1)
        self.ebn = nn.ModuleList([nn.GroupNorm(4, k) for k in c])
        self.dbn = nn.ModuleList([nn.GroupNorm(4, k) for k in c[:5][::-1]])

    def down(self, layer, bn, x):                           # layer -> norm -> halve the size -> GELU
        return F.gelu(F.max_pool2d(bn(layer(x)), 2))

    def up(self, layer, bn, x):                             # layer -> norm -> double the size -> GELU
        return F.gelu(F.interpolate(bn(layer(x)), scale_factor=2, mode="bilinear", align_corners=True))

    def forward(self, x):                                   # x: (B, 3, 256, 256)
        t1 = self.down(self.enc1, self.ebn[0], x)           # 8  channels x 128
        t2 = self.down(self.enc2, self.ebn[1], t1)          # 16 channels x 64
        t3 = self.down(self.enc3, self.ebn[2], t2)          # 24 channels x 32
        t4 = self.down(self.enc4, self.ebn[3], t3)          # 32 channels x 16
        t5 = self.down(self.enc5, self.ebn[4], t4)          # 48 channels x 8
        mid = F.gelu(self.ebn[5](self.enc6(t5)))            # 64 channels x 8  (deepest point)
        t1, t2, t3, t4, t5 = self.bridge([t1, t2, t3, t4, t5])

        d5 = F.gelu(self.dbn[0](self.dec1(mid))) + t5       # the "+ t" is the skip connection
        d4 = self.up(self.dec2, self.dbn[1], d5) + t4
        d3 = self.up(self.dec3, self.dbn[2], d4) + t3
        d2 = self.up(self.dec4, self.dbn[3], d3) + t2
        d1 = self.up(self.dec5, self.dbn[4], d2) + t1
        return F.interpolate(self.final(d1), scale_factor=2, mode="bilinear", align_corners=True)  # logits
