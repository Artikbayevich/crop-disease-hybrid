"""Asos (baseline) modellar va taklif etilayotgan gibrid modellar.

Ikki tarmoqli model:
  F1 = P1(B1(x)),  F2 = P2(B2(x))           -- ikki tarmoqdan belgilar xaritasi
  F  = [F1 ; F2]                             -- kanal bo'yicha birlashtirish
  F' = Ms(Mc(F) * F) * (Mc(F) * F)           -- CBAM: kanal (Mc) va fazoviy (Ms) attention
  y  = softmax(W * GAP(F') + b)              -- klassifikator
bunda B1, B2 - oldindan o'qitilgan tarmoqlar, P1, P2 - 1x1 konvolyutsiyali proyeksiya.

Variantlar:
  hybrid          - asosiy model: EfficientNetV2-S (mahalliy tekstura) + ConvNeXt-Tiny (keng kontekst), ImageNet-21k
  hybrid_swin     - CNN + Transformer: ConvNeXt-Tiny + Swin-Tiny (global attention)
  hybrid_lite     - mobil versiya: MobileNetV3 + EfficientNet-B0 (Telegram-bot / smartfon uchun)
  hybrid_noatt    - ablyatsiya: asosiy model, CBAM'siz
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BASELINES = {
    "vgg16": "vgg16.tv_in1k",
    "resnet50": "resnet50.a1_in1k",
    "mobilenetv3": "mobilenetv3_large_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "swin_tiny": "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}

_EFF2 = "tf_efficientnetv2_s.in21k_ft_in1k"
_CNX = "convnext_tiny.fb_in22k_ft_in1k"
HYBRID_VARIANTS = {
    # nom: (1-tarmoq, 2-tarmoq, attention bormi)
    "hybrid": (_EFF2, _CNX, True),
    "hybrid_swin": (_CNX, "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", True),
    "hybrid_lite": ("mobilenetv3_large_100.ra_in1k", "efficientnet_b0.ra_in1k", True),
    "hybrid_noatt": (_EFF2, _CNX, False),
}
ALL_MODELS = list(BASELINES) + list(HYBRID_VARIANTS)


def create_backbone(name, pretrained, img_size, **kw):
    try:
        return timm.create_model(name, pretrained=pretrained, img_size=img_size, **kw)
    except TypeError:  # CNN'lar img_size qabul qilmaydi
        return timm.create_model(name, pretrained=pretrained, **kw)


def to_nchw(feat, model):
    """Har xil arxitekturalar chiqishini (B, C, H, W) ko'rinishiga keltirish."""
    if feat.dim() == 3:  # ViT: (B, N, C) tokenlar
        feat = feat[:, getattr(model, "num_prefix_tokens", 1):]
        s = int(feat.shape[1] ** 0.5)
        return feat.transpose(1, 2).reshape(feat.shape[0], -1, s, s)
    if getattr(model, "output_fmt", "NCHW") == "NHWC":  # Swin
        return feat.permute(0, 3, 1, 2)
    return feat


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))

    def forward(self, x):
        return torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo va boshq., 2018)."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca, self.sa = ChannelAttention(channels, reduction), SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class HybridNet(nn.Module):
    def __init__(self, num_classes, name1, name2, use_attention=True, pretrained=True,
                 proj_dim=512, dropout=0.3, drop_path=0.1, img_size=224):
        super().__init__()
        kw = dict(num_classes=0, global_pool="", drop_path_rate=drop_path)
        self.b1 = create_backbone(name1, pretrained, img_size, **kw)
        self.b2 = create_backbone(name2, pretrained, img_size, **kw)
        c1, c2 = self._channels(self.b1, img_size), self._channels(self.b2, img_size)
        self.p1 = nn.Sequential(nn.Conv2d(c1, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim), nn.GELU())
        self.p2 = nn.Sequential(nn.Conv2d(c2, proj_dim, 1, bias=False), nn.BatchNorm2d(proj_dim), nn.GELU())
        fused = 2 * proj_dim
        self.attention = CBAM(fused) if use_attention else nn.Identity()
        self.norm = nn.LayerNorm(fused)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fused, num_classes)

    @staticmethod
    def _channels(bb, img_size):
        was = bb.training; bb.eval()
        with torch.no_grad():
            c = to_nchw(bb.forward_features(torch.zeros(1, 3, img_size, img_size)), bb).shape[1]
        bb.train(was)
        return c

    def backbone_parameters(self):
        return list(self.b1.parameters()) + list(self.b2.parameters())

    def forward_features(self, x):
        f1 = self.p1(to_nchw(self.b1.forward_features(x), self.b1))
        f2 = self.p2(to_nchw(self.b2.forward_features(x), self.b2))
        if f1.shape[-2:] != f2.shape[-2:]:
            f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        return self.attention(torch.cat([f1, f2], dim=1))

    def forward_head(self, f):
        return self.fc(self.dropout(self.norm(F.adaptive_avg_pool2d(f, 1).flatten(1))))

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def build_model(name, num_classes, pretrained=True, img_size=224, drop_path=0.1):
    if name in BASELINES:
        kw = dict(num_classes=num_classes)
        if not name.startswith("vgg"):
            kw["drop_path_rate"] = drop_path
        return create_backbone(BASELINES[name], pretrained, img_size, **kw)
    if name in HYBRID_VARIANTS:
        n1, n2, att = HYBRID_VARIANTS[name]
        return HybridNet(num_classes, n1, n2, use_attention=att, pretrained=pretrained,
                         drop_path=drop_path, img_size=img_size)
    raise ValueError(f"Noma'lum model: {name}. Mavjud: {ALL_MODELS}")


def param_groups(model, lr, backbone_lr_mult, weight_decay):
    """Oldindan o'qitilgan qismlarga kichikroq, yangi qatlamlarga kattaroq o'qitish tezligi."""
    if isinstance(model, HybridNet):
        bb = {id(p) for p in model.backbone_parameters()}
        backbone = [p for p in model.parameters() if id(p) in bb]
        head = [p for p in model.parameters() if id(p) not in bb]
    else:
        head_params = {id(p) for p in model.get_classifier().parameters()}
        backbone = [p for p in model.parameters() if id(p) not in head_params]
        head = [p for p in model.parameters() if id(p) in head_params]
    return [{"params": backbone, "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
            {"params": head, "lr": lr, "weight_decay": weight_decay}]


def count_params(model):
    return sum(p.numel() for p in model.parameters())
