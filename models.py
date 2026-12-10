"""Five segmentation models covering different architecture families.

  unet_scratch            classic U-Net, random init            (CNN baseline)
  unet_resnet34           U-Net + ImageNet ResNet-34 encoder    (CNN, skip connections)
  fpn_resnet34            Feature Pyramid Network decoder       (CNN, multi-scale)
  deeplabv3plus_resnet34  DeepLabV3+ (atrous spatial pyramid)   (CNN, atrous convs)
  segformer_b0            SegFormer-B0 (hierarchical Transformer, MiT-B0)  (Transformer)
"""
import os
import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ["unet_scratch", "unet_resnet34", "fpn_resnet34",
               "deeplabv3plus_resnet34", "segformer_b0"]


# ---------------------------------------------------------------- U-Net from scratch
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Original U-Net layout (4 down / 4 up stages) with BatchNorm."""

    def __init__(self, in_channels=3, num_classes=3, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc1 = DoubleConv(in_channels, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.bottleneck = DoubleConv(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.dec4 = DoubleConv(c[3] * 2, c[3])
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = DoubleConv(c[2] * 2, c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = DoubleConv(c[1] * 2, c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = DoubleConv(c[0] * 2, c[0])
        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


# ---------------------------------------------------------------- SegFormer wrapper
class ContigLayerNorm(nn.LayerNorm):
    """LayerNorm that first makes its input contiguous.
    SegFormer feeds transposed (non-contiguous) tensors into LayerNorm, whose backward
    pass crashes on Apple's MPS backend ("view size is not compatible ...")."""

    def forward(self, x):
        return super().forward(x.contiguous())


class SegFormerWrapper(nn.Module):
    """HuggingFace SegFormer -> plain tensor logits at input resolution."""

    def __init__(self, num_classes=3, pretrained=True, checkpoint="nvidia/mit-b0"):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            # ImageNet-pretrained MiT-B0 encoder; the decode head is newly initialised
            # (a "newly initialized weights" warning is expected and fine).
            offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, num_labels=num_classes, local_files_only=offline)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=num_classes))
        # Hugging Face's SegFormer uses ``view`` after transpose in two places.
        # That is valid on CPU but can fail during backward on Apple's MPS
        # backend. Replace those small blocks with reshape-based equivalents.
        for m in self.net.modules():
            if m.__class__.__name__ == "SegformerDWConv":
                m.forward = types.MethodType(_safe_dwconv_forward, m)
            elif m.__class__.__name__ == "SegformerEfficientSelfAttention":
                m.forward = types.MethodType(_safe_attention_forward, m)
        for m in self.net.modules():            # same weights/keys, safer forward on MPS
            if isinstance(m, nn.LayerNorm):
                m.__class__ = ContigLayerNorm

    def forward(self, x):
        logits = self.net(pixel_values=x.contiguous()).logits  # (B, C, H/4, W/4)
        out = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out.contiguous()


def _safe_dwconv_forward(self, hidden_states, height, width):
    batch_size, seq_len, num_channels = hidden_states.shape
    hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, num_channels, height, width)
    hidden_states = self.dwconv(hidden_states)
    return hidden_states.flatten(2).transpose(1, 2)


def _safe_attention_forward(self, hidden_states, height, width, output_attentions=False):
    batch_size, seq_length, _ = hidden_states.shape
    query_layer = self.query(hidden_states).reshape(
        batch_size, -1, self.num_attention_heads, self.attention_head_size
    ).transpose(1, 2)
    if self.sr_ratio > 1:
        batch_size, seq_len, num_channels = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 1).reshape(batch_size, num_channels, height, width)
        hidden_states = self.sr(hidden_states)
        hidden_states = hidden_states.reshape(batch_size, num_channels, -1).permute(0, 2, 1)
        hidden_states = self.layer_norm(hidden_states)
    key_layer = self.key(hidden_states).reshape(
        batch_size, -1, self.num_attention_heads, self.attention_head_size
    ).transpose(1, 2)
    value_layer = self.value(hidden_states).reshape(
        batch_size, -1, self.num_attention_heads, self.attention_head_size
    ).transpose(1, 2)
    attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
    attention_scores = attention_scores / math.sqrt(self.attention_head_size)
    attention_probs = nn.functional.softmax(attention_scores, dim=-1)
    attention_probs = self.dropout(attention_probs)
    context_layer = torch.matmul(attention_probs, value_layer).permute(0, 2, 1, 3).contiguous()
    new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
    context_layer = context_layer.reshape(new_context_layer_shape)
    outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
    return outputs


# ---------------------------------------------------------------- factory
def build_model(name: str, num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    weights = "imagenet" if pretrained else None
    if name == "unet_scratch":
        return UNet(3, num_classes, base=32)
    if name in ("unet_resnet34", "fpn_resnet34", "deeplabv3plus_resnet34"):
        import segmentation_models_pytorch as smp
        cls = {"unet_resnet34": smp.Unet,
               "fpn_resnet34": smp.FPN,
               "deeplabv3plus_resnet34": smp.DeepLabV3Plus}[name]
        return cls(encoder_name="resnet34", encoder_weights=weights, in_channels=3, classes=num_classes)
    if name == "segformer_b0":
        return SegFormerWrapper(num_classes, pretrained)
    raise ValueError(f"Unknown model '{name}'. Choose from {MODEL_NAMES}")
