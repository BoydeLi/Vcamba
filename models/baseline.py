import torch
import torch.nn as nn
import torch.nn.functional as F
from models import build_model
from einops import rearrange, repeat
from .vssblock import VSSBlock
# from mmseg.models import build_segmentor
# from mmcv import ConfigDict
import pdb
from torch.utils.model_zoo import load_url


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        # x = self.relu(x)
        return x

class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 3, 1)
        x = nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x


class FeatureExtraction(nn.Module):
    def __init__(self, config, channel=64, is_pretrained=True, size_img=352):
        super(FeatureExtraction, self).__init__()
        self.pretrained = is_pretrained
        self.size_img = size_img

        # ---- vmamba Backbone ----
        print(f"Creating model: {'vmamba base'}")
        self.backbone = build_model(config, is_pretrain=is_pretrained)
        self.in_planes = config.MODEL.VSSM.EMBED_DIM  # 128 for vmamba-b

        self.rfb1_1 = self.DimReduce(in_dim=self.in_planes, out_dim=channel)
        self.rfb2_1 = self.DimReduce(in_dim=self.in_planes * 2, out_dim=channel)
        self.rfb3_1 = self.DimReduce(in_dim=self.in_planes * 4, out_dim=channel)
        self.rfb4_1 = self.DimReduce(in_dim=self.in_planes * 8, out_dim=channel)

    def DimReduce(self, in_dim=128, out_dim=64, norm_layer=LayerNorm2d):
        return nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=1, padding=1),
            norm_layer(out_dim),
            VSSBlock(hidden_dim=out_dim, mlp_type="ms-mlp", ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        )
    def forward(self, x):
        # Feature Extraction
        outs = self.backbone(x)
        x1, x2, x3, x4 = outs
        x1_rfb = self.rfb1_1(x1)
        x2_rfb = self.rfb2_1(x2)  # channel -> 64
        x3_rfb = self.rfb3_1(x3)  # channel -> 64
        x4_rfb = self.rfb4_1(x4)  # channel -> 64
        return x1_rfb, x2_rfb, x3_rfb, x4_rfb


class PatchExpand(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(
            dim, 4*dim, bias=False) if dim_scale == 4 else nn.Identity()
        self.norm = norm_layer(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1) # B C H W-> B H W C
        x = self.expand(x) # B H W 4C
        B, H, W, C = x.shape
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C//4) # B 2H 2W C
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2) # B 2H 2W C -> B C 2H 2W

        return x

class Decoder(nn.Module):
    def __init__(self, channel=64):
        super(Decoder, self).__init__()

        self.vss1 = VSSBlock(hidden_dim=channel, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        self.pred1 = nn.Conv2d(channel, 1, 3, padding=1)

        self.vss2 = VSSBlock(hidden_dim=channel, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        self.pred2 = nn.Conv2d(channel, 1, 3, padding=1)
        self.up2 = PatchExpand(channel)

        self.vss3 = VSSBlock(hidden_dim=channel, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        self.pred3 = nn.Conv2d(channel, 1, 3, padding=1)
        self.up3 = PatchExpand(channel)

        self.vss4 = VSSBlock(hidden_dim=channel, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        self.pred4 = nn.Conv2d(channel, 1, 3, padding=1)
        self.up4 = PatchExpand(channel)

    def forward(self, x):
        x1_rfb, x2_rfb, x3_rfb, x4_rfb = x[0], x[1], x[2], x[3]

        v4 = self.vss4(x4_rfb)
        pred_4 = self.pred4(v4)
        v4 = self.up4(v4)

        x3_rfb = x3_rfb + v4
        v3 = self.vss3(x3_rfb)
        pred_3 = self.pred3(v3)
        v3 = self.up3(v3)

        x2_rfb = x2_rfb + v3
        v2 = self.vss2(x2_rfb)
        pred_2 = self.pred2(v2)
        v2 = self.up2(v2)

        x1_rfb = x1_rfb + v2
        v1 = self.vss1(x1_rfb)
        pred_1 = self.pred1(v1)

        S_4_pred = F.interpolate(pred_4, scale_factor=32, mode='bilinear')  # Sup-2 (bs, 1, 11, 11) -> (bs, 1, 352, 352)

        S_3_pred = F.interpolate(pred_3, scale_factor=16, mode='bilinear')  # Sup-3 (bs, 1, 22, 22) -> (bs, 1, 352, 352)

        S_2_pred = F.interpolate(pred_2, scale_factor=8, mode='bilinear')  # Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        S_1_pred = F.interpolate(pred_1, scale_factor=4, mode='bilinear')  # Sup-4 (bs, 1, 44, 44) -> (bs, 1, 352, 352)

        return S_4_pred, S_3_pred, S_2_pred, S_1_pred


class Network(nn.Module):
    # res2net based encoder decoder
    def __init__(self, config, channel=64, pretrained=True, imgsize=352):
        super(Network, self).__init__()
        self.channel = channel
        self.imgsize = imgsize
        self.pretrained = pretrained
        self.feat_net = FeatureExtraction(config, self.channel, self.pretrained, self.imgsize)  # transformer encoder
        self.decoder = Decoder(self.channel)
        # if self.pretrained:
        # self.load_model('./resnet50-pretrain.pth')

    def load_model(self, pretrained):
        pretrained_dict = torch.load(pretrained)  # load_url(pretrained)

        print("Load pretrained parameters from {}".format(pretrained))
        self.feat_net.load_state_dict(pretrained_dict, strict=False)

    def forward(self, x, name=None, scene=None):
        fmap = self.feat_net(x)
        out = self.decoder(fmap)
        return out