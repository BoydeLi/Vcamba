import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from vmamba_aftertem import Network
from .vssblock import VSSBlock
from einops import rearrange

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
        return x


class SpatialAttention(nn.Module):
  def __init__(self, in_C, kernel_size=7):
    super(SpatialAttention, self).__init__()

    assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
    padding = 3 if kernel_size == 7 else 1
    self.in_channels = in_C
    self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
    self.sigmoid = nn.Sigmoid()
    self.conv11 = nn.Conv2d(self.in_channels, self.in_channels, kernel_size=1, bias=False)
    self.bn11 = nn.BatchNorm2d(self.in_channels)

  def forward(self, x):
    input = x
    avg_out = torch.mean(x, dim=1, keepdim=True)
    max_out, _ = torch.max(x, dim=1, keepdim=True)
    x = torch.cat([avg_out, max_out], dim=1)
    x = self.conv1(x)
    x = self.sigmoid(x)
    out = input * x

    out = F.relu(self.bn11(self.conv11(out)), inplace=True)

    return out

class ChannelAttention(nn.Module):
  def __init__(self, in_channels, ratio=16):
    super(ChannelAttention, self).__init__()

    self.in_channels = in_channels

    self.linear_1 = nn.Linear(self.in_channels, self.in_channels // ratio)
    self.linear_2 = nn.Linear(self.in_channels // ratio, self.in_channels)
    self.conv1 = nn.Conv2d(self.in_channels, self.in_channels, kernel_size=1, bias=False)
    self.bn1 = nn.BatchNorm2d(self.in_channels)

  def forward(self, input_):
    n_b, n_c, h, w = input_.size()

    feats = F.adaptive_avg_pool2d(input_, (1, 1)).view((n_b, n_c))
    feats = F.relu(self.linear_1(feats))
    feats = torch.sigmoid(self.linear_2(feats))

    feats = feats.view((n_b, n_c, 1, 1))
    feats = feats.expand_as(input_).clone()
    out = torch.mul(input_, feats)
    out = F.relu(self.bn1(self.conv1(out)), inplace=True)

    return out


class ShortsDiffer(nn.Module):
    def __init__(self, in_channels):
        super(ShortsDiffer, self).__init__()
        self.in_channels = in_channels
        self.frame1_conv = BasicConv2d(in_channels, in_channels, 3, padding=1)
        self.frame2_conv = BasicConv2d(in_channels, in_channels, 3, padding=1)
        self.differ_conv = BasicConv2d(in_channels, in_channels, 3, padding=1)
        self.differ_avg = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.diff_aggre = BasicConv2d(in_channels, 1, 1)

    def forward(self, frame1, frame2):  # B, C, H, W
        frame1 = self.frame1_conv(frame1)
        frame2 = self.frame2_conv(frame2)
        frame_diff = frame2 - frame1
        frame_diff = self.differ_conv(frame_diff) + self.differ_avg(frame_diff) + frame_diff
        diff_weight = self.diff_aggre(frame_diff) # B, 1, H, W
        diff_weight = F.sigmoid(diff_weight) # B, 1, H, W
        frame2 = frame2 * diff_weight + frame2 # B, C, H, W
        return frame2

class ShortsMotion(nn.Module):
    def __init__(self, in_channels):
        super(ShortsMotion, self).__init__()
        self.in_channels = in_channels
        self.ShortsDiffer = ShortsDiffer(in_channels)

    def forward(self, x): # B F C H W
        origin_shape = x.shape # B F C H W
        B = origin_shape[0] # batch
        f_size = origin_shape[1] # frames length
        frames = x.split(1, dim=1) # F B 1 C H W
        frames_reshaped = [frame.reshape(B * 1, *origin_shape[2:]) for frame in frames] # F B C H W
        frames_out = [frames_reshaped[0]]
        for i in range(len(frames_reshaped) - 1):
            frame1 = frames_reshaped[i] # B, C, H, W
            frame2 = frames_reshaped[i + 1]
            frame2_out = self.ShortsDiffer(frame1, frame2)
            frames_out.append(frame2_out)
        frames_out_tensor = torch.stack(frames_out, dim=0)  # [F, B, C, H, W]
        frames_out_tensor = frames_out_tensor.permute(1, 0, 2, 3, 4)  # [F, B, C, H, W] -> [B, F, C, H, W]
        return frames_out_tensor

class SBE(nn.Module):
  def __init__(self, in_channels, window_length):
    super(SBE, self).__init__()
    self.window_length = window_length
    self.in_channels = in_channels
    self.CA = ChannelAttention(in_channels)
    self.SA = SpatialAttention(in_channels)
    self.short = ShortsMotion(in_channels)

  def forward(self, x):
    residual = x
    x = self.CA(x) # BF C H W
    x = self.SA(x) + residual # BF C H W
    origin_shape = x.shape # BF C H W
    x_frames = x.view(-1, self.window_length, *origin_shape[1:])  # B F C H W
    shorts = self.short(x_frames) # B F C H W
    shorts = shorts.reshape(-1, *origin_shape[1:])  # BF C H W
    return shorts


class FreTokens(nn.Module):
  def __init__(self, in_channels, window_length, step_size):
    super(FreTokens, self).__init__()
    self.window_length = window_length
    self.in_channels = in_channels
    self.step_size = step_size
    self.fre_chan_VSS = VSSBlock(hidden_dim=window_length, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")

  def forward(self, x):
    B,F,C,H,W = x.shape # B F C H W

    center_y, center_x = H // 2, W // 2

    bands = []
    bands_value = []
    masks = []

    max_radius = int(math.sqrt(center_y ** 2 + center_x ** 2)) + 1

    for r in range(0, max_radius, self.step_size):

        mask = ((torch.arange(H).unsqueeze(1) - center_y) ** 2 + (torch.arange(W).unsqueeze(0) - center_x) ** 2) <= (r + self.step_size) ** 2
        mask = mask & (((torch.arange(H).unsqueeze(1) - center_y) ** 2 + (torch.arange(W).unsqueeze(0) - center_x) ** 2) > (r ** 2))

        if r == 0:
            mask[center_y, center_x] = True
        band_values = x[:, :, :, mask]
        masks.append(mask)
        bands_value.append(band_values)
        avg_band = band_values.mean(dim=3)
        bands.append(avg_band)
    bands_tensor = torch.stack(bands, dim=0)
    bands_tensor = bands_tensor.permute(1, 2, 3, 0)
    bands_weights = self.fre_chan_VSS(bands_tensor)

    bands_weights = torch.sigmoid(bands_weights.permute(3, 0, 1, 2).unsqueeze(-1))
    for i in range(len(bands_value)):
        value = bands_value[i]

        multiplied = value * bands_weights[i]
        bands_value[i] = multiplied
    for i in range(len(masks)):
        x[:, :, :, masks[i]] = bands_value[i]
    return x


class FBFT(nn.Module):
  def __init__(self, in_channels, window_length, step_size):
    super(FBFT, self).__init__()
    self.window_length = window_length
    self.in_channels = in_channels

    self.post_conv = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
    self.weight = nn.Sequential(
        VSSBlock(hidden_dim=in_channels, ssm_ratio=1.0, ssm_init="v4", forward_type="v053f_noz"))

  def forward(self, x):
    origin_shape = x.shape # BF C H W

    f_x = torch.fft.rfft2(x.float(), norm="ortho")
    f_x = torch.fft.fftshift(f_x, dim=(-2,))

    f_real = f_x.real # BF C H W//2+1
    f_imag = f_x.imag
    f_real = self.weight(f_real)

    f_out = torch.complex(f_real, f_imag)
    f_out = torch.fft.ifftshift(f_out, dim=(-2,))
    out = torch.fft.irfft2(f_out, s=x.shape[-2:], norm='ortho')  # .abs()

    out = self.post_conv(out)  # BF C H W

    return out


class FBLM(nn.Module): # Frequency-based long-range motion
  def __init__(self, in_channels, window_length):
    super(FBLM, self).__init__()
    self.window_length = window_length
    self.in_channels = in_channels
    self.fre_time_VSS = VSSBlock(hidden_dim=in_channels, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
    self.pha_amp_VSS = VSSBlock(hidden_dim=2 * in_channels, ssm_ratio=1.0, ssm_init="v3", forward_type="v053d_noz")
    # self.fre_conv1 = nn.Conv2d(in_channels, 1, 1, 1, 0)
    self.pre1 = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
    self.post_conv = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
    self.pha_amp_weight = nn.Sequential(
        nn.Conv2d(2 * in_channels, in_channels, 3, 1, 1, bias=False),
        nn.Sigmoid())

  def forward(self, x):
    origin_shape = x.shape # BF C H W

    f_x = torch.fft.fft2(self.pre1(x) + 1e-8, norm='backward')  # BF C H W
    amp = torch.abs(f_x)  # BF C H W
    pha = torch.angle(f_x)  # BF C H W

    pha_frames = pha.view(-1, self.window_length, *origin_shape[1:])  # B F C H W
    B, F, C, H, W = pha_frames.shape
    pha_x = pha_frames.permute(0, 2, 1, 3, 4).view(B, C, F, -1) # B C F HW
    pha_x = self.fre_time_VSS(pha_x) # B C F HW
    pha_x = pha_x.view(B, C, F, H, W).permute(0, 2, 1, 3, 4)  #[B, F, C, H, W]
    pha_x = pha_x.view(B * F, C, H, W) # BF C H W

    pha_amp = torch.cat((pha_x, amp), dim=1)  # 在 C 维度上拼接 BF 2C H W
    pha_amp = self.pha_amp_VSS(pha_amp)  # BF 2C H W

    pha_amp = self.pha_amp_weight(pha_amp)  # BF C H W

    amp = pha_amp * amp

    f_x = torch.polar(amp, pha_x)
    out = torch.fft.ifft2(f_x, norm='backward').real
    out = self.post_conv(out)  # BF C H W

    return out # BF C H W


class SBLM(nn.Module):  # Space-based long-range motion
    def __init__(self, in_channels, window_length):
        super(SBLM, self).__init__()
        self.window_length = window_length
        self.in_channels = in_channels
        self.spa_time_VSS = VSSBlock(hidden_dim=in_channels, ssm_ratio=1.0, ssm_init="v0", forward_type="v05_noz")
        self.post_conv = nn.Conv2d(in_channels, in_channels, 1, 1, 0)

    def forward(self, x):
        origin_shape = x.shape  # BF C H W
        s_x_frames = x.view(-1, self.window_length, *origin_shape[1:])  # B F C H W
        B, F, C, H, W = s_x_frames.shape # B C F H W
        st_x = s_x_frames.permute(0, 2, 1, 3, 4).view(B, C, F, -1)  # B C F HW
        st_x = self.spa_time_VSS(st_x)  # B C F HW
        st_x = st_x.view(B, C, F, H, W).permute(0, 2, 1, 3, 4)  # [B, F, C, H, W]
        st_x = st_x.view(B * F, C, H, W)  # BF C H W

        out = self.post_conv(st_x)  # BF C H W

        return out  # BF C H W

class SFMA(nn.Module): # space-frequency motion alignment
    def __init__(self, in_channels, window_length):
        super(SFMA, self).__init__()
        self.window_length = window_length
        self.in_channels = in_channels
        self.spa_fre_VSS = VSSBlock(hidden_dim=2 * in_channels, ssm_ratio=1.0, ssm_init="v3", forward_type="v053d_noz")
        self.post_conv = BasicConv2d(2 * in_channels, in_channels, 3, padding=1)

    def forward(self, s_motion, f_motion):
        origin_shape = s_motion.shape  # BF C H W

        sf_motion = torch.cat((s_motion, f_motion), dim=1)  # 在 C 维度上拼接 BF 2C H W

        sf_motion = self.spa_fre_VSS(sf_motion)  # BF 2C H W

        out = self.post_conv(sf_motion)  # BF C H W
        return out  # BF C H W

class DifferenceAwareOps(nn.Module):
    def __init__(self, num_frames):
        super().__init__()
        self.num_frames = num_frames

        self.temperal_proj_norm = nn.LayerNorm(num_frames, elementwise_affine=False)
        self.temperal_proj_kv = nn.Linear(num_frames, 2 * num_frames, bias=False)
        self.temperal_proj = nn.Sequential(
            nn.Conv2d(num_frames, num_frames, 3, 1, 1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(num_frames, num_frames, 3, 1, 1, bias=False),
        )
        for t in self.parameters():
            nn.init.zeros_(t)

    def forward(self, x):
        if self.num_frames == 1:
            return x

        unshifted_x_tmp = rearrange(x, "(b t) c h w -> b c h w t", t=self.num_frames)
        B, C, H, W, T = unshifted_x_tmp.shape
        shifted_x_tmp = torch.roll(unshifted_x_tmp, shifts=1, dims=-1)
        diff_q = shifted_x_tmp - unshifted_x_tmp  # B,C,H,W,T
        diff_q = self.temperal_proj_norm(diff_q)  # normalization along the time

        # merge all channels
        diff_k, diff_v = self.temperal_proj_kv(diff_q).chunk(2, dim=-1)
        diff_qk = torch.einsum("bxhwt, byhwt -> bxyt", diff_q, diff_k) * (H * W) ** -0.5
        temperal_diff = torch.einsum("bxyt, byhwt -> bxhwt", diff_qk.softmax(dim=2), diff_v)

        temperal_diff = rearrange(temperal_diff, "b c h w t -> (b c) t h w")
        shifted_x_tmp = self.temperal_proj(temperal_diff)  # combine different time step
        shifted_x_tmp = rearrange(shifted_x_tmp, "(b c) t h w -> (b t) c h w", c=x.shape[1])
        return x + shifted_x_tmp


class VideoModel(nn.Module):
    def __init__(self, config, is_pretrain=True):
        super(VideoModel, self).__init__()

        self.config = config
        self.is_pretrain = is_pretrain
        self.backbone = Network(config, channel=64, pretrained=is_pretrain, imgsize=352)
        if self.config.MODEL.pretrained_cod10k is not None:
            self.load_backbone(self.config.MODEL.pretrained_cod10k)

        self.in_planes = config.MODEL.VSSM.EMBED_DIM #128 for vmamba-b
        self.windows = config.DATA.Window_Length
        self.step_size = config.MODEL.Step_Size

        print("in_planes:{}".format(self.in_planes))
        print("windows:{}".format(self.windows))
        print("step_size:{}".format(self.step_size))

        self.SBE1 = DifferenceAwareOps(self.windows)
        self.SBE2 = DifferenceAwareOps(self.windows)
        self.SBE3 = DifferenceAwareOps(self.windows)
        self.SBE4 = DifferenceAwareOps(self.windows)

        self.SBLM1 = SBLM(64, self.windows)
        self.SBLM2 = SBLM(64, self.windows)
        self.SBLM3 = SBLM(64, self.windows)
        self.SBLM4 = SBLM(64, self.windows)

        ##frequency level

        self.FBFT1 = FBFT(64, self.windows, self.step_size)
        self.FBFT2 = FBFT(64, self.windows, self.step_size)
        self.FBFT3 = FBFT(64, self.windows, self.step_size)
        self.FBFT4 = FBFT(64, self.windows, self.step_size)

        self.FBLM1 = FBLM(64, self.windows)
        self.FBLM2 = FBLM(64, self.windows)
        self.FBLM3 = FBLM(64, self.windows)
        self.FBLM4 = FBLM(64, self.windows)

        ## alignment and fusion
        self.SFMA1 = SFMA(64, self.windows)
        self.SFMA2 = SFMA(64, self.windows)
        self.SFMA3 = SFMA(64, self.windows)
        self.SFMA4 = SFMA(64, self.windows)

        self.freeze_bn()

    def load_backbone(self, pretrained):
        pretrained_dict = torch.load(pretrained)
        model_dict = self.backbone.state_dict()
        print("Load pretrained cod10k parameters from {}".format(pretrained))
        # pdb.set_trace()
        for k, v in pretrained_dict.items():
            if (k in model_dict):
                print("load:%s" % k)
                # pdb.set_trace()
            else:
                print("jump over:%s" % k)

        pretrained_dict = {k: v for k, v in pretrained_dict.items() if (k in model_dict)}
        model_dict.update(pretrained_dict)
        self.backbone.load_state_dict(model_dict)

    def freeze_bn(self):
        for m in self.backbone.named_modules():
            if isinstance(m[1], nn.BatchNorm2d):
                m[1].eval()

    def forward(self, x):
        origin_shape = x.shape  # B F C H W
        x_in = x.view(-1, *origin_shape[2:]) # BF C H W
        outs = self.backbone.feat_net(x_in)
        f1, f2, f3, f4 = outs

        ## space motion

        s_f4 = self.SBE4(f4)
        s_f3 = self.SBE3(f3)
        s_f2 = self.SBE2(f2)
        s_f1 = self.SBE1(f1)

        smotion_4 = self.SBLM4(s_f4)
        smotion_3 = self.SBLM3(s_f3)
        smotion_2 = self.SBLM2(s_f2)
        smotion_1 = self.SBLM1(s_f1)

        ## frequency motion

        f_f4 = self.FBFT4(f4)
        f_f3 = self.FBFT3(f3)
        f_f2 = self.FBFT2(f2)
        f_f1 = self.FBFT1(f1)

        fmotion_4 = self.FBLM4(f_f4)
        fmotion_3 = self.FBLM3(f_f3)
        fmotion_2 = self.FBLM2(f_f2)
        fmotion_1 = self.FBLM1(f_f1)

        ##alignment
        motion4 = self.SFMA4(smotion_4, fmotion_4)
        motion3 = self.SFMA3(smotion_3, fmotion_3)
        motion2 = self.SFMA2(smotion_2, fmotion_2)
        motion1 = self.SFMA1(smotion_1, fmotion_1)

        motions = [motion1, motion2, motion3, motion4]

        preds = self.backbone.decoder(motions)

        return preds