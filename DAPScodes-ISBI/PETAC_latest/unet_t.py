import torch
import torch.nn as nn
import math


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    downscale_freq_shift: float = 1,
    scale: float = 1,
    max_period: int = 10000,
):
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class Timesteps(nn.Module):
    def __init__(self, num_channels: int, flip_sin_to_cos: bool, downscale_freq_shift: float):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

    def forward(self, timesteps):
        t_emb = get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            downscale_freq_shift=self.downscale_freq_shift,
        )
        return t_emb


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample):
        sample = self.linear_1(sample)
        sample = self.act(sample)
        sample = self.linear_2(sample)
        return sample


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p, time_embed_dim=None, num_groups=32):
        super(ResnetBlock, self).__init__()
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

        num_groups_norm1 = 1 if in_channels < num_groups else num_groups
        self.norm1 = nn.GroupNorm(num_groups_norm1, in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout_p)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        if time_embed_dim is not None:
            self.time_emb_proj = nn.Linear(time_embed_dim, out_channels)
        else:
            self.time_emb_proj = None

    def forward(self, x, temb=None):
        residual = self.residual_conv(x)
        hidden_states = self.norm1(x)
        hidden_states = self.act1(hidden_states)
        hidden_states = self.conv1(hidden_states)

        if self.time_emb_proj is not None and temb is not None:
            time_embedding = self.time_emb_proj(temb)[:, :, None, None]
            hidden_states = hidden_states + time_embedding
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.act2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.conv2(hidden_states)

        output = hidden_states + residual

        return output


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p, time_embed_dim=None):
        super(DownBlock, self).__init__()
        self.maxpool = nn.MaxPool2d(2)
        self.conv_block = ResnetBlock(in_channels, out_channels, dropout_p, time_embed_dim)

    def forward(self, x, temb=None):
        x = self.maxpool(x)
        x = self.conv_block(x, temb)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels1, in_channels2, out_channels, dropout_p, time_embed_dim=None, bilinear=True):
        super(UpBlock, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv1x1 = nn.Conv2d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels1, in_channels2, kernel_size=2, stride=2)
        self.conv = ResnetBlock(in_channels2 * 2, out_channels, dropout_p, time_embed_dim)

    def forward(self, x1, x2, temb=None):
        if self.bilinear:
            x1 = self.conv1x1(x1)
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x, temb)


# class Encoder(nn.Module):
#     def __init__(self, params, time_embed_dim):
#         super(Encoder, self).__init__()
#         self.params = params
#         self.in_chns = self.params['in_chns']
#         self.ft_chns = self.params['feature_chns']
#         self.in_conv = ResnetBlock(self.in_chns, self.ft_chns[0], self.params['dropout'][0], time_embed_dim)
#         self.down1 = DownBlock(self.ft_chns[0], self.ft_chns[1], self.params['dropout'][1], time_embed_dim)
#         self.down2 = DownBlock(self.ft_chns[1], self.ft_chns[2], self.params['dropout'][2], time_embed_dim)
#         self.down3 = DownBlock(self.ft_chns[2], self.ft_chns[3], self.params['dropout'][3], time_embed_dim)
#         self.down4 = DownBlock(self.ft_chns[3], self.ft_chns[4], self.params['dropout'][4], time_embed_dim)
#         self.down5 = DownBlock(self.ft_chns[4], self.ft_chns[5], self.params['dropout'][5], time_embed_dim)

#     def forward(self, x, temb=None):
#         x0 = self.in_conv(x, temb)
#         x1 = self.down1(x0, temb)
#         x2 = self.down2(x1, temb)
#         x3 = self.down3(x2, temb)
#         x4 = self.down4(x3, temb)
#         x5 = self.down5(x4, temb)
#         return [x0, x1, x2, x3, x4, x5]


# class Decoder(nn.Module):
#     def __init__(self, params, time_embed_dim):
#         super(Decoder, self).__init__()
#         self.params = params
#         self.ft_chns = self.params['feature_chns']
#         self.up1 = UpBlock(self.ft_chns[5], self.ft_chns[4], self.ft_chns[4], 0.0, time_embed_dim)
#         self.up2 = UpBlock(self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], 0.0, time_embed_dim)
#         self.up3 = UpBlock(self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], 0.0, time_embed_dim)
#         self.up4 = UpBlock(self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], 0.0, time_embed_dim)
#         self.up5 = UpBlock(self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], 0.0, time_embed_dim)
#         self.out_conv = nn.Conv2d(self.ft_chns[0], self.params['class_num'], kernel_size=3, padding=1)

#     def forward(self, feature, temb=None):
#         x0, x1, x2, x3, x4, x5 = feature[0], feature[1], feature[2], feature[3], feature[4], feature[5]
#         x = self.up1(x5, x4, temb)
#         x = self.up2(x, x3, temb)
#         x = self.up3(x, x2, temb)
#         x = self.up4(x, x1, temb)
#         x = self.up5(x, x0, temb)
#         output = self.out_conv(x)
#         return output

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
        reduced_channels = max(1, in_channels // reduction_ratio)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, reduced_channels, bias=False),
            nn.SiLU(),
            nn.Linear(reduced_channels, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y)
        y = y.view(b, c, 1, 1)
        return x * y.expand_as(x)


class Encoder(nn.Module):
    def __init__(self, params, time_embed_dim):
        super(Encoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']

        if self.in_chns > 1:
            print('Using SEBlock for channel attention in the encoder.')
            self.channel_attention = SEBlock(self.in_chns, reduction_ratio=2)
        else:
            self.channel_attention = nn.Identity()

        self.in_conv = ResnetBlock(self.in_chns, self.ft_chns[0], self.params['dropout'][0], time_embed_dim)
        self.down_blocks = nn.ModuleList()
        for i in range(len(self.ft_chns) - 1):
            block = DownBlock(
                in_channels=self.ft_chns[i],
                out_channels=self.ft_chns[i + 1],
                dropout_p=self.params['dropout'][i + 1],
                time_embed_dim=time_embed_dim
            )
            self.down_blocks.append(block)

    def forward(self, x, temb=None):
        features = []
        x = self.channel_attention(x)
        x = self.in_conv(x, temb)
        features.append(x)
        for block in self.down_blocks:
            x = block(x, temb)
            features.append(x)
        return features


class Decoder(nn.Module):
    def __init__(self, params, time_embed_dim):
        super(Decoder, self).__init__()
        self.params = params
        self.ft_chns = self.params['feature_chns']

        self.up_blocks = nn.ModuleList()
        num_levels = len(self.ft_chns)
        for i in range(num_levels - 1, 0, -1):
            block = UpBlock(
                in_channels1=self.ft_chns[i],
                in_channels2=self.ft_chns[i - 1],
                out_channels=self.ft_chns[i - 1],
                dropout_p=0.0,
                time_embed_dim=time_embed_dim
            )
            self.up_blocks.append(block)
        self.out_conv = nn.Conv2d(self.ft_chns[0], self.params['class_num'], kernel_size=3, padding=1)

    def forward(self, feature, temb=None):
        x = feature[-1]
        for i, block in enumerate(self.up_blocks):
            skip_feature = feature[-2 - i]
            x = block(x, skip_feature, temb)

        output = self.out_conv(x)
        return output


class TimeAwareUNet(nn.Module):
    def __init__(self, in_channels, class_num=1, tembed=False):
        super(TimeAwareUNet, self).__init__()
        params = {
            'in_chns': in_channels,
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'
        }
        self.tembed = tembed
        self.time_embed_dim = None
        if self.tembed:
            time_proj_dim = params['feature_chns'][0]
            self.time_embed_dim = time_proj_dim * 4
            self.time_proj = Timesteps(
                num_channels=time_proj_dim,
                flip_sin_to_cos=False,
                downscale_freq_shift=1.0
            )
            self.time_embedding = TimestepEmbedding(
                in_channels=time_proj_dim,
                time_embed_dim=self.time_embed_dim
            )

        self.encoder = Encoder(params, self.time_embed_dim)
        self.decoder = Decoder(params, self.time_embed_dim)

    def forward(self, x, timestep=None):

        temb = None
        if self.tembed:
            if not torch.is_tensor(timestep):
                timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
            elif torch.is_tensor(timestep) and len(timestep.shape) == 0:
                timestep = timestep[None].to(x.device)
            timestep = timestep.expand(x.shape[0])
            temb = self.time_embedding(self.time_proj(timestep))

        feature = self.encoder(x, temb)
        output = self.decoder(feature, temb)
        return output


class TimeAwareUNet_Control(nn.Module):
    def __init__(self, in_channels, in_cond1, class_num=1, tembed=False):
        super(TimeAwareUNet_Control, self).__init__()
        params = {
            'in_chns': in_channels,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.1, 0.1, 0.2, 0.2, 0.5, 0.5],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'
        }
        params_control = {
            'in_chns': in_cond1,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        self.tembed = tembed
        self.time_embed_dim = None
        if self.tembed:
            time_proj_dim = params['feature_chns'][0]
            self.time_embed_dim = time_proj_dim * 4
            self.time_proj = Timesteps(
                num_channels=time_proj_dim,
                flip_sin_to_cos=False,
                downscale_freq_shift=1.0
            )
            self.time_embedding = TimestepEmbedding(
                in_channels=time_proj_dim,
                time_embed_dim=self.time_embed_dim
            )

        self.encoder = Encoder(params, self.time_embed_dim)
        self.decoder = Decoder(params, self.time_embed_dim)
        self.control_encoder = Encoder(params_control, self.time_embed_dim)

        self.guidance_scales1 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales1.append(scale)

        self.zero_convs = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            # The zero conv acts as a bridge from the control network to the main network.
            # in_channels: from the control encoder's feature map
            # out_channels: to match the main encoder's feature map dimension for addition
            conv = nn.Conv2d(in_channels=params_control['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs.append(conv)

    def forward(self, x, x_cond1, timestep=None):
        temb = None
        if self.tembed:
            if not torch.is_tensor(timestep):
                timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
            elif torch.is_tensor(timestep) and len(timestep.shape) == 0:
                timestep = timestep[None].to(x.device)
            timestep = timestep.expand(x.shape[0])
            temb = self.time_embedding(self.time_proj(timestep))

        features = self.encoder(x, temb)
        control_features = self.control_encoder(x_cond1, temb)

        guided_features = []
        for i in range(len(features)):
            guidance = self.zero_convs[i](control_features[i])
            guided_feature = features[i] + self.guidance_scales1[i] * guidance
            guided_features.append(guided_feature)

        output = self.decoder(guided_features, temb)
        return output


class TimeAwareUNet_DualControl(nn.Module):
    def __init__(self, in_channels, in_cond1, in_cond2, class_num=1, tembed=False):
        super(TimeAwareUNet_DualControl, self).__init__()
        params = {
            'in_chns': in_channels,
            'feature_chns': [128, 128, 256, 256, 512, 512],
            'dropout': [0.1, 0.1, 0.2, 0.2, 0.5, 0.5],
            # 'feature_chns': [64, 64, 128, 256, 512],
            # 'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'
        }
        params_control1 = {
            'in_chns': in_cond1,
            'feature_chns': [128, 128, 256, 256, 512, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 'feature_chns': [64, 64, 128, 256, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        params_control2 = {
            'in_chns': in_cond2,
            'feature_chns': [128, 128, 256, 256, 512, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # 'feature_chns': [64, 64, 128, 256, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        self.tembed = tembed
        self.time_embed_dim = None
        if self.tembed:
            time_proj_dim = params['feature_chns'][0]
            self.time_embed_dim = time_proj_dim * 4
            self.time_proj = Timesteps(
                num_channels=time_proj_dim,
                flip_sin_to_cos=False,
                downscale_freq_shift=1.0
            )
            self.time_embedding = TimestepEmbedding(
                in_channels=time_proj_dim,
                time_embed_dim=self.time_embed_dim
            )
        print(self.time_embed_dim)
        self.encoder = Encoder(params, self.time_embed_dim)
        self.decoder = Decoder(params, self.time_embed_dim)
        self.control_encoder1 = Encoder(params_control1, self.time_embed_dim)
        self.control_encoder2 = Encoder(params_control2, self.time_embed_dim)

        self.guidance_scales1 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales1.append(scale)

        self.guidance_scales2 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales2.append(scale)

        self.zero_convs1 = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            # The zero conv acts as a bridge from the control network to the main network.
            # in_channels: from the control encoder's feature map
            # out_channels: to match the main encoder's feature map dimension for addition
            conv = nn.Conv2d(in_channels=params_control1['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs1.append(conv)

        self.zero_convs2 = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            conv = nn.Conv2d(in_channels=params_control2['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs2.append(conv)

    def forward(self, x, x_cond1, x_cond2, timestep=None):
        temb = None
        if self.tembed:
            if not torch.is_tensor(timestep):
                timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
            elif torch.is_tensor(timestep) and len(timestep.shape) == 0:
                timestep = timestep[None].to(x.device)
            timestep = timestep.expand(x.shape[0])
            temb = self.time_embedding(self.time_proj(timestep))

        features = self.encoder(x, temb)
        control_features1 = self.control_encoder1(x_cond1, temb)
        control_features2 = self.control_encoder2(x_cond2, temb)

        guided_features = []
        for i in range(len(features)):
            guidance1 = self.zero_convs1[i](control_features1[i])
            guidance2 = self.zero_convs2[i](control_features2[i])
            guided_feature = features[i] + self.guidance_scales1[i] * guidance1 + self.guidance_scales2[i] * guidance2
            guided_features.append(guided_feature)

        output = self.decoder(guided_features, temb)
        return output


class TimeAwareUNet_TriControl(nn.Module):
    def __init__(self, in_channels, in_cond1, in_cond2, in_cond3, class_num=1, tembed=False):
        super(TimeAwareUNet_TriControl, self).__init__()
        params = {
            'in_chns': in_channels,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.1, 0.1, 0.2, 0.2, 0.5, 0.5],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'
        }
        params_control1 = {
            'in_chns': in_cond1,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        params_control2 = {
            'in_chns': in_cond2,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        params_control3 = {
            'in_chns': in_cond3,
            # 'feature_chns': [128, 128, 256, 256, 512, 512],
            # 'dropout': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'feature_chns': [64, 64, 128, 256, 512],
            'dropout': [0.0, 0.0, 0.0, 0.0, 0.0],
            'class_num': class_num,
            'bilinear': True,
            'acti_func': 'silu'}

        self.tembed = tembed
        self.time_embed_dim = None
        if self.tembed:
            time_proj_dim = params['feature_chns'][0]
            self.time_embed_dim = time_proj_dim * 4
            self.time_proj = Timesteps(
                num_channels=time_proj_dim,
                flip_sin_to_cos=False,
                downscale_freq_shift=1.0
            )
            self.time_embedding = TimestepEmbedding(
                in_channels=time_proj_dim,
                time_embed_dim=self.time_embed_dim
            )
        print(self.time_embed_dim)
        self.encoder = Encoder(params, self.time_embed_dim)
        self.decoder = Decoder(params, self.time_embed_dim)
        self.control_encoder1 = Encoder(params_control1, self.time_embed_dim)
        self.control_encoder2 = Encoder(params_control2, self.time_embed_dim)
        self.control_encoder3 = Encoder(params_control3, self.time_embed_dim)

        self.guidance_scales1 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales1.append(scale)

        self.guidance_scales2 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales2.append(scale)

        self.guidance_scales3 = nn.ParameterList()
        for i in range(len(params['feature_chns'])):
            scale = nn.Parameter(torch.tensor(1.0))
            self.guidance_scales3.append(scale)

        self.zero_convs1 = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            # The zero conv acts as a bridge from the control network to the main network.
            # in_channels: from the control encoder's feature map
            # out_channels: to match the main encoder's feature map dimension for addition
            conv = nn.Conv2d(in_channels=params_control1['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs1.append(conv)

        self.zero_convs2 = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            conv = nn.Conv2d(in_channels=params_control2['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs2.append(conv)

        self.zero_convs3 = nn.ModuleList()
        for i in range(len(params['feature_chns'])):
            conv = nn.Conv2d(in_channels=params_control3['feature_chns'][i],
                             out_channels=params['feature_chns'][i],
                             kernel_size=1)
            # Initialize weights and biases to zero for training stability
            nn.init.constant_(conv.weight, 0)
            nn.init.constant_(conv.bias, 0)
            self.zero_convs3.append(conv)

    def forward(self, x, x_cond1, x_cond2, x_cond3, timestep=None):
        temb = None
        if self.tembed:
            if not torch.is_tensor(timestep):
                timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
            elif torch.is_tensor(timestep) and len(timestep.shape) == 0:
                timestep = timestep[None].to(x.device)
            timestep = timestep.expand(x.shape[0])
            temb = self.time_embedding(self.time_proj(timestep))

        features = self.encoder(x, temb)
        control_features1 = self.control_encoder1(x_cond1, temb)
        control_features2 = self.control_encoder2(x_cond2, temb)
        control_features3 = self.control_encoder3(x_cond3, temb)

        guided_features = []
        for i in range(len(features)):
            guidance1 = self.zero_convs1[i](control_features1[i])
            guidance2 = self.zero_convs2[i](control_features2[i])
            guidance3 = self.zero_convs3[i](control_features3[i])
            guided_feature = features[i] + self.guidance_scales1[i] * guidance1 + self.guidance_scales2[i] * guidance2 + self.guidance_scales3[i] * guidance3
            guided_features.append(guided_feature)

        output = self.decoder(guided_features, temb)
        return output
