#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from copy import deepcopy
from nnunet.utilities.nd_softmax import softmax_helper
from torch import nn
import torch
import numpy as np
from nnunet.network_architecture.initialization import InitWeights_He
from nnunet.network_architecture.neural_network import SegmentationNetwork
import torch.nn.functional as F


class ConvDropoutNormNonlin(nn.Module):
    """基础卷积块"""

    def __init__(self, input_channels, output_channels,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None):
        super(ConvDropoutNormNonlin, self).__init__()
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        self.conv = self.conv_op(input_channels, output_channels, **self.conv_kwargs)
        if self.dropout_op is not None and self.dropout_op_kwargs['p'] is not None and self.dropout_op_kwargs['p'] > 0:
            self.dropout = self.dropout_op(**self.dropout_op_kwargs)
        else:
            self.dropout = None
        self.instnorm = self.norm_op(output_channels, **self.norm_op_kwargs)
        self.lrelu = self.nonlin(**self.nonlin_kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.lrelu(self.instnorm(x))


class AdaptiveFrequencySelection(nn.Module):
    """
    Adaptive Frequency Selection (AFS) Module
    自适应频率选择模块：为不同器官/区域动态选择最优频率特征

    核心创新：
    - 使用多扩张率卷积模拟不同频率的感受野
    - 通过门控机制自适应选择频率组合
    - 可学习的残差连接保留原始特征
    """

    def __init__(self, channels, num_freq_bands=4, conv_op=nn.Conv3d):
        super().__init__()
        self.num_freq_bands = num_freq_bands

        # 频率选择门控 - 每个空间位置选择不同的频率组合
        self.freq_gate = nn.Sequential(
            conv_op(channels, channels // 4, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            conv_op(channels // 4, num_freq_bands, kernel_size=1),
            nn.Softmax(dim=1)
        )

        # 不同频带的特征提取器（不同扩张率）
        self.freq_processors = nn.ModuleList([
            self._make_freq_processor(channels, conv_op, dilation=d)
            for d in [1, 2, 3, 4]
        ])

        # 融合输出
        self.output_conv = nn.Sequential(
            conv_op(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.residual_weight = nn.Parameter(torch.tensor(0.1))

    def _make_freq_processor(self, channels, conv_op, dilation):
        """创建频率处理器"""
        return nn.Sequential(
            conv_op(channels, channels, kernel_size=3, dilation=dilation, padding=dilation),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
            conv_op(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        identity = x
        gate = self.freq_gate(x)

        multi_freq = []
        for i, processor in enumerate(self.freq_processors):
            freq_feat = processor(x)
            multi_freq.append(freq_feat * gate[:, i:i + 1])

        fused = torch.stack(multi_freq, dim=1).sum(dim=1)
        output = self.output_conv(fused) + self.residual_weight * identity

        # 输出归一化，防止梯度爆炸
        output = torch.tanh(output)

        return output


class ConvBlock(nn.Module):
    """标准卷积块：包含两个卷积层"""

    def __init__(self, in_channels, out_channels, conv_op=nn.Conv3d,
                 norm_op=nn.BatchNorm3d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout3d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None):
        super(ConvBlock, self).__init__()

        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}

        self.conv1 = conv_op(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm1 = norm_op(out_channels, **norm_op_kwargs)
        self.dropout1 = dropout_op(**dropout_op_kwargs) if dropout_op_kwargs['p'] > 0 else None
        self.nonlin1 = nonlin(**nonlin_kwargs)

        self.conv2 = conv_op(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm2 = norm_op(out_channels, **norm_op_kwargs)
        self.dropout2 = dropout_op(**dropout_op_kwargs) if dropout_op_kwargs['p'] > 0 else None
        self.nonlin2 = nonlin(**nonlin_kwargs)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        if self.dropout1 is not None:
            x = self.dropout1(x)
        x = self.nonlin1(x)

        x = self.conv2(x)
        x = self.norm2(x)
        if self.dropout2 is not None:
            x = self.dropout2(x)
        x = self.nonlin2(x)
        return x


class StackedConvLayers(nn.Module):
    """堆叠卷积层（用于编码器）"""

    def __init__(self, input_feature_channels, output_feature_channels, num_convs,
                 conv_op=nn.Conv2d, conv_kwargs=None,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None, first_stride=None, basic_block=ConvDropoutNormNonlin):

        self.input_channels = input_feature_channels
        self.output_channels = output_feature_channels

        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}
        if conv_kwargs is None:
            conv_kwargs = {'kernel_size': 3, 'stride': 1, 'padding': 1, 'dilation': 1, 'bias': True}

        self.nonlin_kwargs = nonlin_kwargs
        self.nonlin = nonlin
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.conv_kwargs = conv_kwargs
        self.conv_op = conv_op
        self.norm_op = norm_op

        if first_stride is not None:
            self.conv_kwargs_first_conv = deepcopy(conv_kwargs)
            self.conv_kwargs_first_conv['stride'] = first_stride
        else:
            self.conv_kwargs_first_conv = conv_kwargs

        super(StackedConvLayers, self).__init__()
        self.blocks = nn.Sequential(
            *([basic_block(input_feature_channels, output_feature_channels, self.conv_op,
                           self.conv_kwargs_first_conv,
                           self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                           self.nonlin, self.nonlin_kwargs)] +
              [basic_block(output_feature_channels, output_feature_channels, self.conv_op,
                           self.conv_kwargs,
                           self.norm_op, self.norm_op_kwargs, self.dropout_op, self.dropout_op_kwargs,
                           self.nonlin, self.nonlin_kwargs) for _ in range(num_convs - 1)]))

    def forward(self, x):
        return self.blocks(x)


class EncoderBlock(nn.Module):
    """
    编码器块: StackedConvLayers → 可选AFS → MaxPooling
    AFS策略: 只在第2、3、4层使用（layer_idx >= 1）
    """

    def __init__(self, input_channels, output_channels, num_convs,
                 conv_op=nn.Conv3d, norm_op=nn.BatchNorm3d,
                 norm_op_kwargs=None, dropout_op=nn.Dropout3d,
                 dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
                 nonlin_kwargs=None, pool_op_kernel_size=(2, 2, 2),
                 use_adaptive_freq=True, basic_block=ConvDropoutNormNonlin,
                 layer_idx=0, total_layers=0):
        super(EncoderBlock, self).__init__()

        conv_kwargs = {'stride': 1, 'dilation': 1, 'bias': True, 'kernel_size': 3, 'padding': 1}

        self.stacked_convs = StackedConvLayers(
            input_channels, output_channels, num_convs,
            conv_op, conv_kwargs, norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            first_stride=None, basic_block=basic_block
        )

        # AFS策略：只在第2层及以后使用（layer_idx >= 1）
        should_use_afs = use_adaptive_freq and (layer_idx >= 1)

        self.use_adaptive_freq = should_use_afs
        if should_use_afs:
            self.adaptive_freq = AdaptiveFrequencySelection(output_channels, conv_op=conv_op)

        self.pool = nn.MaxPool3d(pool_op_kernel_size)
        self.output_channels = output_channels

    def forward(self, x):
        x = self.stacked_convs(x)
        if self.use_adaptive_freq:
            x = self.adaptive_freq(x)
        skip = x
        x = self.pool(x)
        return x, skip


class DecoderBlock(nn.Module):
    """
    解码器块: 上采样 → 通道调整 → AFS → 拼接 → 卷积块
    AFS策略: 只在第1、2、3层使用（即除了最后一层都用）
    """

    def __init__(self, in_channels, skip_channels, out_channels,
                 conv_op=nn.Conv3d, norm_op=nn.BatchNorm3d,
                 norm_op_kwargs=None, dropout_op=nn.Dropout3d,
                 dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
                 nonlin_kwargs=None, upsample_mode='trilinear',
                 use_adaptive_freq=True, layer_idx=0, total_layers=0):
        super(DecoderBlock, self).__init__()

        self.out_channels = out_channels

        # 上采样
        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=False)

        # 通道调整
        if in_channels != out_channels:
            self.upsample_conv = ConvBlock(in_channels, out_channels, conv_op, norm_op,
                                           norm_op_kwargs, dropout_op, dropout_op_kwargs,
                                           nonlin, nonlin_kwargs)
        else:
            self.upsample_conv = nn.Identity()

        # AFS策略：只在第1、2、3层使用（即除了最后一层都用）
        should_use_afs = use_adaptive_freq and (layer_idx <= total_layers - 2)

        self.use_adaptive_freq = should_use_afs
        if should_use_afs:
            self.adaptive_freq = AdaptiveFrequencySelection(out_channels, conv_op=conv_op)

        # 拼接卷积
        self.concat_conv = nn.Sequential(
            conv_op(out_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            norm_op(out_channels, **norm_op_kwargs),
            nonlin(**nonlin_kwargs)
        )

        # 卷积块
        self.conv_block = ConvBlock(out_channels, out_channels, conv_op, norm_op,
                                    norm_op_kwargs, dropout_op, dropout_op_kwargs,
                                    nonlin, nonlin_kwargs)

    def forward(self, x, skip):
        x = self.upsample(x)
        x = self.upsample_conv(x)

        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)

        if self.use_adaptive_freq:
            x = self.adaptive_freq(x)

        x = torch.cat([x, skip], dim=1)
        x = self.concat_conv(x)
        x = self.conv_block(x)

        return x


class TopologicalLoss(nn.Module):
    """
    Topological Loss - 拓扑保持损失
    确保分割结果的解剖连通性（血管、食道等管状结构保持连通）

    核心创新：
    - 计算预测和真值的梯度差异
    - 惩罚同类内的不连通性
    """

    def __init__(self, smooth=1e-5):
        super(TopologicalLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        B, C, D, H, W = pred.shape

        # 3D Sobel算子
        sobel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], device=pred.device).float()
        sobel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], device=pred.device).float()
        sobel_z = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], device=pred.device).float()

        sobel_x = sobel_x.view(1, 1, 3, 3).repeat(C, 1, 1, 1, 1)
        sobel_y = sobel_y.view(1, 1, 3, 3).repeat(C, 1, 1, 1, 1)
        sobel_z = sobel_z.view(1, 1, 3, 3).repeat(C, 1, 1, 1, 1)

        # 计算梯度
        grad_x_pred = F.conv3d(pred, sobel_x, padding=1, groups=C)
        grad_y_pred = F.conv3d(pred, sobel_y, padding=1, groups=C)
        grad_z_pred = F.conv3d(pred, sobel_z, padding=1, groups=C)

        grad_x_target = F.conv3d(target, sobel_x, padding=1, groups=C)
        grad_y_target = F.conv3d(target, sobel_y, padding=1, groups=C)
        grad_z_target = F.conv3d(target, sobel_z, padding=1, groups=C)

        # 梯度一致性损失
        grad_loss = F.l1_loss(grad_x_pred, grad_x_target) + \
                    F.l1_loss(grad_y_pred, grad_y_target) + \
                    F.l1_loss(grad_z_pred, grad_z_target)

        # 连通性损失：惩罚同类内的高梯度
        pred_argmax = torch.argmax(pred, dim=1, keepdim=True)
        pred_argmax_onehot = F.one_hot(pred_argmax.squeeze(1), num_classes=C).permute(0, 4, 1, 2, 3).float()

        same_class_grad = grad_x_pred * pred_argmax_onehot + grad_y_pred * pred_argmax_onehot + grad_z_pred * pred_argmax_onehot
        connectivity_loss = same_class_grad.mean()

        total_loss = grad_loss + 0.5 * connectivity_loss

        return total_loss


class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode='nearest', align_corners=False):
        super(Upsample, self).__init__()
        self.align_corners = align_corners
        self.mode = mode
        self.scale_factor = scale_factor
        self.size = size

    def forward(self, x):
        return nn.functional.interpolate(x, size=self.size, scale_factor=self.scale_factor,
                                         mode=self.mode, align_corners=self.align_corners)


class TopoAFSNet(SegmentationNetwork):
    """
    TopoAFSNet: Topological Adaptive Frequency Selection Network
    For AMOS22 multi-organ segmentation

    两大核心创新:
    1. Adaptive Frequency Selection (AFS) - 自适应频率选择模块
       - 使用多扩张率卷积模拟不同频率的感受野
       - 通过门控机制自适应选择频率组合
       - 编码器2-4层 + 解码器1-3层

    2. Topological Loss - 拓扑保持损失
       - 确保分割结果的解剖连通性
       - 特别适用于管状结构（血管、食道等）

    架构特点:
    - 编码器: StackedConvLayers → 可选AFS → MaxPooling
    - 瓶颈层: 标准卷积堆叠
    - 解码器: 上采样 → 可选AFS → 拼接 → 卷积块
    - 输出: 1x1x1卷积 + Softmax
    """
    DEFAULT_BATCH_SIZE_3D = 2
    DEFAULT_PATCH_SIZE_3D = (64, 192, 160)
    SPACING_FACTOR_BETWEEN_STAGES = 2
    BASE_NUM_FEATURES_3D = 30
    MAX_NUMPOOL_3D = 999
    MAX_NUM_FILTERS_3D = 320

    DEFAULT_PATCH_SIZE_2D = (256, 256)
    BASE_NUM_FEATURES_2D = 30
    DEFAULT_BATCH_SIZE_2D = 50
    MAX_NUMPOOL_2D = 999
    MAX_FILTERS_2D = 480

    use_this_for_batch_size_computation_2D = 19739648
    use_this_for_batch_size_computation_3D = 520000000

    def __init__(self, input_channels, base_num_features, num_classes, num_pool, num_conv_per_stage=2,
                 feat_map_mul_on_downscale=2, conv_op=nn.Conv2d,
                 norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                 dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                 nonlin=nn.LeakyReLU, nonlin_kwargs=None, deep_supervision=True, dropout_in_localization=False,
                 final_nonlin=softmax_helper, weightInitializer=InitWeights_He(1e-2), pool_op_kernel_sizes=None,
                 conv_kernel_sizes=None,
                 upscale_logits=False, convolutional_pooling=False, convolutional_upsampling=False,
                 max_num_features=None, basic_block=ConvDropoutNormNonlin,
                 seg_output_use_bias=False, use_adaptive_freq=True, use_topological_loss=True):
        """
        Args:
            input_channels: 输入通道数
            base_num_features: 基础特征通道数
            num_classes: 分割类别数 (AMOS22: 15)
            num_pool: 池化层数
            num_conv_per_stage: 每层卷积数
            use_adaptive_freq: 是否使用自适应频率选择
            use_topological_loss: 是否使用拓扑保持损失
        """
        super(TopoAFSNet, self).__init__()

        self.convolutional_upsampling = convolutional_upsampling
        self.convolutional_pooling = convolutional_pooling
        self.upscale_logits = upscale_logits
        self.use_adaptive_freq = use_adaptive_freq
        self.use_topological_loss = use_topological_loss

        if nonlin_kwargs is None:
            nonlin_kwargs = {'negative_slope': 1e-2, 'inplace': True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {'p': 0.5, 'inplace': True}
        if norm_op_kwargs is None:
            norm_op_kwargs = {'eps': 1e-5, 'affine': True, 'momentum': 0.1}

        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs
        self.dropout_op_kwargs = dropout_op_kwargs
        self.norm_op_kwargs = norm_op_kwargs
        self.weightInitializer = weightInitializer
        self.conv_op = conv_op
        self.norm_op = norm_op
        self.dropout_op = dropout_op
        self.num_classes = num_classes
        self.final_nonlin = final_nonlin
        self._deep_supervision = deep_supervision
        self.do_ds = deep_supervision

        if conv_op == nn.Conv2d:
            upsample_mode = 'bilinear'
        elif conv_op == nn.Conv3d:
            upsample_mode = 'trilinear'
        else:
            raise ValueError("unknown convolution dimensionality, conv op: %s" % str(conv_op))

        if pool_op_kernel_sizes is None:
            pool_op_kernel_sizes = [(2, 2, 2)] * num_pool

        self.input_shape_must_be_divisible_by = np.prod(pool_op_kernel_sizes, 0, dtype=np.int64)
        self.pool_op_kernel_sizes = pool_op_kernel_sizes

        if max_num_features is None:
            if self.conv_op == nn.Conv3d:
                self.max_num_features = self.MAX_NUM_FILTERS_3D
            else:
                self.max_num_features = self.MAX_FILTERS_2D
        else:
            self.max_num_features = max_num_features

        # ========== 编码器 ==========
        self.encoder_blocks = nn.ModuleList()
        self.skip_features = []

        output_features = base_num_features
        input_features = input_channels

        num_encoder_layers = num_pool

        for d in range(num_encoder_layers):
            encoder_block = EncoderBlock(
                input_channels=input_features,
                output_channels=output_features,
                num_convs=num_conv_per_stage,
                conv_op=conv_op,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                dropout_op=dropout_op,
                dropout_op_kwargs=dropout_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
                pool_op_kernel_size=pool_op_kernel_sizes[d],
                use_adaptive_freq=use_adaptive_freq,
                basic_block=basic_block,
                layer_idx=d,
                total_layers=num_encoder_layers
            )
            self.encoder_blocks.append(encoder_block)
            self.skip_features.append(output_features)

            input_features = output_features
            output_features = int(np.round(output_features * feat_map_mul_on_downscale))
            output_features = min(output_features, self.max_num_features)

        # ========== 瓶颈层 ==========
        conv_kwargs = {'stride': 1, 'dilation': 1, 'bias': True, 'kernel_size': 3, 'padding': 1}

        self.bottleneck_convs = StackedConvLayers(
            input_features, output_features, num_conv_per_stage - 1,
            conv_op, conv_kwargs, norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            basic_block=basic_block
        )

        # 瓶颈层不加AFS
        self.bottleneck_afs = nn.Identity()

        self.bottleneck_out = StackedConvLayers(
            output_features, output_features, 1,
            conv_op, conv_kwargs, norm_op, norm_op_kwargs,
            dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs,
            basic_block=basic_block
        )

        # ========== 解码器 ==========
        if not dropout_in_localization:
            old_dropout_p = self.dropout_op_kwargs['p']
            self.dropout_op_kwargs['p'] = 0.0

        self.decoder_blocks = nn.ModuleList()

        num_decoder_layers = num_pool

        for u in range(num_decoder_layers):
            nfeatures_from_down = output_features if u == 0 else self.decoder_blocks[-1].out_channels
            nfeatures_from_skip = self.skip_features[-(u + 1)]
            out_features = nfeatures_from_skip

            decoder_block = DecoderBlock(
                in_channels=nfeatures_from_down,
                skip_channels=nfeatures_from_skip,
                out_channels=out_features,
                conv_op=conv_op,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                dropout_op=dropout_op,
                dropout_op_kwargs=dropout_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
                upsample_mode=upsample_mode,
                use_adaptive_freq=use_adaptive_freq,
                layer_idx=u,
                total_layers=num_decoder_layers
            )
            self.decoder_blocks.append(decoder_block)

        # ========== 分割输出层 ==========
        self.seg_outputs = nn.ModuleList()
        for ds in range(len(self.decoder_blocks)):
            in_channels_seg = self.decoder_blocks[ds].out_channels
            self.seg_outputs.append(
                conv_op(in_channels_seg, num_classes, kernel_size=1, stride=1, padding=0, bias=seg_output_use_bias)
            )

        # 上采样logits操作
        self.upscale_logits_ops = []
        cum_upsample = np.cumprod(np.vstack(pool_op_kernel_sizes), axis=0)[::-1]
        for usl in range(num_pool - 1):
            if self.upscale_logits:
                self.upscale_logits_ops.append(Upsample(scale_factor=tuple([int(i) for i in cum_upsample[usl + 1]]),
                                                        mode=upsample_mode))
            else:
                self.upscale_logits_ops.append(lambda x: x)

        if not dropout_in_localization:
            self.dropout_op_kwargs['p'] = old_dropout_p

        if self.upscale_logits:
            self.upscale_logits_ops = nn.ModuleList(self.upscale_logits_ops)

        # ========== 拓扑损失 ==========
        if use_topological_loss:
            self.topological_loss_fn = TopologicalLoss()
        else:
            self.topological_loss_fn = None

        if self.weightInitializer is not None:
            self.apply(self.weightInitializer)

    def forward(self, x, target=None):
        """
        前向传播

        Args:
            x: 输入图像 (B, C, D, H, W)
            target: 真值分割图 (可选，用于计算拓扑损失)

        Returns:
            如果target=None: 返回分割输出
            如果target!=None: 返回 (分割输出, 拓扑损失)
        """
        skips = []
        seg_outputs = []

        # 编码器
        for encoder_block in self.encoder_blocks:
            x, skip = encoder_block(x)
            skips.append(skip)

        # 瓶颈层
        x = self.bottleneck_convs(x)
        x = self.bottleneck_afs(x)
        x = self.bottleneck_out(x)

        # 解码器
        for u, decoder_block in enumerate(self.decoder_blocks):
            skip = skips[-(u + 1)]
            x = decoder_block(x, skip)
            seg_output = self.seg_outputs[u](x)
            seg_outputs.append(self.final_nonlin(seg_output))

        # 拓扑损失
        topo_loss = None
        if target is not None and self.topological_loss_fn is not None and self.training:
            topo_loss = self.topological_loss_fn(seg_outputs[-1], target)
            #topo_loss = 0.01*self.topological_loss_fn(seg_outputs[-1], target)

        # 深度监督输出
        if self._deep_supervision and self.do_ds:
            output = tuple([seg_outputs[-1]] + [i(j) for i, j in
                                                zip(list(self.upscale_logits_ops)[::-1], seg_outputs[:-1][::-1])])
        else:
            output = seg_outputs[-1]

        if target is not None:
            return output, topo_loss
        return output

    @staticmethod
    def compute_approx_vram_consumption(patch_size, num_pool_per_axis, base_num_features, max_num_features,
                                        num_modalities, num_classes, pool_op_kernel_sizes, deep_supervision=False,
                                        conv_per_stage=2):
        """
        估算显存消耗（用于plans生成）
        """
        if not isinstance(num_pool_per_axis, np.ndarray):
            num_pool_per_axis = np.array(num_pool_per_axis)

        npool = len(pool_op_kernel_sizes)
        map_size = np.array(patch_size)
        tmp = np.int64((conv_per_stage * 2 + 1) * np.prod(map_size, dtype=np.int64) * base_num_features +
                       num_modalities * np.prod(map_size, dtype=np.int64) +
                       num_classes * np.prod(map_size, dtype=np.int64))

        num_feat = base_num_features

        for p in range(npool):
            for pi in range(len(num_pool_per_axis)):
                map_size[pi] /= pool_op_kernel_sizes[p][pi]
            num_feat = min(num_feat * 2, max_num_features)
            num_blocks = (conv_per_stage * 2 + 1) if p < (npool - 1) else conv_per_stage
            tmp += num_blocks * np.prod(map_size, dtype=np.int64) * num_feat
            if deep_supervision and p < (npool - 2):
                tmp += np.prod(map_size, dtype=np.int64) * num_classes
        return tmp


def get_topo_afs_net(input_channels, base_num_features, num_classes, num_pool, num_conv_per_stage=2,
                     feat_map_mul_on_downscale=2, conv_op=nn.Conv2d,
                     norm_op=nn.BatchNorm2d, norm_op_kwargs=None,
                     dropout_op=nn.Dropout2d, dropout_op_kwargs=None,
                     nonlin=nn.LeakyReLU, nonlin_kwargs=None, deep_supervision=True, dropout_in_localization=False,
                     final_nonlin=softmax_helper, weightInitializer=InitWeights_He(1e-2), pool_op_kernel_sizes=None,
                     conv_kernel_sizes=None,
                     upscale_logits=False, convolutional_pooling=False, convolutional_upsampling=False,
                     max_num_features=None, basic_block=ConvDropoutNormNonlin,
                     seg_output_use_bias=False, use_adaptive_freq=True, use_topological_loss=True):
    """
    Factory function to create TopoAFSNet model instance for AMOS22.

    Args:
        use_adaptive_freq: 是否使用自适应频率选择 (推荐True)
        use_topological_loss: 是否使用拓扑保持损失 (推荐True)

    Returns:
        TopoAFSNet: 用于AMOS22多器官分割的模型
    """
    return TopoAFSNet(input_channels, base_num_features, num_classes, num_pool, num_conv_per_stage,
                      feat_map_mul_on_downscale, conv_op, norm_op, norm_op_kwargs,
                      dropout_op, dropout_op_kwargs, nonlin, nonlin_kwargs, deep_supervision,
                      dropout_in_localization, final_nonlin, weightInitializer, pool_op_kernel_sizes,
                      conv_kernel_sizes, upscale_logits, convolutional_pooling, convolutional_upsampling,
                      max_num_features, basic_block, seg_output_use_bias,
                      use_adaptive_freq, use_topological_loss)