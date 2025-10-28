import copy  # 中文注释：导入Python标准库的深拷贝功能，用于复制模块结构。
import torch  # 中文注释：导入PyTorch以进行张量运算与深度学习构建。
import torch.nn as nn  # 中文注释：引入神经网络层相关的模块，以便构建检测头结构。

from mmcv.cnn import Linear, bias_init_with_prob  # 中文注释：从MMCV中导入线性层封装与偏置初始化工具。
from mmcv.utils import TORCH_VERSION, digit_version  # 中文注释：导入版本号相关工具，用于兼容性判断。
from mmdet.core import (multi_apply, multi_apply, reduce_mean)  # 中文注释：引入mmdet的工具函数用于批量操作与同步求均值。
from mmdet.models.utils.transformer import inverse_sigmoid  # 中文注释：导入逆Sigmoid函数，用于将概率映射回对数几率。
from mmdet.models import HEADS  # 中文注释：引入HEADS注册器，用于注册检测头模块。
from mmdet.models.dense_heads import DETRHead  # 中文注释：继承DETRHead基础实现，复用核心检测逻辑。
from mmdet3d.core.bbox.coders import build_bbox_coder  # 中文注释：用于根据配置构建三维边界框编码器。
from projects.mmdet3d_plugin.core.bbox.util import normalize_bbox  # 中文注释：导入归一化边界框的辅助函数。
from mmcv.runner import force_fp32, auto_fp16  # 中文注释：导入混合精度相关装饰器以控制计算精度。


@HEADS.register_module()  # 中文注释：将检测头注册到MMDetection框架的HEADS注册器中。
class BEVFormerHead(DETRHead):
    """Head of Detr3D.
    Args:
        with_box_refine (bool): Whether to refine the reference points
            in the decoder. Defaults to False.
        as_two_stage (bool) : Whether to generate the proposal from
            the outputs of encoder.
        transformer (obj:`ConfigDict`): ConfigDict is used for building
            the Encoder and Decoder.
        bev_h, bev_w (int): spatial shape of BEV queries.
    """

    def __init__(self,
                 *args,
                 with_box_refine=False,
                 as_two_stage=False,
                 transformer=None,
                 bbox_coder=None,
                 num_cls_fcs=2,
                 code_weights=None,
                 bev_h=30,
                 bev_w=30,
                 **kwargs):

        self.bev_h = bev_h  # 中文注释：记录BEV特征图的高度，以确定网格尺寸。
        self.bev_w = bev_w  # 中文注释：记录BEV特征图的宽度，以确定网格尺寸。
        self.fp16_enabled = False  # 中文注释：初始化时禁用FP16，在需要时通过装饰器启用。

        self.with_box_refine = with_box_refine  # 中文注释：标记是否启用边界框迭代优化。
        self.as_two_stage = as_two_stage  # 中文注释：标记是否使用两阶段流程生成提案。
        if self.as_two_stage:
            transformer['as_two_stage'] = self.as_two_stage  # 中文注释：在配置中记录两阶段标记，使Transformer同步感知。
        if 'code_size' in kwargs:
            self.code_size = kwargs['code_size']  # 中文注释：允许从配置中显式指定边界框编码维度。
        else:
            self.code_size = 10  # 中文注释：默认边界框编码长度为10，对应中心、尺寸、朝向及速度。
        if code_weights is not None:
            self.code_weights = code_weights  # 中文注释：若提供权重配置则直接使用。
        else:
            self.code_weights = [1.0, 1.0, 1.0,
                                 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2]  # 中文注释：默认损失权重强化位置信息，减弱速度误差影响。

        self.bbox_coder = build_bbox_coder(bbox_coder)  # 中文注释：根据配置构建三维边界框编码器实例。
        self.pc_range = self.bbox_coder.pc_range  # 中文注释：记录点云坐标范围，便于归一化与反归一化。
        self.real_w = self.pc_range[3] - self.pc_range[0]  # 中文注释：计算物理空间宽度，用于网格尺度转换。
        self.real_h = self.pc_range[4] - self.pc_range[1]  # 中文注释：计算物理空间长度，用于网格尺度转换。
        # 中文注释：将真实世界的空间范围缓存下来，方便在BEV网格与物理尺寸之间相互转换。
        self.num_cls_fcs = num_cls_fcs - 1  # 中文注释：分类分支的线性层数量减一，因为最后一层单独处理。
        super(BEVFormerHead, self).__init__(
            *args, transformer=transformer, **kwargs)  # 中文注释：调用父类构造函数初始化DETRHead通用逻辑。
        self.code_weights = nn.Parameter(torch.tensor(
            self.code_weights, requires_grad=False), requires_grad=False)  # 中文注释：将损失权重注册为不可训练参数以便设备迁移。

    def _init_layers(self):
        """Initialize classification branch and regression branch of head."""
        cls_branch = []  # 中文注释：初始化分类分支的层列表。
        for _ in range(self.num_reg_fcs):
            cls_branch.append(Linear(self.embed_dims, self.embed_dims))  # 中文注释：堆叠线性层以提取高阶特征。
            cls_branch.append(nn.LayerNorm(self.embed_dims))  # 中文注释：通过层归一化稳定训练。
            cls_branch.append(nn.ReLU(inplace=True))  # 中文注释：使用ReLU激活引入非线性。
        cls_branch.append(Linear(self.embed_dims, self.cls_out_channels))  # 中文注释：最后一层输出类别维度。
        fc_cls = nn.Sequential(*cls_branch)  # 中文注释：将分类层列表封装为顺序模块。

        reg_branch = []  # 中文注释：初始化回归分支的层列表。
        for _ in range(self.num_reg_fcs):
            reg_branch.append(Linear(self.embed_dims, self.embed_dims))  # 中文注释：堆叠线性层增强边界框表征能力。
            reg_branch.append(nn.ReLU())  # 中文注释：使用ReLU激活增强非线性。
        reg_branch.append(Linear(self.embed_dims, self.code_size))  # 中文注释：最后一层输出边界框编码。
        reg_branch = nn.Sequential(*reg_branch)  # 中文注释：将回归层列表封装为顺序模块。

        def _get_clones(module, N):
            return nn.ModuleList([copy.deepcopy(module) for i in range(N)])  # 中文注释：复制模块以供每个解码层独立使用。

        # last reg_branch is used to generate proposal from
        # encode feature map when as_two_stage is True.
        # 中文注释：在两阶段设置下，额外的回归分支用于从编码器特征生成初始提案。
        num_pred = (self.transformer.decoder.num_layers + 1) if \
            self.as_two_stage else self.transformer.decoder.num_layers  # 中文注释：根据流程决定预测头数量，两阶段多一个编码器输出。

        if self.with_box_refine:
            self.cls_branches = _get_clones(fc_cls, num_pred)  # 中文注释：为每层解码器创建独立的分类分支。
            self.reg_branches = _get_clones(reg_branch, num_pred)  # 中文注释：为每层解码器创建独立的回归分支。
        else:
            self.cls_branches = nn.ModuleList(
                [fc_cls for _ in range(num_pred)])  # 中文注释：所有解码层共享同一个分类分支。
            self.reg_branches = nn.ModuleList(
                [reg_branch for _ in range(num_pred)])  # 中文注释：所有解码层共享同一个回归分支。

        if not self.as_two_stage:
            self.bev_embedding = nn.Embedding(
                self.bev_h * self.bev_w, self.embed_dims)  # 中文注释：为每个BEV位置创建可学习的查询嵌入。
            self.query_embedding = nn.Embedding(self.num_query,
                                                self.embed_dims * 2)  # 中文注释：生成目标查询包含内容和位置两部分。

    def init_weights(self):
        """Initialize weights of the DeformDETR head."""
        self.transformer.init_weights()  # 中文注释：触发Transformer内部权重的初始化逻辑。
        if self.loss_cls.use_sigmoid:
            bias_init = bias_init_with_prob(0.01)  # 中文注释：根据正负样本比例生成合适的偏置初始化值。
            for m in self.cls_branches:
                nn.init.constant_(m[-1].bias, bias_init)  # 中文注释：为每个分类分支的输出层设置初始偏置。

    @auto_fp16(apply_to=('mlvl_feats'))
    def forward(self, mlvl_feats, img_metas, prev_bev=None,  only_bev=False):
        """Forward function.
        Args:
            mlvl_feats (tuple[Tensor]): Features from the upstream
                network, each is a 5D-tensor with shape
                (B, N, C, H, W).
            prev_bev: previous bev featues
            only_bev: only compute BEV features with encoder. 
        Returns:
            all_cls_scores (Tensor): Outputs from the classification head, \
                shape [nb_dec, bs, num_query, cls_out_channels]. Note \
                cls_out_channels should includes background.
            all_bbox_preds (Tensor): Sigmoid outputs from the regression \
                head with normalized coordinate format (cx, cy, w, l, cz, h, theta, vx, vy). \
                Shape [nb_dec, bs, num_query, 9].
        """
        bs, num_cam, _, _, _ = mlvl_feats[0].shape  # 中文注释：读取特征张量形状，获得批量和相机数量信息。
        dtype = mlvl_feats[0].dtype  # 中文注释：记录特征数据类型，确保后续张量保持相同精度。
        object_query_embeds = self.query_embedding.weight.to(dtype)  # 中文注释：获取目标查询嵌入并匹配精度。
        bev_queries = self.bev_embedding.weight.to(dtype)  # 中文注释：获取BEV查询嵌入并匹配精度。

        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w),
                               device=bev_queries.device).to(dtype)  # 中文注释：创建全零BEV掩码供位置编码使用。
        bev_pos = self.positional_encoding(bev_mask).to(dtype)  # 中文注释：生成BEV位置编码提供空间先验。
        # 中文注释：将全零的BEV掩码送入位置编码模块，得到固定的空间坐标先验。

        if only_bev:  # only use encoder to obtain BEV features, TODO: refine the workaround
            return self.transformer.get_bev_features(
                mlvl_feats,
                bev_queries,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                img_metas=img_metas,
                prev_bev=prev_bev,
            )  # 中文注释：直接输出编码器得到的BEV特征并跳过检测流程。
        else:
            # 中文注释：标准流程下同时输入BEV查询与目标查询，由Transformer统一建模时空融合和目标检测。
            outputs = self.transformer(
                mlvl_feats,
                bev_queries,
                object_query_embeds,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
                cls_branches=self.cls_branches if self.as_two_stage else None,
                img_metas=img_metas,
                prev_bev=prev_bev
        )  # 中文注释：调用Transformer执行时空融合并返回多尺度特征与参考点。

        bev_embed, hs, init_reference, inter_references = outputs  # 中文注释：解包输出，包括BEV特征、各层隐藏状态以及参考点。
        hs = hs.permute(0, 2, 1, 3)  # 中文注释：调整隐藏状态的维度顺序以便逐层处理。
        outputs_classes = []  # 中文注释：收集各解码层的分类输出。
        outputs_coords = []  # 中文注释：收集各解码层的边界框输出。
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference  # 中文注释：首层使用初始化参考点。
            else:
                reference = inter_references[lvl - 1]  # 中文注释：后续层使用前一层的中间参考点。
            reference = inverse_sigmoid(reference)  # 中文注释：将Sigmoid空间的参考点转换回对数几率空间。
            outputs_class = self.cls_branches[lvl](hs[lvl])  # 中文注释：通过对应的分类头生成类别预测。
            tmp = self.reg_branches[lvl](hs[lvl])  # 中文注释：通过对应的回归头生成边界框增量。

            # TODO: check the shape of reference
            assert reference.shape[-1] == 3
            # 中文注释：将回归分支预测的增量加到参考点上，实现逐层细化目标中心与高度。
            tmp[..., 0:2] += reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            tmp[..., 4:5] += reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()
            tmp[..., 0:1] = (tmp[..., 0:1] * (self.pc_range[3] -
                             self.pc_range[0]) + self.pc_range[0])
            tmp[..., 1:2] = (tmp[..., 1:2] * (self.pc_range[4] -
                             self.pc_range[1]) + self.pc_range[1])
            tmp[..., 4:5] = (tmp[..., 4:5] * (self.pc_range[5] -
                             self.pc_range[2]) + self.pc_range[2])

            # TODO: check if using sigmoid
            outputs_coord = tmp  # 中文注释：缓存当前层的边界框预测结果。
            outputs_classes.append(outputs_class)  # 中文注释：存储当前层的分类输出。
            outputs_coords.append(outputs_coord)  # 中文注释：存储当前层的回归输出。

        outputs_classes = torch.stack(outputs_classes)  # 中文注释：将所有层的分类输出堆叠成统一张量。
        outputs_coords = torch.stack(outputs_coords)  # 中文注释：将所有层的回归输出堆叠成统一张量。

        outs = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            'all_bbox_preds': outputs_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }
        # 中文注释：返回包含BEV特征以及多层解码结果的字典，供损失函数与评估流程使用。

        return outs

    def _get_target_single(self,
                           cls_score,
                           bbox_pred,
                           gt_labels,
                           gt_bboxes,
                           gt_bboxes_ignore=None):
        """"Compute regression and classification targets for one image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_score (Tensor): Box score logits from a single decoder layer
                for one image. Shape [num_query, cls_out_channels].
            bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
                for one image, with normalized coordinate (cx, cy, w, h) and
                shape [num_query, 4].
            gt_bboxes (Tensor): Ground truth bboxes for one image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels (Tensor): Ground truth class indices for one image
                with shape (num_gts, ).
            gt_bboxes_ignore (Tensor, optional): Bounding boxes
                which can be ignored. Default None.
        Returns:
            tuple[Tensor]: a tuple containing the following for one image.
                - labels (Tensor): Labels of each image.
                - label_weights (Tensor]): Label weights of each image.
                - bbox_targets (Tensor): BBox targets of each image.
                - bbox_weights (Tensor): BBox weights of each image.
                - pos_inds (Tensor): Sampled positive indices for each image.
                - neg_inds (Tensor): Sampled negative indices for each image.
        """

        num_bboxes = bbox_pred.size(0)  # 中文注释：记录查询数量以初始化标签和权重。
        # assigner and sampler
        gt_c = gt_bboxes.shape[-1]  # 中文注释：获取真实框编码的维度，支持扩展到多参数。

        assign_result = self.assigner.assign(bbox_pred, cls_score, gt_bboxes,
                                             gt_labels, gt_bboxes_ignore)  # 中文注释：执行匈牙利匹配确定正负样本对应关系。

        sampling_result = self.sampler.sample(assign_result, bbox_pred,
                                              gt_bboxes)  # 中文注释：根据匹配结果抽取最终的正负样本索引。
        # 中文注释：使用匈牙利匹配挑选正负样本，再通过采样器得到最终监督集合。
        pos_inds = sampling_result.pos_inds  # 中文注释：获取正样本索引。
        neg_inds = sampling_result.neg_inds  # 中文注释：获取负样本索引。

        # label targets
        labels = gt_bboxes.new_full((num_bboxes,),
                                    self.num_classes,
                                    dtype=torch.long)  # 中文注释：初始化标签张量并默认填充背景类别。
        labels[pos_inds] = gt_labels[sampling_result.pos_assigned_gt_inds]  # 中文注释：将正样本位置替换为对应的真实类别。
        label_weights = gt_bboxes.new_ones(num_bboxes)  # 中文注释：初始化标签权重，默认为1。
        # 中文注释：默认背景类别填充为num_classes，正样本位置赋值为对应类别并设置权重。

        # bbox targets
        bbox_targets = torch.zeros_like(bbox_pred)[..., :gt_c]  # 中文注释：初始化边界框目标张量。
        bbox_weights = torch.zeros_like(bbox_pred)  # 中文注释：初始化边界框权重张量。
        bbox_weights[pos_inds] = 1.0  # 中文注释：仅对正样本的回归损失赋予权重。

        # DETR
        # 中文注释：采用一对一匹配策略，直接将正样本的真实框作为训练目标。
        bbox_targets[pos_inds] = sampling_result.pos_gt_bboxes
        return (labels, label_weights, bbox_targets, bbox_weights,
                pos_inds, neg_inds)

    def get_targets(self,
                    cls_scores_list,
                    bbox_preds_list,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        """"Compute regression and classification targets for a batch image.
        Outputs from a single decoder layer of a single feature level are used.
        Args:
            cls_scores_list (list[Tensor]): Box score logits from a single
                decoder layer for each image with shape [num_query,
                cls_out_channels].
            bbox_preds_list (list[Tensor]): Sigmoid outputs from a single
                decoder layer for each image, with normalized coordinate
                (cx, cy, w, h) and shape [num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            tuple: a tuple containing the following targets.
                - labels_list (list[Tensor]): Labels for all images.
                - label_weights_list (list[Tensor]): Label weights for all \
                    images.
                - bbox_targets_list (list[Tensor]): BBox targets for all \
                    images.
                - bbox_weights_list (list[Tensor]): BBox weights for all \
                    images.
                - num_total_pos (int): Number of positive samples in all \
                    images.
                - num_total_neg (int): Number of negative samples in all \
                    images.
        """
        assert gt_bboxes_ignore_list is None, \
            'Only supports for gt_bboxes_ignore setting to None.'
        num_imgs = len(cls_scores_list)  # 中文注释：统计批次中的图像数量。
        gt_bboxes_ignore_list = [
            gt_bboxes_ignore_list for _ in range(num_imgs)
        ]

        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, pos_inds_list, neg_inds_list) = multi_apply(
            self._get_target_single, cls_scores_list, bbox_preds_list,
            gt_labels_list, gt_bboxes_list, gt_bboxes_ignore_list)
        # 中文注释：逐图像地生成目标并收集，最终统计整体的正负样本数量用于归一化损失。
        num_total_pos = sum((inds.numel() for inds in pos_inds_list))
        num_total_neg = sum((inds.numel() for inds in neg_inds_list))
        return (labels_list, label_weights_list, bbox_targets_list,
                bbox_weights_list, num_total_pos, num_total_neg)

    def loss_single(self,
                    cls_scores,
                    bbox_preds,
                    gt_bboxes_list,
                    gt_labels_list,
                    gt_bboxes_ignore_list=None):
        """"Loss function for outputs from a single decoder layer of a single
        feature level.
        Args:
            cls_scores (Tensor): Box score logits from a single decoder layer
                for all images. Shape [bs, num_query, cls_out_channels].
            bbox_preds (Tensor): Sigmoid outputs from a single decoder layer
                for all images, with normalized coordinate (cx, cy, w, h) and
                shape [bs, num_query, 4].
            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            gt_bboxes_ignore_list (list[Tensor], optional): Bounding
                boxes which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components for outputs from
                a single decoder layer.
        """
        num_imgs = cls_scores.size(0)
        cls_scores_list = [cls_scores[i] for i in range(num_imgs)]
        bbox_preds_list = [bbox_preds[i] for i in range(num_imgs)]
        cls_reg_targets = self.get_targets(cls_scores_list, bbox_preds_list,
                                           gt_bboxes_list, gt_labels_list,
                                           gt_bboxes_ignore_list)
        (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
         num_total_pos, num_total_neg) = cls_reg_targets
        labels = torch.cat(labels_list, 0)
        label_weights = torch.cat(label_weights_list, 0)
        bbox_targets = torch.cat(bbox_targets_list, 0)
        bbox_weights = torch.cat(bbox_weights_list, 0)

        # classification loss
        cls_scores = cls_scores.reshape(-1, self.cls_out_channels)
        # construct weighted avg_factor to match with the official DETR repo
        cls_avg_factor = num_total_pos * 1.0 + \
            num_total_neg * self.bg_cls_weight
        # 中文注释：按照DETR策略对正负样本进行加权，避免类别不平衡导致的损失震荡。
        if self.sync_cls_avg_factor:
            cls_avg_factor = reduce_mean(
                cls_scores.new_tensor([cls_avg_factor]))

        cls_avg_factor = max(cls_avg_factor, 1)
        loss_cls = self.loss_cls(
            cls_scores, labels, label_weights, avg_factor=cls_avg_factor)

        # Compute the average number of gt boxes accross all gpus, for
        # normalization purposes
        num_total_pos = loss_cls.new_tensor([num_total_pos])
        num_total_pos = torch.clamp(reduce_mean(num_total_pos), min=1).item()

        # regression L1 loss
        bbox_preds = bbox_preds.reshape(-1, bbox_preds.size(-1))
        normalized_bbox_targets = normalize_bbox(bbox_targets, self.pc_range)
        isnotnan = torch.isfinite(normalized_bbox_targets).all(dim=-1)
        bbox_weights = bbox_weights * self.code_weights
        # 中文注释：归一化目标框并配合各维度的权重，强调位置和尺寸等关键属性。

        loss_bbox = self.loss_bbox(
            bbox_preds[isnotnan, :10], normalized_bbox_targets[isnotnan,
                                                               :10], bbox_weights[isnotnan, :10],
            avg_factor=num_total_pos)
        if digit_version(TORCH_VERSION) >= digit_version('1.8'):
            loss_cls = torch.nan_to_num(loss_cls)
            loss_bbox = torch.nan_to_num(loss_bbox)
        return loss_cls, loss_bbox

    @force_fp32(apply_to=('preds_dicts'))
    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_bboxes_ignore=None,
             img_metas=None):
        """"Loss function.
        Args:

            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_bbox_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        enc_cls_scores = preds_dicts['enc_cls_scores']
        enc_bbox_preds = preds_dicts['enc_bbox_preds']

        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device

        gt_bboxes_list = [torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            dim=1).to(device) for gt_bboxes in gt_bboxes_list]
        # 中文注释：将GT转为以重心为中心的参数表示，统一和预测向量的格式。

        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]

        losses_cls, losses_bbox = multi_apply(
            self.loss_single, all_cls_scores, all_bbox_preds,
            all_gt_bboxes_list, all_gt_labels_list,
            all_gt_bboxes_ignore_list)
        # 中文注释：对每个解码层分别计算损失，便于施加层级监督并观察收敛情况。

        loss_dict = dict()
        # loss of proposal generated from encode feature map.
        if enc_cls_scores is not None:
            binary_labels_list = [
                torch.zeros_like(gt_labels_list[i])
                for i in range(len(all_gt_labels_list))
            ]
            enc_loss_cls, enc_losses_bbox = \
                self.loss_single(enc_cls_scores, enc_bbox_preds,
                                 gt_bboxes_list, binary_labels_list, gt_bboxes_ignore)
            loss_dict['enc_loss_cls'] = enc_loss_cls
            loss_dict['enc_loss_bbox'] = enc_losses_bbox

        # loss from the last decoder layer
        loss_dict['loss_cls'] = losses_cls[-1]
        loss_dict['loss_bbox'] = losses_bbox[-1]

        # loss from other decoder layers
        num_dec_layer = 0
        for loss_cls_i, loss_bbox_i in zip(losses_cls[:-1],
                                           losses_bbox[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = loss_cls_i
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = loss_bbox_i
            num_dec_layer += 1
        # 中文注释：逐层记录损失，便于分析不同解码阶段的学习效果。
        return loss_dict

    @force_fp32(apply_to=('preds_dicts'))
    def get_bboxes(self, preds_dicts, img_metas, rescale=False):
        """Generate bboxes from bbox head predictions.
        Args:
            preds_dicts (tuple[list[dict]]): Prediction results.
            img_metas (list[dict]): Point cloud and image's meta info.
        Returns:
            list[dict]: Decoded bbox, scores and labels after nms.
        """

        preds_dicts = self.bbox_coder.decode(preds_dicts)

        num_samples = len(preds_dicts)
        ret_list = []
        for i in range(num_samples):
            preds = preds_dicts[i]
            bboxes = preds['bboxes']

            bboxes[:, 2] = bboxes[:, 2] - bboxes[:, 5] * 0.5
            # 中文注释：将高度中心从重心转换为底部坐标，方便与评测坐标系对齐。

            code_size = bboxes.shape[-1]
            bboxes = img_metas[i]['box_type_3d'](bboxes, code_size)
            scores = preds['scores']
            labels = preds['labels']

            ret_list.append([bboxes, scores, labels])

        return ret_list


@HEADS.register_module()
class BEVFormerHead_GroupDETR(BEVFormerHead):
    def __init__(self,
                 *args,
                 group_detr=1,
                 **kwargs):
        self.group_detr = group_detr
        assert 'num_query' in kwargs
        kwargs['num_query'] = group_detr * kwargs['num_query']
        super().__init__(*args, **kwargs)

    def forward(self, mlvl_feats, img_metas, prev_bev=None,  only_bev=False):
        bs, num_cam, _, _, _ = mlvl_feats[0].shape
        dtype = mlvl_feats[0].dtype
        object_query_embeds = self.query_embedding.weight.to(dtype)
        if not self.training:  # NOTE: Only difference to bevformer head
            object_query_embeds = object_query_embeds[:self.num_query // self.group_detr]
        bev_queries = self.bev_embedding.weight.to(dtype)

        bev_mask = torch.zeros((bs, self.bev_h, self.bev_w),
                               device=bev_queries.device).to(dtype)
        bev_pos = self.positional_encoding(bev_mask).to(dtype)

        if only_bev:
            return self.transformer.get_bev_features(
                mlvl_feats,
                bev_queries,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                img_metas=img_metas,
                prev_bev=prev_bev,
            )
        else:
            outputs = self.transformer(
                mlvl_feats,
                bev_queries,
                object_query_embeds,
                self.bev_h,
                self.bev_w,
                grid_length=(self.real_h / self.bev_h,
                             self.real_w / self.bev_w),
                bev_pos=bev_pos,
                reg_branches=self.reg_branches if self.with_box_refine else None,  # noqa:E501
                cls_branches=self.cls_branches if self.as_two_stage else None,
                img_metas=img_metas,
                prev_bev=prev_bev
        )

        bev_embed, hs, init_reference, inter_references = outputs
        hs = hs.permute(0, 2, 1, 3)
        outputs_classes = []
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid(reference)
            outputs_class = self.cls_branches[lvl](hs[lvl])
            tmp = self.reg_branches[lvl](hs[lvl])
            assert reference.shape[-1] == 3
            tmp[..., 0:2] += reference[..., 0:2]
            tmp[..., 0:2] = tmp[..., 0:2].sigmoid()
            tmp[..., 4:5] += reference[..., 2:3]
            tmp[..., 4:5] = tmp[..., 4:5].sigmoid()
            tmp[..., 0:1] = (tmp[..., 0:1] * (self.pc_range[3] -
                             self.pc_range[0]) + self.pc_range[0])
            tmp[..., 1:2] = (tmp[..., 1:2] * (self.pc_range[4] -
                             self.pc_range[1]) + self.pc_range[1])
            tmp[..., 4:5] = (tmp[..., 4:5] * (self.pc_range[5] -
                             self.pc_range[2]) + self.pc_range[2])
            outputs_coord = tmp
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        outputs_classes = torch.stack(outputs_classes)
        outputs_coords = torch.stack(outputs_coords)

        outs = {
            'bev_embed': bev_embed,
            'all_cls_scores': outputs_classes,
            'all_bbox_preds': outputs_coords,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }

        return outs

    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_bboxes_ignore=None,
             img_metas=None):
        """"Loss function.
        Args:

            gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
                with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            gt_labels_list (list[Tensor]): Ground truth class indices for each
                image with shape (num_gts, ).
            preds_dicts:
                all_cls_scores (Tensor): Classification score of all
                    decoder layers, has shape
                    [nb_dec, bs, num_query, cls_out_channels].
                all_bbox_preds (Tensor): Sigmoid regression
                    outputs of all decode layers. Each is a 4D-tensor with
                    normalized coordinate format (cx, cy, w, h) and shape
                    [nb_dec, bs, num_query, 4].
                enc_cls_scores (Tensor): Classification scores of
                    points on encode feature map , has shape
                    (N, h*w, num_classes). Only be passed when as_two_stage is
                    True, otherwise is None.
                enc_bbox_preds (Tensor): Regression results of each points
                    on the encode feature map, has shape (N, h*w, 4). Only be
                    passed when as_two_stage is True, otherwise is None.
            gt_bboxes_ignore (list[Tensor], optional): Bounding boxes
                which can be ignored for each image. Default None.
        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        assert gt_bboxes_ignore is None, \
            f'{self.__class__.__name__} only supports ' \
            f'for gt_bboxes_ignore setting to None.'

        all_cls_scores = preds_dicts['all_cls_scores']
        all_bbox_preds = preds_dicts['all_bbox_preds']
        enc_cls_scores = preds_dicts['enc_cls_scores']
        enc_bbox_preds = preds_dicts['enc_bbox_preds']
        assert enc_cls_scores is None and enc_bbox_preds is None 

        num_dec_layers = len(all_cls_scores)
        device = gt_labels_list[0].device

        gt_bboxes_list = [torch.cat(
            (gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            dim=1).to(device) for gt_bboxes in gt_bboxes_list]

        all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
        all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
        all_gt_bboxes_ignore_list = [
            gt_bboxes_ignore for _ in range(num_dec_layers)
        ]

        loss_dict = dict()
        loss_dict['loss_cls'] = 0
        loss_dict['loss_bbox'] = 0
        for num_dec_layer in range(all_cls_scores.shape[0] - 1):
            loss_dict[f'd{num_dec_layer}.loss_cls'] = 0
            loss_dict[f'd{num_dec_layer}.loss_bbox'] = 0
        num_query_per_group = self.num_query // self.group_detr
        for group_index in range(self.group_detr):
            group_query_start = group_index * num_query_per_group
            group_query_end = (group_index+1) * num_query_per_group
            group_cls_scores =  all_cls_scores[:, :,group_query_start:group_query_end, :]
            group_bbox_preds = all_bbox_preds[:, :,group_query_start:group_query_end, :]
            losses_cls, losses_bbox = multi_apply(
                self.loss_single, group_cls_scores, group_bbox_preds,
                all_gt_bboxes_list, all_gt_labels_list,
                all_gt_bboxes_ignore_list)
            loss_dict['loss_cls'] += losses_cls[-1] / self.group_detr
            loss_dict['loss_bbox'] += losses_bbox[-1] / self.group_detr
            # loss from other decoder layers
            num_dec_layer = 0
            for loss_cls_i, loss_bbox_i in zip(losses_cls[:-1], losses_bbox[:-1]):
                loss_dict[f'd{num_dec_layer}.loss_cls'] += loss_cls_i / self.group_detr
                loss_dict[f'd{num_dec_layer}.loss_bbox'] += loss_bbox_i / self.group_detr
                num_dec_layer += 1
        return loss_dict