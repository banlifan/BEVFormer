_base_ = [  # 基础配置文件列表开始
    # 基础配置文件列表，首先引用数据集配置
    '../datasets/custom_nus-3d.py',  # 定义自定义 nuScenes 数据集配置
    # 引用默认的运行时配置
    '../_base_/default_runtime.py'  # 默认运行时参数
]  # 基础配置文件列表结束
# 由于上方列表结尾通常需要一个空行，这里使用单独的注释占位
plugin = True  # 开启自定义插件功能
plugin_dir = 'projects/mmdet3d_plugin/'  # 指定插件所在目录

# 如果点云范围发生变化，则模型也需要同步调整相应范围
point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]  # 定义点云裁剪的三维范围
voxel_size = [0.2, 0.2, 8]  # 定义体素尺寸，用于体素化点云



img_norm_cfg = dict(  # 图像归一化配置
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)  # 均值方差与颜色空间设置
# nuScenes 数据集通常用于十个类别的目标检测
class_names = [  # 类别名称列表开始
    'car',  # 小汽车
    'truck',  # 卡车
    'construction_vehicle',  # 工程车辆
    'bus',  # 公交车
    'trailer',  # 挂车
    'barrier',  # 路障
    'motorcycle',  # 摩托车
    'bicycle',  # 自行车
    'pedestrian',  # 行人
    'traffic_cone'  # 交通锥桶
]  # 类别名称列表结束

input_modality = dict(  # 输入模态配置
    use_lidar=False,  # 不使用激光雷达数据
    use_camera=True,  # 使用摄像头图像
    use_radar=False,  # 不使用毫米波雷达
    use_map=False,  # 不使用地图信息
    use_external=True)  # 允许外部辅助信息

_dim_ = 256  # Transformer 的基础通道维度
_pos_dim_ = _dim_//2  # 位置编码维度，通常为基础维度的一半
_ffn_dim_ = _dim_*2  # 前馈网络隐藏层维度，一般为基础维度的两倍
_num_levels_ = 4  # 多尺度特征层级数量
bev_h_ = 200  # BEV 特征图高度
bev_w_ = 200  # BEV 特征图宽度
queue_length = 4  # 序列长度，每个序列包含的帧数

model = dict(  # 模型整体配置
    type='BEVFormer',  # 使用 BEVFormer 模型类型
    use_grid_mask=True,  # 是否使用 Grid Mask 数据增强
    video_test_mode=True,  # 测试阶段启用视频模式
    img_backbone=dict(  # 图像主干网络配置
        type='ResNet',  # 使用 ResNet 骨干
        depth=101,  # ResNet 深度为 101 层
        num_stages=4,  # 网络阶段数
        out_indices=(1, 2, 3),  # 输出的阶段索引
        frozen_stages=1,  # 冻结前一阶段参数
        norm_cfg=dict(type='BN2d', requires_grad=False),  # 批归一化配置
        norm_eval=True,  # 推理阶段使用冻结的均值方差
        style='caffe',  # 使用 Caffe 风格的层定义
        dcn=dict(type='DCNv2', deform_groups=1, fallback_on_stride=False),  # 使用 DCNv2 作为可变形卷积模块
        stage_with_dcn=(False, False, True, True)),  # 指定各阶段是否启用 DCN
    img_neck=dict(  # 图像特征金字塔网络配置
        type='FPN',  # 使用 FPN 融合多尺度特征
        in_channels=[512, 1024, 2048],  # 输入通道列表
        out_channels=_dim_,  # 输出通道数与模型维度一致
        start_level=0,  # 从第0层特征开始融合
        add_extra_convs='on_output',  # 在输出上添加额外卷积
        num_outs=4,  # 输出特征层数
        relu_before_extra_convs=True),  # 额外卷积前使用 ReLU 激活
    pts_bbox_head=dict(  # 点云检测头配置
        type='BEVFormerHead',  # 使用 BEVFormer 的检测头
        bev_h=bev_h_,  # 设置 BEV 特征图高度
        bev_w=bev_w_,  # 设置 BEV 特征图宽度
        num_query=900,  # 查询向量数量
        num_classes=10,  # 检测类别数
        in_channels=_dim_,  # 输入通道与主干输出维度匹配
        sync_cls_avg_factor=True,  # 同步分类损失的平均因子
        with_box_refine=True,  # 启用迭代框回归
        as_two_stage=False,  # 不使用两阶段解码
        transformer=dict(  # Transformer 模块配置
            type='PerceptionTransformer',  # 使用感知 Transformer
            rotate_prev_bev=True,  # 对上一帧 BEV 进行旋转对齐
            use_shift=True,  # 使用平移增强
            use_can_bus=True,  # 使用 CAN 总线车辆位姿信息
            embed_dims=_dim_,  # 嵌入维度
            encoder=dict(  # 编码器配置
                type='BEVFormerEncoder',  # 使用 BEVFormer 专用编码器
                num_layers=6,  # 编码器层数
                pc_range=point_cloud_range,  # 点云范围设置
                num_points_in_pillar=4,  # 每个柱状体采样点数
                return_intermediate=False,  # 不返回中间层特征
                transformerlayers=dict(  # 编码器内部 Transformer 层配置
                    type='BEVFormerLayer',  # 使用 BEVFormer 层
                      attn_cfgs=[  # 注意力配置列表
                        dict(  # 第一个注意力配置
                            type='TemporalSelfAttention',  # 使用时间自注意力
                            embed_dims=_dim_,  # 嵌入维度
                            num_levels=1),  # 仅使用单尺度特征
                        dict(  # 第二个注意力配置
                            type='SpatialCrossAttention',  # 使用空间交叉注意力
                            pc_range=point_cloud_range,  # 点云范围
                            deformable_attention=dict(  # 变形注意力配置
                                type='MSDeformableAttention3D',  # 三维多尺度变形注意力
                                embed_dims=_dim_,  # 嵌入维度
                                num_points=8,  # 每个查询采样点数量
                                num_levels=_num_levels_),  # 采样层级数
                            embed_dims=_dim_,  # 嵌入维度
                          )  # 结束空间交叉注意力配置
                      ],  # 注意力配置列表结束
                    feedforward_channels=_ffn_dim_,  # 前馈网络通道数
                    ffn_dropout=0.1,  # 前馈层的 dropout 比例
                      operation_order=('self_attn', 'norm', 'cross_attn', 'norm',  # 操作执行顺序定义
                                     'ffn', 'norm'))),  # 指定注意力和归一化操作顺序
            decoder=dict(  # 解码器配置
                type='DetectionTransformerDecoder',  # 使用检测 Transformer 解码器
                num_layers=6,  # 解码器层数
                return_intermediate=True,  # 返回每层中间结果
                transformerlayers=dict(  # 解码器内部层配置
                    type='DetrTransformerDecoderLayer',  # 使用 DETR 风格解码层
                      attn_cfgs=[  # 解码器注意力配置列表
                        dict(  # 首个注意力模块
                            type='MultiheadAttention',  # 标准多头自注意力
                            embed_dims=_dim_,  # 嵌入维度
                            num_heads=8,  # 注意力头数
                            dropout=0.1),  # dropout 比例
                        dict(  # 第二个注意力模块
                            type='CustomMSDeformableAttention',  # 自定义多尺度变形注意力
                            embed_dims=_dim_,  # 嵌入维度
                            num_levels=1),  # 仅使用单尺度特征
                      ],  # 解码器注意力配置列表结束

                    feedforward_channels=_ffn_dim_,  # 前馈网络通道数
                    ffn_dropout=0.1,  # 前馈层的 dropout 比例
                      operation_order=('self_attn', 'norm', 'cross_attn', 'norm',  # 解码器操作顺序定义
                                     'ffn', 'norm')))),  # 解码器内部操作顺序
        bbox_coder=dict(  # 边界框编码器配置
            type='NMSFreeCoder',  # 使用无需 NMS 的编码方式
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],  # 输出框的中心范围限制
            pc_range=point_cloud_range,  # 点云范围与全局保持一致
            max_num=300,  # 最大预测数量
            voxel_size=voxel_size,  # 使用的体素尺寸
            num_classes=10),  # 类别数量
        positional_encoding=dict(  # 位置编码配置
            type='LearnedPositionalEncoding',  # 使用可学习的位置编码
            num_feats=_pos_dim_,  # 每个位置的特征维度
            row_num_embed=bev_h_,  # 行方向嵌入数量
            col_num_embed=bev_w_,  # 列方向嵌入数量
              ),  # 位置编码配置结束
        loss_cls=dict(  # 分类损失配置
            type='FocalLoss',  # 使用 Focal Loss
            use_sigmoid=True,  # 采用 Sigmoid 激活
            gamma=2.0,  # Focal Loss 的 gamma 参数
            alpha=0.25,  # Focal Loss 的 alpha 参数
            loss_weight=2.0),  # 分类损失权重
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),  # 边界框 L1 损失及其权重
        loss_iou=dict(type='GIoULoss', loss_weight=0.0)),  # IoU 损失配置与权重
    # 模型训练与测试相关设置
    train_cfg=dict(pts=dict(  # 点云训练配置
        grid_size=[512, 512, 1],  # 体素网格大小
        voxel_size=voxel_size,  # 体素化使用的尺寸
        point_cloud_range=point_cloud_range,  # 点云范围
        out_size_factor=4,  # 输出特征图缩放因子
        assigner=dict(  # 匹配器配置
            type='HungarianAssigner3D',  # 使用匈牙利匹配策略
            cls_cost=dict(type='FocalLossCost', weight=2.0),  # 分类匹配代价
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),  # 边界框回归代价
            iou_cost=dict(type='IoUCost', weight=0.0),  # IoU 代价为零，仅保持接口兼容
            pc_range=point_cloud_range))))  # 匹配时的点云范围

dataset_type = 'CustomNuScenesDataset'  # 指定数据集类型
data_root = 'data/nuscenes/'  # 数据根目录
file_client_args = dict(backend='disk')  # 文件加载方式，使用磁盘


train_pipeline = [  # 训练数据处理流水线
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),  # 加载多视角图像并转换为 float32
    dict(type='PhotoMetricDistortionMultiViewImage'),  # 进行光度学数据增强
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True, with_attr_label=False),  # 加载三维标注信息
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),  # 根据点云范围过滤目标
    dict(type='ObjectNameFilter', classes=class_names),  # 过滤无关类别
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),  # 归一化多视角图像
    dict(type='PadMultiViewImage', size_divisor=32),  # 按 32 的倍数填充图像尺寸
    dict(type='DefaultFormatBundle3D', class_names=class_names),  # 打包数据格式
    dict(type='CustomCollect3D', keys=['gt_bboxes_3d', 'gt_labels_3d', 'img'])  # 收集需要的键值
]  # 训练数据处理流水线结束

test_pipeline = [  # 测试数据处理流水线
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),  # 加载多视角图像并转为 float32
    dict(type='NormalizeMultiviewImage', **img_norm_cfg),  # 归一化图像
    dict(type='PadMultiViewImage', size_divisor=32),  # 填充图像尺寸
    dict(  # 多尺度与翻转增强配置
        type='MultiScaleFlipAug3D',  # 指定增强类型
        img_scale=(1600, 900),  # 图像缩放尺寸
        pts_scale_ratio=1,  # 点云缩放比例
        flip=False,  # 不进行翻转
        transforms=[  # 内部转换步骤列表
            dict(  # 默认打包三维格式
                type='DefaultFormatBundle3D',  # 指定打包方式
                class_names=class_names,  # 传入类别列表
                with_label=False),  # 不包含标签
            dict(type='CustomCollect3D', keys=['img'])  # 收集图像键
        ])  # 结束多尺度增强配置
]  # 测试数据处理流水线结束

data = dict(  # 数据加载整体配置
    samples_per_gpu=1,  # 每个 GPU 的样本数
    workers_per_gpu=4,  # 每个 GPU 的并行加载进程
    train=dict(  # 训练数据配置
        type=dataset_type,  # 使用上方定义的数据集类型
        data_root=data_root,  # 数据根目录
        ann_file=data_root + 'nuscenes_infos_temporal_train.pkl',  # 训练标注文件
        pipeline=train_pipeline,  # 使用训练数据流水线
        classes=class_names,  # 类别列表
        modality=input_modality,  # 输入模态
        test_mode=False,  # 指定为训练模式
        use_valid_flag=True,  # 使用有效标志过滤
        bev_size=(bev_h_, bev_w_),  # BEV 大小
        queue_length=queue_length,  # 历史帧长度
        # 注意：在 KITTI 与 nuScenes 数据集中使用 box_type_3d='LiDAR'
        # 而在 sunrgbd 与 scannet 数据集中使用 box_type_3d='Depth'
        box_type_3d='LiDAR'),  # 指定三维框类型
    val=dict(  # 验证集配置
        type=dataset_type,  # 验证集采用同样的数据集类型
        data_root=data_root,  # 验证数据根目录
        ann_file=data_root + 'nuscenes_infos_temporal_val.pkl',  # 验证标注文件
        pipeline=test_pipeline,  # 验证阶段使用测试流水线
        bev_size=(bev_h_, bev_w_),  # 验证的 BEV 尺寸
        classes=class_names,  # 验证类别列表
        modality=input_modality,  # 验证输入模态
        samples_per_gpu=1),  # 验证阶段每个 GPU 处理的样本数
    test=dict(  # 测试集配置
        type=dataset_type,  # 测试集同样使用该数据集类型
        data_root=data_root,  # 测试数据根目录
        ann_file=data_root + 'nuscenes_infos_temporal_val.pkl',  # 测试标注文件
        pipeline=test_pipeline,  # 测试使用同一流水线
        bev_size=(bev_h_, bev_w_),  # 测试 BEV 尺寸
        classes=class_names,  # 测试类别列表
        modality=input_modality),  # 测试输入模态
    shuffler_sampler=dict(type='DistributedGroupSampler'),  # 打乱采样器
    nonshuffler_sampler=dict(type='DistributedSampler')  # 顺序采样器
)  # 数据配置结束

optimizer = dict(  # 优化器配置
    type='AdamW',  # 使用 AdamW 优化器
    lr=2e-4,  # 学习率
    paramwise_cfg=dict(  # 参数级别的配置
        custom_keys={  # 自定义参数组
            'img_backbone': dict(lr_mult=0.1),  # 图像主干使用较小学习率
        }),  # 自定义参数组配置结束
    weight_decay=0.01)  # 权重衰减系数

optimizer_config = dict(grad_clip=dict(max_norm=35, norm_type=2))  # 梯度裁剪配置
# 学习策略配置
lr_config = dict(  # 学习率策略配置
    policy='CosineAnnealing',  # 使用余弦退火策略
    warmup='linear',  # 线性预热
    warmup_iters=500,  # 预热迭代次数
    warmup_ratio=1.0 / 3,  # 预热起始比例
    min_lr_ratio=1e-3)  # 最小学习率比例
total_epochs = 24  # 总训练轮数
evaluation = dict(interval=1, pipeline=test_pipeline)  # 评估间隔与使用的流水线

runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)  # 训练器类型与最大轮数
load_from = 'ckpts/r101_dcn_fcos3d_pretrain.pth'  # 预训练权重加载路径
log_config = dict(  # 日志配置
    interval=50,  # 日志打印间隔
    hooks=[  # 日志钩子列表
        dict(type='TextLoggerHook'),  # 文本日志钩子
        dict(type='TensorboardLoggerHook')  # TensorBoard 日志钩子
    ])  # 日志配置结束

checkpoint_config = dict(interval=1)  # 模型保存间隔
