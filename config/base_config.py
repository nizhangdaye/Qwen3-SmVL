from dataclasses import dataclass
from typing import List, Optional

from transformers import TrainingArguments


@dataclass
class MyTrainArgs(TrainingArguments):
    """
    自定义训练参数类，继承自TrainingArguments

    这个类定义了训练过程中的所有重要参数，包括：
    - 数据相关参数
    - 训练策略参数
    - 优化器参数
    - 保存和评估策略
    - 实验跟踪参数
    """

    # 数据相关参数
    train_data: str = "cocoqa"  # 训练数据集名称，默认使用cocoqa
    seed: int = 42  # 随机种子，确保实验可复现
    data_seed: int = 42  # 数据划分的随机种子
    max_steps: int = -1  # 最大训练步数，-1 表示按 num_train_epochs 训练

    # 分阶段训练参数
    training_stage: str = "stage1"  # stage1, stage2, stage3
    resume_from_stage: Optional[str] = None  # 从指定阶段恢复训练
    stage1_epochs: int = 1
    stage2_epochs: int = 1
    stage3_epochs: int = 1

    # 各阶段的学习率
    stage1_lr: float = 1e-4
    stage2_lr: float = 5e-5
    stage3_lr: float = 1e-5

    # 批量大小设置
    per_device_train_batch_size: int = 1  # 每个设备的训练批量大小
    per_device_eval_batch_size: int = 1  # 每个设备的评估批量大小（设为1防止显存溢出）
    gradient_accumulation_steps: int = 4  # 梯度累积步数，有效批量大小 = batch_size * gradient_accumulation_steps

    # 数据加载参数
    dataloader_pin_memory: bool = True  # 是否将数据固定在内存中（可能导致显存不足）
    dataloader_num_workers: int = 16  # 数据加载器的工作线程数，增加可以加速数据加载，但可能增加CPU负载
    dataloader_persistent_workers: bool = False  # 是否使用持久化工作线程，减少每个epoch的启动时间
    dataloader_prefetch_factor: int = 4  # 每个工作线程预取的批次数，增加可以减少数据加载等待时间，但可能增加内存使用

    # 学习率和优化器设置
    warmup_ratio: float = 0.1  # 热身阶段的比例（总训练步数的10%）
    lr_scheduler_type: str = "cosine"  # 学习率调度器类型（余弦退火）
    weight_decay: float = 0.01  # 权重衰减（L2正则化）
    optim: str = "adamw_torch"  # 优化器类型

    # 日志和评估设置
    logging_steps: int = 5  # 每5步记录一次日志
    eval_strategy: str = "steps"  # 评估策略：按步数评估
    eval_steps: int = 10  # 每10步进行一次评估

    # 模型保存设置
    save_strategy: str = "steps"  # 保存策略：按步数保存
    save_steps: int = 10  # 每10步保存一次检查点
    save_total_limit: int = 8  # 最多保留8个检查点

    # 精度和性能设置
    bf16: bool = True  # 使用bfloat16混合精度训练（节省显存，加速训练）
    gradient_checkpointing: bool = False  # 梯度检查点（可节省显存但会增加计算时间）

    # 输出和实验跟踪
    output_dir: str = "./model/staged_training"  # 模型输出目录
    overwrite_output_dir: bool = True  # 是否覆盖输出目录
    report_to: str = "swanlab"  # 实验跟踪工具
    run_name: str = "staged_training"  # 实验运行名称
    remove_unused_columns: bool = False  # 不移除未使用的数据列

    # 下游任务配置
    downstream_tasks: Optional[List[str]] = None  # 下游任务列表
    video_data: bool = False  # 是否包含视频数据
