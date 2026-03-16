import argparse
import os
import sys
from pathlib import Path

import torch
from transformers import HfArgumentParser

# Ensure project root is importable regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_train_args(config_path: str):
    from config.base_config import MyTrainArgs

    parser = HfArgumentParser(MyTrainArgs)
    (train_args,) = parser.parse_yaml_file(yaml_file=os.path.abspath(config_path))
    return train_args


# @line_profiler.profile
def main(train_args):
    from src.trainer.Qwen3_SmVL_staged_trainer import Qwen3_SmVL_Staged_Trainer
    from src.utils.utils import print_trainable_parameters

    trainer = Qwen3_SmVL_Staged_Trainer(cfg=train_args)

    # 1. 初始化模型与数据处理器
    trainer.load_processor()
    trainer.init_modules()

    # 2. 数据集准备
    trainer.prepare_datasets()

    # 3. 确定训练阶段
    stages = ["stage1", "stage2", "stage3"]
    if train_args.resume_from_stage:
        start_idx = stages.index(train_args.resume_from_stage)
        stages = stages[start_idx:]
        _print_once(f"从阶段 {train_args.resume_from_stage} 恢复训练")

    # 4. 执行分阶段训练
    for stage in stages:
        if stage == train_args.training_stage or train_args.training_stage == "all":
            trainer.train_stage(stage)

            # 阶段间推理测试
            trainer.test_inference(stage)

    _print_once("分阶段训练完成！")


if __name__ == "__main__":
    from src.utils.utils import _print_once

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/staged_training_test.yaml")
    args = parser.parse_args()
    train_args = load_train_args(args.config)
    _print_once(train_args)
    main(train_args)
