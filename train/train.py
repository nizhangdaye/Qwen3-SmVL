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
    from src.trainer.Qwen3_SmVL_trainer import Qwen3_SmVLTrainer
    from src.utils.utils import print_trainable_parameters

    trainer = Qwen3_SmVLTrainer(cfg=train_args)

    # 1. 初始化模型与数据处理器
    trainer.load_processor()
    trainer.init_modules()

    # 2. 应用参数冻结策略
    trainer.freeze_modules()
    print_trainable_parameters(trainer.qwen_smvl)

    # 3. 数据集准备
    collate_fn, raw_data = trainer.prepare_datasets()

    # 4. 检查和恢复训练检查点
    trainer.check_and_load_checkpoint()

    # 5. 初始化训练器
    trainer.prepare_training(raw_data=raw_data, collate_fn=collate_fn)

    # 6. 启动训练循环
    trainer.train()

    # 7. 保存最终模型
    trainer.save_pretrained()

    # 8. 推理测试
    trainer.inference_test()


if __name__ == "__main__":
    from src.utils.utils import _print_once

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/cocoqa_train.yaml")
    args = parser.parse_args()
    train_args = load_train_args(args.config)
    _print_once(train_args)
    main(train_args)

# python train/train.py --config config/cocoqa_train.yaml
