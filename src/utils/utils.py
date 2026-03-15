import os

import torch


def is_world_main_process():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def is_local_main_process():
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return True

    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return int(local_rank) == 0

    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return torch.distributed.get_rank() % torch.cuda.device_count() == 0

    return torch.distributed.get_rank() == 0


def _is_main_process():
    # backward compatible alias
    return is_world_main_process()


def _print_once(*args, local=False, **kwargs):
    if is_local_main_process() if local else is_world_main_process():
        print(*args, **kwargs)


def print_trainable_parameters(model):
    """
    打印模型中可训练参数的数量和比例

    这有助于了解：
    - 有多少参数参与训练
    - 训练效率如何
    - 内存占用情况

    Args:
        model: 要统计的模型
    """
    trainable_params = 0  # 可训练参数数量
    all_param = 0  # 总参数数量

    # 遍历模型的所有参数
    for _, param in model.named_parameters():
        all_param += param.numel()  # 累加总参数数
        if param.requires_grad:  # 如果参数需要梯度更新
            trainable_params += param.numel()  # 累加可训练参数数

    # 打印参数统计信息（以百万为单位显示）
    _print_once(
        f"trainable params: {trainable_params / (2**20):.2f}M || "
        f"all params: {all_param / (2**20):.2f}M || "
        f"trainable%: {100 * trainable_params / all_param:.2f}%"
    )
