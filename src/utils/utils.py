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
    print(
        f"trainable params: {trainable_params / (2**20):.2f}M || "
        f"all params: {all_param / (2**20):.2f}M || "
        f"trainable%: {100 * trainable_params / all_param:.2f}%"
    )
