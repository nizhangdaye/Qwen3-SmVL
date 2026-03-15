import datasets
import torch

from src.utils.utils import _print_once


def load_mm_data(select_data, data_seed):
    """
    加载多模态训练数据集

    Args:
        select_data (str): 选择的数据集名称，可以是具体的数据集名或"all"
        data_seed (int): 数据种子，用于随机划分训练集和测试集

    Returns:
        datasets.DatasetDict: 包含train和test的数据集字典
    """
    # 定义所有可用的数据集列表（来自Cauldron数据集集合）
    all_data_names = [
        "chartqa",  # 图表问答数据集
        "finqa",  # 金融问答数据集
        "aokvqa",  # A-OKVQA视觉问答数据集
        # "mimic_cgd",          # 医学图像数据集（已注释，质量不佳）
        "figureqa",  # 图形问答数据集
        "diagram_image_to_text",  # 图表转文本数据集
        "geomverse",  # 几何推理数据集
        "ai2d",  # AI2科学图表数据集
        "iam",  # 手写文档数据集
        "infographic_vqa",  # 信息图表问答数据集
        # "localized_narratives", # 局部化叙述数据集（已注释，质量不佳）
        "intergps",  # 地理空间推理数据集
        "hateful_memes",  # 仇恨表情包检测数据集
        "clevr",  # CLEVR视觉推理数据集
        "iconqa",  # 图标问答数据集
        "multihiertt",  # 层次表格推理数据集
        "mapqa",  # 地图问答数据集
        "datikz",  # TikZ图形数据集
        # "okvqa",              # OK-VQA数据集（已注释，质量不佳）
        "hitab",  # 层次表格问答数据集
        "chart2text",  # 图表转文本数据集
        # "ocrvqa",             # OCR视觉问答数据集（已注释，质量不佳）
        # "clevr_math",         # CLEVR数学推理数据集（已注释，质量不佳）
        # "nlvr2",              # NLVR2视觉推理数据集（已注释，质量不佳）
        "cocoqa",  # COCO问答数据集
        "docvqa",  # 文档视觉问答数据集
        "dvqa",  # 条形图问答数据集
    ]

    # 根据选择确定要加载的数据集
    if select_data == "all":
        tmp_data = all_data_names  # 使用所有数据集
    elif select_data in all_data_names:
        tmp_data = [select_data]  # 使用指定的单个数据集
    else:
        raise f"cannot find {tmp_data}"  # 抛出错误：找不到指定数据集

    # 逐个加载数据集并合并
    data_list = []
    for data_name in tmp_data:
        try:
            # 从Cauldron数据集集合中加载指定数据集的训练部分
            data_list.append(datasets.load_dataset("data/the_cauldron", data_name)["train"])
        except Exception:
            _print_once(f"Failed to load dataset: {data_name}")  # 加载失败时打印错误信息

    # 将所有数据集合并为一个数据集
    raw_data = datasets.concatenate_datasets(data_list)

    # 划分训练集和测试集：随机选择64条作为测试集，其余作为训练集
    # 使用固定种子确保结果可复现，64条测试集是为了减少评估时间

    # TODO: 之后可以根据需要调整测试集，训练集大小
    raw_data = raw_data.train_test_split(64, shuffle=True, seed=data_seed)

    # 如果使用全部数据，则限制训练集大小为60K条，避免训练时间过长
    if select_data == "all":
        raw_data["train"] = raw_data["train"].select(range(60 * 1024))

    return raw_data


def data_collate_fix2k(examples, processor, max_length=2048):
    """
    数据整理函数：将原始数据转换为模型可以处理的格式

    此函数的作用：
    1. 处理图像和文本数据
    2. 应用聊天模板格式化对话
    3. 进行分词和编码
    4. 创建训练标签
    5. 处理填充和截断

    Args:
        examples: 批量的原始数据样本
        processor: 模型的处理器（包含分词器和图像处理器）
        max_length: 最大序列长度
    Returns:
        batch: 处理后的批量数据，包含input_ids、attention_mask、pixel_values、labels等
    """
    batch_text = []  # 存储处理后的文本
    batch_image = []  # 存储图像数据

    # 处理批量中的每个样本
    for example in examples:
        # 只取第一张图像，避免显存不足（多图像会占用大量显存）
        images = example["images"][:1]
        batch_image.append(images)
        image_num = len(images)  # 图像数量

        # 获取对话文本内容
        chat_texts = example["texts"][0]

        # 构建对话消息格式，符合聊天模型的输入要求
        messages = [
            {
                "role": "user",  # 用户角色
                "content": [{"type": "image"}] * image_num  # 图像占位符
                + [{"type": "text", "text": chat_texts["user"]}],  # 用户问题
            },
            {
                "role": "assistant",  # 助手角色
                "content": [{"type": "text", "text": chat_texts["assistant"]}],  # 助手回答
            },
        ]

        # 应用聊天模板，将对话格式化为模型需要的文本格式
        # enable_thinking=False: 不启用思考模式
        # add_generation_prompt=False: 不添加生成提示符
        text = processor.apply_chat_template(
            messages, enable_thinking=False, add_generation_prompt=False
        )

        batch_text.append(text)

    # 使用处理器对文本和图像进行编码
    batch = processor(
        text=batch_text,  # 文本列表
        images=batch_image,  # 图像列表
        max_length=max_length,  # 最大长度
        return_tensors="pt",  # 返回PyTorch张量
        padding="max_length",  # 填充到最大长度
        truncation=True,  # 启用截断
    )

    # 创建训练标签：复制input_ids作为标签
    labels = batch["input_ids"].clone()

    # 设置特殊token的标签为-100，这样在计算损失时会被忽略
    labels[labels == processor.tokenizer.pad_token_id] = -100  # 忽略填充token
    labels[labels == processor.image_token_id] = -100  # 忽略图像token

    batch["labels"] = labels

    # 保持在CPU，交由Trainer/Accelerate统一搬运到对应设备
    return batch
