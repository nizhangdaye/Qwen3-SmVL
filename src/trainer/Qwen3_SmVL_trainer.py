import os
from dataclasses import dataclass, field
from functools import partial  # 偏函数工具

import swanlab  # 实验记录工具
import torch
from PIL import Image
from transformers import (
    Qwen2Tokenizer,
    Qwen3ForCausalLM,
    SmolVLMForConditionalGeneration,
    SmolVLMProcessor,
    Trainer,
)
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
from transformers.trainer_utils import get_last_checkpoint  # 获取最新检查点工具

from src.data.mm_data import data_collate_fix2k, load_mm_data
from src.utils.utils import _print_once

# from src.trainer.base_trainer import Trainer


class Qwen3_SmVLTrainer:
    def __init__(self, cfg):
        self.cfg = cfg

    # region 模型初始化
    def init_modules(self, torch_dtype=torch.bfloat16):
        # TODO: 需要将 torch_dtype 的选择放在配置文件中
        # TODO: 模型应该类化，而不是直接在trainer中加载和修改模型结构，这样更清晰、更易维护。
        """
        加载和构建混合多模态模型

        此函数实现了一个创新的模型架构组合：
        1. 使用SmolVLM2的视觉编码器处理图像
        2. 使用Qwen3的语言模型处理文本
        3. 创建新的连接器将视觉特征映射到文本特征空间

        这种组合的优势：
        - SmolVLM2：优秀的视觉理解能力
        - Qwen3：强大的中文语言能力
        - 自定义连接器：优化的跨模态特征映射

        Args:
            device: 运行设备，默认为"cuda:0"
            torch_dtype: PyTorch 数据类型，默认为 torch.bfloat16
        """
        _print_once("正在加载SmolVLM2视觉-语言模型...")
        smolvlm2_02B_model = SmolVLMForConditionalGeneration.from_pretrained(
            "/mnt/s1/zwh/model/SmolVLM2-256M-Video-Instruct",
            torch_dtype=torch.bfloat16,
            _attn_implementation="eager",
        ).to(self.cfg.device)

        _print_once("正在加载Qwen3语言模型...")
        qwen3_06b_model = Qwen3ForCausalLM.from_pretrained(
            "/mnt/s1/zwh/model/Qwen3-0.6B", torch_dtype=torch.bfloat16
        ).to(self.cfg.device)

        _print_once("正在构建连接器配置...")

        @dataclass
        class VisionConfig:
            hidden_size: int = 768

        @dataclass
        class TextConfig:
            hidden_size: int = 1024

        @dataclass
        class ConnectConfig:
            scale_factor: int = 4
            vision_config: VisionConfig = field(default_factory=VisionConfig)
            text_config: TextConfig = field(default_factory=TextConfig)

        new_connector_config = ConnectConfig()

        _print_once("正在创建新的连接器...")
        new_connector = SmolVLMConnector(new_connector_config).to(self.cfg.device).to(torch_dtype)
        smolvlm2_02B_model.model.connector = new_connector

        _print_once("正在替换语言模型组件...")
        smolvlm2_02B_model.model.text_model = qwen3_06b_model.model
        smolvlm2_02B_model.lm_head = qwen3_06b_model.lm_head

        _print_once("正在更新模型配置...")
        # TODO: 需要在文档中详细说明为什么要手动设置这些配置项，以及它们的作用是什么。
        vocab_size = qwen3_06b_model.vocab_size
        smolvlm2_02B_model.vocab_size = vocab_size
        smolvlm2_02B_model.model.vocab_size = vocab_size
        smolvlm2_02B_model.config.vocab_size = vocab_size
        smolvlm2_02B_model.config.text_config.vocab_size = vocab_size
        smolvlm2_02B_model.model.config.vocab_siz = vocab_size
        smolvlm2_02B_model.model.config.text_config.vocab_size = vocab_size

        # TODO: 需要在文档中详细说明为什么要设置这些特殊token的ID，以及它们在模型中的作用是什么。
        image_token_id = 151655
        smolvlm2_02B_model.image_token_id = image_token_id
        smolvlm2_02B_model.model.image_token_id = image_token_id
        smolvlm2_02B_model.config.image_token_id = image_token_id
        smolvlm2_02B_model.model.config.image_token_id = image_token_id

        smolvlm2_02B_model.generation_config.eos_token_id = 151645

        self.qwen_smvl = smolvlm2_02B_model
        _print_once("模型构建完成！")

    # region 数据处理器初始化
    def load_processor(self):
        """
        加载和配置数据处理器

        此函数的作用：
        1. 加载SmolVLM2的图像处理器
        2. 加载Qwen3的分词器
        3. 将两者组合并配置特殊token
        4. 设置聊天模板

        这样做的原因是要将SmolVLM2的视觉处理能力与Qwen3的文本处理能力结合，
        创建一个支持中文的多模态处理器。
        """
        # TODO: 为什么使用SmolVLM2的处理器？且为什么要加载Qwen3的分词器？这两者是如何结合的？需要在文档中详细说明。
        _print_once("正在加载SmolVLM2处理器...")
        smolvlm2_processor = SmolVLMProcessor.from_pretrained(
            "/mnt/s1/zwh/model/SmolVLM2-256M-Video-Instruct"
        )

        _print_once("正在加载Qwen3分词器...")
        qwen3_tokenizer = Qwen2Tokenizer.from_pretrained("/mnt/s1/zwh/model/Qwen3-0.6B")

        _print_once("正在配置处理器...")
        smolvlm2_processor.tokenizer = qwen3_tokenizer

        # 加载聊天模板文件
        # TODO: 聊天模板是如何设计的？它的作用是什么？需要在文档中详细说明。
        with open("chat_template.jinja", "r") as f:
            smolvlm2_processor.chat_template = f.read()

        # 配置特殊token
        # TODO:这些特殊token的作用是什么？为什么要设置这些特定的token？需要在文档中详细说明。
        smolvlm2_processor.fake_image_token = "<vision_start>"
        smolvlm2_processor.image_token = "<|image_pad|>"
        smolvlm2_processor.image_token_id = 151655
        smolvlm2_processor.end_of_utterance_token = "<im_end>"
        smolvlm2_processor.global_image_token = "<|vision_pad|>"
        smolvlm2_processor.video_token = "<|video_pad|>"

        self.qwen_smvl_processor = smolvlm2_processor

    # region 参数冻结
    def freeze_modules(self):
        """
        冻结模型的大部分参数，只训练连接器层

        这是一种高效的微调策略：
        - 冻结视觉编码器：保持图像特征提取能力
        - 冻结语言模型：保持文本生成能力
        - 只训练连接器：学习视觉特征到语言特征的映射
        """
        # 冻结文本模型（语言模型）的所有参数
        for _, param in self.qwen_smvl.model.text_model.named_parameters():
            param.requires_grad = False

        # 冻结视觉模型（图像编码器）的所有参数
        for _, param in self.qwen_smvl.model.vision_model.named_parameters():
            param.requires_grad = False

        # 注释掉的代码：如果需要也可以冻结语言模型头部
        # for _, param in self.qwen_smvl.lm_head.named_parameters():
        #     param.requires_grad = False

    # region 准备数据集
    def prepare_datasets(self):
        """ """
        _print_once(f"正在加载数据集: {self.cfg.train_data}")
        raw_data = load_mm_data(self.cfg.train_data, self.cfg.data_seed)
        _print_once(f"数据集加载完成，总数据条数：{raw_data}")

        # 创建数据整理函数（用于批量处理数据）
        collate_fn = partial(data_collate_fix2k, processor=self.qwen_smvl_processor)
        return collate_fn, raw_data

    # region 检查点管理
    def check_and_load_checkpoint(self):
        # TODO: 目前检查点无法恢复
        self.last_checkpoint = None  # 初始化检查点变量

        # 检查输出目录是否存在且不为空
        if os.path.isdir(self.cfg.output_dir) and not self.cfg.overwrite_output_dir:
            # 尝试获取最新的检查点
            self.last_checkpoint = get_last_checkpoint(self.cfg.output_dir)

            # 如果没有找到检查点但目录不为空，抛出错误
            if self.last_checkpoint is None and len(os.listdir(self.cfg.output_dir)) > 0:
                raise ValueError(
                    f"输出目录 ({self.cfg.output_dir}) 已存在且不为空。"
                    "使用 --overwrite_output_dir 来覆盖现有内容。"
                )

            # 如果找到检查点，打印恢复训练的信息
            if self.last_checkpoint is not None:
                _print_once(
                    f"检测到检查点，将从 {self.last_checkpoint} 恢复训练。"
                    "如要避免此行为，请更改 `--output_dir` 或添加 `--overwrite_output_dir` 从头开始训练。"
                )

    def prepare_training(self, raw_data=None, collate_fn=None):
        self.trainer = Trainer(
            model=self.qwen_smvl,  # 要训练的模型
            args=self.cfg,  # 训练参数
            train_dataset=raw_data["train"],  # 训练数据集
            eval_dataset=raw_data["test"],  # 评估数据集
            data_collator=collate_fn,  # 数据整理函数
        )

    def train(self):
        self.trainer.train(resume_from_checkpoint=self.last_checkpoint)

    def save_pretrained(self):
        self.qwen_smvl.save_pretrained(self.cfg.output_dir)

    # region 推理测试
    def inference_test(self):
        with torch.no_grad():  # 禁用梯度计算以节省内存
            # 只在主进程中进行推理测试
            if self.trainer.state.is_world_process_zero:
                # 定义测试问题
                question = "图中有什么动物？"

                # 构建对话消息格式
                messages = [
                    {
                        "role": "system",
                        "content": "使用中文回答所有问题。",
                        # 注释掉的内容：如果需要思考模式可以启用
                        # "content": "使用中文回答所有问题，在<think>和</think>中写出思考过程，如果没有思考则为<think> </think>",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},  # 图像占位符
                            {"type": "text", "text": question},  # 用户问题
                        ],
                    },
                ]

                # 应用聊天模板格式化输入
                texts = self.qwen_smvl_processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,  # 添加生成提示符
                    tokenize=False,  # 不进行分词
                    enable_thinking=True,  # 启用思考模式
                )

                _print_once("################# 输入文本 #################")
                _print_once(texts)

                # 加载测试图像
                images = [[Image.open("resource/people.png")]]

                # 处理输入数据
                batch = self.qwen_smvl_processor(
                    text=[texts],  # 文本列表
                    images=images,  # 图像列表
                    max_length=1024,  # 最大长度
                    return_tensors="pt",  # 返回PyTorch张量
                    padding_side="left",  # 左侧填充
                    padding=True,  # 启用填充
                ).to(self.qwen_smvl.device, dtype=torch.bfloat16)

                # 生成回答
                generated_ids = self.qwen_smvl.generate(
                    **batch,
                    do_sample=False,  # 不使用随机采样（确定性生成）
                    max_new_tokens=256,  # 最大生成token数
                )

                # 解码生成的文本（包含输入部分）
                model_context = self.qwen_smvl_processor.batch_decode(
                    generated_ids, skip_special_tokens=False
                )

                # 提取仅生成的部分（去除输入部分）
                input_ids_len = batch["input_ids"].shape[1]
                generated_texts = self.qwen_smvl_processor.batch_decode(
                    generated_ids[:, input_ids_len:], skip_special_tokens=True
                )

                _print_once("################# 生成文本 #################")
                _print_once(generated_texts[0])

                # 创建实验记录表格
                table = swanlab.echarts.Table()
                headers = ["输入问题", "模型输出"]
                rows = [[question, generated_texts[0]]]
                table.add(headers, rows)

                # 记录实验结果到SwanLab
                swanlab.log(
                    {
                        "sample/输入图像": swanlab.Image(images[0][0]),  # 输入图像
                        "sample/问题&回复": table,  # 问答表格
                        "sample/上下文": swanlab.Text(model_context[0]),  # 完整上下文
                    }
                )
