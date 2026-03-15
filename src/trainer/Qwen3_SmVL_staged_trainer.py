import os
from dataclasses import dataclass, field, replace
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
    TrainingArguments,
)
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector
from transformers.trainer_utils import get_last_checkpoint  # 获取最新检查点工具

from src.data.mm_data import data_collate_fix2k, load_mm_data
from src.utils.utils import _print_once, print_trainable_parameters


class Qwen3_SmVL_Staged_Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.qwen_smvl = None  # 模型实例
        self.qwen_smvl_processor = None  # 处理器实例
        self.trainer = None  # Trainer实例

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

    # region 准备数据集
    def prepare_datasets(self):
        """ """
        _print_once(f"正在加载数据集: {self.cfg.train_data}")
        self.raw_data = load_mm_data(self.cfg.train_data, self.cfg.data_seed)
        _print_once(f"数据集加载完成，总数据条数：{self.raw_data}")

        # 创建数据整理函数（用于批量处理数据）
        self.collate_fn = partial(data_collate_fix2k, processor=self.qwen_smvl_processor)

    # region 分阶段冻结
    def apply_stage_freeze(self, stage: str):
        """
        冻结模型的大部分参数，只训练连接器层

        这是一种高效的微调策略：
        - 冻结视觉编码器：保持图像特征提取能力
        - 冻结语言模型：保持文本生成能力
        - 只训练连接器：学习视觉特征到语言特征的映射

        Args:
            model: 要冻结的模型
            stage: 训练阶段 ("stage1", "stage2", "stage3")

        Returns:
            model: 冻结参数后的模型
        """
        _print_once(f"应用阶段 {stage} 的参数冻结策略...")

        if stage == "stage1":
            # 阶段1: 冻结视觉和文本模块，只训练连接器
            _print_once("冻结视觉编码器...")
            for _, param in self.qwen_smvl.model.vision_model.named_parameters():
                param.requires_grad = False

            _print_once("冻结文本模型...")
            for _, param in self.qwen_smvl.model.text_model.named_parameters():
                param.requires_grad = False

            _print_once("只训练连接器...")
            for _, param in self.qwen_smvl.model.connector.named_parameters():
                param.requires_grad = True

        elif stage == "stage2":
            # 阶段2: 训练视觉+连接器，冻结文本
            _print_once("解冻视觉编码器...")
            for _, param in self.qwen_smvl.model.vision_model.named_parameters():
                param.requires_grad = True

            _print_once("保持连接器可训练...")
            for _, param in self.qwen_smvl.model.connector.named_parameters():
                param.requires_grad = True

            _print_once("冻结文本模型...")
            for _, param in self.qwen_smvl.model.text_model.named_parameters():
                param.requires_grad = False

        elif stage == "stage3":
            # 阶段3: 全量微调
            _print_once("全量微调：所有参数都可训练...")
            for _, param in self.qwen_smvl.named_parameters():
                param.requires_grad = True

        else:
            raise ValueError(f"未知的训练阶段: {stage}")

    # region 分阶段训练
    def train_stage(self, stage_name):
        """
        执行单个阶段的训练

        Args:
            model: 要训练的模型
            processor: 数据处理器
            raw_data: 训练数据
            stage_args: 当前阶段的训练参数
            stage_name: 阶段名称

        Returns:
            trainer: 训练完成的训练器
        """
        _print_once(f"\n{'=' * 20} 开始 {stage_name} 训练 {'=' * 20}")

        # 应用参数冻结策略
        self.apply_stage_freeze(stage_name)
        print_trainable_parameters(self.qwen_smvl)

        # 检查检查点
        last_checkpoint = None
        stage_output_dir = os.path.join(self.cfg.output_dir, stage_name)

        if os.path.isdir(stage_output_dir) and not self.cfg.overwrite_output_dir:
            last_checkpoint = get_last_checkpoint(stage_output_dir)
            if last_checkpoint is not None:
                _print_once(f"从检查点恢复训练: {last_checkpoint}")

        # 基于完整的 MyTrainArgs 复制一份，仅覆盖当前阶段需要变动的参数。
        stage_training_args = replace(
            self.cfg,
            output_dir=stage_output_dir,
            num_train_epochs=getattr(self.cfg, f"{stage_name}_epochs", 1),
            learning_rate=getattr(self.cfg, f"{stage_name}_lr", 1e-4),
            run_name=f"{self.cfg.run_name}_{stage_name}",
        )

        # 初始化训练器
        self.trainer = Trainer(
            model=self.qwen_smvl,
            args=stage_training_args,
            train_dataset=self.raw_data["train"],
            eval_dataset=self.raw_data["test"],
            data_collator=self.collate_fn,
        )

        # 开始训练
        _print_once(f"开始 {stage_name} 训练...")
        self.trainer.train(resume_from_checkpoint=last_checkpoint)

        # 保存模型
        _print_once(f"保存 {stage_name} 模型...")
        self.qwen_smvl.save_pretrained(stage_output_dir)
        self.qwen_smvl_processor.save_pretrained(stage_output_dir)

        # 记录到SwanLab
        if self.trainer.state.is_world_process_zero:
            swanlab.log(
                {
                    f"{stage_name}/final_loss": self.trainer.state.log_history[-1]["train_loss"],
                    f"{stage_name}/total_steps": self.trainer.state.global_step,
                }
            )

    # region 推理测试
    def test_inference(self, stage_name):
        if not self.trainer.state.is_world_process_zero:
            return

        _print_once(f"\n{'=' * 20} {stage_name} 推理测试 {'=' * 20}")

        with torch.no_grad():
            question = "图中有什么东西？"

            messages = [
                {
                    "role": "system",
                    "content": "使用中文回答所有问题。",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question},
                    ],
                },
            ]

            texts = self.qwen_smvl_processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=True,
            )

            _print_once("输入文本:")
            _print_once(texts)

            images = [[Image.open("resource/people.png")]]

            batch = self.qwen_smvl_processor(
                text=[texts],
                images=images,
                max_length=1024,
                return_tensors="pt",
                padding_side="left",
                padding=True,
            ).to(self.qwen_smvl.device, dtype=torch.bfloat16)

            generated_ids = self.qwen_smvl.generate(**batch, do_sample=False, max_new_tokens=256)

            input_ids_len = batch["input_ids"].shape[1]
            generated_texts = self.qwen_smvl_processor.batch_decode(
                generated_ids[:, input_ids_len:], skip_special_tokens=True
            )

            _print_once(f"{stage_name} 生成结果:")
            _print_once(generated_texts[0])

            # 记录到SwanLab
            table = swanlab.echarts.Table()
            headers = ["阶段", "问题", "回答"]
            rows = [[stage_name, question, generated_texts[0]]]
            table.add(headers, rows)

            swanlab.log(
                {
                    f"{stage_name}/sample/输入图像": swanlab.Image(images[0][0]),
                    f"{stage_name}/sample/问答": table,
                }
            )
