#!/usr/bin/env python3
"""
ICoT Signal Token Trigger System
Replaces fixed newline triggers with configurable signal tokens from system prompts.
"""

import torch
import torch.nn as nn
import re
from typing import Dict, List, Optional, Union, Tuple
import warnings

try:
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    from transformers.utils import logging as hf_logging
except ImportError as e:
    raise ImportError(f"Required transformers library not available: {e}")

from trim_similarity import create_trim_combine_selector


class SignalTokenDetector:
    """检测和处理 ICoT 信号令牌"""

    def __init__(self, default_signals: Optional[List[str]] = None):
        self.default_signals = default_signals or [
            "<|icot_start|>", "<|cot_begin|>", "<|think|>",
            "<|analyze|>", "<|reasoning|>"
        ]
        self.active_signals = self.default_signals.copy()

    def update_signals_from_prompt(self, system_prompt: str):
        """从 system prompt 中提取信号令牌"""
        # 查找 signal_tokens 定义
        signal_pattern = r'signal_tokens?\s*[:=]\s*[\[\"]([^>\]"]+)[\]\"]'
        matches = re.findall(signal_pattern, system_prompt, re.IGNORECASE)

        if matches:
            # 解析信号令牌列表
            signals_str = matches[0]
            # 支持多种分隔符
            new_signals = re.split(r'[,;\|]', signals_str)
            new_signals = [s.strip().strip('"\'') for s in new_signals if s.strip()]

            if new_signals:
                self.active_signals = new_signals
                print(f"✓ Updated signal tokens: {self.active_signals}")

        # 也支持直接在prompt中查找<|xxx|>模式
        token_pattern = r'<\|([^|]+)\|>'
        found_tokens = re.findall(token_pattern, system_prompt)
        if found_tokens:
            formatted_tokens = [f"<|{token}|>" for token in found_tokens]
            self.active_signals.extend(formatted_tokens)
            self.active_signals = list(set(self.active_signals))  # 去重

    def detect_signal_in_text(self, text: str) -> Tuple[bool, Optional[str], int]:
        """
        检测文本中的信号令牌

        Returns:
            (has_signal, signal_token, position)
        """
        for signal in self.active_signals:
            if signal in text:
                position = text.find(signal)
                return True, signal, position

        return False, None, -1

    def should_activate_icot(self, generated_text: str) -> bool:
        """判断是否应该激活 ICoT"""
        has_signal, _, _ = self.detect_signal_in_text(generated_text)
        return has_signal


class ICoTSignalTriggeredQwen2VL:
    """基于信号令牌触发的 ICoT Qwen2-VL"""

    def __init__(
        self,
        model_path: str,
        enable_trim_enhancement: bool = True,
        signal_tokens: Optional[List[str]] = None,
        **model_kwargs
    ):
        self.model_path = model_path
        self.enable_trim_enhancement = enable_trim_enhancement

        # 初始化信号检测器
        self.signal_detector = SignalTokenDetector(signal_tokens)

        # 初始化模型组件
        self.model = None
        self.processor = None
        self.trim_selector = None
        self.device = None

        # 模型配置
        self.model_kwargs = {
            'torch_dtype': torch.bfloat16,
            'device_map': 'auto',
            'attn_implementation': 'eager',
            'trust_remote_code': False,
            **model_kwargs
        }

        # ICoT 状态
        self.icot_active = False
        self.current_system_prompt = ""

        self._initialize_model()

    def _initialize_model(self):
        """初始化模型"""
        try:
            print(f"Loading Qwen2-VL model from {self.model_path}...")

            # 加载模型和处理器
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path, **self.model_kwargs
            )
            self.processor = Qwen2VLProcessor.from_pretrained(self.model_path)
            self.device = next(self.model.parameters()).device

            # 初始化 TRIM 增强（如果启用）
            if self.enable_trim_enhancement:
                self.trim_selector = create_trim_combine_selector(device=self.device)

            # 应用 ICoT 修改
            self._apply_icot_modifications()

            print("✓ ICoT Signal-Triggered Qwen2-VL initialized")

        except Exception as e:
            raise RuntimeError(f"Failed to initialize model: {e}")

    def _apply_icot_modifications(self):
        """应用 ICoT 修改到模型"""
        # 保存原始方法
        self._original_forward = self.model.forward
        self._original_generate = self.model.generate

        # 添加 ICoT 状态到模型
        self.model.icot_state = {
            'active': False,
            'signal_detected': False,
            'current_signal': None,
            'attention_weights': None
        }

        # 包装 forward 方法
        def enhanced_forward(*args, **kwargs):
            return self._enhanced_forward(*args, **kwargs)

        # 包装 generate 方法
        def enhanced_generate(*args, **kwargs):
            return self._enhanced_generate(*args, **kwargs)

        self.model.forward = enhanced_forward
        self.model.generate = enhanced_generate

    def _enhanced_forward(self, *args, **kwargs):
        """增强的前向传播，支持信号令牌触发的 ICoT"""

        # 检查是否启用了 ICoT
        if self.model.icot_state.get('active', False):
            # 启用注意力输出以进行 ICoT 处理
            kwargs['output_attentions'] = True

        # 调用原始前向传播
        outputs = self._original_forward(*args, **kwargs)

        # 如果 ICoT 激活且有注意力权重，进行处理
        if (self.model.icot_state.get('active', False) and
            hasattr(outputs, 'attentions') and outputs.attentions is not None):

            # 处理注意力权重进行 token 选择
            self._process_icot_attention(outputs.attentions)

        return outputs

    def _enhanced_generate(self, *args, **kwargs):
        """增强的生成方法，动态检测信号令牌"""

        # 设置生成回调来检测信号令牌
        original_callback = kwargs.get('stopping_criteria', [])

        # 自定义停止条件检测信号令牌
        def signal_stopping_criteria(input_ids, scores):
            # 解码当前生成的文本
            if hasattr(self, 'processor'):
                try:
                    current_text = self.processor.tokenizer.decode(
                        input_ids[0], skip_special_tokens=False
                    )

                    # 检测信号令牌
                    has_signal, signal, _ = self.signal_detector.detect_signal_in_text(current_text)

                    if has_signal and not self.model.icot_state.get('active', False):
                        # 激活 ICoT
                        self.model.icot_state['active'] = True
                        self.model.icot_state['signal_detected'] = True
                        self.model.icot_state['current_signal'] = signal
                        print(f"🎯 ICoT activated by signal: {signal}")

                except Exception:
                    pass

            return False  # 不停止生成

        # 添加我们的停止条件
        stopping_criteria = kwargs.get('stopping_criteria', [])
        if not isinstance(stopping_criteria, list):
            stopping_criteria = []
        stopping_criteria.append(signal_stopping_criteria)
        kwargs['stopping_criteria'] = stopping_criteria

        # 调用原始生成
        return self._original_generate(*args, **kwargs)

    def _process_icot_attention(self, attention_weights):
        """处理 ICoT 注意力权重进行 token 选择"""
        if not attention_weights:
            return

        try:
            # 获取最后一层的注意力权重
            last_attention = attention_weights[-1]  # [batch, heads, seq_len, seq_len]

            # 平均所有注意力头
            avg_attention = last_attention.mean(dim=1)  # [batch, seq_len, seq_len]

            # 获取视觉 token 的注意力分数
            # 这里需要根据 Qwen2-VL 的具体架构调整
            vision_attention = self._extract_vision_attention(avg_attention)

            # 如果启用 TRIM 增强，结合 TRIM 选择
            if self.enable_trim_enhancement and self.trim_selector:
                self._apply_trim_enhanced_selection(vision_attention)

            # 存储注意力权重供后续使用
            self.model.icot_state['attention_weights'] = vision_attention

        except Exception as e:
            warnings.warn(f"ICoT attention processing failed: {e}")

    def _extract_vision_attention(self, attention_weights):
        """提取视觉 token 的注意力权重"""
        # 这里需要根据 Qwen2-VL 的具体实现来确定视觉token的位置
        # 暂时返回注意力权重，实际使用时需要根据模型架构调整
        return attention_weights

    def _apply_trim_enhanced_selection(self, vision_attention):
        """应用 TRIM 增强的 token 选择"""
        # 结合注意力权重和 TRIM 相似度进行 token 选择
        # 具体实现需要根据视觉特征的格式调整
        pass

    def set_system_prompt(self, system_prompt: str):
        """设置 system prompt 并更新信号令牌"""
        self.current_system_prompt = system_prompt
        self.signal_detector.update_signals_from_prompt(system_prompt)

    def reset_icot_state(self):
        """重置 ICoT 状态"""
        self.model.icot_state = {
            'active': False,
            'signal_detected': False,
            'current_signal': None,
            'attention_weights': None
        }

    def generate_with_signal_icot(
        self,
        inputs: Dict,
        system_prompt: Optional[str] = None,
        **generation_kwargs
    ):
        """使用信号令牌触发的 ICoT 生成"""

        # 更新 system prompt
        if system_prompt:
            self.set_system_prompt(system_prompt)

        # 重置状态
        self.reset_icot_state()

        try:
            # 处理输入
            if 'messages' in inputs:
                # 聊天格式
                messages = inputs['messages']
                if system_prompt and messages:
                    # 添加或更新 system message
                    if messages[0].get('role') == 'system':
                        messages[0]['content'] = system_prompt
                    else:
                        messages.insert(0, {'role': 'system', 'content': system_prompt})

                processed_inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt"
                )
            else:
                # 直接文本格式
                text = inputs.get('text', '')
                if system_prompt:
                    text = f"System: {system_prompt}\n\nUser: {text}"

                processed_inputs = self.processor(
                    text=text,
                    images=inputs.get('images'),
                    return_tensors="pt"
                )

            # 移动到设备
            processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}

            # 生成
            with torch.no_grad():
                outputs = self.model.generate(
                    **processed_inputs,
                    **generation_kwargs
                )

            # 解码输出
            decoded_outputs = self.processor.batch_decode(
                outputs, skip_special_tokens=True
            )

            return {
                'generated_text': decoded_outputs,
                'icot_activated': self.model.icot_state.get('signal_detected', False),
                'signal_used': self.model.icot_state.get('current_signal'),
                'active_signals': self.signal_detector.active_signals
            }

        finally:
            # 重置状态
            self.reset_icot_state()


# 便捷的工厂函数
def create_signal_triggered_icot_model(
    model_type: str,
    model_path: str,
    signal_tokens: Optional[List[str]] = None,
    **kwargs
) -> Union[ICoTSignalTriggeredQwen2VL]:
    """创建信号令牌触发的 ICoT 模型"""

    if model_type.lower() == 'qwen2vl':
        return ICoTSignalTriggeredQwen2VL(
            model_path, signal_tokens=signal_tokens, **kwargs
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")


__all__ = [
    'SignalTokenDetector',
    'ICoTSignalTriggeredQwen2VL',
    'create_signal_triggered_icot_model'
]