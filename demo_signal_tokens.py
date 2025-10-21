#!/usr/bin/env python3
"""
ICoT Signal Token 使用示例
展示如何通过 system prompt 控制 ICoT 激活
"""

import sys
from pathlib import Path
import warnings

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

from icot_signal_trigger import create_signal_triggered_icot_model

def demo_system_prompt_control():
    """演示通过 system prompt 控制 ICoT"""
    print("🎯 ICoT Signal Token 控制演示")
    print("=" * 50)

    # 示例 system prompts
    system_prompts = {
        "默认信号": """
你是一个视觉分析助手。当需要进行详细的视觉推理时，
请输出 <|icot_start|> 来激活交错模态推理模式。
""",

        "自定义信号": """
你是一个视觉分析助手。
signal_tokens: ["<|think|>", "<|analyze|>", "<|reasoning|>"]
当需要深入分析时，使用这些信号令牌。
""",

        "多个信号": """
视觉问答助手配置：
- 简单回答：直接回复
- 复杂分析：使用 <|deep_analysis|>
- 逐步推理：使用 <|step_by_step|>
- 对比分析：使用 <|compare|>
""",

        "JSON配置": """
{
  "role": "视觉助手",
  "signal_tokens": ["<|cot|>", "<|think|>"],
  "behavior": "检测到信号令牌时激活ICoT模式"
}
"""
    }

    # 测试输入
    test_inputs = [
        {
            "description": "正常回答（不触发ICoT）",
            "input": {
                "text": "这张图片显示了什么？",
                "images": None
            }
        },
        {
            "description": "触发ICoT分析",
            "input": {
                "text": "请分析这张图片。<|icot_start|> 让我仔细观察各个细节...",
                "images": None
            }
        },
        {
            "description": "使用自定义信号",
            "input": {
                "text": "这个场景很复杂，<|think|> 我需要系统性地分析...",
                "images": None
            }
        },
        {
            "description": "多步推理",
            "input": {
                "text": "比较这两个物体的差异。<|step_by_step|> 首先观察形状...",
                "images": None
            }
        }
    ]

    try:
        # 创建模型（这里会因为没有实际模型而失败，但可以看到配置）
        print("尝试创建模型（演示配置）...")

        model = create_signal_triggered_icot_model(
            model_type='qwen2vl',
            model_path='Qwen/Qwen2-VL-7B-Instruct',
            signal_tokens=["<|icot_start|>", "<|think|>"]
        )

    except Exception as e:
        print(f"模型创建失败（预期）: {e}")
        print("展示配置逻辑...")

    # 演示信号检测逻辑
    from icot_signal_trigger import SignalTokenDetector

    print("\n📡 信号令牌检测演示")
    print("-" * 30)

    for prompt_name, system_prompt in system_prompts.items():
        print(f"\n🔧 {prompt_name}:")
        print(f"System Prompt: {system_prompt[:100]}...")

        # 创建检测器并更新信号
        detector = SignalTokenDetector()
        detector.update_signals_from_prompt(system_prompt)

        print(f"激活的信号令牌: {detector.active_signals}")

        # 测试检测
        for test in test_inputs:
            text = test["input"]["text"]
            has_signal, signal, pos = detector.detect_signal_in_text(text)

            if has_signal:
                print(f"  ✓ 检测到信号 '{signal}' 在位置 {pos}: {test['description']}")
            else:
                print(f"  - 无信号: {test['description']}")

    return True


def demo_generation_with_signals():
    """演示带信号令牌的生成过程"""
    print("\n🚀 带信号令牌的生成演示")
    print("=" * 50)

    # 模拟生成过程
    generation_scenarios = [
        {
            "system_prompt": """
你是视觉分析专家。
当需要详细分析时，使用 <|analyze|> 激活深度推理模式。
""",
            "user_input": "描述这张厨房图片的细节",
            "simulated_generation": [
                "这张图片显示了一个现代厨房",
                "有不锈钢设备和",
                "<|analyze|>",  # 信号令牌出现
                "让我系统性地分析各个区域：",
                "左侧区域显示了商用烤箱...",
                "右侧可以看到储物柜...",
                "整体布局体现了专业厨房的特点"
            ]
        },
        {
            "system_prompt": """
signal_tokens: ["<|think|>", "<|reasoning|>"]
检测到信号时进入推理模式。
""",
            "user_input": "这两个物体有什么区别？",
            "simulated_generation": [
                "我看到两个不同的物体",
                "<|think|>",  # 信号令牌出现
                "让我仔细比较它们的特征：",
                "形状方面...",
                "颜色方面...",
                "功能方面..."
            ]
        }
    ]

    for i, scenario in enumerate(generation_scenarios, 1):
        print(f"\n场景 {i}:")
        print(f"System Prompt: {scenario['system_prompt'][:50]}...")
        print(f"用户输入: {scenario['user_input']}")
        print("生成过程:")

        # 模拟信号检测
        detector = SignalTokenDetector()
        detector.update_signals_from_prompt(scenario['system_prompt'])

        icot_activated = False
        for step, text_chunk in enumerate(scenario['simulated_generation']):
            print(f"  步骤 {step+1}: {text_chunk}")

            # 检测信号令牌
            has_signal, signal, _ = detector.detect_signal_in_text(text_chunk)
            if has_signal and not icot_activated:
                print(f"    🎯 检测到信号令牌 '{signal}' - ICoT 激活！")
                icot_activated = True
                print("    📊 开始注意力驱动的视觉token选择...")

    return True


def demo_configuration_formats():
    """演示不同的配置格式"""
    print("\n⚙️ 配置格式演示")
    print("=" * 50)

    configs = [
        ("直接列表", 'signal_tokens: ["<|think|>", "<|analyze|>"]'),
        ("括号格式", 'signal_tokens=["<|cot|>", "<|reasoning|>"]'),
        ("文本中嵌入", '使用 <|think|> 和 <|analyze|> 进行分析'),
        ("JSON格式", '{"signal_tokens": ["<|step1|>", "<|step2|>"]}'),
        ("冒号分隔", 'signals: <|a|>,<|b|>,<|c|>'),
        ("分号分隔", 'tokens: <|x|>;<|y|>;<|z|>')
    ]

    from icot_signal_trigger import SignalTokenDetector

    for format_name, config_text in configs:
        print(f"\n📝 {format_name}:")
        print(f"配置: {config_text}")

        detector = SignalTokenDetector()
        original_signals = detector.active_signals.copy()

        detector.update_signals_from_prompt(config_text)

        if detector.active_signals != original_signals:
            print(f"✓ 解析成功: {detector.active_signals}")
        else:
            print("- 未检测到新信号令牌")

    return True


def main():
    """主演示函数"""
    print("🎯 ICoT Signal Token 系统演示")
    print("=" * 60)

    demos = [
        ("System Prompt 控制", demo_system_prompt_control),
        ("生成过程演示", demo_generation_with_signals),
        ("配置格式", demo_configuration_formats)
    ]

    results = {}
    for demo_name, demo_func in demos:
        try:
            print(f"\n{'='*20} {demo_name} {'='*20}")
            results[demo_name] = demo_func()
        except Exception as e:
            print(f"❌ {demo_name} 失败: {e}")
            results[demo_name] = False

    # 总结
    print("\n" + "="*60)
    print("📊 演示总结")
    print("="*60)

    for demo_name, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"{demo_name:20s}: {status}")

    print(f"\n💡 核心特性:")
    print("- ✅ System prompt 配置信号令牌")
    print("- ✅ 动态检测生成中的信号")
    print("- ✅ 灵活的配置格式支持")
    print("- ✅ 注意力驱动的token选择")

    return all(results.values())


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    success = main()
    sys.exit(0 if success else 1)