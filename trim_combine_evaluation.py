#!/usr/bin/env python3
"""
TRIM+ICoT Evaluation Script
Comprehensive evaluation framework for TRIM+ICoT enhanced models.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import torch
import numpy as np
from dataclasses import dataclass

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from trim_combine_models import create_trim_combine_model
from eval_scripts import judge_answer, ALPHA_MAP


@dataclass
class EvaluationConfig:
    """Configuration for TRIM+ICoT evaluation."""
    model_type: str = 'qwen2vl'  # 'qwen2vl' or 'chameleon'
    model_path: str = 'Qwen/Qwen2-VL-7B-Instruct'
    enable_trim_combine: bool = True
    icot_ratio: float = 0.3
    trim_ratio: float = 0.4
    aggregate_ratio: float = 0.3
    max_new_tokens: int = 150
    temperature: float = 0.7
    do_sample: bool = True


class TRIMCombineEvaluator:
    """Evaluator for TRIM+ICoT enhanced models."""

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.model = None
        self.results = []
        self.metrics = {}

    def initialize_model(self):
        """Initialize the TRIM+ICoT enhanced model."""
        print(f"Initializing {self.config.model_type} with TRIM+ICoT...")

        try:
            self.model = create_trim_combine_model(
                model_type=self.config.model_type,
                model_path=self.config.model_path,
                enable_trim_combine=self.config.enable_trim_combine,
                icot_ratio=self.config.icot_ratio,
                trim_ratio=self.config.trim_ratio,
                aggregate_ratio=self.config.aggregate_ratio
            )
            print("✓ Model initialized successfully")
            return True

        except Exception as e:
            print(f"✗ Failed to initialize model: {e}")
            return False

    def evaluate_single_sample(
        self,
        question: str,
        image_path: Optional[str] = None,
        choices: Optional[List[str]] = None,
        correct_answer: Optional[str] = None,
        icot_mode: bool = False
    ) -> Dict[str, Any]:
        """Evaluate a single sample."""

        if not self.model:
            raise RuntimeError("Model not initialized")

        # Prepare input text
        if icot_mode and choices:
            # Generate ICoT tokens for multiple choice
            icot_text = self._generate_icot_prompt(question, choices)
        else:
            icot_text = question

        # Prepare inputs
        inputs = {
            'text': icot_text,
            'images': [image_path] if image_path else None
        }

        # Generate response
        start_time = time.time()
        try:
            result = self.model.generate_with_trim_icot(
                inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample
            )

            generated_text = result['generated_text'][0] if isinstance(result['generated_text'], list) else result['generated_text']
            selection_info = result.get('selection_info', [])

        except Exception as e:
            generated_text = f"Error: {e}"
            selection_info = []

        generation_time = time.time() - start_time

        # Evaluate answer if choices provided
        is_correct = False
        predicted_answer = None
        if choices and correct_answer:
            is_correct = judge_answer(generated_text, choices, correct_answer)
            # Extract predicted answer
            for i, choice in enumerate(choices):
                if ALPHA_MAP[i] in generated_text:
                    predicted_answer = ALPHA_MAP[i]
                    break

        # Compile result
        evaluation_result = {
            'question': question,
            'icot_mode': icot_mode,
            'generated_text': generated_text,
            'predicted_answer': predicted_answer,
            'correct_answer': correct_answer,
            'is_correct': is_correct,
            'generation_time': generation_time,
            'selection_info': selection_info,
            'choices': choices
        }

        return evaluation_result

    def _generate_icot_prompt(self, question: str, choices: List[str]) -> str:
        """Generate ICoT prompt with coordinate tokens."""
        # Create a prompt that includes coordinate tokens for analysis
        icot_prompt = f"""Analyze this image step by step to answer the question: {question}

<image0-16-0-16>Looking at the upper left quadrant, I can observe key elements and details.
<image16-32-0-16>Examining the upper right section reveals additional important information.
<image0-16-16-32>The lower left area shows complementary visual cues.
<image16-32-16-32>Finally, the lower right region provides context for the overall scene.

Based on my systematic analysis of these regions, I can determine the answer.

Choices:
"""
        for i, choice in enumerate(choices):
            icot_prompt += f"{ALPHA_MAP[i]}) {choice}\n"

        icot_prompt += "\nAnswer: ("

        return icot_prompt

    def evaluate_dataset(
        self,
        dataset: List[Dict[str, Any]],
        enable_icot_comparison: bool = True
    ) -> Dict[str, Any]:
        """Evaluate a complete dataset."""

        print(f"Evaluating dataset with {len(dataset)} samples...")

        results = []
        for i, sample in enumerate(dataset):
            print(f"Processing sample {i+1}/{len(dataset)}")

            # Extract sample information
            question = sample.get('question', '')
            image_path = sample.get('image_path', None)
            choices = sample.get('choices', [])
            correct_answer = sample.get('answer', '')

            # Evaluate without ICoT
            result_normal = self.evaluate_single_sample(
                question, image_path, choices, correct_answer, icot_mode=False
            )
            result_normal['mode'] = 'normal'

            results.append(result_normal)

            # Evaluate with ICoT if enabled
            if enable_icot_comparison and choices:
                result_icot = self.evaluate_single_sample(
                    question, image_path, choices, correct_answer, icot_mode=True
                )
                result_icot['mode'] = 'icot'
                results.append(result_icot)

        # Compute metrics
        metrics = self._compute_metrics(results)

        return {
            'results': results,
            'metrics': metrics,
            'config': self.config.__dict__
        }

    def _compute_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute evaluation metrics."""
        metrics = {
            'total_samples': len(results),
            'normal_mode': {'count': 0, 'correct': 0, 'accuracy': 0.0, 'avg_time': 0.0},
            'icot_mode': {'count': 0, 'correct': 0, 'accuracy': 0.0, 'avg_time': 0.0},
            'overall': {'correct': 0, 'accuracy': 0.0, 'avg_time': 0.0},
            'token_selection_stats': {}
        }

        normal_times = []
        icot_times = []
        all_times = []

        for result in results:
            mode = result.get('mode', 'unknown')
            is_correct = result.get('is_correct', False)
            gen_time = result.get('generation_time', 0.0)

            all_times.append(gen_time)

            if mode == 'normal':
                metrics['normal_mode']['count'] += 1
                if is_correct:
                    metrics['normal_mode']['correct'] += 1
                normal_times.append(gen_time)

            elif mode == 'icot':
                metrics['icot_mode']['count'] += 1
                if is_correct:
                    metrics['icot_mode']['correct'] += 1
                icot_times.append(gen_time)

            if is_correct:
                metrics['overall']['correct'] += 1

        # Compute accuracies
        if metrics['normal_mode']['count'] > 0:
            metrics['normal_mode']['accuracy'] = metrics['normal_mode']['correct'] / metrics['normal_mode']['count']
            metrics['normal_mode']['avg_time'] = np.mean(normal_times)

        if metrics['icot_mode']['count'] > 0:
            metrics['icot_mode']['accuracy'] = metrics['icot_mode']['correct'] / metrics['icot_mode']['count']
            metrics['icot_mode']['avg_time'] = np.mean(icot_times)

        if len(results) > 0:
            metrics['overall']['accuracy'] = metrics['overall']['correct'] / len(results)
            metrics['overall']['avg_time'] = np.mean(all_times)

        # Token selection statistics
        selection_infos = [r.get('selection_info', []) for r in results if r.get('selection_info')]
        if selection_infos:
            flat_selections = [info for sublist in selection_infos for info in sublist]
            if flat_selections:
                strategies = [info.get('selection_strategy', 'unknown') for info in flat_selections]
                final_tokens = [info.get('final_tokens', 0) for info in flat_selections if 'final_tokens' in info]

                metrics['token_selection_stats'] = {
                    'strategies_used': list(set(strategies)),
                    'avg_final_tokens': np.mean(final_tokens) if final_tokens else 0,
                    'token_reduction_ratio': (np.mean(final_tokens) / 1024) if final_tokens else 0  # Assuming 1024 original tokens
                }

        return metrics

    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save evaluation results to file."""
        try:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"✓ Results saved to {output_path}")
        except Exception as e:
            print(f"✗ Failed to save results: {e}")

    def print_summary(self, metrics: Dict[str, Any]):
        """Print evaluation summary."""
        print("\n" + "=" * 60)
        print("📊 TRIM+ICoT Evaluation Summary")
        print("=" * 60)

        print(f"Total Samples: {metrics['total_samples']}")

        if metrics['normal_mode']['count'] > 0:
            print(f"\n🔹 Normal Mode:")
            print(f"  Samples: {metrics['normal_mode']['count']}")
            print(f"  Accuracy: {metrics['normal_mode']['accuracy']:.2%}")
            print(f"  Avg Time: {metrics['normal_mode']['avg_time']:.2f}s")

        if metrics['icot_mode']['count'] > 0:
            print(f"\n🔸 ICoT Mode:")
            print(f"  Samples: {metrics['icot_mode']['count']}")
            print(f"  Accuracy: {metrics['icot_mode']['accuracy']:.2%}")
            print(f"  Avg Time: {metrics['icot_mode']['avg_time']:.2f}s")

        print(f"\n📈 Overall:")
        print(f"  Accuracy: {metrics['overall']['accuracy']:.2%}")
        print(f"  Avg Time: {metrics['overall']['avg_time']:.2f}s")

        if metrics.get('token_selection_stats'):
            stats = metrics['token_selection_stats']
            print(f"\n🎯 Token Selection:")
            print(f"  Strategies: {', '.join(stats.get('strategies_used', []))}")
            print(f"  Avg Tokens: {stats.get('avg_final_tokens', 0):.1f}")
            print(f"  Reduction: {stats.get('token_reduction_ratio', 0):.2%}")


def create_sample_dataset() -> List[Dict[str, Any]]:
    """Create a sample dataset for testing."""
    return [
        {
            'question': 'What is the main object in this image?',
            'choices': ['Chair', 'Table', 'Computer', 'Book'],
            'answer': 'A',
            'image_path': None  # Would be actual image path
        },
        {
            'question': 'What color is predominant in this scene?',
            'choices': ['Red', 'Blue', 'Green', 'Yellow'],
            'answer': 'B',
            'image_path': None
        },
        {
            'question': 'How many people are visible?',
            'choices': ['One', 'Two', 'Three', 'Four'],
            'answer': 'C',
            'image_path': None
        }
    ]


def main():
    """Main evaluation function."""
    print("🧪 TRIM+ICoT Evaluation Framework")
    print("=" * 50)

    # Configuration
    config = EvaluationConfig(
        model_type='qwen2vl',
        model_path='Qwen/Qwen2-VL-7B-Instruct',
        enable_trim_combine=True
    )

    # Create evaluator
    evaluator = TRIMCombineEvaluator(config)

    # Initialize model
    if not evaluator.initialize_model():
        print("Failed to initialize model. Exiting.")
        return False

    # Create sample dataset
    dataset = create_sample_dataset()

    # Run evaluation
    print("Starting evaluation...")
    results = evaluator.evaluate_dataset(dataset, enable_icot_comparison=True)

    # Print summary
    evaluator.print_summary(results['metrics'])

    # Save results
    output_path = 'trim_combine_evaluation_results.json'
    evaluator.save_results(results, output_path)

    print(f"\n✅ Evaluation completed successfully!")
    print(f"Results saved to: {output_path}")

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)