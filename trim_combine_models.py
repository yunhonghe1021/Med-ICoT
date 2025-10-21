#!/usr/bin/env python3
"""
TRIM+ICoT Enhanced Qwen2-VL Implementation
Combines TRIM similarity-based selection with ICoT coordinate-based selection.
"""

import torch
import torch.nn as nn
import warnings
from typing import Dict, List, Tuple, Optional, Union
import re

try:
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    from transformers.utils import logging as hf_logging
except ImportError as e:
    raise ImportError(f"Required transformers library not available: {e}")

from trim_similarity import create_trim_combine_selector, TRIMCombineSelector


class TRIMCombineQwen2VL:
    """Enhanced Qwen2-VL with TRIM+ICoT combined token selection."""

    def __init__(
        self,
        model_path: str,
        clip_model_name: str = "openai/clip-vit-large-patch14-336",
        enable_trim_combine: bool = True,
        icot_ratio: float = 0.3,
        trim_ratio: float = 0.4,
        aggregate_ratio: float = 0.3,
        **model_kwargs
    ):
        self.model_path = model_path
        self.clip_model_name = clip_model_name
        self.enable_trim_combine = enable_trim_combine
        self.icot_ratio = icot_ratio
        self.trim_ratio = trim_ratio
        self.aggregate_ratio = aggregate_ratio

        # Initialize model and processor
        self.model = None
        self.processor = None
        self.trim_selector = None
        self.device = None

        # Model configuration
        self.model_kwargs = {
            'torch_dtype': torch.bfloat16,
            'device_map': 'auto',
            'attn_implementation': 'eager',  # Required for attention modifications
            'trust_remote_code': False,
            **model_kwargs
        }

        self._initialize_components()

    def _initialize_components(self):
        """Initialize model, processor, and TRIM selector."""
        try:
            # Initialize model
            print(f"Loading Qwen2-VL model from {self.model_path}...")
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_path,
                **self.model_kwargs
            )

            # Initialize processor
            self.processor = Qwen2VLProcessor.from_pretrained(self.model_path)

            # Get device
            self.device = next(self.model.parameters()).device

            # Initialize TRIM selector if enabled
            if self.enable_trim_combine:
                print("Initializing TRIM+ICoT combined selector...")
                self.trim_selector = create_trim_combine_selector(
                    self.clip_model_name,
                    device=self.device
                )

            # Apply ICoT modifications
            self._apply_icot_modifications()

            print("✓ TRIM+ICoT enhanced Qwen2-VL initialized successfully")

        except Exception as e:
            raise RuntimeError(f"Failed to initialize TRIM+ICoT Qwen2-VL: {e}")

    def _apply_icot_modifications(self):
        """Apply ICoT modifications to the model."""
        # Store original forward method
        self._original_forward = self.model.forward

        # Add ICoT state
        self.model.icot_active = False
        self.model.icot_context = None
        self.model.trim_combine_active = self.enable_trim_combine

        # Wrap forward method
        def enhanced_forward(*args, **kwargs):
            return self._enhanced_forward(*args, **kwargs)

        self.model.forward = enhanced_forward

    def _enhanced_forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """Enhanced forward with TRIM+ICoT processing."""

        # Apply TRIM+ICoT processing if enabled and pixel values present
        if (self.enable_trim_combine and
            pixel_values is not None and
            hasattr(self.model, 'icot_context') and
            self.model.icot_context is not None):

            # Process vision inputs with TRIM+ICoT
            processed_pixel_values, selection_info = self._process_vision_with_trim_combine(
                pixel_values, self.model.icot_context
            )

            # Use processed pixel values
            pixel_values = processed_pixel_values

            # Store selection info for debugging
            if not hasattr(self.model, '_last_selection_info'):
                self.model._last_selection_info = []
            self.model._last_selection_info.append(selection_info)

        # Call original forward
        return self._original_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            **kwargs
        )

    def _process_vision_with_trim_combine(
        self,
        pixel_values: torch.Tensor,
        text_context: str
    ) -> Tuple[torch.Tensor, Dict]:
        """Process vision inputs with TRIM+ICoT selection."""

        if not self.trim_selector:
            warnings.warn("TRIM selector not initialized, using original pixel values")
            return pixel_values, {'strategy': 'none'}

        try:
            # Extract vision features using the model's vision tower
            with torch.no_grad():
                # Get vision embeddings from the model
                vision_outputs = self.model.visual.forward(pixel_values)
                vision_features = vision_outputs.last_hidden_state  # [batch_size, num_patches, hidden_size]

            # Apply TRIM+ICoT selection
            selected_features, selection_info = self.trim_selector.select_tokens_trim_combine(
                vision_features,
                text_context,
                icot_ratio=self.icot_ratio,
                trim_ratio=self.trim_ratio,
                aggregate_ratio=self.aggregate_ratio
            )

            # Convert back to pixel value format (this is model-specific)
            # For now, we'll return the processed features
            # In a real implementation, you'd need to map back to the model's expected format

            return selected_features, selection_info

        except Exception as e:
            warnings.warn(f"TRIM+ICoT processing failed: {e}, using original pixel values")
            return pixel_values, {'strategy': 'fallback', 'error': str(e)}

    def set_icot_context(self, text: str):
        """Set the ICoT context for processing."""
        self.model.icot_context = text

        # Check if ICoT tokens are present
        icot_pattern = r'<image\d+-\d+-\d+-\d+>'
        has_icot = bool(re.search(icot_pattern, text))
        self.model.icot_active = has_icot

    def reset_icot_state(self):
        """Reset ICoT state."""
        self.model.icot_active = False
        self.model.icot_context = None
        if hasattr(self.model, '_last_selection_info'):
            del self.model._last_selection_info

    def generate_with_trim_icot(
        self,
        inputs: Dict,
        generation_config: Optional[Dict] = None,
        **kwargs
    ):
        """Generate with TRIM+ICoT processing."""

        # Extract text for context
        if 'text' in inputs:
            text_input = inputs['text']
            if isinstance(text_input, list):
                text_input = text_input[0] if text_input else ""
        else:
            text_input = ""

        # Set ICoT context
        self.set_icot_context(text_input)

        try:
            # Process inputs
            processed_inputs = self.processor(
                text=inputs.get('text', ''),
                images=inputs.get('images', None),
                return_tensors="pt"
            )

            # Move to device
            processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **processed_inputs,
                    **(generation_config or {}),
                    **kwargs
                )

            # Decode outputs
            decoded_outputs = self.processor.batch_decode(
                outputs,
                skip_special_tokens=True
            )

            return {
                'generated_text': decoded_outputs,
                'selection_info': getattr(self.model, '_last_selection_info', [])
            }

        finally:
            # Reset state
            self.reset_icot_state()

    def get_selection_stats(self) -> Dict:
        """Get statistics about token selection."""
        if not hasattr(self.model, '_last_selection_info'):
            return {'no_data': True}

        stats = {
            'total_generations': len(self.model._last_selection_info),
            'selection_strategies': [],
            'average_tokens': {}
        }

        for info in self.model._last_selection_info:
            stats['selection_strategies'].append(info.get('selection_strategy', 'unknown'))

            if 'final_tokens' in info:
                strategy = info.get('selection_strategy', 'unknown')
                if strategy not in stats['average_tokens']:
                    stats['average_tokens'][strategy] = []
                stats['average_tokens'][strategy].append(info['final_tokens'])

        # Compute averages
        for strategy, token_counts in stats['average_tokens'].items():
            stats['average_tokens'][strategy] = sum(token_counts) / len(token_counts)

        return stats


class TRIMCombineChameleon:
    """Enhanced Chameleon with TRIM+ICoT combined token selection."""

    def __init__(
        self,
        model_path: str,
        clip_model_name: str = "openai/clip-vit-large-patch14-336",
        enable_trim_combine: bool = True,
        icot_ratio: float = 0.3,
        trim_ratio: float = 0.4,
        aggregate_ratio: float = 0.3,
        **model_kwargs
    ):
        self.model_path = model_path
        self.clip_model_name = clip_model_name
        self.enable_trim_combine = enable_trim_combine
        self.icot_ratio = icot_ratio
        self.trim_ratio = trim_ratio
        self.aggregate_ratio = aggregate_ratio

        # Initialize components
        self.model = None
        self.processor = None
        self.trim_selector = None
        self.device = None

        # Model configuration
        self.model_kwargs = {
            'torch_dtype': torch.bfloat16,
            'device_map': 'auto',
            'trust_remote_code': False,
            **model_kwargs
        }

        self._initialize_components()

    def _initialize_components(self):
        """Initialize model, processor, and TRIM selector."""
        try:
            # Import Chameleon components
            from transformers import ChameleonForConditionalGeneration
            from processing_chameleon import ChameleonProcessor

            # Initialize model
            print(f"Loading Chameleon model from {self.model_path}...")
            self.model = ChameleonForConditionalGeneration.from_pretrained(
                self.model_path,
                **self.model_kwargs
            )

            # Initialize processor
            self.processor = ChameleonProcessor.from_pretrained(self.model_path)

            # Get device
            self.device = next(self.model.parameters()).device

            # Initialize TRIM selector if enabled
            if self.enable_trim_combine:
                print("Initializing TRIM+ICoT combined selector...")
                self.trim_selector = create_trim_combine_selector(
                    self.clip_model_name,
                    device=self.device
                )

            # Apply ICoT modifications
            self._apply_icot_modifications()

            print("✓ TRIM+ICoT enhanced Chameleon initialized successfully")

        except Exception as e:
            raise RuntimeError(f"Failed to initialize TRIM+ICoT Chameleon: {e}")

    def _apply_icot_modifications(self):
        """Apply ICoT modifications to the Chameleon model."""
        # Store original forward method
        self._original_forward = self.model.forward

        # Add ICoT state
        self.model.icot_active = False
        self.model.icot_context = None
        self.model.trim_combine_active = self.enable_trim_combine

        # Wrap forward method (similar to Qwen2-VL but for Chameleon)
        def enhanced_forward(*args, **kwargs):
            return self._enhanced_forward(*args, **kwargs)

        self.model.forward = enhanced_forward

    def _enhanced_forward(self, *args, **kwargs):
        """Enhanced forward with TRIM+ICoT processing for Chameleon."""

        # Apply TRIM+ICoT processing if enabled
        if (self.enable_trim_combine and
            hasattr(self.model, 'icot_context') and
            self.model.icot_context is not None):

            # Process inputs with TRIM+ICoT (Chameleon-specific)
            # This would need to be adapted based on Chameleon's specific architecture
            pass

        # Call original forward
        return self._original_forward(*args, **kwargs)

    def set_icot_context(self, text: str):
        """Set the ICoT context for processing."""
        self.model.icot_context = text

        # Check if ICoT tokens are present
        icot_pattern = r'<image\d+-\d+-\d+-\d+>'
        has_icot = bool(re.search(icot_pattern, text))
        self.model.icot_active = has_icot

    def reset_icot_state(self):
        """Reset ICoT state."""
        self.model.icot_active = False
        self.model.icot_context = None

    def generate_with_trim_icot(self, inputs: Dict, **kwargs):
        """Generate with TRIM+ICoT processing for Chameleon."""

        # Extract text for context
        text_input = inputs.get('text', '')
        if isinstance(text_input, list):
            text_input = text_input[0] if text_input else ""

        # Set ICoT context
        self.set_icot_context(text_input)

        try:
            # Process inputs (Chameleon-specific)
            processed_inputs = self.processor(
                text=text_input,
                images=inputs.get('images', None),
                return_tensors="pt"
            )

            # Move to device
            processed_inputs = {k: v.to(self.device) for k, v in processed_inputs.items()}

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(**processed_inputs, **kwargs)

            # Decode outputs
            decoded_outputs = self.processor.decode(outputs[0], skip_special_tokens=True)

            return {
                'generated_text': decoded_outputs,
                'model_type': 'chameleon'
            }

        finally:
            # Reset state
            self.reset_icot_state()


def create_trim_combine_model(
    model_type: str,
    model_path: str,
    clip_model_name: str = "openai/clip-vit-large-patch14-336",
    **kwargs
) -> Union[TRIMCombineQwen2VL, TRIMCombineChameleon]:
    """
    Factory function to create TRIM+ICoT enhanced models.

    Args:
        model_type: 'qwen2vl' or 'chameleon'
        model_path: Path to the model
        clip_model_name: CLIP model for similarity computation
        **kwargs: Additional model arguments

    Returns:
        Enhanced model instance
    """
    if model_type.lower() == 'qwen2vl':
        return TRIMCombineQwen2VL(model_path, clip_model_name, **kwargs)
    elif model_type.lower() == 'chameleon':
        return TRIMCombineChameleon(model_path, clip_model_name, **kwargs)
    else:
        raise ValueError(f"Unsupported model type: {model_type}. Use 'qwen2vl' or 'chameleon'")


__all__ = [
    'TRIMCombineQwen2VL',
    'TRIMCombineChameleon',
    'create_trim_combine_model'
]