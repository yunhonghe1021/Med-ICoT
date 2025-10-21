#!/usr/bin/env python3
"""
Protected Processor Implementation
Secure wrapper for Qwen2-VL processor with input validation.
"""

import re
import hashlib
import warnings
from typing import Dict, List
from PIL import Image
import torch
import numpy as np

try:
    from transformers import Qwen2VLProcessor
except ImportError as e:
    raise ImportError(f"Required transformers library not available: {e}")


class ProcessorSecurityError(Exception):
    """Raised when processor security is compromised."""
    pass


class ProtectedProcessor:
    """Protected wrapper for Qwen2-VL processor with security measures."""

    def __init__(self, processor_path: str, config: Dict, **kwargs):
        self._processor_path = processor_path
        self._config = config
        self._max_pixels = kwargs.get('max_pixels', 12845056)
        self._min_pixels = kwargs.get('min_pixels', 3136)

        # Security settings
        self._max_image_size = 50 * 1024 * 1024  # 50MB per image
        self._max_text_length = 100000  # 100K characters
        self._allowed_image_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

        # Initialize processor
        self._initialize_processor(**kwargs)

    def _initialize_processor(self, **kwargs):
        """Initialize processor with security measures."""
        try:
            processor_kwargs = {
                'max_pixels': self._max_pixels,
                'min_pixels': self._min_pixels,
                **kwargs
            }

            self._processor = Qwen2VLProcessor.from_pretrained(
                self._processor_path,
                **processor_kwargs
            )

            # Add security methods
            self._add_security_methods()

        except Exception as e:
            raise RuntimeError(f"Failed to initialize protected processor: {e}")

    def _add_security_methods(self):
        """Add security methods to processor."""
        original_call = self._processor.__call__

        def secure_call(*args, **kwargs):
            # Validate inputs before processing
            self._validate_call_inputs(*args, **kwargs)
            return original_call(*args, **kwargs)

        self._processor.__call__ = secure_call

    def _validate_call_inputs(self, *args, **kwargs):
        """Validate inputs to processor call."""
        # Check text inputs
        text_inputs = kwargs.get('text', [])
        if args and isinstance(args[0], (list, str)):
            text_inputs = args[0]

        if text_inputs:
            self._validate_text_inputs(text_inputs)

        # Check image inputs
        image_inputs = kwargs.get('images', [])
        if len(args) > 1:
            image_inputs = args[1]

        if image_inputs:
            self._validate_image_inputs(image_inputs)

    def _validate_text_inputs(self, text_inputs):
        """Validate text inputs for security."""
        if isinstance(text_inputs, str):
            text_inputs = [text_inputs]

        for text in text_inputs:
            if not isinstance(text, str):
                continue

            # Length check
            if len(text) > self._max_text_length:
                raise ValueError(f"Text input exceeds maximum length: {len(text)}")

            # Content security check
            self._check_text_security(text)

    def _check_text_security(self, text: str):
        """Check text for security threats."""
        # Check for code injection
        dangerous_patterns = [
            r'__import__\s*\(',
            r'exec\s*\(',
            r'eval\s*\(',
            r'subprocess\.',
            r'os\.system',
            r'open\s*\(',
            r'file\s*\(',
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                raise ProcessorSecurityError(f"Dangerous pattern detected: {pattern}")

        # Check for excessive special characters (potential encoding attacks)
        special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text)
        if special_char_ratio > 0.3:
            warnings.warn("High ratio of special characters detected in text")

    def _validate_image_inputs(self, image_inputs):
        """Validate image inputs for security."""
        if not isinstance(image_inputs, list):
            image_inputs = [image_inputs]

        for i, image in enumerate(image_inputs):
            try:
                self._validate_single_image(image, i)
            except Exception as e:
                raise ValueError(f"Invalid image at index {i}: {e}")

    def _validate_single_image(self, image, index: int):
        """Validate a single image input."""
        if isinstance(image, str):
            # File path - validate path security
            self._validate_image_path(image)
            image = Image.open(image)

        elif isinstance(image, bytes):
            # Raw bytes - size check
            if len(image) > self._max_image_size:
                raise ValueError(f"Image {index} exceeds maximum size")

        elif isinstance(image, np.ndarray):
            # NumPy array - validate dimensions and size
            if image.size * image.itemsize > self._max_image_size:
                raise ValueError(f"Image array {index} exceeds maximum size")

        elif isinstance(image, torch.Tensor):
            # PyTorch tensor - validate
            if image.numel() * image.element_size() > self._max_image_size:
                raise ValueError(f"Image tensor {index} exceeds maximum size")

        elif isinstance(image, Image.Image):
            # PIL Image - validate
            self._validate_pil_image(image, index)

        else:
            raise ValueError(f"Unsupported image type at index {index}: {type(image)}")

    def _validate_image_path(self, path: str):
        """Validate image file path for security."""
        # Check for path traversal
        if '..' in path or path.startswith('/'):
            if not path.startswith('/tmp/') and not path.startswith('/data/'):
                raise ValueError("Unsafe file path detected")

        # Check file extension
        import os
        _, ext = os.path.splitext(path.lower())
        if ext not in self._allowed_image_formats:
            raise ValueError(f"Unsupported image format: {ext}")

        # Check if file exists and is readable
        if not os.path.isfile(path):
            raise ValueError(f"Image file not found: {path}")

        # Check file size
        if os.path.getsize(path) > self._max_image_size:
            raise ValueError(f"Image file too large: {path}")

    def _validate_pil_image(self, image: Image.Image, index: int):
        """Validate PIL Image object."""
        # Check image size
        width, height = image.size
        if width * height > 4096 * 4096:  # 16MP max
            raise ValueError(f"Image {index} resolution too high: {width}x{height}")

        # Check mode
        if image.mode not in ['RGB', 'RGBA', 'L', 'P']:
            warnings.warn(f"Unusual image mode for image {index}: {image.mode}")

        # Estimate memory usage
        estimated_size = width * height * len(image.getbands()) * 4  # 4 bytes per channel
        if estimated_size > self._max_image_size:
            raise ValueError(f"Image {index} estimated memory usage too high")

    def process_icot_tokens(self, text: str) -> List[Dict]:
        """Process ICoT coordinate tokens securely."""
        if not isinstance(text, str):
            raise ValueError("Text input must be string")

        # Security check on text
        self._check_text_security(text)

        # Extract ICoT tokens
        pattern = r'<image(\d+)-(\d+)-(\d+)-(\d+)>'
        matches = re.findall(pattern, text)

        icot_regions = []
        for match in matches:
            try:
                start_h, end_h, start_w, end_w = map(int, match)

                # Validate coordinates
                if not self._validate_coordinates(start_h, end_h, start_w, end_w):
                    warnings.warn(f"Invalid ICoT coordinates: {match}")
                    continue

                icot_regions.append({
                    'start_h': start_h,
                    'end_h': end_h,
                    'start_w': start_w,
                    'end_w': end_w,
                    'area': (end_h - start_h) * (end_w - start_w)
                })

            except ValueError as e:
                warnings.warn(f"Failed to parse ICoT coordinates {match}: {e}")

        return icot_regions

    def _validate_coordinates(self, start_h: int, end_h: int, start_w: int, end_w: int) -> bool:
        """Validate ICoT coordinates."""
        # Check bounds
        if not (0 <= start_h < end_h <= 32):
            return False
        if not (0 <= start_w < end_w <= 32):
            return False

        # Check area (prevent huge regions)
        area = (end_h - start_h) * (end_w - start_w)
        if area > 256:  # Max 16x16 region
            return False

        return True

    def create_secure_messages(self, text: str, images: List, template_type: str = "chat"):
        """Create secure message format for Qwen2-VL."""
        # Validate inputs
        self._validate_text_inputs([text])
        if images:
            self._validate_image_inputs(images)

        # Process ICoT tokens
        icot_regions = self.process_icot_tokens(text)

        messages = []

        if template_type == "chat":
            content = []

            # Add images
            for image in images:
                if isinstance(image, str):
                    image = Image.open(image)
                content.append({"type": "image", "image": image})

            # Add text
            content.append({"type": "text", "text": text})

            messages.append({
                "role": "user",
                "content": content
            })

        else:
            raise ValueError(f"Unsupported template type: {template_type}")

        return messages, icot_regions

    def __call__(self, *args, **kwargs):
        """Secure call to processor."""
        return self._processor(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        """Secure chat template application."""
        return self._processor.apply_chat_template(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """Secure decode."""
        return self._processor.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        """Secure batch decode."""
        return self._processor.batch_decode(*args, **kwargs)

    def get_stats(self) -> Dict:
        """Get processor statistics."""
        return {
            'processor_path': self._processor_path.split('/')[-1],
            'max_pixels': self._max_pixels,
            'min_pixels': self._min_pixels,
            'max_image_size': self._max_image_size,
            'max_text_length': self._max_text_length,
            'allowed_formats': list(self._allowed_image_formats)
        }

    @classmethod
    def create_secure_instance(cls, processor_path: str, config: Dict, **kwargs):
        """Factory method to create secure processor instance."""
        if not isinstance(config, dict):
            raise ValueError("Config must be a dictionary")

        return cls(processor_path, config, **kwargs)


__all__ = ['ProtectedProcessor', 'ProcessorSecurityError']