#!/usr/bin/env python3
"""
Protected Qwen2-VL Model Implementation
Advanced security wrapper for ICoT-enabled Qwen2-VL model.
"""

import hashlib
import warnings
import functools
from typing import Dict
import torch
import threading
import time

# Secure imports with error handling
try:
    from transformers import Qwen2VLForConditionalGeneration
    from transformers.utils import logging as hf_logging
except ImportError as e:
    raise ImportError(f"Required transformers library not available: {e}")

# Import signal trigger system
try:
    from ..icot_signal_trigger import SignalTokenDetector
except ImportError:
    # Fallback for direct imports
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from icot_signal_trigger import SignalTokenDetector


class ModelIntegrityError(Exception):
    """Raised when model integrity is compromised."""
    pass


class SecureModelProxy:
    """Secure proxy for model operations with monitoring."""

    def __init__(self, model, session_id: str):
        self._model = model
        self._session_id = session_id
        self._call_count = 0
        self._last_call = time.time()
        self._lock = threading.Lock()

        # Initialize signal token detector for ICoT
        self._signal_detector = SignalTokenDetector()
        self._current_system_prompt = ""

        # Hook into model methods
        self._wrap_model_methods()

    def _wrap_model_methods(self):
        """Wrap critical model methods with security."""
        critical_methods = ['forward', 'generate', '__call__']

        for method_name in critical_methods:
            if hasattr(self._model, method_name):
                original_method = getattr(self._model, method_name)
                wrapped_method = self._create_secure_wrapper(original_method, method_name)
                setattr(self._model, method_name, wrapped_method)

    def _create_secure_wrapper(self, original_method, method_name: str):
        """Create a secure wrapper for a model method."""
        @functools.wraps(original_method)
        def secure_wrapper(*args, **kwargs):
            with self._lock:
                self._call_count += 1
                current_time = time.time()

                # Rate limiting
                if current_time - self._last_call < 0.01:  # 10ms minimum
                    time.sleep(0.01)

                self._last_call = current_time

            # Input validation
            self._validate_inputs(args, kwargs, method_name)

            try:
                # Call original method
                result = original_method(*args, **kwargs)

                # Output validation
                self._validate_outputs(result, method_name)

                return result

            except Exception as e:
                self._log_error(f"Method {method_name} failed: {e}")
                raise

        return secure_wrapper

    def _validate_inputs(self, args, kwargs, method_name: str):
        """Validate inputs to prevent malicious usage."""
        # Check for suspicious patterns in text inputs
        for arg in args:
            if isinstance(arg, str):
                self._check_text_safety(arg)

        for value in kwargs.values():
            if isinstance(value, str):
                self._check_text_safety(value)

        # Method-specific validations
        if method_name == 'generate':
            self._validate_generation_params(kwargs)

    def _check_text_safety(self, text: str):
        """Check text for potentially unsafe content."""
        # Check for code injection patterns
        dangerous_patterns = [
            'import ', 'exec(', 'eval(', '__import__',
            'subprocess', 'os.system', 'open(',
            'file(', 'input(', 'raw_input('
        ]

        text_lower = text.lower()
        for pattern in dangerous_patterns:
            if pattern in text_lower:
                raise ValueError(f"Potentially unsafe pattern detected: {pattern}")

        # Check length limits
        if len(text) > 100000:  # 100KB limit
            raise ValueError("Input text exceeds maximum length")

    def _validate_generation_params(self, kwargs):
        """Validate generation parameters."""
        # Check max_new_tokens
        max_tokens = kwargs.get('max_new_tokens', 0)
        if max_tokens > 2048:
            warnings.warn("Large max_new_tokens may cause excessive resource usage")

        # Check for suspicious generation settings
        if kwargs.get('do_sample', False):
            temp = kwargs.get('temperature', 1.0)
            if temp < 0.1 or temp > 2.0:
                warnings.warn(f"Unusual temperature value: {temp}")

    def _validate_outputs(self, result, method_name: str):
        """Validate model outputs."""
        if result is None:
            raise ValueError(f"Method {method_name} returned None")

        # Check output size
        if hasattr(result, 'shape') and hasattr(result, 'numel'):
            if result.numel() > 1e8:  # 100M elements
                warnings.warn("Large output tensor detected")

    def _log_error(self, message: str):
        """Log error with session information."""
        error_msg = f"[Session {self._session_id[:8]}] {message}"
        print(f"ERROR: {error_msg}")

    def set_system_prompt(self, system_prompt: str):
        """Set system prompt and update signal tokens."""
        self._current_system_prompt = system_prompt
        self._signal_detector.update_signals_from_prompt(system_prompt)

    def check_signal_activation(self, text: str) -> bool:
        """Check if text contains signal tokens for ICoT activation."""
        return self._signal_detector.should_activate_icot(text)

    def get_active_signals(self) -> list:
        """Get currently active signal tokens."""
        return self._signal_detector.active_signals

    def __getattr__(self, name):
        """Delegate attribute access to the wrapped model."""
        return getattr(self._model, name)


class ProtectedQwen2VL:
    """Protected wrapper for Qwen2-VL model with advanced security."""

    def __init__(self, model_path: str, config: Dict, session_id: str, **kwargs):
        self._model_path = model_path
        self._config = config
        self._session_id = session_id
        self._initialized = False

        # Security state
        self._access_count = 0
        self._last_access = time.time()
        self._integrity_hash = None

        # Initialize model with protection
        self._initialize_model(**kwargs)

    def _initialize_model(self, **kwargs):
        """Initialize the model with security measures."""
        try:
            # Validate model path
            self._validate_model_path()

            # Configure transformers logging
            hf_logging.set_verbosity_error()

            # Load model with protection
            model_kwargs = {
                'torch_dtype': torch.bfloat16,
                'device_map': 'auto',
                'attn_implementation': 'eager',  # Required for ICoT
                'trust_remote_code': False,  # Security: don't trust remote code
                **kwargs
            }

            # Load base model
            base_model = Qwen2VLForConditionalGeneration.from_pretrained(
                self._model_path,
                **model_kwargs
            )

            # Apply ICoT modifications securely
            self._apply_icot_modifications(base_model)

            # Wrap with security proxy
            self._model = SecureModelProxy(base_model, self._session_id)

            # Compute integrity hash
            self._compute_integrity_hash()

            self._initialized = True

        except Exception as e:
            raise RuntimeError(f"Failed to initialize protected model: {e}")

    def _validate_model_path(self):
        """Validate the model path for security."""
        # Check for path traversal
        if '..' in self._model_path:
            raise ValueError("Path traversal detected in model path")

        # Check for local file access
        if self._model_path.startswith('/') and not self._model_path.startswith('/tmp/'):
            # Only allow specific local paths
            allowed_prefixes = ['/opt/models/', '/data/models/']
            if not any(self._model_path.startswith(prefix) for prefix in allowed_prefixes):
                raise ValueError("Unauthorized local path access")

    def _apply_icot_modifications(self, model):
        """Apply ICoT modifications securely."""
        # Check if model supports the required modifications
        required_attrs = ['config', 'forward', 'generate']
        for attr in required_attrs:
            if not hasattr(model, attr):
                raise ModelIntegrityError(f"Model missing required attribute: {attr}")

        # Apply ICoT state tracking
        model.icot_active = False
        model.icot_session = self._session_id
        model.num_selected_patches = self._config.get('num_selected_patches', 64)

        # Hook into forward method for ICoT
        original_forward = model.forward

        def icot_forward(*args, **kwargs):
            # Add ICoT parameters with defaults
            kwargs.setdefault('enable_icot', True)
            kwargs.setdefault('icot_token_pattern', r"<image\d+-\d+-\d+-\d+>")

            return original_forward(*args, **kwargs)

        model.forward = icot_forward

        # Add ICoT utility methods
        def set_icot_context(text: str):
            model._current_input_text = text

        def reset_icot_state():
            model.icot_active = False
            if hasattr(model, '_current_input_text'):
                delattr(model, '_current_input_text')

        model.set_icot_context = set_icot_context
        model.reset_icot_state = reset_icot_state

    def _compute_integrity_hash(self):
        """Compute integrity hash of the model state."""
        state_dict = self._model._model.state_dict()
        hash_obj = hashlib.sha256()

        # Hash a subset of parameters (for performance)
        param_count = 0
        for param in state_dict.values():
            if param_count > 100:  # Limit for performance
                break

            param_bytes = param.cpu().numpy().tobytes()
            hash_obj.update(param_bytes)
            param_count += 1

        self._integrity_hash = hash_obj.hexdigest()

    def _verify_integrity(self):
        """Verify model integrity hasn't been compromised."""
        if not self._integrity_hash:
            return True  # Skip if not computed

        current_hash = self._compute_integrity_hash()
        if current_hash != self._integrity_hash:
            raise ModelIntegrityError("Model integrity compromised!")

        return True

    def process_secure(self, inputs: Dict, **kwargs) -> Dict:
        """Process inputs with full security."""
        if not self._initialized:
            raise RuntimeError("Model not initialized")

        # Update access tracking
        self._access_count += 1
        self._last_access = time.time()

        # Verify integrity
        self._verify_integrity()

        try:
            # Validate inputs
            self._validate_process_inputs(inputs)

            # Process with ICoT
            if 'text' in inputs and any('<image' in str(inputs['text'])):
                # ICoT mode detected
                self._model._model.set_icot_context(str(inputs['text']))

            # Generate with monitoring
            result = self._model.generate(
                **inputs,
                output_attentions=True,  # Required for ICoT
                **kwargs
            )

            return {'generated_ids': result}

        except Exception:
            # Reset state on error
            if hasattr(self._model._model, 'reset_icot_state'):
                self._model._model.reset_icot_state()
            raise

    def _validate_process_inputs(self, inputs: Dict):
        """Validate processing inputs."""
        # Check required fields
        if not isinstance(inputs, dict):
            raise ValueError("Inputs must be a dictionary")

        # Validate tensor shapes
        for value in inputs.values():
            if isinstance(value, torch.Tensor):
                if value.numel() > 1e7:  # 10M elements max
                    raise ValueError(f"Input tensor too large")

    def get_stats(self) -> Dict:
        """Get model usage statistics."""
        return {
            'access_count': self._access_count,
            'last_access': self._last_access,
            'initialized': self._initialized,
            'model_path': self._model_path.split('/')[-1],  # Only filename
            'session_id': self._session_id[:8],
            'integrity_verified': self._integrity_hash is not None
        }

    def secure_cleanup(self):
        """Perform secure cleanup."""
        if hasattr(self, '_model') and self._model:
            # Clear model from memory
            if hasattr(self._model._model, 'cpu'):
                self._model._model.cpu()

            del self._model._model
            del self._model

        # Clear sensitive data
        self._integrity_hash = None
        self._initialized = False

    @classmethod
    def create_secure_instance(cls, model_path: str, config: Dict, session_id: str, **kwargs):
        """Factory method to create a secure instance."""
        # Additional validation
        if not session_id:
            raise ValueError("Session ID required for security")

        if not isinstance(config, dict):
            raise ValueError("Config must be a dictionary")

        return cls(model_path, config, session_id, **kwargs)


def _check_transformers_version():
    """Check transformers version for known vulnerabilities."""
    try:
        import transformers
        version = transformers.__version__

        # Check for known vulnerable versions (example)
        vulnerable_versions = ['4.30.0', '4.30.1']
        if version in vulnerable_versions:
            warnings.warn(f"Transformers version {version} has known security issues")

    except Exception:
        pass


# Module initialization
_check_transformers_version()


__all__ = ['ProtectedQwen2VL', 'ModelIntegrityError']