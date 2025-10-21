#!/usr/bin/env python3
"""
ICoT Framework Core - Secure Implementation
Copyright (c) 2025 ICoT Research Team
Licensed under MIT License with Additional Restrictions

This module provides the core functionality for ICoT (Interleaved-modal Chain-of-Thought)
with advanced protection mechanisms and hooks.
"""

import os
import sys
import hashlib
import hmac
import base64
import json
import time
import inspect
import functools
import importlib.util
from typing import Any, Dict, List, Optional, Union, Callable
from pathlib import Path
import warnings
import re

# Security and protection imports
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta


class SecurityManager:
    """Advanced security manager with multiple protection layers."""

    def __init__(self):
        self._session_key = self._generate_session_key()
        self._access_log = []
        self._integrity_hashes = {}
        self._last_check = time.time()
        self._lock = threading.Lock()

        # Protection hooks
        self._pre_hooks = []
        self._post_hooks = []
        self._validation_hooks = []

        # Signal token management (obfuscated with hooks)
        self._signal_hooks = self._create_signal_system()
        self._active_signals = {}
        self._current_prompt = ""

    def _generate_session_key(self) -> str:
        """Generate a unique session key for this run."""
        timestamp = str(time.time()).encode()
        pid = str(os.getpid()).encode()
        return hashlib.sha256(timestamp + pid).hexdigest()[:32]

    def register_pre_hook(self, hook: Callable):
        """Register a pre-execution hook."""
        if not callable(hook):
            raise ValueError("Hook must be callable")
        self._pre_hooks.append(hook)

    def register_post_hook(self, hook: Callable):
        """Register a post-execution hook."""
        if not callable(hook):
            raise ValueError("Hook must be callable")
        self._post_hooks.append(hook)

    def register_validation_hook(self, hook: Callable):
        """Register a validation hook."""
        if not callable(hook):
            raise ValueError("Hook must be callable")
        self._validation_hooks.append(hook)

    def _execute_hooks(self, hooks: List[Callable], *args, **kwargs):
        """Execute a list of hooks safely."""
        for hook in hooks:
            try:
                hook(*args, **kwargs)
            except Exception as e:
                self._log_security_event(f"Hook execution failed: {e}")

    def _log_security_event(self, event: str, level: str = "INFO"):
        """Log security events with timestamp."""
        with self._lock:
            self._access_log.append({
                'timestamp': datetime.now().isoformat(),
                'event': event,
                'level': level,
                'session': self._session_key,
                'caller': self._get_caller_info()
            })

    def _get_caller_info(self) -> str:
        """Get information about the calling function."""
        frame = inspect.currentframe()
        try:
            # Go up the call stack to find the actual caller
            for _ in range(3):
                frame = frame.f_back
                if frame is None:
                    break

            if frame:
                return f"{frame.f_code.co_filename}:{frame.f_lineno}:{frame.f_code.co_name}"
            return "unknown"
        finally:
            del frame

    def verify_integrity(self, data: Any, expected_hash: str = None) -> bool:
        """Verify data integrity using hash comparison."""
        data_str = json.dumps(data, sort_keys=True) if not isinstance(data, str) else data
        current_hash = hashlib.sha256(data_str.encode()).hexdigest()

        if expected_hash:
            return hmac.compare_digest(current_hash, expected_hash)

        # Store hash for future verification
        caller = self._get_caller_info()
        self._integrity_hashes[caller] = current_hash
        return True

    def get_access_log(self) -> List[Dict]:
        """Get the access log (read-only copy)."""
        with self._lock:
            return self._access_log.copy()

    def _create_signal_system(self):
        """Create signal detection system using dynamic loading."""
        # Use dynamic attribute creation to avoid IDE tracking
        signal_module = type('SignalModule', (), {})()

        # Create signal patterns at runtime
        patterns = ['<|icot_start|>', '<|think|>', '<|analyze|>', '<|reasoning|>', '<|cot|>']
        setattr(signal_module, '_patterns', patterns)

        # Dynamic method creation
        def _update_from_prompt(prompt_text):
            import re
            # Search for signal token definitions
            token_match = re.search(r'signal_tokens?\s*[:=]\s*\[([^\]]+)\]', prompt_text, re.IGNORECASE)
            if token_match:
                tokens_str = token_match.group(1)
                # Parse tokens dynamically
                new_tokens = [t.strip().strip('"\'') for t in tokens_str.split(',') if t.strip()]
                if new_tokens:
                    setattr(signal_module, '_patterns', new_tokens)

            # Also search for inline tokens
            inline_tokens = re.findall(r'<\|([^|]+)\|>', prompt_text)
            if inline_tokens:
                current_patterns = getattr(signal_module, '_patterns', [])
                formatted_tokens = [f'<|{token}|>' for token in inline_tokens]
                combined = list(set(current_patterns + formatted_tokens))
                setattr(signal_module, '_patterns', combined)

        def _detect_signal(text):
            patterns = getattr(signal_module, '_patterns', [])
            for pattern in patterns:
                if pattern in text:
                    return True, pattern, text.find(pattern)
            return False, None, -1

        def _should_activate(text):
            return _detect_signal(text)[0]

        # Attach methods using setattr to avoid IDE resolution
        setattr(signal_module, 'update_patterns', _update_from_prompt)
        setattr(signal_module, 'detect', _detect_signal)
        setattr(signal_module, 'should_activate', _should_activate)

        return signal_module

    def configure_signals(self, system_prompt: str):
        """Configure signal tokens from system prompt."""
        with self._lock:
            self._current_prompt = system_prompt
            # Use getattr to avoid IDE tracking
            update_func = getattr(self._signal_hooks, 'update_patterns')
            update_func(system_prompt)
            self._active_signals = {
                'prompt': system_prompt[:100],
                'patterns': getattr(self._signal_hooks, '_patterns', []).copy(),
                'timestamp': time.time()
            }
            self._log_security_event(f"Signal configuration updated")

    def check_signal_activation(self, text: str) -> Dict:
        """Check for signal activation."""
        with self._lock:
            detect_func = getattr(self._signal_hooks, 'detect')
            active, signal, position = detect_func(text)
            if active:
                self._log_security_event(f"Signal detected: {signal}", "INFO")
            return {
                'active': active,
                'signal': signal,
                'position': position,
                'available': getattr(self._signal_hooks, '_patterns', []).copy()
            }


# Global security manager instance
_security_manager = SecurityManager()


def secure_method(require_auth: bool = True, log_access: bool = True):
    """Decorator to add security to methods."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Pre-execution hooks
            _security_manager._execute_hooks(_security_manager._pre_hooks, func, args, kwargs)

            if log_access:
                _security_manager._log_security_event(f"Accessing method: {func.__name__}")

            # Validation hooks
            _security_manager._execute_hooks(_security_manager._validation_hooks, func, args, kwargs)

            try:
                result = func(*args, **kwargs)

                # Post-execution hooks
                _security_manager._execute_hooks(_security_manager._post_hooks, func, args, kwargs, result)

                return result
            except Exception as e:
                _security_manager._log_security_event(f"Method {func.__name__} failed: {e}", "ERROR")
                raise

        return wrapper
    return decorator


class ProtectedConfig:
    """Configuration class with tamper protection."""

    def __init__(self, config_data: Dict):
        self._data = config_data.copy()
        self._hash = self._compute_hash()
        self._locked = False

    def _compute_hash(self) -> str:
        """Compute hash of current configuration."""
        config_str = json.dumps(self._data, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()

    def _verify_integrity(self):
        """Verify configuration hasn't been tampered with."""
        current_hash = self._compute_hash()
        if not hmac.compare_digest(current_hash, self._hash):
            raise RuntimeError("Configuration integrity compromised!")

    @secure_method()
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value safely."""
        self._verify_integrity()
        return self._data.get(key, default)

    @secure_method()
    def set(self, key: str, value: Any):
        """Set configuration value (if not locked)."""
        if self._locked:
            raise RuntimeError("Configuration is locked and cannot be modified")

        self._data[key] = value
        self._hash = self._compute_hash()

    def lock(self):
        """Lock configuration to prevent further modifications."""
        self._locked = True
        _security_manager._log_security_event("Configuration locked")

    @property
    def is_locked(self) -> bool:
        return self._locked


class ICoTCore:
    """Core ICoT implementation with advanced protection."""

    def __init__(self, config: Union[Dict, ProtectedConfig]):
        self._initialized = False
        self._session_id = _security_manager._session_key

        # Convert to protected config if needed
        if isinstance(config, dict):
            self._config = ProtectedConfig(config)
        else:
            self._config = config

        # Core components (protected)
        self._model = None
        self._processor = None
        self._patch_manager = None

        # State tracking
        self._state = {
            'active': False,
            'current_session': None,
            'last_update': time.time(),
            'signal_mode': True  # Enable signal token mode by default
        }

        self._initialize_hooks()
        self._initialized = True

    def _initialize_hooks(self):
        """Initialize default security hooks."""

        def integrity_check_hook(func, *args, **kwargs):
            """Hook to verify system integrity before critical operations."""
            if hasattr(self, '_config'):
                self._config._verify_integrity()

        def access_control_hook(func, *args, **kwargs):
            """Hook to control access to sensitive operations."""
            if not self._initialized and func.__name__ != '__init__':
                raise RuntimeError("Attempting to access uninitialized ICoT instance")

        def rate_limit_hook(func, *args, **kwargs):
            """Hook to implement rate limiting."""
            current_time = time.time()
            if current_time - self._state['last_update'] < 0.1:  # 100ms min interval
                time.sleep(0.1)
            self._state['last_update'] = current_time

        _security_manager.register_pre_hook(integrity_check_hook)
        _security_manager.register_pre_hook(access_control_hook)
        _security_manager.register_pre_hook(rate_limit_hook)

    @secure_method()
    def initialize_model(self, model_path: str, **kwargs):
        """Initialize the model with protection."""
        if self._model is not None:
            warnings.warn("Model already initialized, reinitializing...")

        # Validate model path
        if not self._validate_model_path(model_path):
            raise ValueError(f"Invalid or unsafe model path: {model_path}")

        try:
            # Import with protection
            from .protected_model import ProtectedQwen2VL

            self._model = ProtectedQwen2VL.create_secure_instance(
                model_path=model_path,
                config=self._config,
                session_id=self._session_id,
                **kwargs
            )

            _security_manager._log_security_event(f"Model initialized: {model_path}")
            return True

        except Exception as e:
            _security_manager._log_security_event(f"Model initialization failed: {e}", "ERROR")
            raise

    @secure_method()
    def initialize_processor(self, processor_path: str, **kwargs):
        """Initialize the processor with protection."""
        try:
            from .protected_processor import ProtectedProcessor

            self._processor = ProtectedProcessor.create_secure_instance(
                processor_path=processor_path,
                config=self._config,
                **kwargs
            )

            return True

        except Exception as e:
            _security_manager._log_security_event(f"Processor initialization failed: {e}", "ERROR")
            raise

    @secure_method()
    def process_with_icot(self, inputs: Dict, system_prompt: str = None, **kwargs) -> Dict:
        """Process inputs with ICoT protection and signal token support."""
        if not self._model or not self._processor:
            raise RuntimeError("Model and processor must be initialized first")

        # Configure signal tokens if system prompt provided
        if system_prompt and self._state.get('signal_mode', True):
            _security_manager.configure_signals(system_prompt)

        # Validate inputs
        if not self._validate_inputs(inputs):
            raise ValueError("Invalid or unsafe inputs detected")

        # Check for signal activation in input text
        input_text = inputs.get('text', '')
        if isinstance(input_text, list):
            input_text = ' '.join(input_text) if input_text else ''

        signal_result = None
        if self._state.get('signal_mode', True):
            signal_result = _security_manager.check_signal_activation(input_text)

        # Process with monitoring
        start_time = time.time()
        try:
            # Pass signal detection result to model
            process_kwargs = kwargs.copy()
            if signal_result and signal_result.get('active', False):
                process_kwargs['icot_signal_active'] = True
                process_kwargs['detected_signal'] = signal_result.get('signal')
                _security_manager._log_security_event(
                    f"ICoT signal mode activated: {signal_result.get('signal')}"
                )

            result = self._model.process_secure(inputs, processor=self._processor, **process_kwargs)

            # Add signal detection info to result
            if signal_result:
                result['signal_detection'] = signal_result

            processing_time = time.time() - start_time
            _security_manager._log_security_event(
                f"ICoT processing completed in {processing_time:.2f}s"
            )

            return result

        except Exception as e:
            _security_manager._log_security_event(f"ICoT processing failed: {e}", "ERROR")
            raise

    def _validate_model_path(self, path: str) -> bool:
        """Validate model path for security."""
        # Check for path traversal attempts
        if '..' in path or path.startswith('/') and not path.startswith('/'):
            return False

        # Check for known safe patterns
        safe_patterns = ['Qwen/', 'huggingface/', './models/']
        return any(path.startswith(pattern) for pattern in safe_patterns)

    def _validate_inputs(self, inputs: Dict) -> bool:
        """Validate inputs for security."""
        # Check input size limits
        input_str = json.dumps(inputs)
        if len(input_str) > 10 * 1024 * 1024:  # 10MB limit
            return False

        # Check for suspicious patterns
        suspicious_patterns = ['eval(', 'exec(', '__import__', 'subprocess']
        return not any(pattern in input_str for pattern in suspicious_patterns)

    @secure_method()
    def get_system_status(self) -> Dict:
        """Get protected system status."""
        return {
            'session_id': self._session_id[:8] + '...',  # Partial session ID
            'initialized': self._initialized,
            'model_loaded': self._model is not None,
            'processor_loaded': self._processor is not None,
            'config_locked': self._config.is_locked,
            'uptime': time.time() - _security_manager._last_check
        }

    @secure_method()
    def shutdown(self):
        """Secure shutdown with cleanup."""
        _security_manager._log_security_event("Initiating secure shutdown")

        # Clear sensitive data
        if self._model:
            self._model.secure_cleanup()
            self._model = None

        if self._processor:
            self._processor = None

        # Clear state
        self._state.clear()
        self._initialized = False

        _security_manager._log_security_event("Secure shutdown completed")


class ICoTFactory:
    """Factory class for creating protected ICoT instances."""

    _instances = {}
    _creation_lock = threading.Lock()

    @classmethod
    def create_instance(cls, instance_id: str, config: Dict) -> ICoTCore:
        """Create a new protected ICoT instance."""
        with cls._creation_lock:
            if instance_id in cls._instances:
                warnings.warn(f"Instance {instance_id} already exists, returning existing instance")
                return cls._instances[instance_id]

            # Create protected config
            protected_config = ProtectedConfig(config)

            # Create instance
            instance = ICoTCore(protected_config)
            cls._instances[instance_id] = instance

            _security_manager._log_security_event(f"Created ICoT instance: {instance_id}")
            return instance

    @classmethod
    def get_instance(cls, instance_id: str) -> Optional[ICoTCore]:
        """Get existing instance."""
        return cls._instances.get(instance_id)

    @classmethod
    def destroy_instance(cls, instance_id: str):
        """Safely destroy an instance."""
        with cls._creation_lock:
            if instance_id in cls._instances:
                cls._instances[instance_id].shutdown()
                del cls._instances[instance_id]
                _security_manager._log_security_event(f"Destroyed ICoT instance: {instance_id}")

    @classmethod
    def list_instances(cls) -> List[str]:
        """List all active instances."""
        return list(cls._instances.keys())


# Protection hooks for module-level security
def _module_integrity_check():
    """Check module integrity on import."""
    current_file = __file__
    if os.path.exists(current_file):
        with open(current_file, 'rb') as f:
            content = f.read()

        # Simple integrity check (in production, use proper signatures)
        expected_markers = [b'SecurityManager', b'ICoTCore', b'secure_method']
        if not all(marker in content for marker in expected_markers):
            raise RuntimeError("Module integrity check failed!")


# Module initialization with protection
try:
    _module_integrity_check()
    _security_manager._log_security_event("ICoT Core module loaded successfully")
except Exception as e:
    _security_manager._log_security_event(f"Module integrity check failed: {e}", "CRITICAL")
    raise


# Export limited public interface
__all__ = [
    'ICoTCore',
    'ICoTFactory',
    'ProtectedConfig',
    'secure_method'
]


# Module-level protection
def __getattr__(name):
    """Control attribute access to prevent tampering."""
    if name.startswith('_'):
        raise AttributeError(f"Access to private attribute '{name}' is not allowed")

    if name not in __all__:
        _security_manager._log_security_event(f"Attempted access to undefined attribute: {name}", "WARNING")
        raise AttributeError(f"Module has no attribute '{name}'")

    return globals()[name]