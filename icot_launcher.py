#!/usr/bin/env python3
"""
ICoT Secure Launcher
Protected and user-friendly interface for ICoT operations.
"""

import os
import sys
import json
import time
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Any
import threading
from datetime import datetime

# Secure imports
try:
    from icot_core import ICoTFactory, ProtectedConfig
    from icot_core.protected_model import ProtectedQwen2VL
    from icot_core.protected_processor import ProtectedProcessor
except ImportError:
    # Add current directory to path if running directly
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from icot_core import ICoTFactory, ProtectedConfig


class SecureLauncher:
    """Secure launcher with access control and monitoring."""

    def __init__(self):
        self._session_id = self._generate_session_id()
        self._start_time = time.time()
        self._instances = {}
        self._access_log = []
        self._config_locked = False

        # Default secure configuration
        self._default_config = {
            'model_path': 'Qwen/Qwen2-VL-7B-Instruct',
            'max_pixels': 12845056,
            'min_pixels': 3136,
            'attn_implementation': 'eager',
            'torch_dtype': 'bfloat16',
            'num_selected_patches': 64,
            'enable_monitoring': True,
            'max_concurrent_instances': 3,
            'session_timeout': 3600,  # 1 hour
            'enable_signal_tokens': True,  # Enable signal token system
            'default_signals': ['<|icot_start|>', '<|think|>', '<|analyze|>'],
        }

    def _generate_session_id(self) -> str:
        """Generate secure session ID."""
        import uuid
        return str(uuid.uuid4())[:8]

    def _log_access(self, operation: str, details: str = "", level: str = "INFO"):
        """Log access with timestamp."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'session_id': self._session_id,
            'operation': operation,
            'details': details,
            'level': level
        }
        self._access_log.append(log_entry)

        # Print to console if not in quiet mode
        print(f"[{level}] {operation}: {details}")

    def validate_config(self, config: Dict) -> bool:
        """Validate configuration for security."""
        required_keys = ['model_path', 'max_pixels', 'min_pixels']

        for key in required_keys:
            if key not in config:
                self._log_access("config_validation", f"Missing required key: {key}", "ERROR")
                return False

        # Validate model path
        model_path = config['model_path']
        if isinstance(model_path, str):
            # Check for suspicious patterns
            if '..' in model_path or model_path.startswith('/root/'):
                self._log_access("config_validation", f"Suspicious model path: {model_path}", "ERROR")
                return False

        # Validate pixel limits
        max_pixels = config.get('max_pixels', 0)
        min_pixels = config.get('min_pixels', 0)

        if not (1000 <= min_pixels <= max_pixels <= 50000000):
            self._log_access("config_validation", "Invalid pixel limits", "ERROR")
            return False

        return True

    def create_instance(self, instance_name: str, config: Optional[Dict] = None) -> str:
        """Create a new ICoT instance securely."""
        # Check instance limits
        if len(self._instances) >= self._default_config['max_concurrent_instances']:
            raise RuntimeError("Maximum number of instances reached")

        # Use default config if none provided
        if config is None:
            config = self._default_config.copy()
        else:
            # Merge with defaults
            merged_config = self._default_config.copy()
            merged_config.update(config)
            config = merged_config

        # Validate configuration
        if not self.validate_config(config):
            raise ValueError("Invalid configuration provided")

        try:
            # Create protected config
            protected_config = ProtectedConfig(config)

            # Lock configuration immediately for security
            protected_config.lock()

            # Create instance
            instance = ICoTFactory.create_instance(instance_name, config)

            # Initialize model and processor
            instance.initialize_model(
                model_path=config['model_path'],
                torch_dtype=config.get('torch_dtype', 'bfloat16'),
                attn_implementation=config.get('attn_implementation', 'eager')
            )

            instance.initialize_processor(
                processor_path=config['model_path'],
                max_pixels=config['max_pixels'],
                min_pixels=config['min_pixels']
            )

            # Store instance info
            self._instances[instance_name] = {
                'instance': instance,
                'created_at': time.time(),
                'last_used': time.time(),
                'config': config
            }

            self._log_access("instance_created", f"Instance '{instance_name}' created successfully")
            return instance_name

        except Exception as e:
            self._log_access("instance_creation_failed", f"Failed to create instance '{instance_name}': {e}", "ERROR")
            raise

    def process_request(self, instance_name: str, text: str, images: List = None, **kwargs) -> Dict:
        """Process a request securely."""
        if instance_name not in self._instances:
            raise ValueError(f"Instance '{instance_name}' not found")

        instance_info = self._instances[instance_name]
        instance = instance_info['instance']

        # Update last used timestamp
        instance_info['last_used'] = time.time()

        try:
            # Prepare inputs
            inputs = {'text': text}
            if images:
                inputs['images'] = images

            # Process with ICoT
            result = instance.process_with_icot(inputs, **kwargs)

            self._log_access("request_processed", f"Request processed for instance '{instance_name}'")
            return result

        except Exception as e:
            self._log_access("request_failed", f"Request failed for instance '{instance_name}': {e}", "ERROR")
            raise

    def get_instance_status(self, instance_name: str) -> Dict:
        """Get status of a specific instance."""
        if instance_name not in self._instances:
            return {'status': 'not_found'}

        instance_info = self._instances[instance_name]
        instance = instance_info['instance']

        try:
            status = instance.get_system_status()
            status.update({
                'created_at': instance_info['created_at'],
                'last_used': instance_info['last_used'],
                'uptime': time.time() - instance_info['created_at']
            })
            return status

        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def list_instances(self) -> List[Dict]:
        """List all active instances."""
        instances = []
        for name, info in self._instances.items():
            instances.append({
                'name': name,
                'created_at': info['created_at'],
                'last_used': info['last_used'],
                'status': 'active'
            })
        return instances

    def destroy_instance(self, instance_name: str) -> bool:
        """Destroy an instance securely."""
        if instance_name not in self._instances:
            self._log_access("destroy_failed", f"Instance '{instance_name}' not found", "WARNING")
            return False

        try:
            instance_info = self._instances[instance_name]
            instance = instance_info['instance']

            # Shutdown instance
            instance.shutdown()

            # Remove from factory
            ICoTFactory.destroy_instance(instance_name)

            # Remove from local tracking
            del self._instances[instance_name]

            self._log_access("instance_destroyed", f"Instance '{instance_name}' destroyed successfully")
            return True

        except Exception as e:
            self._log_access("destroy_failed", f"Failed to destroy instance '{instance_name}': {e}", "ERROR")
            return False

    def cleanup_inactive_instances(self, timeout_seconds: int = None):
        """Clean up inactive instances."""
        if timeout_seconds is None:
            timeout_seconds = self._default_config['session_timeout']

        current_time = time.time()
        inactive_instances = []

        for name, info in self._instances.items():
            if current_time - info['last_used'] > timeout_seconds:
                inactive_instances.append(name)

        for name in inactive_instances:
            self._log_access("cleanup", f"Cleaning up inactive instance: {name}")
            self.destroy_instance(name)

        return len(inactive_instances)

    def get_launcher_stats(self) -> Dict:
        """Get launcher statistics."""
        return {
            'session_id': self._session_id,
            'uptime': time.time() - self._start_time,
            'active_instances': len(self._instances),
            'max_instances': self._default_config['max_concurrent_instances'],
            'total_log_entries': len(self._access_log),
            'config_locked': self._config_locked
        }

    def export_logs(self, filepath: str = None) -> str:
        """Export access logs to file."""
        if filepath is None:
            filepath = f"icot_logs_{self._session_id}_{int(time.time())}.json"

        try:
            with open(filepath, 'w') as f:
                json.dump({
                    'session_id': self._session_id,
                    'export_time': datetime.now().isoformat(),
                    'logs': self._access_log
                }, f, indent=2)

            self._log_access("logs_exported", f"Logs exported to {filepath}")
            return filepath

        except Exception as e:
            self._log_access("export_failed", f"Failed to export logs: {e}", "ERROR")
            raise

    def shutdown_all(self):
        """Shutdown all instances and cleanup."""
        self._log_access("shutdown_initiated", "Shutting down all instances")

        # Destroy all instances
        instance_names = list(self._instances.keys())
        for name in instance_names:
            self.destroy_instance(name)

        # Export final logs
        try:
            self.export_logs()
        except Exception:
            pass

        self._log_access("shutdown_complete", "All instances shut down")


class InteractiveInterface:
    """Interactive command-line interface for ICoT."""

    def __init__(self):
        self.launcher = SecureLauncher()
        self.current_instance = None

    def run(self):
        """Run interactive interface."""
        print("=" * 60)
        print("ICoT Secure Interactive Interface")
        print("=" * 60)
        print(f"Session ID: {self.launcher._session_id}")
        print("Type 'help' for available commands")
        print()

        try:
            while True:
                try:
                    command = input(f"ICoT[{self.current_instance or 'none'}]> ").strip()

                    if not command:
                        continue

                    self.process_command(command)

                except KeyboardInterrupt:
                    print("\nUse 'quit' to exit properly")
                except EOFError:
                    break

        except Exception as e:
            print(f"Fatal error: {e}")
        finally:
            self.shutdown()

    def process_command(self, command: str):
        """Process interactive command."""
        parts = command.split()
        cmd = parts[0].lower()

        if cmd == 'help':
            self.show_help()
        elif cmd == 'create':
            self.cmd_create(parts[1:])
        elif cmd == 'use':
            self.cmd_use(parts[1:])
        elif cmd == 'process':
            self.cmd_process(parts[1:])
        elif cmd == 'status':
            self.cmd_status(parts[1:])
        elif cmd == 'list':
            self.cmd_list()
        elif cmd == 'destroy':
            self.cmd_destroy(parts[1:])
        elif cmd == 'cleanup':
            self.cmd_cleanup()
        elif cmd == 'stats':
            self.cmd_stats()
        elif cmd == 'logs':
            self.cmd_logs(parts[1:])
        elif cmd == 'signals':
            self.cmd_signals(parts[1:])
        elif cmd == 'prompt':
            self.cmd_prompt(parts[1:])
        elif cmd in ['quit', 'exit']:
            self.shutdown()
            sys.exit(0)
        else:
            print(f"Unknown command: {cmd}. Type 'help' for available commands.")

    def show_help(self):
        """Show help information."""
        help_text = """
Available Commands:
  create <name>          - Create new ICoT instance
  use <name>             - Switch to instance
  process <text>         - Process text with current instance
  status [name]          - Show instance status
  list                   - List all instances
  destroy <name>         - Destroy instance
  cleanup                - Clean up inactive instances
  stats                  - Show launcher statistics
  logs [export]          - Show or export logs
  signals [list|set]     - Manage signal tokens
  prompt <system_prompt> - Set system prompt with signal config
  quit/exit              - Exit interface

Examples:
  create myinstance
  use myinstance
  process "What is in this image?"
  status myinstance
"""
        print(help_text)

    def cmd_create(self, args):
        """Create instance command."""
        if not args:
            print("Usage: create <instance_name>")
            return

        name = args[0]
        try:
            self.launcher.create_instance(name)
            print(f"✓ Instance '{name}' created successfully")
            if self.current_instance is None:
                self.current_instance = name
                print(f"✓ Switched to instance '{name}'")
        except Exception as e:
            print(f"✗ Failed to create instance: {e}")

    def cmd_use(self, args):
        """Use instance command."""
        if not args:
            print("Usage: use <instance_name>")
            return

        name = args[0]
        if name in self.launcher._instances:
            self.current_instance = name
            print(f"✓ Switched to instance '{name}'")
        else:
            print(f"✗ Instance '{name}' not found")

    def cmd_process(self, args):
        """Process command with signal token support."""
        if not self.current_instance:
            print("✗ No instance selected. Use 'use <instance_name>' first")
            return

        if not args:
            print("Usage: process <text>")
            print("The text will be checked for signal tokens automatically")
            return

        text = ' '.join(args)

        # Check for signal tokens in the text
        from icot_core import _security_manager
        signal_check = _security_manager.check_signal_activation(text)

        if signal_check.get('active', False):
            print(f"🎯 Signal token detected: {signal_check.get('signal')}")

        try:
            result = self.launcher.process_request(self.current_instance, text)
            print("✓ Processing completed")

            # Display result in a user-friendly way
            if 'generated_ids' in result:
                print(f"Generated tokens: {len(result['generated_ids'][0])} tokens")

            # Show signal detection info
            if 'signal_detection' in result:
                sig_info = result['signal_detection']
                if sig_info.get('active'):
                    print(f"📊 ICoT mode was activated by signal: {sig_info.get('signal')}")
                else:
                    print("📋 Normal processing mode (no signals detected)")

        except Exception as e:
            print(f"✗ Processing failed: {e}")

    def cmd_status(self, args):
        """Status command."""
        if args:
            name = args[0]
        elif self.current_instance:
            name = self.current_instance
        else:
            print("Usage: status <instance_name> or select an instance first")
            return

        status = self.launcher.get_instance_status(name)
        print(f"Status for '{name}':")
        for key, value in status.items():
            print(f"  {key}: {value}")

    def cmd_list(self):
        """List instances command."""
        instances = self.launcher.list_instances()
        if not instances:
            print("No active instances")
            return

        print("Active instances:")
        for inst in instances:
            marker = "* " if inst['name'] == self.current_instance else "  "
            print(f"{marker}{inst['name']} (created: {time.ctime(inst['created_at'])})")

    def cmd_destroy(self, args):
        """Destroy instance command."""
        if not args:
            print("Usage: destroy <instance_name>")
            return

        name = args[0]
        if name == self.current_instance:
            self.current_instance = None

        success = self.launcher.destroy_instance(name)
        if success:
            print(f"✓ Instance '{name}' destroyed")
        else:
            print(f"✗ Failed to destroy instance '{name}'")

    def cmd_cleanup(self):
        """Cleanup command."""
        count = self.launcher.cleanup_inactive_instances()
        print(f"✓ Cleaned up {count} inactive instances")

    def cmd_stats(self):
        """Stats command."""
        stats = self.launcher.get_launcher_stats()
        print("Launcher Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

    def cmd_logs(self, args):
        """Logs command."""
        if args and args[0] == 'export':
            try:
                filepath = self.launcher.export_logs()
                print(f"✓ Logs exported to: {filepath}")
            except Exception as e:
                print(f"✗ Failed to export logs: {e}")
        else:
            logs = self.launcher._access_log[-10:]  # Show last 10 entries
            print("Recent log entries:")
            for log in logs:
                print(f"  [{log['level']}] {log['timestamp']}: {log['operation']} - {log['details']}")

    def cmd_signals(self, args):
        """Signal tokens management command."""
        if not args:
            print("Usage: signals [list|set <tokens>]")
            return

        action = args[0]
        if action == 'list':
            # Show current signal configuration
            from icot_core import _security_manager
            signal_patterns = getattr(_security_manager._signal_hooks, '_patterns', [])
            print("Current signal tokens:")
            for i, token in enumerate(signal_patterns, 1):
                print(f"  {i}. {token}")

            if hasattr(_security_manager, '_current_prompt') and _security_manager._current_prompt:
                print(f"\nCurrent system prompt: {_security_manager._current_prompt[:100]}...")

        elif action == 'set' and len(args) > 1:
            # Set new signal tokens manually
            new_tokens = ' '.join(args[1:]).split(',')
            new_tokens = [token.strip() for token in new_tokens if token.strip()]

            if new_tokens:
                from icot_core import _security_manager
                setattr(_security_manager._signal_hooks, '_patterns', new_tokens)
                print(f"✓ Signal tokens updated: {new_tokens}")
            else:
                print("✗ No valid tokens provided")
        else:
            print("Usage: signals [list|set <token1,token2,...>]")

    def cmd_prompt(self, args):
        """System prompt configuration command."""
        if not args:
            print("Usage: prompt <system_prompt_text>")
            print("Example: prompt 'You are an assistant. Use <|think|> for deep analysis.'")
            return

        prompt_text = ' '.join(args)
        try:
            from icot_core import _security_manager
            _security_manager.configure_signals(prompt_text)
            print(f"✓ System prompt configured")
            print(f"Detected signals: {getattr(_security_manager._signal_hooks, '_patterns', [])}")
        except Exception as e:
            print(f"✗ Failed to configure prompt: {e}")

    def shutdown(self):
        """Shutdown interface."""
        print("Shutting down...")
        self.launcher.shutdown_all()
        print("Goodbye!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="ICoT Secure Launcher")
    parser.add_argument('--interactive', '-i', action='store_true', help='Run in interactive mode')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--instance-name', type=str, default='default', help='Instance name')
    parser.add_argument('--model-path', type=str, help='Model path override')
    parser.add_argument('--text', type=str, help='Text to process (non-interactive mode)')
    parser.add_argument('--images', type=str, nargs='+', help='Image paths')

    args = parser.parse_args()

    if args.interactive:
        # Run interactive interface
        interface = InteractiveInterface()
        interface.run()
    else:
        # Run single command
        launcher = SecureLauncher()

        try:
            # Create configuration
            config = {}
            if args.model_path:
                config['model_path'] = args.model_path

            # Create instance
            launcher.create_instance(args.instance_name, config)
            print(f"✓ Created instance: {args.instance_name}")

            # Process text if provided
            if args.text:
                images = []
                if args.images:
                    from PIL import Image
                    images = [Image.open(img) for img in args.images]

                result = launcher.process_request(args.instance_name, args.text, images)
                print("✓ Processing completed")
                print(f"Result: {result}")

        except Exception as e:
            print(f"✗ Error: {e}")
        finally:
            launcher.shutdown_all()


if __name__ == '__main__':
    main()