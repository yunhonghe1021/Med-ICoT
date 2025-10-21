#!/usr/bin/env python3
"""
Example: Basic ICoT Usage
Demonstrates how to use the secure ICoT framework.
"""

import sys
import os
from pathlib import Path

# Add ICoT core to path
sys.path.insert(0, str(Path(__file__).parent))

from icot_core import ICoTFactory, ProtectedConfig
from icot_monitor import get_monitor
from PIL import Image


def basic_usage_example():
    """Basic usage example with security."""
    print("🔐 ICoT Secure Framework - Basic Usage Example")
    print("=" * 50)

    # Start monitoring
    monitor = get_monitor()
    monitor.start()
    print("✓ Monitoring started")

    try:
        # Create secure configuration
        config = {
            'model_path': 'Qwen/Qwen2-VL-7B-Instruct',
            'max_pixels': 12845056,
            'min_pixels': 3136,
            'attn_implementation': 'eager',
            'torch_dtype': 'bfloat16',
            'num_selected_patches': 64,
            'enable_monitoring': True
        }

        print("✓ Configuration created")

        # Create ICoT instance
        instance_id = 'example_session'
        instance = ICoTFactory.create_instance(instance_id, config)
        print(f"✓ Instance '{instance_id}' created")

        # Initialize model and processor
        print("Loading model and processor...")
        instance.initialize_model(config['model_path'])
        instance.initialize_processor(config['model_path'])
        print("✓ Model and processor loaded")

        # Example 1: Normal text processing (no ICoT)
        print("\n--- Example 1: Normal Processing ---")
        text_input = "What is the main subject in this image? Let me think step by step:"

        result = instance.process_with_icot({
            'text': text_input
        })

        print(f"✓ Normal processing completed")
        print(f"Result type: {type(result)}")

        # Example 2: ICoT processing with coordinate tokens
        print("\n--- Example 2: ICoT Processing ---")
        icot_text = """What is happening in this kitchen?

<image11-21-0-11>Looking at this specific region, I can see large commercial ovens.
<image4-10-23-29>In this area, there are visible grease stains on the equipment.
<image21-32-1-9>This section shows opened cabinet doors.

Based on these observations..."""

        result_icot = instance.process_with_icot({
            'text': icot_text
        })

        print(f"✓ ICoT processing completed")
        print(f"Result type: {type(result_icot)}")

        # Get system status
        print("\n--- System Status ---")
        status = instance.get_system_status()
        for key, value in status.items():
            print(f"{key}: {value}")

        # Get monitoring status
        print("\n--- Monitoring Status ---")
        monitor_status = monitor.get_status()
        perf = monitor_status['performance']['current_metrics']
        print(f"CPU Usage: {perf.get('cpu', {}).get('usage_percent', 'N/A')}%")
        print(f"Memory Usage: {perf.get('memory', {}).get('percentage', 'N/A')}%")

        print("\n✓ Example completed successfully!")

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Cleanup
        try:
            ICoTFactory.destroy_instance(instance_id)
            print("✓ Instance cleaned up")
        except Exception:
            pass

        monitor.stop()
        print("✓ Monitoring stopped")


def security_features_demo():
    """Demonstrate security features."""
    print("\n🛡️ Security Features Demo")
    print("=" * 30)

    from icot_core import _security_manager

    # Show access log
    print("Recent security events:")
    logs = _security_manager.get_access_log()
    for log in logs[-5:]:  # Show last 5 events
        print(f"  [{log['level']}] {log['event']}: {log.get('caller', 'unknown')}")

    # Demo input validation
    print("\nTesting input validation...")
    try:
        # This should be blocked
        dangerous_input = "import os; os.system('rm -rf /')"
        config = {'model_path': 'Qwen/Qwen2-VL-7B-Instruct'}
        instance = ICoTFactory.create_instance('test_security', config)

        # This should trigger security warnings
        result = instance.process_with_icot({
            'text': dangerous_input
        })

    except Exception as e:
        print(f"✓ Security system blocked dangerous input: {e}")

    # Demo configuration protection
    print("\nTesting configuration protection...")
    try:
        protected_config = ProtectedConfig({'test': 'value'})
        protected_config.lock()
        protected_config.set('new_key', 'new_value')  # This should fail

    except Exception as e:
        print(f"✓ Configuration protection working: {e}")


if __name__ == '__main__':
    basic_usage_example()
    security_features_demo()