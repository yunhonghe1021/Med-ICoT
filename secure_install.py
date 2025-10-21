#!/usr/bin/env python3
"""
ICoT Secure Installation Script
Automated setup with integrity verification and protection mechanisms.
"""

import os
import sys
import shutil
import hashlib
import subprocess
import importlib.util
from pathlib import Path
from typing import Dict, List, Optional
import json
import time


class SecureInstaller:
    """Secure installer with verification and rollback capabilities."""

    def __init__(self):
        self.install_log = []
        self.backup_files = {}
        self.installed_files = []
        self.verification_hashes = {}

    def log(self, message: str, level: str = "INFO"):
        """Log installation steps."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        print(log_entry)
        self.install_log.append(log_entry)

    def verify_system_requirements(self) -> bool:
        """Verify system requirements."""
        self.log("Verifying system requirements...")

        # Check Python version
        if sys.version_info < (3, 8):
            self.log("Python 3.8+ required", "ERROR")
            return False

        # Check required packages
        required_packages = [
            'torch', 'transformers', 'PIL', 'numpy',
            'psutil', 'GPUtil', 'ruamel.yaml'
        ]

        missing_packages = []
        for package in required_packages:
            try:
                importlib.import_module(package.replace('PIL', 'PIL.Image'))
            except ImportError:
                missing_packages.append(package)

        if missing_packages:
            self.log(f"Missing packages: {', '.join(missing_packages)}", "ERROR")
            self.log("Install with: pip install " + " ".join(missing_packages))
            return False

        self.log("System requirements verified ✓")
        return True

    def find_transformers_path(self) -> Optional[str]:
        """Find transformers installation path."""
        try:
            spec = importlib.util.find_spec("transformers")
            if spec and spec.origin:
                path = str(Path(spec.origin).parent)
                self.log(f"Found transformers at: {path}")
                return path
        except Exception as e:
            self.log(f"Error finding transformers: {e}", "ERROR")
        return None

    def create_backup(self, file_path: str) -> str:
        """Create secure backup of file."""
        if not os.path.exists(file_path):
            return ""

        backup_path = f"{file_path}.icot_backup_{int(time.time())}"
        try:
            shutil.copy2(file_path, backup_path)
            self.backup_files[file_path] = backup_path
            self.log(f"Created backup: {backup_path}")
            return backup_path
        except Exception as e:
            self.log(f"Failed to create backup for {file_path}: {e}", "ERROR")
            raise

    def compute_file_hash(self, file_path: str) -> str:
        """Compute SHA256 hash of file."""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except Exception as e:
            self.log(f"Failed to compute hash for {file_path}: {e}", "ERROR")
            return ""

    def install_core_modifications(self, transformers_path: str) -> bool:
        """Install core ICoT modifications to transformers."""
        self.log("Installing core ICoT modifications...")

        # Files to modify
        target_files = {
            'modeling_qwen2_vl.py': os.path.join(transformers_path, 'models', 'qwen2_vl', 'modeling_qwen2_vl.py'),
            'generation_utils.py': os.path.join(transformers_path, 'generation', 'utils.py')
        }

        # Verify target files exist
        for name, path in target_files.items():
            if not os.path.exists(path):
                self.log(f"Target file not found: {path}", "ERROR")
                return False

        # Create backups
        for name, path in target_files.items():
            self.create_backup(path)

        # Apply modifications
        try:
            # Modify Qwen2-VL modeling file
            if not self._modify_qwen2vl_modeling(target_files['modeling_qwen2_vl.py']):
                return False

            # Modify generation utils
            if not self._modify_generation_utils(target_files['generation_utils.py']):
                return False

            self.log("Core modifications installed successfully ✓")
            return True

        except Exception as e:
            self.log(f"Failed to install modifications: {e}", "ERROR")
            self.rollback()
            return False

    def _modify_qwen2vl_modeling(self, file_path: str) -> bool:
        """Apply ICoT modifications to Qwen2-VL modeling file."""
        self.log("Modifying Qwen2-VL modeling file...")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Check if already modified
            if 'ICoT' in content or 'selected_vokens' in content:
                self.log("File already contains ICoT modifications", "WARNING")
                return True

            # Apply modifications (simplified version for security)
            modifications = self._get_qwen2vl_modifications()

            # Insert modifications at appropriate points
            for modification in modifications:
                if modification['search'] in content:
                    content = content.replace(modification['search'], modification['replace'])
                    self.log(f"Applied modification: {modification['name']}")
                else:
                    self.log(f"Search pattern not found for: {modification['name']}", "WARNING")

            # Write modified content
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)

            # Store hash for verification
            self.verification_hashes[file_path] = self.compute_file_hash(file_path)
            self.installed_files.append(file_path)

            return True

        except Exception as e:
            self.log(f"Failed to modify Qwen2-VL file: {e}", "ERROR")
            return False

    def _modify_generation_utils(self, file_path: str) -> bool:
        """Apply ICoT modifications to generation utils."""
        self.log("Modifying generation utils...")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Check if already modified
            if 'selected_vokens' in content:
                self.log("Generation utils already modified", "WARNING")
                return True

            # Apply modification
            search_pattern = "input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)"
            replace_pattern = """# ICoT modification: insert selected visual tokens before next token
            if 'selected_vokens' in outputs and outputs.selected_vokens is not None:
                input_ids = torch.cat([input_ids, outputs.selected_vokens, next_tokens[:, None]], dim=-1)
            else:
                input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)"""

            if search_pattern in content:
                content = content.replace(f"            {search_pattern}", replace_pattern)
                self.log("Applied generation utils modification")
            else:
                self.log("Generation utils search pattern not found", "WARNING")
                return False

            # Write modified content
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)

            # Store hash for verification
            self.verification_hashes[file_path] = self.compute_file_hash(file_path)
            self.installed_files.append(file_path)

            return True

        except Exception as e:
            self.log(f"Failed to modify generation utils: {e}", "ERROR")
            return False

    def _get_qwen2vl_modifications(self) -> List[Dict]:
        """Get list of modifications for Qwen2-VL."""
        return [
            {
                'name': 'Add ICoT output class',
                'search': 'rope_deltas: Optional[torch.LongTensor] = None\n\n\nclass Qwen2VLRotaryEmbedding',
                'replace': '''rope_deltas: Optional[torch.LongTensor] = None


@dataclass
class Qwen2VLCausalLMOutputWithPastForInterCoT(Qwen2VLCausalLMOutputWithPast):
    """Extended output for ICoT with selected visual tokens."""
    selected_vokens: torch.LongTensor = None


class Qwen2VLRotaryEmbedding'''
            },
            {
                'name': 'Add ICoT initialization',
                'search': 'self.rope_deltas = None  # cache rope_deltas here\n\n        # Initialize weights and apply final processing\n        self.post_init()',
                'replace': '''self.rope_deltas = None  # cache rope_deltas here

        # ICoT: Initialize tracking variables (activated by prompt detection)
        self.icot_active = False
        self.icot_patch_pattern = None
        self.num_selected_patches = 64
        self.query_image_info = {}

        # Initialize weights and apply final processing
        self.post_init()'''
            }
        ]

    def install_icot_package(self, install_dir: str) -> bool:
        """Install ICoT package files."""
        self.log("Installing ICoT package...")

        # Create package directory
        package_dir = os.path.join(install_dir, 'icot_core')
        os.makedirs(package_dir, exist_ok=True)

        # Copy package files
        package_files = [
            '__init__.py',
            'protected_model.py',
            'protected_processor.py'
        ]

        for file_name in package_files:
            source_path = os.path.join(os.path.dirname(__file__), 'icot_core', file_name)
            target_path = os.path.join(package_dir, file_name)

            if os.path.exists(source_path):
                shutil.copy2(source_path, target_path)
                self.installed_files.append(target_path)
                self.log(f"Installed: {file_name}")
            else:
                self.log(f"Source file not found: {source_path}", "WARNING")

        # Install launcher and monitor
        launcher_files = [
            'icot_launcher.py',
            'icot_monitor.py'
        ]

        for file_name in launcher_files:
            source_path = os.path.join(os.path.dirname(__file__), file_name)
            target_path = os.path.join(install_dir, file_name)

            if os.path.exists(source_path):
                shutil.copy2(source_path, target_path)
                self.installed_files.append(target_path)
                self.log(f"Installed: {file_name}")

        self.log("ICoT package installed ✓")
        return True

    def create_configuration(self, install_dir: str) -> bool:
        """Create default configuration files."""
        self.log("Creating configuration files...")

        config_dir = os.path.join(install_dir, 'config')
        os.makedirs(config_dir, exist_ok=True)

        # Default configuration
        default_config = {
            'model_path': 'Qwen/Qwen2-VL-7B-Instruct',
            'max_pixels': 12845056,
            'min_pixels': 3136,
            'attn_implementation': 'eager',
            'torch_dtype': 'bfloat16',
            'num_selected_patches': 64,
            'enable_monitoring': True,
            'max_concurrent_instances': 3,
            'session_timeout': 3600,
            'security': {
                'enable_integrity_checks': True,
                'max_input_size': 104857600,  # 100MB
                'allowed_model_paths': [
                    'Qwen/', 'huggingface/', './models/', '/tmp/', '/data/'
                ]
            }
        }

        config_path = os.path.join(config_dir, 'icot_config.json')
        with open(config_path, 'w') as f:
            json.dump(default_config, f, indent=2)

        self.installed_files.append(config_path)
        self.log(f"Created configuration: {config_path}")

        # Create launcher script
        launcher_script = f"""#!/bin/bash
# ICoT Secure Launcher Script

ICOT_DIR="{install_dir}"
cd "$ICOT_DIR"

echo "ICoT Secure Framework"
echo "====================="

# Activate monitoring
python icot_monitor.py --start &
MONITOR_PID=$!

# Launch interactive interface
python icot_launcher.py --interactive

# Cleanup
kill $MONITOR_PID 2>/dev/null
echo "ICoT session ended"
"""

        launcher_path = os.path.join(install_dir, 'launch_icot.sh')
        with open(launcher_path, 'w') as f:
            f.write(launcher_script)

        os.chmod(launcher_path, 0o755)
        self.installed_files.append(launcher_path)
        self.log(f"Created launcher script: {launcher_path}")

        return True

    def verify_installation(self) -> bool:
        """Verify installation integrity."""
        self.log("Verifying installation...")

        # Check all installed files exist
        for file_path in self.installed_files:
            if not os.path.exists(file_path):
                self.log(f"Installed file missing: {file_path}", "ERROR")
                return False

        # Verify file hashes for critical files
        for file_path, expected_hash in self.verification_hashes.items():
            current_hash = self.compute_file_hash(file_path)
            if current_hash != expected_hash:
                self.log(f"File integrity check failed: {file_path}", "ERROR")
                return False

        self.log("Installation verification passed ✓")
        return True

    def rollback(self):
        """Rollback installation in case of failure."""
        self.log("Rolling back installation...")

        # Restore backed up files
        for original_path, backup_path in self.backup_files.items():
            if os.path.exists(backup_path):
                try:
                    shutil.copy2(backup_path, original_path)
                    self.log(f"Restored: {original_path}")
                except Exception as e:
                    self.log(f"Failed to restore {original_path}: {e}", "ERROR")

        # Remove installed files
        for file_path in self.installed_files:
            if os.path.exists(file_path):
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                    self.log(f"Removed: {file_path}")
                except Exception as e:
                    self.log(f"Failed to remove {file_path}: {e}", "ERROR")

        self.log("Rollback completed")

    def save_installation_record(self, install_dir: str):
        """Save installation record for future reference."""
        record = {
            'installation_date': time.strftime("%Y-%m-%d %H:%M:%S"),
            'installed_files': self.installed_files,
            'backup_files': self.backup_files,
            'verification_hashes': self.verification_hashes,
            'install_log': self.install_log
        }

        record_path = os.path.join(install_dir, 'icot_installation.json')
        with open(record_path, 'w') as f:
            json.dump(record, f, indent=2)

        self.log(f"Installation record saved: {record_path}")

    def install(self, install_dir: str = None) -> bool:
        """Main installation method."""
        try:
            self.log("Starting ICoT secure installation...")

            # Verify requirements
            if not self.verify_system_requirements():
                return False

            # Find transformers
            transformers_path = self.find_transformers_path()
            if not transformers_path:
                return False

            # Set default install directory
            if install_dir is None:
                install_dir = os.path.join(os.path.expanduser('~'), 'icot_secure')

            # Create install directory
            os.makedirs(install_dir, exist_ok=True)
            self.log(f"Installing to: {install_dir}")

            # Install components
            if not self.install_core_modifications(transformers_path):
                return False

            if not self.install_icot_package(install_dir):
                return False

            if not self.create_configuration(install_dir):
                return False

            # Verify installation
            if not self.verify_installation():
                self.rollback()
                return False

            # Save installation record
            self.save_installation_record(install_dir)

            self.log("ICoT installation completed successfully! ✓")
            self.log(f"Run: {os.path.join(install_dir, 'launch_icot.sh')}")

            return True

        except Exception as e:
            self.log(f"Installation failed: {e}", "ERROR")
            self.rollback()
            return False


def main():
    """Main installation entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="ICoT Secure Installation")
    parser.add_argument('--install-dir', type=str, help='Installation directory')
    parser.add_argument('--verify-only', action='store_true', help='Only verify requirements')
    parser.add_argument('--force', action='store_true', help='Force installation')

    args = parser.parse_args()

    installer = SecureInstaller()

    if args.verify_only:
        success = installer.verify_system_requirements()
        sys.exit(0 if success else 1)

    # Confirm installation
    if not args.force:
        print("This will install ICoT with modifications to your transformers library.")
        print("Backups will be created, but proceed with caution.")
        response = input("Continue? [y/N]: ")
        if response.lower() != 'y':
            print("Installation cancelled.")
            sys.exit(0)

    # Run installation
    success = installer.install(args.install_dir)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()