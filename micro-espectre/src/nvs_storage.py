"""
Micro-ESPectre - Configuration Persistence

Uses ESP32 NVS (Non-Volatile Storage) for configuration persistence.
Manages saving and loading of system configuration across reboots.

Author: Francesco Pace <francesco.pace@gmail.com>
License: GPLv3
"""
import errno
import json
import os


def _remove_if_present(path):
    try:
        os.remove(path)
    except OSError as error:
        # MicroPython exposes the errno as the first positional argument.
        if not error.args or error.args[0] != errno.ENOENT:
            raise


def _read_config(path):
    with open(path, 'r') as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


class NVSStorage:
    """Single-writer JSON configuration storage."""

    CONFIG_FILE = "espectre_config.json"

    def __init__(self):
        self.config = {}

    def load(self):
        """Return the saved object, or None without retaining stale settings."""
        self.config = {}
        try:
            self.config = _read_config(self.CONFIG_FILE)
        except OSError as error:
            if error.args and error.args[0] == errno.ENOENT:
                print("No saved configuration found. Using defaults")
            else:
                print("Cannot read saved configuration")
            return None
        except Exception:
            print("Invalid saved configuration")
            return None
        print("Loaded saved configuration")
        return self.config

    def save(self, config_data):
        """Check a closed temporary file before replacing the current settings."""
        if not isinstance(config_data, dict):
            return False
        temporary = str(self.CONFIG_FILE) + ".tmp"
        try:
            with open(temporary, 'w') as stream:
                json.dump(config_data, stream)
            saved = _read_config(temporary)
            # MicroPython exposes rename but not necessarily replace. Never
            # delete the previous file to work around an unsupported overwrite.
            getattr(os, "replace", os.rename)(temporary, self.CONFIG_FILE)
            temporary = None
        except Exception:
            # Exceptions may contain a private path or a configuration value.
            print("Cannot save configuration")
            return False
        finally:
            if temporary is not None:
                try:
                    _remove_if_present(temporary)
                except OSError:
                    print("Cannot remove temporary configuration file")
        self.config = saved
        print("Configuration saved")
        return True

    def exists(self):
        """Check if the saved configuration is readable."""
        try:
            with open(self.CONFIG_FILE, 'r'):
                return True
        except OSError:
            return False

    def erase(self):
        """Remove both saved and unfinished configuration files."""
        try:
            _remove_if_present(self.CONFIG_FILE)
            self.config = {}
            _remove_if_present(str(self.CONFIG_FILE) + ".tmp")
        except OSError:
            print("Cannot erase configuration")
            return False
        print("Configuration erased")
        return True

    def save_full_config(self, seg):
        """
        Save complete configuration
        
        Args:
            seg: SegmentationContext instance
        """
        config_data = {
            "segmentation": {
                "threshold": seg.threshold,
                "window_size": seg.window_size,
                "normalization_scale": seg.normalization_scale
            }
        }
                
        return self.save(config_data)
    
    def load_and_apply(self, seg):
        """
        Load configuration and apply to segmentation
        
        Args:
            seg: SegmentationContext instance
            
        Returns:
            dict: Loaded configuration, or None if not found
        """
        config_data = self.load()
        if not config_data:
            return None
        
        # Apply segmentation parameters
        if "segmentation" in config_data:
            seg_cfg = config_data["segmentation"]
            seg.threshold = seg_cfg.get("threshold", seg.threshold)
            seg.window_size = seg_cfg.get("window_size", seg.window_size)
            seg.normalization_scale = seg_cfg.get("normalization_scale", seg.normalization_scale)
            
            # Reset buffer if window size changed
            seg.turbulence_buffer = [0.0] * seg.window_size
            seg.buffer_index = 0
            seg.buffer_count = 0
            
            #print(f"Segmentation config loaded: threshold={seg.threshold:.2f}, window={seg.window_size}, norm_scale={seg.normalization_scale:.3f}")
        
        return config_data
