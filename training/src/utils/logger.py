"""Re-export the gateway console logger for training scripts."""

from gateway.app.utils.logger import get_logger

__all__ = ["get_logger"]
