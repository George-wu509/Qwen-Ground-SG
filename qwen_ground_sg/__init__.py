# qwen_ground_sg/__init__.py

"""
Qwen-Ground-SG: A Multi-Modal Library for Enhanced Visual Understanding.

This package provides a high-level API to integrate Qwen2-VL and Grounded SAM
for advanced image and video analysis tasks.
"""

from .main_pipeline import VisionPipeline

__version__ = "0.1.0"
__all__ = ["VisionPipeline"]