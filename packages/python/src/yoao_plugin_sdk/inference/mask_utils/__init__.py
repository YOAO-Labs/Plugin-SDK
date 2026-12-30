"""mask_utils — 共享 mask → polygon 工具。"""

from yoao_plugin_sdk._version import __version__ as __version__
from yoao_plugin_sdk.inference.mask_utils.polygon import (
    MultiPolygonRing,
    mask_to_multi_polygon,
    mask_to_polygon,
    mask_to_preview_polygon,
)
from yoao_plugin_sdk.inference.mask_utils.normalize import normalize_coords
from yoao_plugin_sdk.inference.mask_utils.rle import decode_coco_rle, encode_coco_rle, validate_coco_rle
from yoao_plugin_sdk.inference.mask_utils.prompt_adapters import (
    LOW_RES_MASK_SIDE,
    MAX_ADAPTED_SCRIBBLE_POINTS,
    PromptAdapterError,
    mask_prompt_to_low_res_logits,
    scribbles_to_point_prompts,
)

__all__ = [
    "MultiPolygonRing",
    "mask_to_multi_polygon",
    "mask_to_polygon",
    "mask_to_preview_polygon",
    "normalize_coords",
    "decode_coco_rle",
    "encode_coco_rle",
    "LOW_RES_MASK_SIDE",
    "MAX_ADAPTED_SCRIBBLE_POINTS",
    "PromptAdapterError",
    "mask_prompt_to_low_res_logits",
    "scribbles_to_point_prompts",
    "validate_coco_rle",
]
