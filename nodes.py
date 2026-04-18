"""
Image Batch Utility Nodes for ComfyUI

Provides nodes for splitting / unpacking image batches into individual images.
No external dependencies beyond ComfyUI core.
"""

import torch


class ImageBatchUnpack:
    """
    Unpack an image batch into individual images.

    Takes a single IMAGE batch of shape [B, H, W, C] and outputs
    B separate IMAGE outputs. Useful for processing each image
    in a batch independently through downstream nodes.

    If the batch has fewer images than the max output slots,
    the extra outputs will be None / empty tensors.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ["IMAGE"] * 16
    OUTPUT_IS_LIST = [False] * 16
    FUNCTION = "unpack"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def unpack(images, **kwargs):
        """
        Split a batch of images [B, H, W, C] into individual [1, H, W, C] tensors.
        Extra slots are filled with zero tensors of the same spatial size.
        """
        batch_size = images.shape[0]
        results = []

        for i in range(16):
            if i < batch_size:
                # Keep as [1, H, W, C] to stay as a valid IMAGE
                results.append(images[i:i+1])
            else:
                # Fill remaining slots with empty [1, H, W, C]
                results.append(torch.zeros(1, *images.shape[1:], dtype=images.dtype))

        return tuple(results)


class ImageBatchUnpackDynamic:
    """
    Unpack an image batch into a list of individual images.

    Unlike ImageBatchUnpack (which has 16 fixed output slots),
    this node outputs a LIST of images, so it works with any
    batch size without wasted slots.

    Output: LIST[IMAGE] where each item is [1, H, W, C].
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "unpack"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def unpack(images, **kwargs):
        """
        Split a batch of images [B, H, W, C] into B individual [1, H, W, C] tensors.
        """
        result = [images[i:i+1] for i in range(images.shape[0])]
        return (result,)


class ImageBatchCount:
    """
    Return the number of images in a batch.

    Useful for conditional logic or debugging workflows.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("INT",)
    FUNCTION = "count"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def count(images, **kwargs):
        return (images.shape[0],)


class ImageBatchSlice:
    """
    Slice an image batch by index range.

    Takes start (inclusive) and end (exclusive) indices and returns
    the corresponding sub-batch. Supports negative indexing.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "start": ("INT", {"default": 0, "min": -9999, "max": 9999}),
                "end": ("INT", {"default": 1, "min": -9999, "max": 9999}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "slice_batch"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def slice_batch(images, start, end, **kwargs):
        batch_size = images.shape[0]
        # Clamp to valid range
        s = max(start, 0) if start >= 0 else max(batch_size + start, 0)
        e = min(end, batch_size) if end >= 0 else min(batch_size + end, batch_size)
        s = min(s, batch_size)
        e = max(e, s)
        return (images[s:e],)


class ImageBatchPick:
    """
    Pick a single image from a batch by index.

    Supports negative indexing (e.g., -1 for the last image).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "index": ("INT", {"default": 0, "min": -9999, "max": 9999}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "pick"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def pick(images, index, **kwargs):
        batch_size = images.shape[0]
        if index < 0:
            index = batch_size + index
        index = max(0, min(index, batch_size - 1))
        return (images[index:index+1],)


class MaskBatchUnpackDynamic:
    """
    Unpack a mask batch into a list of individual masks.

    Input:  MASK [B, H, W] → Output: LIST[MASK] of [1, H, W] items.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK",),
            }
        }

    RETURN_TYPES = ("MASK",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "unpack"
    CATEGORY = "mask/batch"
    OUTPUT_NODE = False

    @staticmethod
    def unpack(masks, **kwargs):
        result = [masks[i:i+1] for i in range(masks.shape[0])]
        return (result,)


# ── Registration ──────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "ImageBatchUnpack": ImageBatchUnpack,
    "ImageBatchUnpackDynamic": ImageBatchUnpackDynamic,
    "ImageBatchCount": ImageBatchCount,
    "ImageBatchSlice": ImageBatchSlice,
    "ImageBatchPick": ImageBatchPick,
    "MaskBatchUnpackDynamic": MaskBatchUnpackDynamic,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ImageBatchUnpack": "🧩 Image Batch Unpack (16-slot)",
    "ImageBatchUnpackDynamic": "🧩 Image Batch Unpack (List)",
    "ImageBatchCount": "🔢 Image Batch Count",
    "ImageBatchSlice": "✂️ Image Batch Slice",
    "ImageBatchPick": "👆 Image Batch Pick",
    "MaskBatchUnpackDynamic": "🧩 Mask Batch Unpack (List)",
}
