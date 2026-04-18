"""
Image Batch Utility Nodes for ComfyUI

Provides nodes for splitting / unpacking image batches into individual images.
No external dependencies beyond ComfyUI core.
"""

import torch


def _flatten_to_list(tensors):
    """Flatten a mixed input (list of tensors or single batch tensor) into
    a flat list of [1, H, W, C] (image) or [1, H, W] (mask) items.

    Each item keeps its ORIGINAL spatial size — no padding or resizing.
    """
    if isinstance(tensors, (list, tuple)):
        # Already a list — expand any multi-item tensors inside
        items = []
        for t in tensors:
            for i in range(t.shape[0]):
                items.append(t[i:i+1])
        return items
    else:
        # Single batch tensor — split into individual items
        return [tensors[i:i+1] for i in range(tensors.shape[0])]


class ImageBatchUnpack:
    """
    Unpack an image batch into individual images.

    Takes a single IMAGE batch of shape [B, H, W, C] and outputs
    B separate IMAGE outputs. Useful for processing each image
    in a batch independently through downstream nodes.

    If the batch has fewer images than the max output slots,
    the extra outputs will be empty tensors.

    Supports INPUT_IS_LIST: when fed from a node with OUTPUT_IS_LIST=True
    (e.g. SEGSPreview), each list item is extracted directly — no
    concatenation or padding, so each image keeps its original size.
    """

    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            }
        }

    RETURN_TYPES = ["IMAGE"] * 4
    OUTPUT_IS_LIST = [False] * 4
    FUNCTION = "unpack"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def unpack(images, **kwargs):
        """
        Split images into individual [1, H, W, C] tensors.
        Each output keeps its original spatial size.
        Extra slots (beyond available images) are filled with 1x1 placeholders.
        """
        items = _flatten_to_list(images)
        results = []

        for i in range(4):
            if i < len(items):
                results.append(items[i])
            else:
                # Tiny placeholder — avoids passing huge zero-padded tensors
                results.append(torch.zeros(1, 1, 1, 3, dtype=torch.float32))

        return tuple(results)


class ImageBatchUnpackDynamic:
    """
    Unpack an image batch into a list of individual images.

    Unlike ImageBatchUnpack (which has 4 fixed output slots),
    this node outputs a LIST of images, so it works with any
    batch size without wasted slots.

    Output: LIST[IMAGE] where each item is [1, H, W, C].
    Each image keeps its original spatial size.
    """

    INPUT_IS_LIST = True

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
        Split images into a list of individual [1, H, W, C] tensors.
        Each image keeps its original spatial size.
        """
        items = _flatten_to_list(images)
        return (items,)


class ImageBatchCount:
    """
    Return the number of images in a batch.

    Useful for conditional logic or debugging workflows.
    Supports INPUT_IS_LIST for compatibility with list-output nodes.
    """

    INPUT_IS_LIST = True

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
        # INPUT_IS_LIST: images is a list of tensors
        if isinstance(images, (list, tuple)):
            total = sum(t.shape[0] for t in images) if len(images) > 0 else 0
            return (total,)
        return (images.shape[0],)


class ImageBatchSlice:
    """
    Slice an image batch by index range.

    Takes start (inclusive) and end (exclusive) indices and returns
    the corresponding images as a list. Supports negative indexing.
    Each image keeps its original spatial size.
    """

    INPUT_IS_LIST = True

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
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "slice_batch"
    CATEGORY = "image/batch"
    OUTPUT_NODE = False

    @staticmethod
    def slice_batch(images, start, end, **kwargs):
        """
        Return images[start:end] as a list of [1, H, W, C] tensors.
        Each image keeps its original spatial size.
        """
        items = _flatten_to_list(images)
        n = len(items)
        # Clamp to valid range
        s = max(start, 0) if start >= 0 else max(n + start, 0)
        e = min(end, n) if end >= 0 else min(n + end, n)
        s = min(s, n)
        e = max(e, s)
        return (items[s:e],)


class ImageBatchPick:
    """
    Pick a single image from a batch by index.

    Supports negative indexing (e.g., -1 for the last image).
    The picked image keeps its original spatial size.
    """

    INPUT_IS_LIST = True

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
        """
        Return a single [1, H, W, C] tensor at the given index.
        The image keeps its original spatial size.
        """
        items = _flatten_to_list(images)
        n = len(items)
        if n == 0:
            return (torch.zeros(1, 1, 1, 3, dtype=torch.float32),)
        if index < 0:
            index = n + index
        index = max(0, min(index, n - 1))
        return (items[index],)


class MaskBatchUnpackDynamic:
    """
    Unpack a mask batch into a list of individual masks.

    Input:  MASK [B, H, W] → Output: LIST of [1, H, W] items.
    Each mask keeps its original spatial size.
    """

    INPUT_IS_LIST = True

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
        """
        Split masks into a list of individual [1, H, W] tensors.
        Each mask keeps its original spatial size.
        """
        # Same flatten logic but for 3-D masks
        if isinstance(masks, (list, tuple)):
            items = []
            for t in masks:
                for i in range(t.shape[0]):
                    items.append(t[i:i+1])
        else:
            items = [masks[i:i+1] for i in range(masks.shape[0])]
        return (items,)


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
    "ImageBatchUnpack": "🧩 Image Batch Unpack (4-slot)",
    "ImageBatchUnpackDynamic": "🧩 Image Batch Unpack (List)",
    "ImageBatchCount": "🔢 Image Batch Count",
    "ImageBatchSlice": "✂️ Image Batch Slice",
    "ImageBatchPick": "👆 Image Batch Pick",
    "MaskBatchUnpackDynamic": "🧩 Mask Batch Unpack (List)",
}
