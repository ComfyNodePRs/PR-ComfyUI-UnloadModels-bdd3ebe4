"""Free models ComfyUI's own memory manager will not free.

ComfyUI evicts models under VRAM pressure, but `free_memory()` only looks at models
sitting on the device it is freeing:

    # comfy/model_management.py
    if device is None or shift_model.device == device:

A text encoder loaded to the CPU therefore never gets evicted, no matter how tight
VRAM gets. It is used once to build the conditioning and then occupies RAM for the
rest of the render. `--cache-none` does not help: that controls the node output
cache, not `current_loaded_models`.

The same thing happens one stage later. After sampling, the diffusion model is still
staged when the VAE needs room to decode, so ComfyUI logs `0 models unloaded` and
loads the VAE on top of it.

These two nodes are passthroughs. Wire one into an existing link, the data goes
through untouched, and the models you no longer need are gone by the time the next
node runs.
"""

import gc
import logging

import comfy.model_management as mm

log = logging.getLogger(__name__)


class AnyType(str):
    """A type that satisfies ComfyUI's link validation against anything.

    Lets one node sit in a CONDITIONING link, a LATENT link, or an IMAGE link
    without needing a separate class per type.
    """

    def __ne__(self, other):
        return False


ANY = AnyType("*")


def _size_mb(loaded):
    return loaded.model_memory() / (1024 ** 2)


def _unload(should_unload, label):
    """Unload every loaded model for which should_unload(name, loaded) is true.

    Returns megabytes freed. Never raises: a failed unload costs memory, not the
    render, so it is logged and skipped.
    """
    freed = 0.0
    for loaded in list(mm.current_loaded_models):
        patcher = loaded.model
        if patcher is None:  # weakref already dead
            continue

        name = patcher.model.__class__.__name__
        if not should_unload(name, loaded):
            log.debug("%s: keeping %s (device=%s)", label, name, loaded.device)
            continue

        size = _size_mb(loaded)
        try:
            # None skips the partial-unload path and detaches the model fully.
            loaded.model_unload(None)
        except Exception:
            log.exception("%s: could not unload %s, leaving it loaded", label, name)
            continue

        try:
            mm.current_loaded_models.remove(loaded)
        except ValueError:
            pass

        freed += size
        log.debug("%s: unloaded %s (%.0f MB)", label, name, size)

    gc.collect()
    mm.soft_empty_cache()

    if freed:
        log.info("%s: freed %.0f MB", label, freed)
    else:
        log.info("%s: nothing to free", label)
    return freed


def _keep_list(keep):
    return [part.strip().lower() for part in keep.split(",") if part.strip()]


def _is_kept(name, keep):
    lowered = name.lower()
    return any(part in lowered for part in keep)


class UnloadCPUModels:
    """Free models parked on the CPU, which VRAM pressure will never evict."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "passthrough": (ANY,),
            },
            "optional": {
                "keep": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Comma-separated substrings of class names to keep loaded. Case-insensitive.",
                    },
                ),
            },
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("passthrough",)
    FUNCTION = "unload"
    CATEGORY = "advanced/memory"
    DESCRIPTION = (
        "Frees CPU-resident models such as the text encoder, which ComfyUI's VRAM "
        "pressure never evicts. Passes its input through unchanged."
    )

    def unload(self, passthrough, keep=""):
        render_device = mm.get_torch_device()
        kept = _keep_list(keep)

        def should_unload(name, loaded):
            if kept and _is_kept(name, kept):
                return False
            # Anything already on the render device is either in use now or is
            # what ComfyUI's own eviction is for. Only the off-device models are
            # invisible to it.
            return loaded.device != render_device

        _unload(should_unload, "UnloadCPUModels")
        return (passthrough,)


class UnloadAfterSampling:
    """Free the diffusion model once sampling is done, before the VAE decodes.

    This cannot change the output. The latents are already computed, so the weights
    that produced them are dead memory by the time this runs.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "passthrough": (ANY,),
            },
            "optional": {
                "keep": (
                    "STRING",
                    {
                        "default": "VAE",
                        "multiline": False,
                        "tooltip": "Comma-separated substrings of class names to keep loaded. Case-insensitive. The VAE runs next, so keep it.",
                    },
                ),
            },
        }

    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("passthrough",)
    FUNCTION = "unload"
    CATEGORY = "advanced/memory"
    DESCRIPTION = (
        "Frees the diffusion model after sampling so the VAE has room to decode. "
        "Passes its input through unchanged."
    )

    def unload(self, passthrough, keep="VAE"):
        kept = _keep_list(keep)

        def should_unload(name, loaded):
            return not _is_kept(name, kept)

        _unload(should_unload, "UnloadAfterSampling")
        return (passthrough,)


NODE_CLASS_MAPPINGS = {
    "UnloadCPUModels": UnloadCPUModels,
    "UnloadAfterSampling": UnloadAfterSampling,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "UnloadCPUModels": "Unload CPU Models",
    "UnloadAfterSampling": "Unload After Sampling",
}
