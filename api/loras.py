
from pathlib        import Path
from typing         import Union

from api.models     import (
    load_diffusers_model,
    save_diffusers_model
)

# --- LoRA merging ---
def diffusers_with_lora(
    base_path: Union[str, Path],
    lora_path: Union[str, Path],
    dest_path: Union[str, Path]
) -> None:
    """
    Load a Diffusers model, apply LoRA weights, fuse and save the resulting model.

    Assumes the Diffusers pipeline has 'load_lora_weights' and 'fuse_lora' methods.

    Args:
        base_path: Path to base Diffusers model folder.
        lora_path: Path to LoRA weights folder/file.
        dest_path: Path to save fused Diffusers model.
    """
    model = load_diffusers_model(base_path)

    model.load_lora_weights(lora_path)
    model.fuse_lora()
    model.unload_lora_weights()

    save_diffusers_model(dest_path, model)
    print("[INFO] LoRA merge completed.")
