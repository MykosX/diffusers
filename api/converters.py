
import torch
import os

from diffusers      import UNet2DConditionModel, AutoencoderKL
from transformers   import CLIPTextModel, CLIPTextModelWithProjection, AutoConfig

from collections    import defaultdict
from pathlib        import Path
from typing         import List, Dict, Union

from api.models     import (
    load_diffusers_model,
    load_checkpoint_model,
    load_safetensors_model,
    
    save_diffusers_model,
    save_safetensors_model,
    
    unload_model
)

# --- Conversion functions ---

def checkpoint_to_safetensors(checkpoint_path: Union[str, Path], safetensors_path: Union[str, Path]) -> None:
    """Convert a checkpoint (.pt/.ckpt) model to safetensors format."""
    print("[INFO] Converting checkpoint to safetensors")
    model_state = load_checkpoint_model(checkpoint_path)

    save_safetensors_model(safetensors_path, model_state)
    print("[INFO] Conversion complete.")

def diffusers_to_safetensors(
    diffusers_path: Union[str, Path],
    component_rel_paths: List[str],
    safetensors_path: Union[str, Path]
) -> None:
    """
    Merge safetensors components from a Diffusers folder into a single safetensors file.

    Args:
        diffusers_path: Base path of the Diffusers model folder.
        component_rel_paths: Relative paths of component safetensors files inside the folder.
        safetensors_path: Path to save the merged safetensors file.
    """
    diffusers_path = Path(diffusers_path)
    safetensors_path = Path(safetensors_path)
    merged_state = {}

    for rel_path in component_rel_paths:
        full_path = diffusers_path / rel_path
        if not full_path.is_file():
            print(f"[WARNING] Component file not found: {full_path}")
            continue
        component_name = Path(rel_path).parts[0]

        component_state = load_safetensors_model(str(full_path), device="cpu")

        # Prefix keys with component name
        for key, tensor in component_state.items():
            merged_state[f"{component_name}.{key}"] = tensor
        print(f"[INFO] Merged component '{component_name}'\n")
        
        unload_model(component_state)

    save_safetensors_model(str(safetensors_path), merged_state)

def safetensors_to_diffusers(
    diffusers_path: Union[str, Path],
    component_rel_paths: List[str],
    safetensors_path: Union[str, Path]
) -> None:
    """
    Split a merged safetensors file into individual components for a Diffusers folder.

    Args:
        safetensors_path: Path to the merged safetensors file.
        diffusers_path: Base path to save component files.
        component_rel_paths: List of relative component paths (e.g. 'unet/model.safetensors').
    """
    diffusers_path = Path(diffusers_path)
    safetensors_path = Path(safetensors_path)

    full_state = load_safetensors_model(str(safetensors_path), device="cpu")

    # Build mapping: folder name (prefix) -> relative path
    valid_components = {
        Path(p).parts[0]: p for p in component_rel_paths
    }

    component_states: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)

    for full_key, tensor in full_state.items():
        if "." not in full_key:
            print(f"[WARNING] Skipping key without component prefix: {full_key}")
            continue

        prefix, subkey = full_key.split(".", 1)

        if prefix not in valid_components:
            print(f"[WARNING] Unknown component prefix '{prefix}' in key: {full_key}")
            continue

        component_states[prefix][subkey] = tensor

    for prefix, rel_path in valid_components.items():
        comp_state = component_states.get(prefix)
        if not comp_state:
            print(f"[WARNING] No keys found for component '{prefix}'")
            continue

        save_path = diffusers_path / rel_path
        save_safetensors_model(str(save_path), comp_state)

        print(f"[INFO] Extracted component '{save_path}'")
        unload_model(comp_state)
        print("\n")

    print(f"[INFO] Completed splitting '{safetensors_path}' into {len(component_states)} components.")

def shards_to_unique(dir_path: Union[str, Path], file_path: Union[str, Path]):
    """
    Merges multiple sharded .safetensors files from `dir_path` into a single .safetensors file at `file_path`.

    Args:
        dir_path (str | Path): Directory containing the sharded .safetensors files.
        file_path (str | Path): Path to save the merged single .safetensors file.
    """
    dir_path = Path(dir_path)
    file_path = Path(file_path)
    state_dict = {}

    # Sort ensures correct loading order if shards are numbered
    shard_files = sorted(dir_path.glob("*.safetensors"))

    print(f"Found {len(shard_files)} shard(s). Merging into: {file_path.name}")

    for shard in shard_files:
        print(f"Loading: {shard.name}")
        data = load_safetensors_model(shard)
        overlapping_keys = set(state_dict.keys()) & set(data.keys())
        if overlapping_keys:
            raise ValueError(f"Overlapping keys detected in {shard.name}: {overlapping_keys}")
        state_dict.update(data)

    save_safetensors_model(file_path, state_dict)
    print(f"Saved merged file: {file_path.resolve()}")

# --- Copy functions ---

def copy_diffusers_model(src_path: Union[str, Path], dest_path: Union[str, Path], device: str = "cpu", type: str = 'float32'):
    """Creates a copy diffusers of src model and saves it at dest path."""
    if type == 'float16':
        dtype = torch.float16
    else:
        dtype = torch.float32
        
    model = load_diffusers_model(src_path, device=device, dtype=dtype)
    save_diffusers_model(dest_path, model)

def init_safetensors(diff_path, component_paths, component_types):
    assert len(component_paths) == len(component_types), "Mismatch in paths and types"
    
    type_map = {
        "CLIPTextModel": CLIPTextModel,
        "CLIPTextModelWithProjection": CLIPTextModelWithProjection,
        "UNet2DConditionModel": UNet2DConditionModel,
        "AutoencoderKL": AutoencoderKL,
    }

    for rel_path, type_str in zip(component_paths, component_types):
        abs_path = os.path.join(diff_path, rel_path)
        component_dir = os.path.dirname(abs_path)
        config_path = os.path.join(component_dir, "config.json")

        # Load class
        model_class = type_map.get(type_str)
        if model_class is None:
            raise ValueError(f"Unsupported type: {type_str}")

        # Load config and initialize model
        if "CLIPTextModel" in type_str:
            config = AutoConfig.from_pretrained(config_path, local_files_only=True)
            model = model_class(config)
        else:
            model = model_class.from_config(config_path)

        # Zero out all weights
        for param in model.parameters():
            param.data.zero_()

        # Save state dict as safetensors
        state_dict = model.state_dict()
        save_safetensors_model(abs_path, state_dict)
