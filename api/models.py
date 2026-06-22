
import gc
import torch
import safetensors.torch as safe_torch

from diffusers  import DiffusionPipeline
from pathlib    import Path
from typing     import Dict, Union

from api.utils  import(
    ensure_dir_exists,
    is_checkpoint_file,
    is_diffusers_dir,
    is_safetensors_file
)

# --- Loading functions ---

def load_diffusers_model(model_path: Union[str, Path], device: str = "cpu", dtype: torch.dtype = torch.float32) -> DiffusionPipeline:
    """Load a Diffusers model from the specified directory."""
    model_path = Path(model_path)
    if not is_diffusers_dir(model_path):
        print(f"[ERROR] Directory '{model_path}' is not a valid Diffusers model folder.")

    print(f"[INFO] Loading Diffusers model from '{model_path}'")
    pipe = DiffusionPipeline.from_pretrained(str(model_path), torch_dtype=dtype)

    return pipe.to(device)

def load_checkpoint_model(model_path: Union[str, Path], device: str = "cpu", dtype: torch.dtype = torch.float32) -> dict:
    """Load a checkpoint (.pt or .ckpt) model as a state dict."""
    model_path = Path(model_path)
    if not is_checkpoint_file(model_path):
        print(f"[ERROR] File '{model_path}' is not a recognized checkpoint (.pt/.ckpt) file.")

    print(f"[INFO] Loading checkpoint model from '{model_path}'")
    model = torch.load(str(model_path), map_location=device)

    if isinstance(model, dict) and "state_dict" in model:
        model = model["state_dict"]

    # Optionally cast tensors to dtype
    model = {k: v.to(dtype) if isinstance(v, torch.Tensor) else v for k, v in model.items()}

    return model

def load_safetensors_model(model_path: Union[str, Path], device: str = "cpu", dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
    """Load a safetensors model file."""
    model_path = Path(model_path)
    if not is_safetensors_file(model_path):
        print(f"[ERROR] File '{model_path}' is not a valid safetensors file.")

    print(f"[INFO] Loading safetensors model from '{model_path}'")
    state = safe_torch.load_file(str(model_path), device=device)

    # Cast tensors to dtype
    state = {k: v.to(dtype) if isinstance(v, torch.Tensor) else v for k, v in state.items()}

    return state

# --- Saving functions ---

def save_diffusers_model(model_path: Union[str, Path], model: DiffusionPipeline) -> None:
    """Save a Diffusers model to a directory."""
    model_path = Path(model_path)
    if model_path.exists() and not model_path.is_dir():
        print(f"[WARNING] Target diffusers path '{model_path}' exists and is not a directory.")

    ensure_dir_exists(model_path)
    print(f"[INFO] Saving Diffusers model to '{model_path}'")
    model.save_pretrained(str(model_path), safe_serialization=True)

def save_checkpoint_model(model_path: Union[str, Path], model_state: dict) -> None:
    """Save a checkpoint model state dict to a file."""
    model_path = Path(model_path)
    if not is_checkpoint_file(model_path):
        print(f"[WARNING] Saving checkpoint to a file that doesn't end with .pt or .ckpt: {model_path}")

    ensure_dir_exists(model_path)
    print(f"[INFO] Saving checkpoint model to '{model_path}'")
    torch.save(model_state, str(model_path))

def save_safetensors_model(model_path: Union[str, Path], model_state: Union[dict, torch.nn.Module]) -> None:
    """Save a model state dict or module as a safetensors file."""
    model_path = Path(model_path)
    if not is_safetensors_file(model_path):
        print(f"[WARNING] Saving safetensors to a file without '.safetensors' extension: {model_path}")

    # If model_state is a module, extract state_dict
    if hasattr(model_state, "state_dict"):
        model_state = model_state.state_dict()

    ensure_dir_exists(model_path)
    print(f"[INFO] Saving safetensors model to '{model_path}'")
    safe_torch.save_file(model_state, str(model_path))

# --- Misc utils ---

def unload_model(model: object) -> None:
    """Attempt to unload model from memory and clear cache."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[DEBUG] Unloaded model and cleared cache.")
