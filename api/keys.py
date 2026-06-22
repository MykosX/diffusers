
import hashlib
import json
import torch
import os

from diffusers      import UNet2DConditionModel, AutoencoderKL
from transformers   import CLIPTextModel, CLIPTextModelWithProjection
from pathlib        import Path
from typing         import List, Dict, Optional, Union

from api.models     import (
    load_safetensors_model,
    save_safetensors_model,
    unload_model
)

from api.utils      import (
    ensure_dir_exists,
    key_has_prefix,
    key_has_wildcard,
    save_list_as_csv
)

# --- Check limits ---
def check_limits(
    safe_path: Union[str, Path],
    report_file_path: Union[str, Path],
    dtype: str = "float16"
) -> None:
    """
    Check whether tensor values in a safetensors file fit within the range of the target dtype.

    Args:
        safe_path: Path to the input .safetensors file.
        report_file_path: Path to the output CSV file.
        dtype: Target data type to validate against (e.g., 'float16', 'bfloat16').
    """
    safe_path = Path(safe_path)
    report_file_path = Path(report_file_path)
    ensure_dir_exists(report_file_path)

    # Get min/max for target dtype
    try:
        type_info = torch.finfo(getattr(torch, dtype))
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"Invalid dtype '{dtype}' passed to check_limits().")

    min_val, max_val = type_info.min, type_info.max
    print(f"[INFO] Checking tensor limits against {dtype} range: [{min_val}, {max_val}]")

    state_dict = load_safetensors_model(str(safe_path), device="cpu")
    rows = []
    header = ["Key", "Min", "Max", "Result"]

    for key, tensor in state_dict.items():
        try:
            min_tensor = float(tensor.min())
            max_tensor = float(tensor.max())
        except RuntimeError as e:
            print(f"[WARN] Skipping key {key} due to error: {e}")
            continue

        result = "IN" if min_val <= min_tensor and max_tensor <= max_val else "OUT"

        rows.append({
            "Key": key,
            "Min": f"{min_tensor:.4f}",
            "Max": f"{max_tensor:.4f}",
            "Result": result
        })

    save_list_as_csv(report_file_path, rows, header)
    print(f"[INFO] Saved report to: {report_file_path.resolve()}")

# --- Compare models ---
def hash_path(path: Path, length: int = 4) -> str:
    return hashlib.md5(str(path).encode()).hexdigest()[:length]

def compare_safetensors(
    model_paths: List[Union[str, Path]],
    report_file_path: Union[str, Path],
    filter_keys: Optional[List[str]] = None,
    separator: str = ","
) -> None:
    """
    Compare multiple safetensors model files and save key/shape/type info as a CSV.

    Args:
        model_paths: List of paths to safetensors model files.
        report_file_path: Path to CSV report file.
        filter_keys: Optional list of keys to compare.
                     Supports either prefix ("unet") or wildcard ("unet.*.bias").
        separator: Separator used in the CSV file (default is comma).
    """
    def key_matches(key: str) -> bool:
        return any(
            key_has_wildcard(key, pattern) if "*" in pattern else key_has_prefix(key, pattern)
            for pattern in filter_keys
        )

    model_paths = [Path(p) for p in model_paths]
    model_names = [f"{p.stem}_{hash_path(p)}" for p in model_paths]

    # Load all models
    models: List[Dict[str, torch.Tensor]] = []
    all_keys = set()
    for path in model_paths:
        state = load_safetensors_model(str(path), device="cpu")
        models.append(state)
        all_keys.update(state.keys())

        unload_model(state)

    # Filter keys if needed
    if filter_keys:
        all_keys = sorted([k for k in all_keys if key_matches(k)])
    else:
        all_keys = sorted(all_keys)

    print(f"[INFO] Comparing {len(all_keys)} keys across {len(model_paths)} models")

    # Prepare CSV rows
    header = ["Count", "Key"] + model_names + ["Result"]
    rows = []

    for i, key in enumerate(all_keys, start=1):
        row = {
            "Count": str(i),
            "Key": key
        }

        types_shapes = set()
        missing = False

        for name, model in zip(model_names, models):
            if key in model:
                tensor = model[key]
                tag = f"{tuple(tensor.shape)}:{tensor.dtype}"
                types_shapes.add(tag)
                row[name] = tag
            else:
                row[name] = "MISSING"
                missing = True

        # Check consistency
        if missing or len(types_shapes) > 1:
            row["Result"] = "MISMATCH"
        else:
            row["Result"] = "OK"

        rows.append(row)

    # Save to CSV
    save_list_as_csv(report_file_path, rows, header, separator=separator)

# --- Extract keys ---
def extract_keys(safetensors_path: Union[str, Path], report_file_path: Union[str, Path]) -> List[str]:
    """
    Extracts keys from a .safetensors file and saves them to a JSON file.

    Args:
        safetensors_path: Path to the .safetensors file.
        report_file_path: Output JSON file path.

    Returns:
        List of extracted keys.
    """
    try:
        model = load_safetensors_model(str(safetensors_path), device="cpu")
        keys = list(model.keys())

        ensure_dir_exists(report_file_path)

        with open(report_file_path, "w", encoding="utf-8") as f:
            json.dump({"keys": keys}, f, indent=2)

        print(f"✅ Extracted {len(keys)} keys to {report_file_path}")

    except Exception as e:
        print(f"❌ Failed to extract keys: {e}")

# --- Check coverage ---
def check_coverage(
    safetensors_path: Union[str, Path],
    filter_keys_path: Union[str, Path],
    report_file_path: Union[str, Path] = None
) -> Dict[str, List[str]]:
    """
    Checks which keys from the safetensors file match each filter pattern read from a JSON file.

    Args:
        safetensors_path: Path to the .safetensors file.
        filter_keys_path: Path to JSON file containing {"keys": [patterns]}.
        report_file_path: Optional path to save unmatched keys as a JSON file.

    Returns:
        A dict with:
            - Each pattern and its matched keys.
            - "_unmatched_keys": keys not matched by any pattern.
    """
    try:
        safetensors_path = Path(safetensors_path)
        filter_keys_path = Path(filter_keys_path)

        # Load model keys
        model = load_safetensors_model(str(safetensors_path), device="cpu")
        all_keys = list(model.keys())

        # Load filter patterns from JSON
        with filter_keys_path.open("r", encoding="utf-8") as f:
            filter_data = json.load(f)
        filter_keys = filter_data.get("keys", [])

        result = {}
        matched_keys = set()

        for pattern in filter_keys:
            if "*" in pattern:
                matches = [k for k in all_keys if key_has_wildcard(k, pattern)]
            else:
                matches = [k for k in all_keys if key_has_prefix(k, pattern)]

            result[pattern] = matches
            matched_keys.update(matches)

        unmatched = sorted(set(all_keys) - matched_keys)
        result["_unmatched_keys"] = unmatched

        if report_file_path:
            report_file_path = Path(report_file_path)

            ensure_dir_exists(report_file_path)

            with report_file_path.open("w", encoding="utf-8") as f:
                json.dump({"unmatched_keys": unmatched}, f, indent=2)
            print(f"📁 Unmatched keys saved to: {report_file_path}")

        print(f"✅ Coverage check complete.")
        print(f"🔹 Total keys: {len(all_keys)}")
        print(f"🔹 Matched: {len(matched_keys)}")
        print(f"🔸 Unmatched: {len(unmatched)}")

    except Exception as e:
        print(f"❌ Failed to check coverage: {e}")
