
import json
import torch

from pathlib        import Path
from typing         import List, Dict, Optional, Union

from api.models     import (
    load_safetensors_model,
    save_safetensors_model,
    unload_model
)
from api.utils      import match_and_substitute_key, pattern_to_regex

from itertools      import product

# --- Compare tensors ---
def tensors_match(t1: torch.Tensor, t2: torch.Tensor, tolerance: float = 1e-5) -> bool:
    """
    Return True if tensors are similar within a given tolerance.
    Use cosine similarity or relative difference.
    """
    if t1.dtype != t2.dtype or t1.shape != t2.shape:
        return False

    # Flatten for comparison
    t1_flat = t1.view(-1).float()
    t2_flat = t2.view(-1).float()

    # Cosine similarity close to 1
    cos_sim = torch.nn.functional.cosine_similarity(t1_flat, t2_flat, dim=0)
    return cos_sim > (1.0 - tolerance)

def compare_tensors(
    safe_a_path: Union[str, Path],
    safe_b_path: Union[str, Path],
    report_file_path: Union[str, Path],
    tolerance: float = 1e-5
):
    """
    Compares tensors in two safetensors files, ignoring key names.
    Outputs list of key pairs that match.
    """
    safe_a = load_safetensors_model(str(safe_a_path), device="cpu")
    safe_b = load_safetensors_model(str(safe_b_path), device="cpu")

    keys_a = list(safe_a.keys())
    keys_b = list(safe_b.keys())

    matches = {}

    print(f" Started comparison.")
    for ka, kb in product(keys_a, keys_b):
        ta = safe_a[ka]
        tb = safe_b[kb]

        if ta.shape != tb.shape or ta.dtype != tb.dtype:
            continue

        if tensors_match(ta, tb, tolerance=tolerance):
            matches[kb] = ka

    # Save to JSON
    with open(report_file_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2)

    print(f"✅ Comparison complete. Found {len(matches)} matching tensor pairs.")
    print(f"📄 Report saved to: {report_file_path}")

# --- Remove tensors ---
def remove_tensors(
    src_path: Union[str, Path],
    keys_path: Union[str, Path],
    dest_path: Union[str, Path],
) -> None:
    """
    Remove tensors from a safetensors file based on key patterns loaded from a JSON file.

    JSON file format:
    [
        "exact.match.key",
        "prefix.with.dots",
        "wildcard.*.match"
    ]
    """
    src_path = Path(src_path)
    keys_path = Path(keys_path)
    dest_path = Path(dest_path)

    print(f"[INFO] Loading model from: {src_path}")
    tensors: Dict[str, torch.Tensor] = load_safetensors_model(str(src_path), device="cpu")

    print(f"[INFO] Loading key patterns from: {keys_path}")
    with open(keys_path, "r", encoding="utf-8") as f:
        key_patterns: List[str] = json.load(f)

    def should_remove(key: str) -> bool:
        for pattern in key_patterns:
            if "*" in pattern:
                if key_has_wildcard(key, pattern):
                    return True
            elif "." in pattern:
                if key_has_prefix(key, pattern):
                    return True
            elif key == pattern:
                return True
        return False

    removed_keys = []
    kept_tensors = {}

    for k, v in tensors.items():
        if should_remove(k):
            removed_keys.append(k)
        else:
            kept_tensors[k] = v

    save_safetensors_model(str(dest_path), kept_tensors)

    print(f"[INFO] Removed {len(removed_keys)} tensors:")
    for key in removed_keys:
        print(f"  - {key}")
    print(f"[INFO] Saved result to: {dest_path}")

# --- Interpolation safetensors ---
def sum_tensors(
    model_a_path: Union[str, Path],
    model_b_path: Union[str, Path],
    dest_path: Union[str, Path],
    scale: float,
    mode: str
) -> None:
    """
    Merge two safetensors models using lerp or slerp.

    Args:
        model_a_path: Path to the first safetensors model.
        model_b_path: Path to the second safetensors model.
        dest_path: Destination path for the resulting model.
        scale: Interpolation factor (1 = model_a, 0 = model_b).
        mode: Merge mode: "lerp" or "slerp".
    """
    mode = mode.lower()
    if mode not in {"lerp", "slerp"}:
        raise ValueError("mode must be one of: 'lerp', 'slerp'")

    if not (0.0 <= scale <= 1.0):
        raise ValueError("scale must be between 0.0 and 1.0")

    print(f"[INFO] Using mode: {mode.upper()} and scale: {scale}")

    model_a_path = Path(model_a_path)
    model_b_path = Path(model_b_path)
    dest_path = Path(dest_path)

    model_a = load_safetensors_model(str(model_a_path), device="cpu")
    model_b = load_safetensors_model(str(model_b_path), device="cpu")

    def lerp(t: float, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # (t=1 => a), (t=0 => b)
        return (1.0 - t) * b + t * a

    def slerp(t: float, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_flat = a.view(-1).float()
        b_flat = b.view(-1).float()

        a_norm = a_flat / (a_flat.norm() + 1e-9)
        b_norm = b_flat / (b_flat.norm() + 1e-9)

        dot = torch.clamp(torch.dot(a_norm, b_norm), -1.0, 1.0)
        omega = torch.acos(dot)
        sin_omega = torch.sin(omega)

        if sin_omega < 1e-6:
            # Too close → fall back to lerp
            out = (1.0 - t) * b_flat + t * a_flat
        else:
            out = (torch.sin((1.0 - t) * omega) / sin_omega) * b_flat + \
                  (torch.sin(t * omega) / sin_omega) * a_flat

        return out.view_as(a)

    all_keys = set(model_a.keys()) | set(model_b.keys())
    result: Dict[str, torch.Tensor] = {}

    for key in all_keys:
        ta = model_a.get(key)
        tb = model_b.get(key)

        if ta is not None and tb is not None:
            if mode == "lerp":
                result[key] = lerp(scale, ta, tb)
            elif mode == "slerp":
                result[key] = slerp(scale, ta, tb)
        elif ta is not None:
            result[key] = ta.clone()
        else:
            result[key] = tb.clone()

    unload_model(model_a)
    unload_model(model_b)

    save_safetensors_model(str(dest_path), result)

# --- Alter tensors ---
def alter_tensors(
    src_path: Union[str, Path],
    rules_path: Union[str, Path],
    dest_path: Union[str, Path]
) -> None:
    """
    Apply transformation/remap rules to a safetensors file.
    Command-based keys must return a dict whose keys replace the <command> marker in replace-key.
    Invalid or unmatched keys are dropped.
    """
    src_path = Path(src_path)
    rules_path = Path(rules_path)
    dest_path = Path(dest_path)

    tensors = load_safetensors_model(str(src_path), device="cpu")

    print(f"[INFO] Loading rules from: {rules_path}")
    with open(rules_path, "r", encoding="utf-8") as f:
        rules: List[Dict] = json.load(f)

    new_tensors = {}
    processed_keys = set()

    for key, tensor in tensors.items():
        matched = False
        for rule in rules:
            find_key = rule["find-key"]
            replace_key = rule["replace-key"]
            command = rule.get("command", None)

            is_match, _ = match_and_substitute_key(key, find_key, replace_key)
            if not is_match:
                continue

            matched = True
            if command:
                try:
                    local_vars = {"tensor": tensor}
                    result = eval(command, {"__builtins__": {}}, local_vars)
                    if not isinstance(result, dict):
                        raise ValueError("Command must return a dict of tensors.")

                    valid_found = False
                    for subkey, subtensor in result.items():
                        submatch, new_key = match_and_substitute_key(
                            key, find_key, replace_key, command_output_key=subkey
                        )
                        if submatch:
                            new_tensors[new_key] = subtensor
                            processed_keys.add(key)
                            valid_found = True
                        else:
                            print(f"[WARN] Subkey '{subkey}' did not match the pattern and was skipped.")

                    if not valid_found:
                        print(f"[WARN] No valid tensors returned for key '{key}', skipping.")

                except Exception as e:
                    print(f"[ERROR] Failed command on '{key}': {e}")

                break  # Stop processing rules once matched

            else:
                # No command, just remap keys
                matched_simple, new_key = match_and_substitute_key(key, find_key, replace_key)
                if matched_simple:
                    new_tensors[new_key] = tensor
                    processed_keys.add(key)
                break

        if not matched:
            # Keep original tensor and key if no rule matched
            new_tensors[key] = tensor

    save_safetensors_model(str(dest_path), new_tensors)
    print(f"[INFO] Transformation complete.")

# --- remove nans ---
def remove_nans(
    src_path: Union[str, Path],
    dest_path: Union[str, Path]
) -> None:
    """
    Replaces nans with zeros
    """
    tensors = load_safetensors_model(str(src_path), device="cpu")

    # Replace NaNs with 0
    for k in tensors:
        tensor = tensors[k]
        if torch.isnan(tensor).any():
            tensors[k] = torch.nan_to_num(tensor, nan=0.0)

    save_safetensors_model(str(dest_path), tensors)
