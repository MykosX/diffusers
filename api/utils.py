
import csv
import re
import torch

from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

# --- Pattern Utilities ---

def key_has_prefix(key: str, prefix: str) -> bool:
    return key.startswith(prefix)

def key_has_wildcard(key: str, pattern: str) -> bool:
    key_parts = key.split(".")
    pattern_parts = pattern.split(".")
    if len(key_parts) != len(pattern_parts):
        return False
    return all(p == "*" or p == k for k, p in zip(key_parts, pattern_parts))

def pattern_to_regex(p: str) -> Tuple[str, List[str]]:
    regex_parts = []
    group_names = []

    for token in p.split("."):
        if token == "**":
            # unnamed capturing group for multi-segments
            regex_parts.append(r"(.+)")
            group_names.append(None)  # unnamed group
        elif token == "*":
            # unnamed capturing group for single segment
            regex_parts.append(r"([^\.]+)")
            group_names.append(None)  # unnamed group
        elif "{" in token and "}" in token:
            # Named groups like {name} or multi like {a}_{b}
            sub_parts = re.findall(r"\{(\w+)\}", token)
            group_names.extend(sub_parts)

            regex_token = re.escape(token)
            for name in sub_parts:
                regex_token = regex_token.replace(r"\{" + name + r"\}", f"(?P<{name}>[^\.]+)")
            regex_parts.append(regex_token)
        else:
            regex_parts.append(re.escape(token))

    return "^" + r"\.".join(regex_parts) + "$", group_names

def extract_regex_and_groups(pattern: str) -> Tuple[str, list[str]]:
    """
    Convert a custom pattern to regex and return (regex_pattern, group_names).
    Supports:
        - . → \.
        - * → [^\.]+
        - ** → .+
        - (name) → (?P<name>[^\.]+)
        - () → ([^\.]+)
    """
    group_names = []
    regex_parts = []

    for token in pattern.split("."):
        if token == "**":
            regex_parts.append(r".+")
        elif token == "*":
            regex_parts.append(r"([^\.]+)")
        elif token.startswith("(") and token.endswith(")"):
            inner = token[1:-1]
            if inner:
                group_names.append(inner)
                regex_parts.append(f"(?P<{inner}>[^\.]+)")
            else:
                regex_parts.append(r"([^\.]+)")
        else:
            regex_parts.append(re.escape(token))

    return "^" + r"\.".join(regex_parts) + "$", group_names

def apply_replace_key(dest_pattern: str, group_dict: Dict[str, str], extra_group: Optional[str] = None) -> str:
    """
    Replaces group placeholders in the dest_pattern using group_dict and optional unnamed group.
    """
    result = dest_pattern
    for name, val in group_dict.items():
        result = result.replace(f"({name})", val)

    if extra_group is not None:
        result = re.sub(r"\(\)", extra_group, result)

    return result

def match_to_group(pattern: str, name: str) -> bool:
    """
    Check whether a given name would match the capture group portion in pattern.
    """
    _, group_names = extract_regex_and_groups(pattern)
    group_set = set(group_names)
    return name in group_set or "()" in pattern

def match_and_substitute_key(key: str, src_pattern: str, dest_pattern: str, command_output_key: str = None) -> Tuple[bool, str]:
    """
    Match key against src_pattern and generate a new key using dest_pattern.
    If command_output_key is given, replace <command> marker in dest_pattern with it.
    """
    # Step 1: Build regex and group info
    regex_parts = []
    group_names = []
    wildcard_types = []  # Either "single" or "multi"

    for token in src_pattern.split("."):
        if token == "**":
            regex_parts.append(r"(.+)")
            group_names.append(None)
            wildcard_types.append("multi")
        elif token == "*":
            regex_parts.append(r"([^\.]+)")
            group_names.append(None)
            wildcard_types.append("single")
        elif "{" in token and "}" in token:
            sub_parts = re.findall(r"\{(\w+)\}", token)
            group_names.extend(sub_parts)
            regex_token = re.escape(token)
            for name in sub_parts:
                regex_token = regex_token.replace(r"\{" + name + r"\}", f"(?P<{name}>[^\.]+)")
            regex_parts.append(regex_token)
        else:
            regex_parts.append(re.escape(token))

    pattern_regex = "^" + r"\.".join(regex_parts) + "$"
    match = re.match(pattern_regex, key)
    if not match:
        return False, key

    # Step 2: Replace named groups
    result = dest_pattern
    named_values = match.groupdict()
    for name, val in named_values.items():
        result = result.replace(f"{{{name}}}", val)

    # Step 3: Replace "*" and "**" in order using placeholder tokens
    temp_result = result
    temp_tokens = []

    for i, wt in enumerate(wildcard_types):
        placeholder = f"__WILD_{i}__"
        temp_tokens.append(placeholder)
        if wt == "single":
            temp_result = temp_result.replace("*", placeholder, 1)
        else:  # multi
            temp_result = temp_result.replace("**", placeholder, 1)

    all_groups = match.groups()
    unnamed_values = [g for i, g in enumerate(all_groups) if i >= len(named_values)]

    # Fill placeholders with actual matched values
    for placeholder, value in zip(temp_tokens, unnamed_values):
        temp_result = temp_result.replace(placeholder, value)

    result = temp_result

    # Step 4: Command key substitution
    if command_output_key:
        for placeholder in ["<command>", "{command}", "(command)"]:
            result = result.replace(placeholder, command_output_key)

    return True, result

def match_group_token(pattern: str, token: str, group: str) -> bool:
    """
    Check if a value `token` would match the named group `group` in the given pattern.
    Useful for filtering command-generated tensors.
    """
    regex, _ = pattern_to_regex(pattern)
    match = re.match(regex, token)
    return match is not None and group in match.groupdict()

# --- File and Directory Utilities ---

def ensure_dir_exists(path: Union[str, Path]) -> None:
    path = Path(path)
    dir_path = path.parent if path.suffix else path
    dir_path.mkdir(parents=True, exist_ok=True)

def is_diffusers_dir(path: Path) -> bool:
    return (path / "model_index.json").exists()

def is_checkpoint_file(path: Path) -> bool:
    return path.suffix in {".pt", ".ckpt"}

def is_safetensors_file(path: Path) -> bool:
    return path.suffix == ".safetensors"

def save_list_as_csv(
    path: Union[str, Path],
    rows: List[Dict[str, str]],
    header: List[str],
    separator: str = ","
) -> None:
    path = Path(path)
    ensure_dir_exists(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, delimiter=separator)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] CSV saved to: {path} (separator='{separator}')")
