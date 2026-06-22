
from api.converters import (
    checkpoint_to_safetensors,
    diffusers_to_safetensors,
    safetensors_to_diffusers,
    shards_to_unique,
    copy_diffusers_model,
    init_safetensors
)

from api.keys import (
    check_limits,
    compare_safetensors,
    extract_keys,
    check_coverage
)

from api.tensors import (
    compare_tensors,
    remove_tensors,
    sum_tensors,
    alter_tensors,
    remove_nans
)
from api.loras import (
    diffusers_with_lora
)

# -- Conversion commands ---
def cmd_checkpoint_to_safetensors(action):
    checkpoint_to_safetensors(
        checkpoint_path     =   action.get("checkpoint-path"),
        safetensors_path    =   action.get("safetensors-path")
    )

def cmd_diffusers_to_safetensors(action):
    diffusers_to_safetensors(
        diffusers_path      =   action.get("diffusers-path"),
        component_rel_paths =   action.get("component-paths", []),
        safetensors_path    =   action.get("safetensors-path")
    )

def cmd_safetensors_to_diffusers(action):
    safetensors_to_diffusers(
        diffusers_path      =   action.get("diffusers-path"),
        component_rel_paths =   action.get("component-paths", []),
        safetensors_path    =   action.get("safetensors-path")
    )

def cmd_shards_to_unique(action):
    shards_to_unique(
        dir_path            =   action.get("dir-path"),
        file_path           =   action.get("file-path")
    )

def cmd_copy_diffusers_model(action):
    copy_diffusers_model(
        src_path            =   action.get("src-path"),
        dest_path           =   action.get("dest-path"),
        device              =   action.get("device", "cpu"),
        type                =   action.get("type", "float32")
    )

def cmd_init_safetensors(action):
    init_safetensors(
        diff_path           =   action.get("diffusers-path"),
        component_paths     =   action.get("component-paths"),
        component_types     =   action.get("component-types")
    )

# --- Key handling commands ---
def cmd_check_limits(action):
    check_limits(
        safe_path           =   action.get("safe-path"),
        report_file_path    =   action.get("report-file-path"),
        dtype               =   action.get("dtype", "float16")
    )

def cmd_compare_safetensors(action):
    compare_safetensors(
        model_paths         =   action.get("model-paths"),
        report_file_path    =   action.get("report-file-path"),
        filter_keys         =   action.get("filter-keys", []),
        separator           =   action.get("separator", "@")
    )

def cmd_extract_keys(action):
    extract_keys(
        safetensors_path    =   action.get("safetensors-path"),
        report_file_path    =   action.get("report-file-path")
    )

def cmd_check_coverage(action):
    check_coverage(
        safetensors_path    =   action.get("safetensors-path"),
        filter_keys_path    =   action.get("filter-keys-path"),
        report_file_path    =   action.get("report-file-path")
    )

# --- Tensors handling commands ---
def cmd_compare_tensors(action):
    compare_tensors(
        safe_a_path         =   action.get("safe-a-path"),
        safe_b_path         =   action.get("safe-b-path"),
        report_file_path    =   action.get("report-file-path")
    )

def cmd_remove_tensors(action):
    remove_tensors(
        src_path            =   action.get("src-path"),
        dest_path           =   action.get("dest-path"),
        keys_path           =   action.get("keys-path")
    )

def cmd_sum_tensors(action):
    sum_tensors(
        model_a_path        =   action.get("model-path-a"),
        model_b_path        =   action.get("model-path-b"),
        dest_path           =   action.get("dest-path"),
        scale               =   action.get("scale", 0.5),
        mode                =   action.get("mode", "lerp")
    )

def cmd_alter_tensors(action):
    alter_tensors(
        src_path            =   action.get("src-path"),
        rules_path          =   action.get("rules-path"),
        dest_path           =   action.get("dest-path")
    )

def cmd_remove_nans(action):
    remove_nans(
        src_path            =   action.get("src-path"),
        dest_path           =   action.get("dest-path")
    )

# --- Lora handling commands ---
def cmd_diffusers_with_lora(action):
    diffusers_with_lora(
        base_path           =   action.get("base-path"),
        lora_path           =   action.get("lora-path"),
        dest_path           =   action.get("dest-path")
    )

COMMAND_FUNC = {
    #converters
    "checkpoint-to-safetensors" : cmd_checkpoint_to_safetensors,
    "diffusers-to-safetensors"  : cmd_diffusers_to_safetensors,
    "safetensors-to-diffusers"  : cmd_safetensors_to_diffusers,
    "shards-to-unique"          : cmd_shards_to_unique,
    "copy-diffusers"            : cmd_copy_diffusers_model,
    "init-safetensors"          : cmd_init_safetensors,
    #key handlers
    "check-limits"              : cmd_check_limits,
    "compare-safetensors"       : cmd_compare_safetensors,
    "extract-keys"              : cmd_extract_keys,
    "check-coverage"            : cmd_check_coverage,
    #tensor handlers
    "compare-tensors"           : cmd_compare_tensors,
    "remove-tensors"            : cmd_remove_tensors,
    "sum-tensors"               : cmd_sum_tensors,
    "alter-tensors"             : cmd_alter_tensors,
    "remove-nans"               : cmd_remove_nans,
    #lora handlers
    "diffusers-with-lora"       : cmd_diffusers_with_lora
}

def get_command(command):
    return COMMAND_FUNC.get(command)
