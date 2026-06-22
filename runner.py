
import json

from api import commands

def process_pipelines(pipelines_path: str):
    with open(pipelines_path, "r", encoding="utf-8") as f:
        pipe_list = json.load(f)

    for pipeline in pipe_list.get("pipelines", []):
        pipeline_path = pipeline.get("pipeline-path")
        enabled = pipeline.get("enabled", True)
        
        if enabled:
            print(f"\n🚀 Processing pipeline: {pipeline_path}")
            run_from_config(pipeline_path)
        else:
            print(f"\n⚠️ Skipping pipeline: {pipeline_path}")

def run_from_config(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    for action in config.get("actions", []):
        command = action.get("command")
        enabled = action.get("enabled", True)
        
        if enabled:
            command_func = commands.get_command(command)

            if command_func:
                print(f"\n🚀 Running command: {command}")
                command_func(action)
            else:
                print(f"\n[ERROR] Unknown command: {command}")
        else:
            print(f"\n⚠️ Skipping command: {command}")

if __name__ == "__main__":
    process_pipelines("pipelines.json")
