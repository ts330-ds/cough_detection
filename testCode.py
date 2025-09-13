from pathlib import Path

dataset_path = Path("dataset")
json_files = list(dataset_path.glob("*.json"))
webm_files = list(dataset_path.glob("*.webm"))

print("JSON files found:", json_files)
print("WEBM files found:", webm_files)
