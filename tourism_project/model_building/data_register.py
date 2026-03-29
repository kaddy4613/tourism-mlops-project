from huggingface_hub import HfApi
import os

repo_id = "Kaddy4613/visit-tourism-dataset"
repo_type = "dataset"

# Use token from GitHub Secrets
api = HfApi(token=os.getenv("HF_TOKEN"))

folder_path = "tourism_project/data"
print("Files in folder:", os.listdir(folder_path))

api.upload_folder(
    folder_path=folder_path,
    repo_id=repo_id,
    repo_type=repo_type,
    commit_message="Updating dataset"
)

print("Upload complete.")
