
from huggingface_hub import HfApi
from huggingface_hub import login
import os

# Login (safe method)
login()

repo_id = "Kaddy4613/visit-tourism-dataset"
repo_type = "dataset"

# Initialize API client
api = HfApi()

# Debug: check files in folder
folder_path = "tourism_project/data"
print("Files in folder:", os.listdir(folder_path))

# Upload dataset (no repo creation needed now)
api.upload_folder(
    folder_path=folder_path,
    repo_id=repo_id,
    repo_type=repo_type,
    commit_message="Updating dataset"
)

print("Upload complete.")
