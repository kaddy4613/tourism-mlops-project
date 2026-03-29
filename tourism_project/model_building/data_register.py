from huggingface_hub import HfApi, login
import os

# Authenticate with HF token
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise ValueError("HF_TOKEN environment variable is not set")

login(token=hf_token)

repo_id = "Kaddy4613/visit-tourism-dataset"
repo_type = "dataset"

api = HfApi()

folder_path = "tourism_project/data"
print("Files in folder:", os.listdir(folder_path))

api.upload_folder(
    folder_path=folder_path,
    repo_id=repo_id,
    repo_type=repo_type,
    commit_message="Updating dataset"
)

print("Upload complete.")
