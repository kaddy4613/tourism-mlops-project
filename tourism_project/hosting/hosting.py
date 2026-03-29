
from huggingface_hub import HfApi
import os

api = HfApi(token=os.getenv("HF_TOKEN"))

api.upload_folder(
    folder_path="tourism_project/deployment",   # unchanged
    repo_id="Kaddy4613/visit-tourism-app",      # ✅ changed
    repo_type="space",                          # unchanged
    path_in_repo="",                            # unchanged
)
