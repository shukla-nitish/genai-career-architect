from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import FileResponse

import os

from main import FILES_DIR

files_router = APIRouter(prefix="/files", tags=["File Fetcher for Resume/Cover Letter"])

# @files_router.get("/")
# def list_files():
#     return os.listdir(FILES_DIR)

@files_router.get("/{file_id}")
def serve_file(file_id: str):
    file_path = os.path.join(FILES_DIR, file_id)
    print(f"==================================== Exporting {file_path} ================================")
    return FileResponse(file_path, media_type="application/pdf")