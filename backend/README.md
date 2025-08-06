# AI Career Architect - Backend
This directory contains the FastAPI backend for the AI Career Architect application.

## Setup and Installation
### 1. Create a Virtual Environment
It's highly recommended to use a virtual environment to manage project dependencies.

> On macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
> On Windows:
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install Dependencies
With your virtual environment activated, install all the required libraries from the requirements.txt file.
```bash
pip install -r backend/requirements.txt
```
### 3. Run the Application
Navigate to the backend directory and run the application using uvicorn.
```bash
cd backend
uvicorn main:app --reload
```
- `main`: Refers to the `main.py` file.

- `app`: Refers to the `app = FastAPI()` object inside main.py.

- `--reload`: This flag makes the server automatically restart whenever you save a file, which is very useful for development.

### 4. Access the API Documentation
Once the server is running, you can access the interactive API documentation (provided automatically by FastAPI) by navigating to one of the following URLs in your browser:

Swagger UI:
`http://127.0.0.1:8000/docs`