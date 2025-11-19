# 1. Use a lightweight Linux (Slim) image with Python 3.9 installed
FROM python:3.9-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Set environment variables (show Python outputs instantly, avoid creating .pyc files)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 4. Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy all project code into the container
COPY . .

# 6. Expose the port FastAPI will run on
EXPOSE 8000

# 7. Command to run when the container starts
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
