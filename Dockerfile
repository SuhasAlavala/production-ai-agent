# Dockerfile — one image, shared by both the API and the UI

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code.
COPY step2.py api.py app.py ./

# Default command. Docker Compose overrides this per service,
# but this makes the image useful on its own (it runs the API).
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
