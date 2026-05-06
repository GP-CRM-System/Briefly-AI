FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose the FastAPI port (Hugging Face defaults to 7860)
EXPOSE 7860

# Command to run the API
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]