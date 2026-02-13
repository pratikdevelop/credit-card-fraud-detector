# Multi-stage Docker build for fraud detection API

# Stage 1: Training
FROM python:3.9-slim AS trainer

WORKDIR /app

# Install training dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy training code
COPY fraud_detection_realtime.py .

# Train the model
RUN python fraud_detection_realtime.py

# Stage 2: Production
FROM python:3.9-slim

WORKDIR /app

# Install production dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY fraud_api.py .

# Copy trained model from trainer stage
COPY --from=trainer /app/fraud_model.pkl .

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:5000/health').raise_for_status()" || exit 1

# Run the API
CMD ["python", "fraud_api.py"]
