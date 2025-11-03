# Base: lightweight Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source code
COPY . .

# Set environment variable
ENV PYTHONPATH=/app

# Expose the port for the FastAPI server
EXPOSE 8000

# Default command (will be overridden by docker-compose and docker run)
CMD ["echo", "Container build complete!"]