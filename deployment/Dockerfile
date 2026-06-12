# Use an official, lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy system requirements first to leverage Docker caching layers
COPY requirements.txt .

# Install dependencies cleanly without saving temporary cache files
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application workspace code
COPY . .

# Expose the standard Streamlit networking port
EXPOSE 8501

# Run the system application when the container launches
CMD ["python", "-m", "streamlit", "run", "api/app.py", "--server.port=8501", "--server.address=0.0.0.0"]