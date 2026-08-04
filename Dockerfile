FROM python:3.11-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file first
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r --index-url
https://download.pytorch.org/whl/cpu
torch==2.9.0
RUN grep -v "^torch=="
requirements.txt>
requirements-no-torch.txt && \
  pip install --no-cache-dir -r
requirements-no-torch.txt

# Copy the entire project
COPY . .

# Expose Streamlit's port
EXPOSE 8501

# Run Streamlit
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
