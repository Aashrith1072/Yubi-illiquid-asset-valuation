FROM python:3.12.4-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
COPY app.py .
COPY data.csv .
EXPOSE 8501
CMD ["sh", "-c", "python src/main_yubi.py && python tests/test_yubi.py"]