FROM python:3.12-slim

WORKDIR /app_root

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./model ./model
COPY ./app ./app
COPY ./frontend ./frontend

EXPOSE 8000
EXPOSE 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
