FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# train.csv is copied; *.pkl is excluded via .dockerignore — train during build
RUN python train.py

ENV FLASK_DEBUG=false
ENV FLASK_HOST=0.0.0.0
ENV PORT=5000

EXPOSE 5000

CMD ["python", "app.py"]
