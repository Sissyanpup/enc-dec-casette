FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ofdm_qam64.py .

RUN mkdir -p /data

VOLUME ["/data"]

ENTRYPOINT ["python", "ofdm_qam64.py"]
CMD ["test"]
