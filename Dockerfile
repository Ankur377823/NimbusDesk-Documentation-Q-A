FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# install dependencies first, so this layer is reused when only code changes
COPY requirements.txt .
# This image's OpenSSL 3.5 opens TLS connections with a large post-quantum handshake.
# From some networks (seen on an Azure VM) pypi.org never answers it, so pip times out.
# For the install step only, use the classic key-exchange groups instead.
RUN printf 'openssl_conf = openssl_init\n[openssl_init]\nssl_conf = ssl_sect\n[ssl_sect]\nsystem_default = system_default_sect\n[system_default_sect]\nGroups = X25519:prime256v1:secp384r1\n' > /tmp/pip-openssl.cnf \
    && OPENSSL_CONF=/tmp/pip-openssl.cnf pip install --no-cache-dir -r requirements.txt \
    && rm /tmp/pip-openssl.cnf

COPY src ./src
COPY scripts ./scripts
COPY ui ./ui

EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]