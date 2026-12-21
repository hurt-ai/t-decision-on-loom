# Loom judge service: the library, the package, the vendor's adapter file and tokenizer are mounted, not baked in
# (libloom_text_embed needs glibc >= 2.38). Python packages pinned to the vendor adapter image's versions.
FROM ubuntu:26.04
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir numpy==2.5.5 transformers==5.27.0 tokenizers==0.23.3 \
       httpx==0.29.0 jinja2==3.1.6
COPY judge_service.py /app/judge_service.py
ENTRYPOINT ["/venv/bin/python", "/app/judge_service.py"]
