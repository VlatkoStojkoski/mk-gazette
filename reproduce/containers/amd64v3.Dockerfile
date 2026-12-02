# The build the earlier 300-dpi pass (reader `tesseract_300`) ran on: Ubuntu 26.04 x86-64 with the amd64v3 package
# variants (AVX2), the build its machines installed. A plain amd64 Tesseract differs in a fraction of a percent of words.
#   docker build --platform linux/amd64 -f reproduce/containers/amd64v3.Dockerfile -t mk-gazette-amd64v3 .
FROM --platform=linux/amd64 ubuntu:26.04
RUN echo 'APT::Architecture-Variants "amd64v3";' > /etc/apt/apt.conf.d/99variants \
    && apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \
      tesseract-ocr=5.5.0-1build1 libtesseract5=5.5.0-1build1 libleptonica6=1.86.0-1 \
      tesseract-ocr-mkd=1:4.1.0-2build1 tesseract-ocr-osd=1:4.1.0-2build1 tesseract-ocr-sqi=1:4.1.0-2build1 \
      poppler-utils=26.01.0-2ubuntu0.3 python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv && /venv/bin/pip install -q pymupdf==2.1 pillow==13.0.0 numpy==2.5.5
ENV PATH=/venv/bin:$PATH OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1
