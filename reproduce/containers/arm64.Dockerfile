# The build the 200-dpi renders, stock Tesseract and the fine-tuned Tesseract ran on: Ubuntu 26.04 on arm64 (Graviton).
# Tesseract's words and confidences depend on the exact binary build, and MuPDF's anti-aliasing on the CPU architecture,
# so byte-identical output needs this image. On an x86 host, run it under QEMU (qemu-user-binfmt); it is slow.
#   docker build --platform linux/arm64 -f reproduce/containers/arm64.Dockerfile -t mk-gazette-arm64 .
FROM --platform=linux/arm64 ubuntu:26.04
RUN apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \
      tesseract-ocr=5.5.0-1build1 libtesseract5=5.5.0-1build1 libleptonica6=1.86.0-1 \
      tesseract-ocr-mkd=1:4.1.0-2build1 tesseract-ocr-osd=1:4.1.0-2build1 tesseract-ocr-sqi=1:4.1.0-2build1 \
      poppler-utils=26.01.0-2ubuntu0.3 python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv && /venv/bin/pip install -q pymupdf==2.1 pillow==13.0.0 numpy==2.5.5
ENV PATH=/venv/bin:$PATH OMP_THREAD_LIMIT=1
