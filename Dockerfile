FROM ubuntu:22.04

LABEL maintainer="Sarder Lab <anish.tatke@ufl.edu>"
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# --- Base OS & toolchain ---
RUN apt-get update && \
    apt-get install -y --no-install-recommends software-properties-common gnupg ca-certificates && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get dist-upgrade -y && \
    apt-get install -y --no-install-recommends \
      # Build & VCS
      build-essential cmake autoconf automake libtool pkg-config git curl wget unzip \
      # Python 3.12 toolchain
      python3.12 python3.12-dev python3.12-venv \
      # Image/video deps (Pillow/OpenCV wheels)
      libjpeg-turbo8-dev zlib1g-dev libpng-dev libopenjp2-7-dev libtiff5 libtiff-dev \
      libfreetype6-dev libwebp-dev libopenexr-dev \
      ffmpeg libsm6 libxext6 libxrender1 libx11-6 \
      # XML (lxml wheels)
      libxml2-dev libxslt1-dev \
      # SSL / crypto / FFI
      libssl-dev libffi-dev \
      # HDF5 stack (h5py & friends)
      libhdf5-dev \
      # Networking / curl dev headers
      libcurl4-openssl-dev libexpat1-dev \
      # Optional: memcached client headers (your prior image included it)
      libmemcached-dev \
    && rm -rf /var/lib/apt/lists/*

# Make python3.12 the default and bootstrap pip
RUN ln -sf /usr/bin/python3.12 /usr/bin/python && \
    ln -sf /usr/bin/python3.12 /usr/bin/python3 && \
    curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && \
    python /tmp/get-pip.py && rm -f /tmp/get-pip.py && \
    ln -sf /usr/local/bin/pip /usr/bin/pip

# Show tool versions
RUN which python && python --version && pip --version

# Workspace
ENV APP_DIR=/opt/SC_seg_interactive
WORKDIR $APP_DIR
COPY . $APP_DIR/

# Upgrade base tooling and install your package into system Python (no conda)
RUN pip install --upgrade "pip<25" "setuptools<81" wheel && \
    pip install . && \
    python -c "import sys; print('Python OK:', sys.version)" && \
    pip freeze

# Validate Slicer CLI discovery if this is part of your flow
WORKDIR $APP_DIR/SC_seg/cli
RUN python -m slicer_cli_web.cli_list_entrypoint --list_cli && \
    python -m slicer_cli_web.cli_list_entrypoint GlomSegmentation --help

WORKDIR $APP_DIR
ENTRYPOINT ["/bin/bash", "docker-entrypoint.sh"]