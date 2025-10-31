# This Dockerfile is used to generate the docker image dsarchive/histomicstk
# This docker image includes the HistomicsTK python package along with its
# dependencies.
#

FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04
LABEL com.nvidia.volumes.needed="nvidia_driver"

LABEL maintainer="Sarder Lab - <anish.tatke@ufl.edu>"

RUN echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! STARTING THE BUILD !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
ENV PIP_ONLY_BINARY=:all:

# Remove bad/stale CUDA repo (defensive)
RUN test ! -f /etc/apt/sources.list.d/cuda.list || rm /etc/apt/sources.list.d/cuda.list

RUN apt-get update && \
    apt-get install --yes --no-install-recommends software-properties-common gnupg ca-certificates && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get --yes --no-install-recommends -o Dpkg::Options::="--force-confdef" -o Dpkg::Options::="--force-confold" dist-upgrade && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      # Build & VCS
      build-essential cmake autoconf automake libtool pkg-config git curl wget unzip \
      # Python 3.12 toolchain
      python3.12 python3.12-dev python3.12-venv \
      # (Optional) Qt if any PyQt usage is triggered in CLIs
      python3-pyqt5 \
      # Imaging/video/X for Pillow/OpenCV wheels
      libjpeg-turbo8-dev zlib1g-dev libpng-dev libopenjp2-7-dev libtiff5 libtiff-dev \
      libfreetype6-dev libwebp-dev libopenexr-dev \
      ffmpeg libsm6 libxext6 libxrender1 libx11-6 \
      # XML (lxml)
      libxml2-dev libxslt1-dev \
      # SSL / FFI
      libssl-dev libffi-dev \
      # HDF5 (h5py & friends)
      libhdf5-dev \
      # Curl headers
      libcurl4-openssl-dev libexpat1-dev \
      # Optional: memcached client headers (kept for parity with earlier images)
      libmemcached-dev && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! CHECKPOINT !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

WORKDIR /
# Make Python 3.12 default + pip
RUN rm -f /usr/bin/python /usr/bin/python3 && \
    ln -sf /usr/bin/python3.12 /usr/bin/python && \
    ln -sf /usr/bin/python3.12 /usr/bin/python3 && \
    curl -sS https://bootstrap.pypa.io/get-pip.py -o get-pip.py && \
    python get-pip.py && \
    rm get-pip.py && \
    ln -sf /usr/local/bin/pip /usr/bin/pip

RUN which python && python --version && pip --version

ENV build_path=/opt/build

# Project files (Slicer CLI plugin source)
ENV app_path=/opt/GlomSegmentation
RUN mkdir -p $app_path
WORKDIR $app_path
COPY . $app_path/

# Robust, offline-style install of torch 2.9.0 (cu126)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
ENV PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10

# # 1) Download wheels separately (retriable + resumable with cache mounts, if BuildKit is on)
# RUN --mount=type=cache,target=/root/.cache/pip \
#     mkdir -p /wheels && \
#     pip download \
#       --extra-index-url ${TORCH_INDEX_URL} \
#       --only-binary=:all: --prefer-binary \
#       --progress-bar off \
#       torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
#       -d /wheels && \
#     ls -lh /wheels

# # 2) Install from local wheels (no network)
# RUN pip install --no-index --find-links=/wheels torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 && \
#     rm -rf /wheels

# Install the rest from setup.py (your package deps)
RUN pip install --no-cache-dir --upgrade pip "setuptools<81" wheel setuptools-scm && \
    pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
        torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 && \
    pip install . && \
    pip list --format=freeze > /tmp/requirements.txt && \
    rm -rf /root/.cache/pip

# Slicer CLI discovery smoke tests
WORKDIR $app_path/GlomSegmentation/cli
RUN python -m slicer_cli_web.cli_list_entrypoint --list_cli && \
    python -m slicer_cli_web.cli_list_entrypoint DA_Glom_Segmentation --help

ENTRYPOINT ["/bin/bash", "docker-entrypoint.sh"]