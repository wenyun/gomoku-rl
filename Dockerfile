# PyTorch image with CUDA 12.8, which has Blackwell (sm_100) support needed for B200 GPUs.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# A few system tools that are handy for long-running training (htop, tmux for attaching, git).
RUN apt-get update && apt-get install -y --no-install-recommends \
        git tmux htop vim less procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Source is bind-mounted at runtime so we can iterate without rebuilding.
CMD ["bash"]
