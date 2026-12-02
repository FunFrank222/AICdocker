# 步骤1: 选择一个包含CUDA 11.8的PyTorch 2.0.1基础镜像
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# 步骤2: 设置环境变量，避免一些交互式提问
ENV DEBIAN_FRONTEND=noninteractive

# 步骤3: 安装系统依赖（如OpenCV和文本编辑器sed）
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    sed \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 步骤4: 设置工作目录
WORKDIR /project

# 步骤5: 复制并安装Python依赖
COPY requirements.txt .
RUN sed -i '/^torch==/d;/^torchvision==/d;/^torchaudio==/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 步骤6: 复制所有项目文件到工作目录
# 这会把 AIC-2025...源代码文件夹 和 pretrained_models 文件夹都复制进去
COPY . .

# 步骤7: 赋予执行脚本权限
RUN chmod +x run.sh

# 步骤8: 设置默认启动命令
CMD ["/bin/bash"]