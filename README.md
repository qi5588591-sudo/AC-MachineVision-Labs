# 机器视觉课程实验

四项实验分别使用各目录 `图片/` 中的实拍图像。程序默认把结果按原图文件名写入同目录的 `结果/`。各实验的运行方法、结果与分析见对应说明。

## 配置 cq 环境

Windows 和 Python 3.12 下，在仓库根目录运行。环境目录名 `cq` 使用姓名拼音首字母，PyTorch 使用 CPU 版本。

```powershell
$cq = Join-Path $env:LOCALAPPDATA 'MachineVisionEnvs/cq'
python -m venv $cq
$python = Join-Path $cq 'Scripts/python.exe'
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt --index-url https://pypi.org/simple
& $python -m pip check
```

## 运行实验

| 实验 | 在仓库根目录运行 |
| --- | --- |
| [一　图像滤波与特征](实验一) | `& $python 实验一/filter_features.py` |
| [二　车道线检测](实验二) | `& $python 实验二/detect_lanes.py` |
| [三　手写学号识别](实验三) | `& $python 实验三/recognize.py` |
| [四　校园共享单车检测](实验四) | `& $python 实验四/detect_bicycles.py` |

实验三默认加载仓库中的 CNN 权重。使用 `--train` 可下载 MNIST 并重新训练。实验四首次运行时下载并验证 COCO 预训练权重。两项实验的下载缓存都位于 `%LOCALAPPDATA%/MachineVisionData`。
