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

## 验收操作

1. 在 VS Code 打开仓库文件夹，打开 PowerShell 终端并运行下面的命令。当前设备已配置 `cq` 时，可以直接运行。

   ```powershell
   $python = Join-Path $env:LOCALAPPDATA 'MachineVisionEnvs/cq/Scripts/python.exe'
   & $python .\run.py
   ```

2. 老师指定某个实验时，输入 `1`–`4` 后回车。若要一次演示四项，输入 `A`。每项结束后，终端会显示结果目录并返回菜单。输入 `Q` 退出。
3. 在 VS Code 的资源管理器中打开对应的 `结果/` 目录，按原图文件名找到结果。可用下表中的文件和方法说明回答提问。

| 菜单项 | 可以展示的结果 | 可以说明的原理 |
| --- | --- | --- |
| [1　图像滤波与特征](实验一) | 两种滤波图、RGB 直方图和 `LBP纹理.npy` | Sobel 结合两个方向的梯度，LBP 比较中心像素与八邻域 |
| [2　车道线检测](实验二) | `车道线.jpg`、`车道线.json` | 用颜色和道路区域筛选边缘，再用概率霍夫变换找线段 |
| [3　手写学号识别](实验三) | `分割与识别.jpg`、`学号.txt` 和 MNIST 测试统计 | 分割单个数字、归一化为 28×28，再用 CNN 分类 |
| [4　校园共享单车检测](实验四) | `共享单车.jpg`、`整图基线.jpg`、`检测结果.json` | YOLO 定位自行车，使用颜色筛选共享单车，再合并重复框 |

可在验收前用 `& $python .\run.py all` 预跑四项，检查汇总为成功 4 项。已激活 `cq` 时可直接输入 `python run.py` 或 `python run.py all`。单项也可以用 `python run.py 2` 直接运行。

实验三默认加载仓库中的 CNN 权重。需要复训时可单独运行 `& $python 实验三/recognize.py --train`。实验四首次运行时下载并校验 COCO 预训练权重，之后使用本地缓存。两项实验的下载缓存都位于 `%LOCALAPPDATA%/MachineVisionData`。
