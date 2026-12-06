"""Run the four machine vision labs with one command."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
LABS = {
    "1": ("图像滤波与特征", ROOT / "实验一" / "filter_features.py"),
    "2": ("车道线检测", ROOT / "实验二" / "detect_lanes.py"),
    "3": ("手写学号识别", ROOT / "实验三" / "recognize.py"),
    "4": ("校园共享单车检测", ROOT / "实验四" / "detect_bicycles.py"),
}


def run_lab(number):
    name, script = LABS[number]
    print(f"\n正在运行实验 {number}  {name}", flush=True)
    completed = subprocess.run([sys.executable, "-u", str(script)], cwd=ROOT)
    if completed.returncode == 0:
        print(f"实验 {number} 完成，结果目录  {script.parent / '结果'}", flush=True)
    else:
        print(f"实验 {number} 失败，退出码 {completed.returncode}。请查看上方运行日志。",
              file=sys.stderr, flush=True)
    return completed.returncode == 0


def run_all():
    succeeded = []
    failed = []
    for number in LABS:
        if run_lab(number):
            succeeded.append(number)
        else:
            failed.append(number)
    print(f"\n全部实验运行结束，共 {len(LABS)} 项。")
    print(f"成功 {len(succeeded)} 项  {', '.join(succeeded) or '无'}")
    print(f"失败 {len(failed)} 项  {', '.join(failed) or '无'}")
    return int(bool(failed))


def menu():
    while True:
        print("\n机器视觉实验")
        for number, (name, _) in LABS.items():
            print(f"  {number}  {name}")
        print("  A  运行全部")
        print("  Q  退出")
        try:
            choice = input("请选择实验  ").strip().lower()
        except EOFError:
            return
        if choice == "q":
            return
        if choice == "a":
            run_all()
        elif choice in LABS:
            run_lab(choice)
        else:
            print("请输入 1–4、A 或 Q。")


def main():
    parser = argparse.ArgumentParser(description="运行机器视觉课程实验")
    parser.add_argument("lab", nargs="?", choices=(*LABS, "all"), type=str.lower,
                        help="选择实验编号或 all，省略时打开菜单")
    args = parser.parse_args()
    try:
        if args.lab == "all":
            return run_all()
        if args.lab is not None:
            return int(not run_lab(args.lab))
        menu()
    except KeyboardInterrupt:
        print("\n运行已中断。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
