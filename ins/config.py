"""工程路径配置：所有脚本只从这里取数据目录。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "01 示例数据"
DATA_DIR_CART = PROJECT_ROOT / "data" / "02 小推车实验数据"
OUT_DIR = PROJECT_ROOT / "out"
