"""Generate original, disjoint arithmetic examples for plumbing checks only."""

import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parents[1] / "data"
    directory.mkdir(exist_ok=True)
    for split, start, count in [("train", 10, 256), ("val", 1000, 32)]:
        path = directory / f"demo_{split}.jsonl"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        with path.open("w") as file:
            for i in range(start, start + count):
                a, b = i, i % 17 + 2
                messages = [
                    {"role": "system", "content": "你是一个回答准确、简洁的中文助手。"},
                    {"role": "user", "content": f"仓库原有 {a} 件商品，又收到 {b} 件。现在共有多少件？写出算式和答案。"},
                    {"role": "assistant", "content": f"{a} + {b} = {a + b}，现在共有 {a + b} 件商品。"},
                ]
                file.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    (directory / "README.md").write_text(
        "# 流程验证数据\n\n由 `scripts/prepare_demo_data.py` 原创生成，train 256 条、val 32 条，"
        "问题互不重复。仅验证训练、保存恢复和量化链路；不能用来宣称通用能力提升。"
        "未使用现有测评集。正式训练请指定独立的业务 train/val JSONL。\n")


if __name__ == "__main__":
    main()
