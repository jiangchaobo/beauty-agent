"""知识库数据校验：替换真实数据后先跑此脚本，确保字段结构正确再上线。

运行：python validate_data.py
可通过环境变量 KNOWLEDGE_PATH / STORES_PATH 指向自定义文件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from config import settings

KB_REQUIRED = {"id", "title", "category", "content", "suitable", "risk_level", "reference_price"}
STORE_REQUIRED = {"id", "name", "address", "phone", "hours"}
VALID_RISK = {"低", "中", "高"}


def check(path: str, required: set[str], label: str) -> list[str]:
    errors: list[str] = []
    p = Path(path)
    if not p.exists():
        return [f"{label}: 文件不存在 {path}"]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{label}: JSON 非法 {exc}"]
    if not isinstance(data, list) or not data:
        return [f"{label}: 必须是非空数组"]
    ids = set()
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            errors.append(f"{label}[{i}]: 不是对象")
            continue
        missing = required - set(item)
        if missing:
            errors.append(f"{label}[{i}]: 缺字段 {sorted(missing)}")
        if "id" in item:
            if item["id"] in ids:
                errors.append(f"{label}[{i}]: id 重复 {item['id']}")
            ids.add(item["id"])
        if label == "knowledge" and item.get("risk_level") not in VALID_RISK:
            errors.append(f"{label}[{i}]: risk_level 须为 低/中/高，实际 {item.get('risk_level')}")
        if label == "knowledge" and not isinstance(item.get("suitable"), list):
            errors.append(f"{label}[{i}]: suitable 须为数组")
    return errors


def main() -> None:
    errors = check(settings.knowledge_path, KB_REQUIRED, "knowledge")
    errors += check(settings.stores_path, STORE_REQUIRED, "stores")
    if errors:
        print("数据校验失败：")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    kb = json.loads(Path(settings.knowledge_path).read_text(encoding="utf-8"))
    print(f"数据校验通过：知识库 {len(kb)} 条，门店数据字段完整。")
    print("提示：示例数据中的地址/电话/价格均为占位值，上线前须替换为真实信息。")


if __name__ == "__main__":
    main()
