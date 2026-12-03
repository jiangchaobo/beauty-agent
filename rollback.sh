#!/usr/bin/env bash
# 灰度回滚：一键切回上一版本。回滚触发条件见 README。
# 用法：
#   ./rollback.sh shadow     # 切影子模式（只跑不返回）
#   ./rollback.sh full       # 恢复正常
#   ./rollback.sh prompt classifier v1.0.0   # Prompt 回滚到指定版本
set -euo pipefail

ACTION="${1:-}"
shift || true

case "$ACTION" in
  shadow)
    export ROLLOUT_MODE=shadow
    echo "已切影子模式（本进程内生效）。生产环境需同步修改配置中心/环境变量并重启。"
    ;;
  full)
    export ROLLOUT_MODE=full
    echo "已恢复正常模式。"
    ;;
  prompt)
    NAME="${1:-}"
    VERSION="${2:-}"
    if [[ -z "$NAME" || -z "$VERSION" ]]; then
      echo "用法: ./rollback.sh prompt <classifier|answer> <version>"
      exit 1
    fi
    META="prompts/${NAME}/meta.json"
    python3 - "$META" "$VERSION" <<'PY'
import json, sys
path, version = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as f:
    meta = json.load(f)
if version not in [h["version"] for h in meta["history"]]:
    print(f"错误：版本 {version} 不在历史中")
    sys.exit(1)
meta["current"] = version
with open(path, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"Prompt {path} 已回滚到 {version}")
PY
    ;;
  *)
    echo "用法: ./rollback.sh {shadow|full|prompt <name> <version>}"
    exit 1
    ;;
esac
