#!/bin/bash
# 一键安装 Claude Code（走 DeepSeek Anthropic 兼容接口，适配国内服务器）
#
# 用法（任意新服务器，root 执行）：
#   DEEPSEEK_API_KEY=sk-xxx bash setup_claude_code.sh
#
# key 获取顺序：环境变量 DEEPSEEK_API_KEY > 本机已有 ~/.claude/settings.json。
# 幂等：已装过会跳过；重复执行会刷新配置。全程国内镜像（npmmirror），
# 不依赖 Anthropic 官方网络（国内被墙）。
set -e

REGISTRY_MIRROR="https://registry.npmmirror.com"
BASE_URL="https://api.deepseek.com/anthropic"

# ── 0. API key（不写死在脚本里）───────────────────────────────
AUTH_TOKEN="${DEEPSEEK_API_KEY:-}"
if [ -z "$AUTH_TOKEN" ] && [ -f ~/.claude/settings.json ]; then
    AUTH_TOKEN=$(node -e "try{console.log(require(process.env.HOME+'/.claude/settings.json').env.ANTHROPIC_AUTH_TOKEN||'')}catch(e){console.log('')}" 2>/dev/null)
fi
if [ -z "$AUTH_TOKEN" ]; then
    echo "错误：未找到 DeepSeek API key。"
    echo "用法：DEEPSEEK_API_KEY=sk-xxx bash setup_claude_code.sh"
    exit 1
fi

# ── 1. node（claude-code 需要 node >= 18）──────────────────────
if command -v node >/dev/null 2>&1 && [ "$(node -p 'process.versions.node.split(".")[0]')" -ge 18 ]; then
    echo "[1/4] node 已就绪: $(node --version)"
else
    echo "[1/4] 安装 node（npmmirror 二进制，自动选最新 v22）..."
    NODE_VER=$(curl -fsSL -m 20 "https://nodejs.org/dist/index.json" \
        | python3 -c "import json,sys; vs=[v['version'] for v in json.load(sys.stdin) if v['version'].startswith('v22.')]; print(sorted(vs,key=lambda s:[int(x) for x in s[1:].split('.')])[-1])" \
        2>/dev/null || echo "v22.23.5")
    echo "  node 版本: $NODE_VER"
    cd /usr/local
    curl -fsSL "$REGISTRY_MIRROR/-/binary/node/$NODE_VER/node-$NODE_VER-linux-x64.tar.xz" \
        | tar -xJ --strip-components=1
    node --version && npm --version
fi

# ── 2. claude-code ────────────────────────────────────────────
if command -v claude >/dev/null 2>&1; then
    echo "[2/4] claude-code 已安装: $(claude --version)"
else
    echo "[2/4] 安装 claude-code（npmmirror）..."
    npm config set registry "$REGISTRY_MIRROR"
    npm install -g @anthropic-ai/claude-code
fi

# ── 3. 中转配置（DeepSeek 接口，与 Mac 端 cc-switch 同款）──────
echo "[3/4] 写入中转配置..."
mkdir -p ~/.claude
ENV_BLOCK='{
    "ANTHROPIC_BASE_URL": "'$BASE_URL'",
    "ANTHROPIC_AUTH_TOKEN": "'$AUTH_TOKEN'",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-4-5",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL_NAME": "deepseek-v4-flash",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "claude-opus-5",
    "ANTHROPIC_DEFAULT_OPUS_MODEL_NAME": "deepseek-v4-pro",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-5",
    "ANTHROPIC_DEFAULT_SONNET_MODEL_NAME": "deepseek-v4-pro"
}'
export ENV_BLOCK
node - <<'NODEEOF'
const fs = require('fs');
const os = require('os');
const path = require('path');
const p = path.join(os.homedir(), '.claude', 'settings.json');
const cfg = fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, 'utf8')) : {};
const env = Object.assign(cfg.env || {}, JSON.parse(process.env.ENV_BLOCK));
cfg.env = env;
cfg.model = cfg.model || 'haiku';
fs.mkdirSync(path.dirname(p), { recursive: true });
fs.writeFileSync(p, JSON.stringify(cfg, null, 2));
console.log('  settings.json 已更新');
NODEEOF

# ── 4. 验证 ───────────────────────────────────────────────────
echo "[4/4] 验证..."
claude --version
echo "安装完成。直接运行: claude"
