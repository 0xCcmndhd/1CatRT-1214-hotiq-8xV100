#!/usr/bin/env bash
# make check: scan the tree for secrets, private paths and stray build artefacts.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
fail=0
say() { echo "check: $*"; }

# 1. secret-shaped strings (tokens, keys, LAN addresses, private paths, host names)
PAT='github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|192\.168\.[0-9]+\.[0-9]+|/home/[a-z]|api[_-]?key[[:space:]]*=[[:space:]]*["'"'"'][^"'"'"']{8,}|password[[:space:]]*=[[:space:]]*["'"'"'][^"'"'"']{8,}'
# only our files: the upstream vLLM tree has example IPs and dummy keys in its docs
OURS="hotiq-1214 README.md NOTICE TODO.md Makefile .github/workflows/hotiq-1214.yml"
hits=$(grep -rInE "$PAT" $OURS --exclude-dir=__pycache__ --exclude=check_secrets.sh 2>/dev/null | grep -v -E "tokenizer|num_speculative_tokens|token path|token data|token reuse|token cache|tokens" | head -20)
if [ -n "$hits" ]; then echo "$hits"; say "FAIL: secret-shaped strings found"; fail=1; else say "ok: no secret-shaped strings"; fi

# 2. no private notes, backups, bytecode or compiled libraries tracked
bad=$(git ls-files | grep -E '(^|/)private/|\.orig$|\.pyc$|\.so$|__pycache__' | head -10)
if [ -n "$bad" ]; then echo "$bad"; say "FAIL: private/backup/binary files tracked"; fail=1; else say "ok: no private/, .orig, .pyc or .so tracked"; fi

# 3. the overlay manifest is consistent
python3 - <<'EOF' || fail=1
import hashlib, os
O = "hotiq-1214"
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(O, "MANIFEST")) if l.strip() and not l.startswith("#")]
for rel, base, new in rows:
    p = os.path.join(O, "files", rel)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h == new, f"{rel}: files/ sha mismatch"
print(f"check: ok: MANIFEST consistent ({len(rows)} files)")
EOF

# 4. every file under hotiq-1214/ is tracked (the upstream .gitignore ignores MANIFEST and build/)
untracked=$(git status --ignored --short hotiq-1214 | grep -E '^(\?\?|!!)' | head -10)
if [ -n "$untracked" ]; then echo "$untracked"; say "FAIL: untracked or ignored files under hotiq-1214/"; fail=1; else say "ok: every file under hotiq-1214/ is tracked"; fi

exit $fail
