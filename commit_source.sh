#!/usr/bin/env bash
# Commit project source only (exclude datasets, checkpoints, run outputs).
set -euo pipefail

cd "$(dirname "$0")"

if ! git rev-parse --git-dir >/dev/null 2>&1; then
  echo "Not a git repository. Run: git init"
  exit 1
fi

# Stage everything, then let .gitignore drop excluded paths
git add -A

# Show what will be committed
echo "=== Staged files ==="
git diff --cached --name-only
echo ""
echo "=== Staged size (approx) ==="
git diff --cached --stat

read -r -p "Commit with message 'Initial source commit'? [y/N] " ans
if [[ "${ans,,}" != "y" ]]; then
  echo "Aborted. Staged files remain; run 'git reset' to unstage."
  exit 0
fi

git commit -m "$(cat <<'EOF'
Initial source commit.

Exclude datasets, model checkpoints, and experiment run outputs via .gitignore.
EOF
)"

git status
