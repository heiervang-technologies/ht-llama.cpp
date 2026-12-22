#!/usr/bin/env bash
# Run from a clean candidate branch. Leave the original branch intact.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
test -z "$(git status --porcelain)" || { echo "Dirty checkout" >&2; exit 1; }
old=$(cat scripts/ht/base)
git merge-base --is-ancestor "$old" HEAD
git fetch --no-tags https://github.com/ggml-org/llama.cpp.git refs/heads/master
new=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor "$old" "$new"
if [[ "$new" == "$old" ]]; then
    echo "Already based on $new"
    exit 0
fi
dst="$HOME/worktrees/ht-sync-${new:0:12}"
git worktree add -b "ht-sync/${new:0:12}" "$dst" HEAD
cd "$dst"
git rebase --onto "$new" "$old"
echo "$new" > scripts/ht/base
git commit -m "ht: record upstream $new" -- scripts/ht/base
git diff --check "$new"
git diff --stat "$new"
echo "Candidate in $dst. Run scripts/ht/README.md gates before promotion."
