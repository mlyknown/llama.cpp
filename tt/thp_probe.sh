#!/bin/bash
# Locate the Q4_R pp512 baseline gap (492/451 recorded vs ~358 today, same binary+model):
# A/B the THP mode on the Q4 pair, then try a fresh v3.1 build from the Mac worktree.
cd ~/rq4-bench
NEW=llama.cpp/build/bin/llama-bench
OLD=./llama-bench-v31

echo "=== THP=madvise (current), Q4 pair, 2 reps ==="
$OLD -m Qwen3-4B-Q4_R-v31.gguf -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'
$NEW -m Qwen3-4B-Q4_R.gguf    -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'

sudo sh -c 'echo always > /sys/kernel/mm/transparent_hugepage/enabled'
echo "=== THP=always, Q4 pair, 2 reps ==="
$OLD -m Qwen3-4B-Q4_R-v31.gguf -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'
$NEW -m Qwen3-4B-Q4_R.gguf    -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'
sudo sh -c 'echo madvise > /sys/kernel/mm/transparent_hugepage/enabled'

echo "=== fresh v3.1 build from mac worktree ==="
rsync_note="source must be pushed from mac: llama.cpp-v31 -> rq4-bench/llama-v31-src"
if [ -d llama-v31-src ]; then
  cmake --build llama-v31-src/build --target llama-bench -j 100 2>&1 | tail -1
  echo "--- fresh-v31 vs preserved, same model, 2 reps ---"
  ./llama-v31-src/build/bin/llama-bench -m Qwen3-4B-Q4_R-v31.gguf -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'
  $OLD -m Qwen3-4B-Q4_R-v31.gguf -t 64 -p 512 -r 2 2>/dev/null | grep -E '^\|'
fi
echo THP_AND_FRESH_DONE
