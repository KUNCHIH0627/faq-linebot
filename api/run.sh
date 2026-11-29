#!/usr/bin/env bash
# Linux / macOS 啟動：  ./run.sh
cd "$(dirname "$0")"
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7777}"
