#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p log
exec streamlit run app.py >> log/run.log 2>> log/run.log.err
