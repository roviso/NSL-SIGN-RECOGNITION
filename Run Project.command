#!/bin/bash
cd "$(dirname "$0")" || exit 1
./run.sh all && open results/index.html
