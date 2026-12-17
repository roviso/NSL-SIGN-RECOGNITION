#!/usr/bin/env bash
# Installs the Claude Code project settings and slash commands for this project.
# Run once from the project folder:  bash claude-setup/install.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p .claude/commands
cp claude-setup/settings.json .claude/settings.json
cp claude-setup/commands/*.md .claude/commands/
echo "Done. Open this folder in Claude Code; it will read CLAUDE.md and the /debug, /explain, /check-brief, /proofread and /log-ai-use commands."
