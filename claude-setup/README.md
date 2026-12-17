# Claude Code setup

Remote tools can't write into `.claude/`, so the project settings live here. Install them once:

```bash
cd ~/Documents/MSCIT/"Computer Vision"/NSL-Sign-Recognition
bash claude-setup/install.sh
```

What gets installed:
- `.claude/settings.json`: permissions (asks before editing notebooks/report or installing packages; never reads raw videos or model weights)
- `.claude/commands/`: `/debug`, `/explain`, `/check-brief`, `/proofread`, `/log-ai-use`

`CLAUDE.md` describes the project, experiment plan and evidence requirements.
