# Loom Orchestration - Repository Guide

This repository uses **Loom** for AI-powered development orchestration.

---

## ⚠️ COMPUTE RESOURCE GUIDELINES

**CRITICAL**: Local machine (localhost) is NOT a compute platform!

### Where to Run Different Tasks

**✅ Run Locally (Safe)**:
- Code editing and file operations
- Git operations (commit, push, pull)
- Quick tests (`pytest tests/test_foo.py -k specific_test`)
- Documentation updates
- Installing dependencies (`uv sync`)

**❌ NEVER Run Locally (Will Melt CPU)**:
- Nash equilibrium analysis (`compute_nash.py`, `compute_nash_v2.py`)
- Evolution experiments (`run_evolution.py` with large populations)
- Training runs (any `train_*.py` script)
- Large-scale tournaments or benchmarks
- Parallel experiments (multiple scenarios at once)

**🚀 Use Remote Servers Instead**:

Available compute hosts are listed in `.env` (gitignored — see `.env.example` for the structure). Hosts come and go (cloud rentals, lab clusters, personal machines), so the inventory is local to each clone. Common slots:

- `COMPUTE_HOST_PRIMARY` — personal CPU host (e.g., a Mac Studio). Default for evolution, Nash analysis, P3 sweeps. The Bucket Brigade env is CPU-bound; parallelism is the win, not GPU.
- `COMPUTE_HOST_CLUSTER` — lab cluster slot (e.g., `alc-*`). GPU-class but the env doesn't benefit much from GPU.
- `COMPUTE_HOST_LAMBDA` / `COMPUTE_HOST_GCP` — rented cloud instances.

Agents should `source .env`, pick the first non-empty option in priority order, and verify the host resolves before launching work: `ssh -o BatchMode=yes -o ConnectTimeout=5 $HOST echo ok`.

**How to Use Remote Servers**:

```bash
source .env
HOST="$COMPUTE_HOST_PRIMARY"  # or whichever fits the workload

# SSH in
ssh "$HOST"

# Repo path on the remote varies — check ~/GitHub/bucket-brigade first, fall back to ~/bucket-brigade.
cd ~/GitHub/bucket-brigade  # or ~/bucket-brigade
git pull

# Run heavy computation in tmux for persistence
tmux new -s experiment
uv run python experiments/scripts/compute_nash_v2.py ...

# Detach: Ctrl+B, D
# Reattach later: tmux attach -s experiment
```

**One-time setup gotchas (if you are provisioning a fresh remote on macOS):**

- Non-interactive SSH PATH is bare. In scripted SSH commands, prepend:
  `export PATH="/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"`.
- `uv` creates venvs without `pip` by default. To use the canonical
  `bucket-brigade-core/build.sh` Rust extension build (which calls
  `python -m pip install -e . --no-build-isolation`), first seed pip into
  the venv: `uv pip install pip`.
- Rust build env vars (see `bucket-brigade-core/build.sh`):
  `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`, `RUSTC_WRAPPER=` (unset any sccache wrapper).
- After a rebase that touches `bucket-brigade-core/src/`, `pytest` will fail
  loudly via the `tests/conftest.py` staleness check if the installed `.so` is
  older than the Rust sources. Fix: `bash bucket-brigade-core/build.sh`.
  Escape hatch (CI / mtime-unreliable environments):
  `BUCKET_BRIGADE_ALLOW_STALE_RUST=1`.

**See `experiments/REMOTE_EXECUTION.md` for detailed remote workflow guide.**

---

## What is Loom?

Loom is a multi-terminal desktop application for macOS that orchestrates AI-powered development workers using git worktrees and GitHub as the coordination layer. It enables both automated orchestration (Tauri App Mode) and manual coordination (Manual Orchestration Mode).

**Loom Repository**: https://github.com/loomhq/loom

## Usage Modes

Loom supports two complementary workflows:

### 1. Manual Orchestration Mode (MOM)

Use Claude Code terminals with specialized roles for hands-on development coordination.

**Setup**:
1. Open Claude Code in this repository
2. Use slash commands to assume roles: `/builder`, `/judge`, `/curator`, etc.
3. Each terminal acts as a specialized agent following role guidelines

**When to use MOM**:
- Learning Loom workflows
- Direct control over agent actions
- Debugging and iterating on processes
- Working with smaller teams

**Example workflow**:
```bash
# Terminal 1: Builder working on feature
/builder
# Claims loom:ready issue, implements, creates PR

# Terminal 2: Judge reviewing PRs
/judge
# Reviews PR with loom:review-requested, provides feedback

# Terminal 3: Curator maintaining issues
/curator
# Enhances unlabeled issues, marks as loom:ready
```

### 2. Tauri App Mode

Launch the Loom desktop application for automated orchestration with visual terminal management.

**Setup**:
1. Install Loom app (see main repository for download)
2. Open Loom application
3. Select this repository as workspace
4. Configure terminals with roles and intervals
5. Start engine - terminals launch automatically

**When to use Tauri App**:
- Production-scale development
- Fully autonomous agent workflows
- Visual monitoring of multiple agents
- Hands-off orchestration

**Features**:
- Visual terminal multiplexing
- Real-time agent monitoring
- Autonomous mode with configurable intervals
- Persistent workspace configuration

## Agent Roles

Loom provides specialized roles for different development tasks. Each role follows specific guidelines and uses GitHub labels for coordination.

### Available Roles

**Builder** (Manual, `builder.md`)
- **Purpose**: Implement features and fixes
- **Workflow**: Claims `loom:issue` → implements → tests → creates PR with `loom:review-requested`
- **When to use**: Feature development, bug fixes, refactoring

**Judge** (Autonomous 5min, `judge.md`)
- **Purpose**: Review pull requests
- **Workflow**: Finds `loom:review-requested` PRs → reviews → approves or requests changes
- **When to use**: Code quality assurance, automated reviews

**Curator** (Autonomous 5min, `curator.md`)
- **Purpose**: Enhance and organize issues
- **Workflow**: Finds unlabeled issues → adds context → marks as `loom:issue`
- **When to use**: Issue backlog maintenance, quality improvement

**Architect** (Autonomous 15min, `architect.md`)
- **Purpose**: Create architectural proposals
- **Workflow**: Analyzes codebase → creates proposal issues with `loom:architect`
- **When to use**: System design, technical decision making

**Hermit** (Autonomous 15min, `hermit.md`)
- **Purpose**: Identify code simplification opportunities
- **Workflow**: Analyzes complexity → creates removal proposals with `loom:hermit`
- **When to use**: Code simplification, reducing technical debt

**Doctor** (Manual, `doctor.md`)
- **Purpose**: Fix bugs and address PR feedback
- **Workflow**: Claims bug reports or addresses PR comments → fixes → pushes changes
- **When to use**: Bug fixes, PR maintenance

**Guide** (Autonomous 15min, `guide.md`)
- **Purpose**: Prioritize and triage issues
- **Workflow**: Reviews issue backlog → updates priorities → organizes labels
- **When to use**: Project planning, issue organization

**Driver** (Manual, `driver.md`)
- **Purpose**: Direct command execution
- **Workflow**: Plain shell environment for custom tasks
- **When to use**: Ad-hoc tasks, debugging, manual operations

### Role Definitions

Full role definitions with detailed guidelines are available in:
- `.loom/roles/builder.md`
- `.loom/roles/judge.md`
- `.loom/roles/curator.md`
- And more...

## Label-Based Workflow

Agents coordinate work through GitHub labels. This enables autonomous operation without direct communication.

### Label Flow

**Issue Lifecycle**:
```
(created) → loom:issue → loom:building → (closed)
           ↑ Curator      ↑ Builder
```

**PR Lifecycle**:
```
(created) → loom:review-requested → loom:pr → (merged)
           ↑ Builder                ↑ Judge    ↑ Human
```

**Proposal Lifecycle**:
```
(created) → loom:architect → (approved) → loom:issue
           ↑ Architect       ↑ Human      ↑ Ready for Builder

(created) → loom:hermit → (approved) → loom:issue
           ↑ Hermit       ↑ Human      ↑ Ready for Builder
```

### Label Definitions

- **`loom:issue`**: Issue approved for work, ready for Builder to claim
- **`loom:building`**: Issue being implemented OR PR under review
- **`loom:review-requested`**: PR ready for Judge to review
- **`loom:pr`**: PR approved by Judge, ready for human to merge
- **`loom:architect`**: Architectural proposal awaiting user approval
- **`loom:hermit`**: Simplification proposal awaiting user approval
- **`loom:curated`**: Issue enhanced by Curator, awaiting approval
- **`loom:blocked`**: Implementation blocked, needs help
- **`loom:urgent`**: Critical issue requiring immediate attention

## Git Worktree Workflow

Loom uses git worktrees to isolate agent work. Loom supports two types of worktrees depending on the usage mode:

### Worktree Strategy Overview

**Terminal Worktrees** (`.loom/worktrees/terminal-N`):
- **Purpose**: Agent isolation in Tauri App Mode
- **When**: Created automatically for each terminal in the Loom desktop application
- **Why**: Allows multiple autonomous agents to work on different branches simultaneously without conflicts
- **Scope**: Per terminal/agent (persistent across app restarts)
- **Used in**: Tauri App Mode only

**Issue Worktrees** (`.loom/worktrees/issue-N`):
- **Purpose**: Issue-specific work isolation for Builder agents
- **When**: Created manually by Builder when claiming an issue (both MOM and Tauri App)
- **Why**: Isolates work on specific issues with dedicated feature branches
- **Scope**: Per issue (temporary, cleaned up when PR is merged)
- **Used in**: Both Manual Orchestration Mode and Tauri App Mode

### When to Use Which Worktree Type

**Manual Orchestration Mode (Claude Code CLI)**:
- No terminal worktrees (agents work in main workspace initially)
- Builder creates issue worktrees via `./.loom/scripts/worktree.sh <issue-number>`
- Single agent per terminal, human-controlled

**Tauri App Mode (Autonomous Agents)**:
- Automatic terminal worktrees for agent isolation (`.loom/worktrees/terminal-N`)
- Builder ALSO creates issue worktrees when claiming work (`.loom/worktrees/issue-N`)
- Multiple autonomous agents can run simultaneously
- Builder works in issue worktree, not terminal worktree

### Creating Worktrees (for Agents)

When claiming an issue, create a worktree:

```bash
# Agent claims issue #42
gh issue edit 42 --remove-label "loom:issue" --add-label "loom:building"

# Create worktree for issue
./.loom/scripts/worktree.sh 42
# Creates: .loom/worktrees/issue-42
# Branch: feature/issue-42

# Change to worktree
cd .loom/worktrees/issue-42

# Do the work...
# ... implement, test, commit ...

# Push and create PR
git push -u origin feature/issue-42
gh pr create --label "loom:review-requested"
```

### Worktree Best Practices

- **Always use the helper script**: `./.loom/scripts/worktree.sh <issue-number>`
- **Never run git worktree directly**: The helper prevents nested worktrees
- **One worktree per issue**: Keeps work isolated and organized
- **Semantic naming**: Worktrees named `.loom/worktrees/issue-{number}`
- **Clean up when done**: Worktrees are automatically removed when PRs are merged

### Worktree Helper Commands

```bash
# Create worktree for issue
./.loom/scripts/worktree.sh 42

# Check if you're in a worktree
./.loom/scripts/worktree.sh --check

# Show help
./.loom/scripts/worktree.sh --help
```

## Development Workflow

### As a Builder (Manual Mode)

1. **Find ready issue**:
   ```bash
   gh issue list --label="loom:issue"
   ```

2. **Claim issue**:
   ```bash
   gh issue edit 42 --remove-label "loom:issue" --add-label "loom:building"
   ```

3. **Create worktree**:
   ```bash
   ./.loom/scripts/worktree.sh 42
   cd .loom/worktrees/issue-42
   ```

4. **Implement and test**:
   ```bash
   # Make changes...
   # Run tests...
   git add -A
   git commit -m "Implement feature X"
   ```

5. **Create PR**:
   ```bash
   git push -u origin feature/issue-42
   gh pr create --label "loom:review-requested" --body "Closes #42"
   ```

### As a Judge (Autonomous or Manual)

1. **Find PR to review**:
   ```bash
   gh pr list --label="loom:review-requested"
   ```

2. **Review PR**:
   ```bash
   gh pr checkout 123
   # Review code, run tests, check for issues
   ```

3. **Provide feedback**:
   ```bash
   # If changes needed:
   gh pr review 123 --request-changes --body "Feedback here"
   gh pr edit 123 --remove-label "loom:review-requested"

   # If approved:
   gh pr review 123 --approve
   gh pr edit 123 --remove-label "loom:review-requested" --add-label "loom:pr"
   ```

### As a Curator (Autonomous or Manual)

1. **Find unlabeled issues**:
   ```bash
   gh issue list --label="!loom:issue,!loom:building,!loom:architect,!loom:hermit"
   ```

2. **Enhance issue**:
   ```bash
   # Add technical details, acceptance criteria, references
   gh issue edit 42 --body "Enhanced description..."
   ```

3. **Mark as ready**:
   ```bash
   gh issue edit 42 --add-label "loom:issue"
   ```

## Configuration

### Workspace Configuration

Configuration is stored in `.loom/config.json` (gitignored, local to your machine):

```json
{
  "nextAgentNumber": 3,
  "terminals": [
    {
      "id": "terminal-1",
      "name": "Builder",
      "role": "builder",
      "roleConfig": {
        "workerType": "claude",
        "roleFile": "builder.md",
        "targetInterval": 0,
        "intervalPrompt": ""
      }
    }
  ]
}
```

### Custom Roles

Create custom roles by adding files to `.loom/roles/`:

```bash
# Create custom role definition
cat > .loom/roles/my-role.md <<EOF
# My Custom Role

You are a specialist in {{workspace}}.

## Your Role
...
EOF

# Optional: Add metadata
cat > .loom/roles/my-role.json <<EOF
{
  "name": "My Custom Role",
  "description": "Brief description",
  "defaultInterval": 300000,
  "defaultIntervalPrompt": "Continue working",
  "autonomousRecommended": false,
  "suggestedWorkerType": "claude"
}
EOF
```

### Branch Protection

Loom works best with branch protection enabled on your default branch. Branch protection ensures all changes go through the PR workflow and prevents accidental direct commits.

#### During Installation

The installation script optionally configures branch protection:

**Interactive mode**: Prompts you to enable protection
```bash
./scripts/install-loom.sh /path/to/repo
# Will prompt: Configure branch protection rules for 'main' branch? (y/N)
```

**Non-interactive mode**: Skips branch protection (configure manually)
```bash
./scripts/install-loom.sh --yes /path/to/repo
# Skips protection setup for automation safety
```

#### Manual Configuration

Configure branch protection after installation:

```bash
./scripts/install/setup-branch-protection.sh /path/to/repo main
```

Or configure via GitHub Settings:
1. Go to: `Settings > Branches` in your repository
2. Add rule for your default branch (usually `main`)
3. Enable:
   - Require pull request reviews (1 approval)
   - Dismiss stale reviews on new commits
   - Prevent force pushes
   - Prevent branch deletion

#### Protection Rules Applied

The setup script configures these rules:
- ✅ Require pull request before merging
- ✅ Require 1 approval (can be bypassed by admins)
- ✅ Dismiss stale reviews when new commits pushed
- ✅ Prevent force pushes
- ✅ Prevent branch deletion

#### Why Branch Protection?

**Enforces Loom workflow**:
- All changes require pull requests
- PRs require Judge review before merge
- Prevents bypassing label-based coordination
- Maintains audit trail of all changes

**Requirements**:
- Admin permissions on target repository
- GitHub CLI authenticated
- Default branch must exist

**Troubleshooting**:
If setup fails, it's usually due to:
- Lacking admin permissions (ask repo owner)
- Branch doesn't exist yet (push at least one commit)
- GitHub API unreachable (check network/auth)

## Troubleshooting

### Common Issues

**Cleaning Up Stale Worktrees and Branches**:

Use the `clean.sh` helper script to restore your repository to a clean state:

```bash
# Interactive mode - prompts for confirmation (default)
./.loom/scripts/clean.sh

# Preview mode - shows what would be cleaned without making changes
./.loom/scripts/clean.sh --dry-run

# Non-interactive mode - auto-confirms all prompts (for CI/automation)
./.loom/scripts/clean.sh --force

# Deep clean - also removes build artifacts (target/, node_modules/)
./.loom/scripts/clean.sh --deep

# Combine flags
./.loom/scripts/clean.sh --deep --force  # Non-interactive deep clean
./.loom/scripts/clean.sh --deep --dry-run  # Preview deep clean
```

**What clean.sh does**:
- Removes worktrees for closed GitHub issues (prompts per worktree in interactive mode)
- Deletes local feature branches for closed issues
- Cleans up Loom tmux sessions
- (Optional with `--deep`) Removes `target/` and `node_modules/` directories

**IMPORTANT**: For **CI pipelines and automation**, always use `--force` flag to prevent hanging on prompts:
```bash
./.loom/scripts/clean.sh --force  # Non-interactive, safe for automation
```

**Manual cleanup** (if needed):
```bash
# List worktrees
git worktree list

# Remove specific stale worktree
git worktree remove .loom/worktrees/issue-42 --force

# Prune orphaned worktrees
git worktree prune
```

**Labels out of sync**:
```bash
# Re-sync labels from configuration
gh label sync --file .github/labels.yml
```

**Terminal won't start (Tauri App)**:
```bash
# Check daemon logs
tail -f ~/.loom/daemon.log

# Check terminal logs
tail -f /tmp/loom-terminal-1.out
```

**Claude Code not found**:
```bash
# Ensure Claude Code CLI is in PATH
which claude

# Install if missing (see Claude Code documentation)
```

## Remote Development

This repository supports remote development workflows for running computationally intensive tasks (GPU training, evolution experiments) on remote machines while maintaining local development.

### Why Remote Development?

- **GPU Access**: Train models on machines with CUDA-capable GPUs
- **Computational Power**: Run evolution experiments faster on high-core-count machines
- **Long-Running Tasks**: Keep experiments running even when local machine sleeps
- **Resource Isolation**: Don't bog down local machine with heavy computation

### Architecture

**Simplified Approach**: We use standard SSH + tmux instead of complex tooling like MCP servers. This provides reliability and simplicity.

**Key Components**:
- **SSH**: Secure connection to remote host
- **tmux**: Persistent terminal sessions that survive disconnection
- **uv**: Fast Python package management (works the same remotely)
- **rsync/git**: Code synchronization between local and remote

### Quick Start

**1. SSH Setup**

Configure SSH connection in `~/.ssh/config`:

```ssh
Host my-gpu-server
    HostName 192.168.1.100
    User rwalters
    Port 22
    IdentityFile ~/.ssh/id_ed25519

# For SkyPilot clusters (with jump host)
Host my-cluster
    HostName my-cluster
    User root
    ProxyCommand ssh -W %h:%p jump-host
```

**2. Connect and Setup Environment**

```bash
# Connect to remote host
ssh my-gpu-server

# Start persistent tmux session
tmux new -s dev

# Clone repository (first time only)
git clone https://github.com/rjwalters/bucket-brigade.git
cd bucket-brigade

# Setup Python environment
uv venv
source .venv/bin/activate  # Linux/macOS
uv sync --extra rl  # Install dependencies including RL/GPU packages

# Detach from tmux: Ctrl+B, then D
# Reconnect later: tmux attach -s dev
```

**3. Run Commands Remotely**

From your local machine:

```bash
# Run single command
ssh my-gpu-server "cd bucket-brigade && uv run python scripts/train.py"

# Run in background with tmux
ssh my-gpu-server "tmux new -d -s training 'cd bucket-brigade && uv sync --extra rl && uv run python scripts/train.py'"

# Check status
ssh my-gpu-server "tmux ls"

# Attach to session
ssh my-gpu-server -t "tmux attach -t training"
```

### Common Workflows

#### Training on GPU

```bash
# Start training session
ssh my-gpu-server

# In tmux session
cd bucket-brigade
git pull  # Get latest code
uv sync --extra rl  # Update dependencies

# Run training (logs to file)
uv run python -m experiments.p3_specialization.train \
  --num-iterations 1000 \
  --rollout-steps 256 \
  2>&1 | tee logs/training_$(date +%Y%m%d_%H%M%S).log

# Detach: Ctrl+B, D
# Training continues in background
```

#### Evolution Experiments

```bash
# Run massive evolution sweep
ssh my-gpu-server

# In tmux
cd bucket-brigade
./experiments/scripts/refresh_all_research_auto.sh \
  POPULATION=200 GENERATIONS=200 \
  2>&1 | tee research_$(date +%Y%m%d).log

# Check progress
tail -f research_*.log

# Detach and let it run (takes hours)
```

#### Interactive Development

For quick iterations, keep a tmux session open:

```bash
# Terminal 1: SSH connection with tmux
ssh my-gpu-server -t "tmux attach -t dev || tmux new -s dev"

# Terminal 2: Local Claude Code
# Make changes locally, push to git

# Back to Terminal 1 (remote tmux):
git pull
uv run pytest tests/
```

### Code Synchronization Strategies

#### Option 1: Git-Based (Recommended)

**Local workflow**:
```bash
# Make changes locally
git add .
git commit -m "Update training script"
git push
```

**Remote workflow**:
```bash
# On remote machine
git pull
uv sync  # If dependencies changed
# Run updated code
```

**Benefits**:
- Clean history
- Works with team collaboration
- Safe (changes reviewed before running remotely)

#### Option 2: Direct rsync (For Quick Testing)

```bash
# From local machine - sync code to remote
rsync -avz --exclude='.venv' --exclude='node_modules' \
  --exclude='.git' --exclude='__pycache__' \
  ./ my-gpu-server:~/bucket-brigade/

# Sync specific directory
rsync -avz ./bucket_brigade/ my-gpu-server:~/bucket-brigade/bucket_brigade/

# Sync results back from remote
rsync -avz my-gpu-server:~/bucket-brigade/experiments/ ./experiments/
```

**Benefits**:
- Fast iteration during development
- No git commits for experimental changes

**Drawbacks**:
- Can get out of sync
- No history of changes

#### Option 3: Hybrid Approach

```bash
# Experimental changes: Use rsync
rsync -avz ./scripts/train.py my-gpu-server:~/bucket-brigade/scripts/

# Stable changes: Use git
git add . && git commit && git push
ssh my-gpu-server "cd bucket-brigade && git pull"
```

### Managing Remote Sessions

#### tmux Cheat Sheet

```bash
# Create new session
tmux new -s session-name

# List sessions
tmux ls

# Attach to session
tmux attach -t session-name

# Detach from session: Ctrl+B, D

# Kill session
tmux kill-session -t session-name

# Create new window: Ctrl+B, C
# Switch windows: Ctrl+B, 0-9
# Split pane vertically: Ctrl+B, %
# Split pane horizontally: Ctrl+B, "
```

#### Monitor Long-Running Tasks

```bash
# Run with logging
uv run python script.py 2>&1 | tee output.log

# Check progress from another terminal
ssh my-gpu-server "tail -f bucket-brigade/output.log"

# Check GPU usage
ssh my-gpu-server "nvidia-smi"

# Check CPU/memory
ssh my-gpu-server "htop"
```

### SSH Tunneling for Jupyter/TensorBoard

```bash
# Forward port from remote to local
ssh -L 8888:localhost:8888 my-gpu-server

# Start Jupyter on remote
uv run jupyter lab --no-browser --port 8888

# Access on local browser: http://localhost:8888

# TensorBoard
ssh -L 6006:localhost:6006 my-gpu-server
uv run tensorboard --logdir=./logs --port 6006
# Access: http://localhost:6006
```

### Environment Management

#### Remote Python Environment

```bash
# Setup (one time)
ssh my-gpu-server
cd bucket-brigade
uv venv
source .venv/bin/activate
uv sync --extra rl

# Check what's installed
uv pip list

# Update dependencies after pyproject.toml changes
git pull
uv sync --extra rl
```

#### Verify GPU Access

```bash
# Check CUDA availability
ssh my-gpu-server "cd bucket-brigade && uv run python -c 'import torch; print(torch.cuda.is_available())'"

# Check GPU details
ssh my-gpu-server "nvidia-smi"
```

### Retrieving Results

#### Small Files (Logs, Configs)

```bash
# Copy single file
scp my-gpu-server:~/bucket-brigade/results.json ./

# Copy logs
scp my-gpu-server:~/bucket-brigade/logs/*.log ./logs/
```

#### Large Results (Experiments, Models)

```bash
# Rsync with compression
rsync -avz --progress \
  my-gpu-server:~/bucket-brigade/experiments/scenarios/ \
  ./experiments/scenarios/

# Archive first, then download
ssh my-gpu-server "cd bucket-brigade && tar czf results.tar.gz experiments/"
scp my-gpu-server:~/bucket-brigade/results.tar.gz ./
tar xzf results.tar.gz
```

#### Git-Based (Preferred)

```bash
# On remote machine after experiments complete
git add experiments/
git commit -m "experiment: Add results from GPU run"
git push

# On local machine
git pull
```

### Troubleshooting

#### Connection Issues

```bash
# Test basic connectivity
ping my-gpu-server

# Test SSH
ssh -v my-gpu-server  # Verbose output

# Check SSH config
ssh -G my-gpu-server  # Show resolved config
```

#### tmux Session Lost

```bash
# List all sessions
ssh my-gpu-server "tmux ls"

# Attach to any available session
ssh my-gpu-server -t "tmux attach"

# If session truly lost, check process
ssh my-gpu-server "ps aux | grep python"
```

#### Out of Sync Code

```bash
# On remote machine
git status
git stash  # Save local changes
git pull
git stash pop  # Reapply changes

# Or reset to remote
git fetch origin
git reset --hard origin/main
```

#### Disk Space Issues

```bash
# Check disk usage
ssh my-gpu-server "df -h"

# Find large directories
ssh my-gpu-server "du -sh ~/bucket-brigade/* | sort -h"

# Clean up
ssh my-gpu-server "cd bucket-brigade && rm -rf .venv && uv venv && uv sync"
```

### Best Practices

1. **Always use tmux** for any long-running tasks
2. **Log everything** with `2>&1 | tee logfile.log`
3. **Commit results** via git rather than just copying files
4. **Monitor GPU usage** with `nvidia-smi` before starting jobs
5. **Use git branches** for experimental remote work
6. **Keep .venv synced** with `uv sync` after dependency changes
7. **Test locally first** before running expensive remote experiments

### Security Notes

- **Never commit credentials** - use environment variables or `.env` files (gitignored)
- **Use SSH keys** instead of passwords
- **Set up SSH agent** for easier key management
- **Restrict SSH config** file permissions: `chmod 600 ~/.ssh/config`

### See Also

- **Remote Execution Guide**: `experiments/REMOTE_EXECUTION.md` - Detailed guide for running research experiments
- **Training Guide**: `docs/TRAINING_GUIDE.md` - PPO training with `JointPPOTrainer`
- **Hyperparameter Tuning**: `docs/HYPERPARAMETER_TUNING.md` - Optuna-based tuning guide

## Resources

### Loom Documentation

- **Main Repository**: https://github.com/loomhq/loom
- **Getting Started**: https://github.com/loomhq/loom#getting-started
- **Role Definitions**: See `.loom/roles/*.md` in this repository
- **Workflow Details**: See `.loom/LOOM_AGENTS.md` in this repository

### Local Configuration

- **Configuration**: `.loom/config.json` (your local terminal setup)
- **Role Definitions**: `.loom/roles/*.md` (default and custom roles)
- **Scripts**: `.loom/scripts/` (helper scripts for worktrees, etc.)
- **GitHub Labels**: `.github/labels.yml` (label definitions)

## Support

For issues with Loom itself:
- **GitHub Issues**: https://github.com/loomhq/loom/issues
- **Documentation**: https://github.com/loomhq/loom/blob/main/CLAUDE.md

For issues specific to this repository:
- Use the repository's normal issue tracker
- Tag issues with Loom-related labels when applicable

---

*This guide was generated by the Loom installation process.*

<!-- BEGIN LOOM ORCHESTRATION -->
This repository uses [Loom](https://github.com/2AMLogic/loom) for AI-powered development orchestration — see the Loom repository for the full guide (roles, labels, worktrees, configuration). When installed, Loom also writes a locally-substituted copy of that guide to `.loom/CLAUDE.md`.

Work is coordinated through `loom:` labels on issues and pull requests, and the same roles run either under `loom-daemon` or by hand in an attended session — daemon mode is optional. Create the labels once with `.loom/scripts/sync-labels.sh` (an install ships `.github/labels.yml` but does not create the labels on the forge). A pull request ready for review carries `loom:review-requested`; Judge reviews it and applies `loom:pr` (approved) or `loom:changes-requested`; Doctor fixes a `loom:changes-requested` pull request and returns it to `loom:review-requested`. Only a `loom:pr` pull request gets merged, and always via this repo's merge script (`.loom/scripts/merge-pr.sh`) — never a raw forge merge command such as `gh pr merge`. Full state machine: `.loom/docs/label-state-machine.md`.
<!-- END LOOM ORCHESTRATION -->

<!-- BEGIN ANVIL -->
This repository uses [Anvil](https://github.com/rjwalters/anvil) for AI-powered artifact creation. See `.anvil/CLAUDE.md` for the full guide (skills, rubric, state machine). To upgrade Anvil, re-run `install-anvil.sh .` from the anvil checkout without `--skills=` to pick up newly-shipped skills; pass `--skills=...` only to install a strict subset.
<!-- END ANVIL -->
