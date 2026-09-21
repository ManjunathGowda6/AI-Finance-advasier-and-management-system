import os
import sys
import time
import subprocess
from datetime import datetime

# GitHub repository configuration
GITHUB_USERNAME = "p27012026"
GITHUB_EMAIL = "p27012026@gmail.com"
REPO_NAME = "ethnotechfianace"
REMOTE_URL = f"https://github.com/{GITHUB_USERNAME}/{REPO_NAME}.git"

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def run_git_cmd(cmd: list) -> tuple[bool, str]:
    """Execute git CLI command in project directory."""
    try:
        res = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
            encoding='utf-8',
            errors='ignore'
        )
        output = (res.stdout + "\n" + res.stderr).strip()
        return res.returncode == 0, output
    except Exception as e:
        return False, str(e)

def setup_git_config():
    """Configure local git user details and remote URL."""
    print("[*] Setting up Git user configuration...")
    run_git_cmd(["git", "config", "user.name", GITHUB_USERNAME])
    run_git_cmd(["git", "config", "user.email", GITHUB_EMAIL])

    # Check existing remotes
    success, remotes = run_git_cmd(["git", "remote", "-v"])
    if "origin" not in remotes:
        print(f"[*] Adding remote origin: {REMOTE_URL}")
        run_git_cmd(["git", "remote", "add", "origin", REMOTE_URL])
    else:
        # Ensure remote URL is updated
        run_git_cmd(["git", "remote", "set-url", "origin", REMOTE_URL])

def get_current_branch() -> str:
    """Get current active git branch name."""
    success, branch = run_git_cmd(["git", "branch", "--show-current"])
    branch = branch.strip()
    return branch if branch else "master"

def sync_to_github(custom_commit_msg: str = None):
    """Stage, commit, and push local changes to GitHub."""
    setup_git_config()
    branch = get_current_branch()

    print(f"\n==================================================")
    print(f"[SYNC] Starting Auto Git Sync for [{REPO_NAME}] on branch [{branch}]")
    print(f"==================================================")

    # 1. Stage all changes
    print("[+] Staging files (git add .)...")
    success, out = run_git_cmd(["git", "add", "."])
    if not success:
        print(f"[ERROR] Error staging files:\n{out}")
        return False

    # 2. Check for changes
    success, status = run_git_cmd(["git", "status", "--porcelain"])
    if not status.strip():
        print("[OK] Working directory is clean. Nothing new to commit.")
    else:
        # 3. Commit changes
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        commit_msg = custom_commit_msg or f"Auto-sync update: {timestamp}"
        print(f"[*] Committing changes: '{commit_msg}'")
        success, out = run_git_cmd(["git", "commit", "-m", commit_msg])
        if not success:
            print(f"[NOTE] Commit status:\n{out}")

    # 4. Push to remote
    print(f"[*] Pushing to GitHub ({REMOTE_URL})...")
    success, out = run_git_cmd(["git", "push", "-u", "origin", branch])

    if success or "Everything up-to-date" in out:
        print("\n[SUCCESS] Local code is fully synchronized with GitHub! [OK]")
        print(f"[*] Repository URL: https://github.com/{GITHUB_USERNAME}/{REPO_NAME}\n")
        return True
    else:
        print(f"\n[!] Git Push requires one-time authentication or PAT token.\n")
        print("--------------------------------------------------")
        print("💡 ONE-TIME MANUAL AUTHENTICATION STEP:")
        print("If GitHub prompts for credentials or Personal Access Token (PAT):")
        print("1. Create a Personal Access Token on GitHub:")
        print("   GitHub -> Settings -> Developer Settings -> Personal Access Tokens -> Tokens (classic)")
        print("   Select 'repo' scope and click 'Generate Token'.")
        print("2. Run this command once in CMD to store your credentials:")
        print(f"   git remote set-url origin https://<YOUR_GITHUB_TOKEN>@github.com/{GITHUB_USERNAME}/{REPO_NAME}.git")
        print("   git push -u origin master")
        print("--------------------------------------------------\n")
        print(f"Raw Output:\n{out}")
        return False

def auto_sync_loop(interval_seconds: int = 60):
    """Run continuous background monitoring every N seconds."""
    print(f"[*] Starting continuous auto-sync loop (checking every {interval_seconds}s)... Press Ctrl+C to stop.\n")
    try:
        while True:
            sync_to_github()
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\n[*] Auto-sync loop stopped by user.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        auto_sync_loop(interval)
    else:
        custom_msg = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
        sync_to_github(custom_msg)
