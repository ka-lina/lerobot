"""Apply the workspace OpenCV compatibility patch to the pinned LeRobot submodule.

No cameras or motors are opened. Existing unrelated dependency edits are kept.
Run once after cloning/updating the submodule, before its editable installation.
"""

from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[1]
    dependency = root / "lerobot"
    patch = root / "patches" / "lerobot-opencv-fixed-profile.patch"
    command = ["git", "-C", str(dependency), "apply"]
    check = subprocess.run(command + ["--check", str(patch)], capture_output=True, text=True)
    if check.returncode == 0:
        subprocess.run(command + [str(patch)], check=True)
        print("Applied the LeRobot fixed-camera-profile patch.")
        return
    reverse = subprocess.run(command + ["--reverse", "--check", str(patch)], capture_output=True, text=True)
    if reverse.returncode == 0:
        print("The camera patch is already applied.")
        return
    raise SystemExit("Camera patch does not match this dependency checkout; no files changed.\n" + check.stderr)


if __name__ == "__main__":
    main()
