"""Verify Python 3.12 and virtual environment configuration."""

import sys


def main() -> int:
    """Print Python version, executable path, and venv status."""
    version_info = sys.version_info
    is_python_312 = version_info.major == 3 and version_info.minor == 12
    venv_active = sys.prefix != sys.base_prefix

    print(f"Python version : {version_info.major}.{version_info.minor}.{version_info.micro}")
    print(f"Executable : {sys.executable}")
    print(f"Venv active : {venv_active}")

    if not is_python_312:
        print("ERROR: Python 3.12.x is required.")
        return 1
    if not venv_active:
        print("ERROR: Virtual environment (.venv) is not active.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
