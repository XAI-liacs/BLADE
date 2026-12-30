"""Build the CEC2005 evaluator wheels once with local Eigen headers on Linux."""

import os
import subprocess
import tempfile
from pathlib import Path

import virtualenv

from run_rule_driven4 import CEC2005, WHEEL_DIR


def main():
    dependencies = CEC2005().dependencies
    with tempfile.TemporaryDirectory(prefix="cec2005-build-") as directory:
        root = Path(directory)
        virtualenv.cli_run([directory])
        pip = [str(root / "bin" / "python"), "-m", "pip"]
        subprocess.run([*pip, "install", "cmeel-eigen==3.4.1"], check=True)
        headers, = root.glob("lib/python*/site-packages/cmeel.prefix/include/eigen3")
        env = os.environ.copy()
        env["CPLUS_INCLUDE_PATH"] = os.pathsep.join(
            filter(None, [str(headers), env.get("CPLUS_INCLUDE_PATH")])
        )
        subprocess.run(
            [*pip, "wheel", "--wheel-dir", str(WHEEL_DIR), *dependencies],
            check=True,
            env=env,
        )


if __name__ == "__main__":
    main()
