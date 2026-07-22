## Setup Guide

This guide will walk you through setting up the environment and running the animation script.
Follow these steps in order to configure the environment:

### 1. Create Environment

```
conda create -n animate python==3.10 -y
conda activate animate
pip install -r requirements.txt
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### 2. Install diffvg Component
The project relies on a custom setup of the pydiffvg library downloaded via KaggleHub. Run the following Python setup automation block to build and register it:
```
import kagglehub
import shutil
import os
import sys
from pathlib import Path
import subprocess
import ctypes
from concurrent.futures import ProcessPoolExecutor

diffvg_path = kagglehub.dataset_download('tomirol/diffvg')
out_path = Path("/tmp/diffvg").resolve()

if not out_path.exists():
    shutil.copytree(Path(diffvg_path) / "diffvg", str(out_path))
	
output = subprocess.check_output(f"pip uninstall tensorflow -y && cd {str(out_path)} && python setup.py install", shell=True, text=True)
sys.path.append(str(out_path / "dist/diffvg-0.0.1-py3.10-linux-x86_64.egg"))

print("diffvg built and installed successfully!")
```
## Running the Animation

You can either execute the full automated pipeline from scratch or run the final animation step standalone.

### 1. Run the Full Pipeline (Recommended)
To execute the complete end-to-end pipeline, use auto_pipeline.py.
```
python auto_pipeline.py --sketch <sketch_name> [options]
```
Example Command:
```
python auto_pipeline.py --sketch butterfly --use_mock --skip_animate --debug
```
**Available Flags:**

* `--sketch`: (Required) The name of your input sketch target (e.g., `butterfly`).
* `--use_mock`: Uses pre-generated static responses located inside the `mock-response/` directory instead of calling live external APIs.
* `--skip_animate`: Skips executing the final `animate_omniscribble.py` trajectory optimization step.
* `--debug`: Enables verbose logging, printing detailed LLM raw responses and troubleshooting logs directly to the terminal.

### 2. Run Standalone Animation Step
```bash
python animate.py --name <sketch_name>
```

**Example Command:**

```bash
python animate.py --name physic
```
