# Synthetic-Surface-Defects

## Installation

### 1. Install BlenderProc
```bash
pip install blenderproc
```

### 2. Install pycairo
#### 2.1 Install dependencies
```bash
sudo apt update
sudo apt install libcairo2-dev pkg-config
```

#### 2.2 Install Python 3.11 (Debian/Ubuntu)
Pycairo requires python 3.11 in order to work with BlenderProc 2.8.0 / Blender 4.2.1 LTS.

Add the deadsnakes PPA and install Python 3.11 dev and venv packages:
```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.11-venv python3.11-dev
```

#### 2.3 Install pycairo into BlenderProc
Use BlenderProc's pip wrapper:
```bash
blenderproc pip install pycairo
```
### 3. Download CC_Textures
```bash
blenderproc download cc_textures <output_dir>
```

### 4. (Optional) Install debugpy for IDE debug support
```bash
blenderproc pip install debugpy
```

## Quickstart

- BlenderProc needs to be installed on your machine (currently running version 2.8.0)
- You need cctextures from ambientcg. BlenderProc provides a script to download the full library.

To run/debug the script cd into its directory and execute "blenderproc run/debug createScene.py" with the following arguments:
- -obj \<path to .obj file\> (example: .\Objects\K0795.250083.obj)
- -runs \<number of picture sets\> (default: 1) 
- -frames \<number of pictures per set\> (default: 1) 
- -fits \<True/False\> If set to True makes sure that the camera only accepts poses with a positive y-value relative to the object (To not show the "bottom" of K0795.250083.obj) (default: False)
- -cc \<path to cctextures directory\> (example: E:\DataGeneration\BlenderProc\resources\cctextures)
- -res \<wanted resolution fot the pictures\> (default: 620 620)

Example:
```bash
blenderproc run createScene_tripod.py --blend_file Objects/daytona_custom.blend --cc_material_path <cc_textures dir> --length 0.3 
```

To visualize and save a copy of the coco-annotations execute:
```bash
blenderproc vis coco -i \<picture number\> -b output -s
```
If you want to do this for all pictures inside the output folder execute vis.bat. 
ATTENTION: This will open an instance of every single annotated picture and also save a copy to the output folder.

## Authors and acknowledgment
The blender model being used is a combination of the two following projects:
- "2022 Ferrari Daytona SP3" (https://skfb.ly/pqXFP) by Ddiaz Design is licensed under Creative Commons Attribution (http://creativecommons.org/licenses/by/4.0/).

- "Ferrari Daytona SP3 2022 | www.vecarz.com" (https://skfb.ly/p8K7s) by vecarz is licensed under Creative Commons Attribution (http://creativecommons.org/licenses/by/4.0/).



