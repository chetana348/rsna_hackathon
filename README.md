# Universal Segmentator (UniSeg)

The official repository for **Universal Segmentator (UniSeg)**, developed by Chetana Krishnan at The Ohio State University as part of the **RSNA Vibe Coding Hackathon 2026**.

UniSeg is a **training-free, human-guided medical image segmentation tool** for CT and MRI. It uses a mass-equilibrium approach to find candidate regions directly from the image, then uses radiologist input to identify or guide the region of interest.

**[Try the browser demo](https://rsna-universal-segmentator.exotictoast4.chatgpt.site/)**

> Research prototype. UniSeg has not been clinically validated.

## Why UniSeg?

Supervised segmentation models often require large annotated datasets. Their performance can change when they encounter a new scanner, acquisition protocol, or imaging modality. UniSeg explores a modality-agnostic alternative that uses the image at hand and lightweight human input, with no pretrained weights or dataset-level training.

## How mass-equilibrium segmentation works

UniSeg examines intensity changes along multiple directions through an image. It gives strong gradients more influence as potential boundaries and estimates a local **mass equilibrium**, or equilibrium point, along each direction. Pixels then propagate and vote on labels through these local relationships. Over successive iterations, groups of pixels converge into candidate regions.

These relationships are recomputed for each scan. UniSeg uses them to outline regions, while the radiologist supplies the anatomical intent. Heavy can also estimate simple foreground and background intensity statistics from the current image’s scribbles.

## Two ways to guide segmentation

| Version | When the radiologist acts | Workflow |
|---|---|---|
| **UniSeg Light (`Univ_L`)** | After segmentation | Run the mass-equilibrium algorithm to generate candidate regions. Use clicks or boxes to select and combine the relevant regions. In multiclass examples, each class can have its own box. |
| **UniSeg Heavy (`UnivSeg_H`)** | Before segmentation | Draw a short foreground scribble inside the target. Radial probing uses image gradients around the stroke to propose background seeds. Foreground and background seeds then guide binary segmentation. |

Light is useful when the initial candidate map gives the radiologist regions they can readily recognize and combine. Heavy lets the radiologist identify a small, subtle, or poorly defined target upfront.

## Datasets used

The below datasets are publicly available. No institutional datasets were used in this project. You can just google these names and you will find the respective sources. 

- **Panther PDAC** and **Medical Segmentation Decathlon (MSD) PDAC** for pancreatic organ and cancer MRI and CT examples
- **Prostate158** and **ProstateX** for prostate MRI cancer and gland examples
- **CHAOS MRI/CT** for abdominal segmentation examples
- **ACDC** for cardiac MRI examples
- **CKD kidney examples**, including polycystic kidney cases (Daniel, A. J et.al)

## Repository layout

```text
.
├── heavy/
│   ├── compute_ME_H.m
│   ├── uniSeg_H.m
│   ├── run_H.m
│   └── generate_scribbles_radial_probing.py
└── light/
    ├── compute_ME_L.m
    ├── univSeg_L.m
    └── run_L.m
```

## Run locally

### Requirements

- **MATLAB** with **Image Processing Toolbox**. The current code calls `gather`, so have **Parallel Computing Toolbox** available if your MATLAB installation requires it for that function. Heavy also supports optional GPU execution.
- **2D grayscale TIFF images** for the workflows below.
- **Python 3** if you want to generate simulated scribbles for Heavy.

### 1. Prepare the MATLAB helper filenames

After cloning, rename these two files in your local copy so MATLAB can resolve the names called by the segmentation functions:

| Filename in the repository | Rename locally to |
|---|---|
| `light/compute_ME_L.m` | `light/computeME_L.m` |
| `heavy/compute_ME_H.m` | `heavy/computeME_H.m` |

The run scripts call the segmentation functions, which call their equilibrium helpers. Start with the run script for the version you want to use.

### 2. Run UniSeg Light

1. In `light/run_L.m`, set `input_folder`, `output_folder`, and `ext`. The default input pattern is `*.tif` under `light/examples/images`.
2. From the repository root in MATLAB, run:

   ```matlab
   cd light
   run_L
   ```

3. Open the color-coded candidate maps in the configured output folder. Use the browser demo to try the interactive click and box workflow.

### 3. Run UniSeg Heavy

1. Prepare a scribble TIFF on the same pixel grid as the input image. Use `0` for unlabeled pixels, `1` for foreground, and `2` for background.
2. To generate **simulated** scribbles for cases with reference masks, install the Python dependencies, edit `image_dir`, `gt_dir`, and `out_dir` in the script, then run it from the repository root:

   ```bash
   python -m pip install numpy scipy scikit-learn opencv-python tifffile
   python heavy/generate_scribbles_radial_probing.py
   ```

   The batch helper uses the reference mask to simulate the foreground stroke. For a new scan, use a radiologist-provided stroke.

3. In `heavy/run_H.m`, set the input TIFF path, then load and pass the scribble as the third argument. The checked-in example currently calls `uniSeg_H` with two arguments. Also set `randIterNum` below `maxIter` so the run can enter the majority-voting phase:

   ```matlab
   param.randIterNum = 300;
   param.maxIter = 500;
   scribble = imread('case_scribble.tif');
   L = uniSeg_H(I, param, scribble);
   ```

4. From the repository root in MATLAB, run:

   ```matlab
   cd heavy
   run_H
   ```

## Try it in your browser

Prefer to skip the MATLAB setup? The browser demo was built with ChatGPT and runs in a modern web browser. Open the link, choose **Light** or **Heavy**, and try the included CT and MRI samples. Visitors don’t need to install MATLAB, download files, or sign in.

[Launch the UniSeg demo](https://rsna-universal-segmentator.exotictoast4.chatgpt.site/)
