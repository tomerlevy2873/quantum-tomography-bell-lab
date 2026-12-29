# Quantum State Tomography with a Classical Laser: Can Entanglement Be Emulated?

## Overview

This repository contains the analysis code for a classical optical emulation of quantum
state tomography, based on the setup of E. Arbel et al., *Optical emulation of quantum
state tomography and Bell test - A novel undergraduate experiment*, Results in Optics 21,
100847 (2025). Laser pulses polarized as H or V are split between two arms (Alice and Bob)
and recorded by four cameras. The script `tomography_analysis.py` reads the recordings,
converts every pulse into 0/1 readings, counts coincidences in the H/V and D/A bases, and
computes the joint probabilities, their errors and the real part of the corner element of
the density matrix, Re(rho_41). It can be used to analyze any data set recorded in the
format described below.

## Repository contents

| File | Description | Inputs | Outputs |
|---|---|---|---|
| `tomography_analysis.py` | Sets the camera thresholds from the calibration videos, counts coincidences in both bases and computes the probabilities, their errors and Re(rho_41) | Four videos in the folder `data` | Files in the folder `results` |
| `README.md` | This file | - | - |

## Quick start

    pip install opencv-python numpy scipy matplotlib
    python tomography_analysis.py

Put the four input videos in a folder named `data` next to the script. The videos are not
stored in the repository because of their size.

## Input

| File in `data/` | Setup | Content |
|---|---|---|
| `calib_5H.mp4` | H/V basis | A few H pulses (for example 5) |
| `calib_5V.mp4` | H/V basis | A few V pulses (for example 5) |
| `run_HV.mp4` | H/V basis | A sequence of H and V pulses |
| `run_DA.mp4` | D/A basis | A sequence of H and V pulses |

Each video is a recording of the computer screen with the four camera previews. The same
four cameras are used in both bases:

| | Left: H/V basis | Left: D/A basis | Right: H/V basis | Right: D/A basis |
|---|---|---|---|---|
| **Top (Alice)** | V_A | D_A | H_A | A_A |
| **Bottom (Bob)** | V_B | D_B | H_B | A_B |

The first letter is the measured polarization and the second is the arm (A = Alice,
B = Bob). The H and V pulses can be sent in any order and in any number. The code does not
need to know what was sent.

## Output

The script writes to the folder `results`:

| File | Content |
|---|---|
| `results.json` | Thresholds, counts, probabilities in both bases, their errors, Re(rho_41) and its error |
| `pulses_HV.csv` | One row per pulse: light in each camera and 0/1 reading |
| `pulses_DA.csv` | One row per pulse: light in each camera and 0/1 reading |
| `check_regions.png` | The area that was measured in each camera. **Always look at it.** |

## Performing the experiment

### Setup

1. A pulsed red laser, followed by a half-wave plate (HWP) that sets H or V.
2. A 50:50 beam splitter that sends half of the light to Alice and half to Bob.
3. In each arm, a polarizing beam splitter (PBS) and two cameras, one for H and one for V.
4. **D/A basis only:** one more HWP before the PBS of each arm, with its axis at 22.5 deg
   from the vertical, between V and D. It turns D into V and A into H, so the V cameras
   measure D and the H cameras measure A. The source still sends only H and V.

### Camera settings

Use manual mode in all cameras (exposure, gain and white balance), with the same settings
in all videos. Avoid saturation. If the light is too strong, lower the exposure, add
attenuation or shift the beam so that only part of it enters the camera.

### Recording

1. Make the room dark. Arrange the four previews as in the table above. Do not cover them,
   and keep the mouse outside them.
2. Send a few pulses before starting to record, so that the laser is stable.
3. Record the two calibration videos, and then `run_HV.mp4`.
4. Add the two wave plates and record `run_DA.mp4`. In both runs send H and V in a random
   order, and leave about one second between pulses.
5. Do not change the cameras, the laser or the size of the windows between videos.
6. Record at a high frame rate, 60 frames per second if possible.

**Angle of the wave plates.** Send H pulses and rotate the plate until the V camera is
darkest (axis along H or V). Then rotate it by 22.5 deg from there, so that the axis lies
between V and D.

## How the analysis works

1. **Light of a pulse.** In each camera the code finds the large disc of light, subtracts
   the background and adds up the red light in a fixed box around the disc. Small
   reflections next to the disc stay outside the box.
2. **Threshold.** In the calibration it is known what each camera should read: an H pulse
   is 1 in H_A and H_B and 0 in V_A and V_B, and a V pulse is the opposite. For each
   camera, mean_1 is the average light of the pulses that should be 1, and mean_0 is the
   average light of the pulses that should be 0. Then

       threshold = mean_0 + f * (mean_1 - mean_0)

   The fraction f is set by `THRESHOLD_FRACTION` at the top of the script (default 0.15).
   In the D/A basis the light of each arm is divided between two cameras, so f should be
   well below 0.5.
3. **Reading.** A camera reads 1 if its light is above the threshold and 0 if not. The same
   thresholds are used in both bases.
4. **Coincidences.** N_ij is the number of pulses in which camera i of Alice and camera j
   of Bob both read 1. The probabilities are normalized by the total number of
   coincidences N in that basis:

       P_ij = N_ij / N

   In the D/A basis one pulse can light both cameras of an arm, so it can add to several
   counts.
5. **Corner element.** When P_HV = P_VH = 0, all the elements in rows and columns 2 and 3
   of the density matrix are 0, and

       Re(rho_41) = (P_DD - P_DA - P_AD + P_AA) / 2

   The result is 0 for a classical mixture of HH and VV, and 1/2 for the Bell state Psi_1.
   The imaginary part of rho_41 cannot be found from the H/V and D/A bases alone.

## Errors

The script assigns a binomial error to every probability:

    sigma_P = sqrt( P (1 - P) / N )

The error of the corner element is propagated from the four D/A errors:

    sigma = 0.5 * sqrt(sigma_DD^2 + sigma_DA^2 + sigma_AD^2 + sigma_AA^2)

The error of each threshold is found from the errors of the two calibration means
(std / sqrt(n)). As a check, the script repeats the count with all the thresholds moved by
one error in each direction and prints the largest change in the probabilities.
