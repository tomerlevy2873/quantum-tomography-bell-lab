"""
Quantum tomography emulation - data analysis (state Psi_1)

This script reads four screen recordings of the four camera previews and finds the
diagonal of the density matrix in two bases:
    H/V basis:  P_HH, P_HV, P_VH, P_VV
    D/A basis:  P_DD, P_DA, P_AD, P_AA
The first letter is Alice's result and the second letter is Bob's result.

How a pulse is read: every camera has one fixed threshold, found only from the
calibration videos. A camera reads 1 if its light is above the threshold and 0 if not.
Exactly the same thresholds and the same function are used in both bases. The code does
not know what was sent or what result is expected.

INPUT  (in DATA_FOLDER)
    calib_5H.mp4   a few H pulses, H/V basis    used to set the thresholds
    calib_5V.mp4   a few V pulses, H/V basis    used to set the thresholds
    run_HV.mp4     the measurement in the H/V basis
    run_DA.mp4     the measurement in the D/A basis (the same source, with a
                   half-wave plate at 22.5 deg from the vertical before the PBS
                   of each arm)
    In both measurements the source sends H and V pulses in a random order. The code
    does not need to know how many pulses of each kind were sent, or when.

OUTPUT (in RESULTS_FOLDER)
    results.json       thresholds, counts, both diagonals and their errors
    pulses_HV.csv      light and 0/1 reading of every pulse in run_HV
    pulses_DA.csv      light and 0/1 reading of every pulse in run_DA
    check_regions.png  picture that shows which area was measured in each camera

Run:  python tomography_analysis.py
"""
import csv
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import find_objects, label

# ------------------------------- settings --------------------------------
DATA_FOLDER = "data"
RESULTS_FOLDER = "results"

CAMERAS = ["V_A", "H_A", "V_B", "H_B"]   # top left, top right, bottom left, bottom right
# Name of each camera in the D/A measurement. The half-wave plate (axis at 22.5 deg from
# the vertical) turns D into V and A into H, so a camera that measured V now measures D,
# and one that measured H measures A.
# First letter = measured polarization, second letter = arm (A = Alice, B = Bob).
NAME_IN_DA = {"V_A": "D_A", "H_A": "A_A", "V_B": "D_B", "H_B": "A_B"}

# threshold = mean_0 + THRESHOLD_FRACTION * (mean_1 - mean_0)
# In the D/A basis the light of each arm is divided between two cameras, so the fraction
# should be well below 0.5.
THRESHOLD_FRACTION = 0.15

NOISE = 12            # pixels less than this above the background are ignored
REGION_MARGIN = 6     # pixels added around the light spot
MIN_PULSE = 0.05      # a pulse is present above 5% of the brightest calibration image
MAX_GAP = 5           # frames; light separated by less than this is the same pulse
PAD = 2               # frames added before and after a pulse (cameras are not synchronized)
SAME_IMAGE = 0.05     # images that differ by less than 5% are the same camera image


# ----------------------------- reading videos ----------------------------
def read_frames(path):
    """Give the frames of a video one by one."""
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise FileNotFoundError("Cannot open " + path)
    while True:
        ok, frame = video.read()
        if not ok:
            break
        yield frame
    video.release()


def get_background(path):
    """Median of about 60 frames. The pulses are short, so they do not appear in it."""
    video = cv2.VideoCapture(path)
    step = max(1, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) // 60)
    video.release()
    samples = [frame for i, frame in enumerate(read_frames(path)) if i % step == 0]
    return np.median(np.array(samples), axis=0).astype(np.uint8)


def find_previews(background):
    """Find the four black camera pictures on the screen.
    Returns {camera: (x0, y0, x1, y1)}."""
    dark = background.max(axis=2) < 30
    height, width = dark.shape
    blobs, _ = label(dark)
    boxes = []
    for i, (ys, xs) in enumerate(find_objects(blobs), start=1):
        big = (ys.stop - ys.start) * (xs.stop - xs.start) > 0.04 * height * width
        touches_edge = (xs.start == 0 or ys.start == 0 or xs.stop == width or ys.stop == height)
        if big and not touches_edge and np.mean(blobs[ys, xs] == i) > 0.9:
            # 3 pixels are removed on each side because the edge is blurred
            boxes.append((xs.start + 3, ys.start + 3, xs.stop - 3, ys.stop - 3))
    if len(boxes) != 4:
        raise ValueError("Found %d camera previews instead of 4" % len(boxes))
    boxes.sort(key=lambda b: b[1])                       # top pair, then bottom pair
    ordered = sorted(boxes[:2]) + sorted(boxes[2:])      # left to right in each pair
    return dict(zip(CAMERAS, ordered))


def red_light(frame, background, box):
    """Red light above the background in one preview (the laser is red)."""
    x0, y0, x1, y1 = box
    light = cv2.subtract(frame[y0:y1, x0:x1, 2], background[y0:y1, x0:x1, 2])
    light[light <= NOISE] = 0
    return light


# ----------------------------- light per pulse ---------------------------
def find_spot(path, camera):
    """Find the large disc of light in the brightest image of one camera.
    Small bright dots next to it are reflections and stay outside the region.
    Returns (x0, y0, x1, y1) inside the preview."""
    background = get_background(path)
    box = find_previews(background)[camera]
    images = (red_light(frame, background, box) for frame in read_frames(path))
    best = max(images, key=lambda image: image.sum(dtype=float))
    blobs, _ = label(best > 0)
    sizes = np.bincount(blobs.ravel())[1:]
    ys, xs = find_objects(blobs)[np.argmax(sizes)]
    h, w = best.shape
    return (max(0, xs.start - REGION_MARGIN), max(0, ys.start - REGION_MARGIN),
            min(w, xs.stop + REGION_MARGIN), min(h, ys.stop + REGION_MARGIN))


def measure_video(path, spots):
    """Amount of light in the spot of each camera, in every frame."""
    background = get_background(path)
    previews = find_previews(background)
    light = {c: [] for c in CAMERAS}
    previous = {c: None for c in CAMERAS}
    for frame in read_frames(path):
        for c in CAMERAS:
            x0, y0, x1, y1 = spots[c]
            image = red_light(frame, background, previews[c])[y0:y1, x0:x1].copy()
            total = image.sum(dtype=float)
            if total == 0:
                previous[c] = None
            elif (previous[c] is not None and
                  cv2.absdiff(image, previous[c]).sum(dtype=float) < SAME_IMAGE * total):
                total = 0.0      # the recorder saved the same camera image again: skip it
            else:
                previous[c] = image
            light[c].append(total)
    return {c: np.array(light[c]) for c in CAMERAS}


def find_pulses(light, min_light):
    """A pulse is a group of frames in which at least one camera sees light.
    Returns a list of (first frame, last frame + 1)."""
    active = np.zeros(len(light[CAMERAS[0]]), dtype=bool)
    for c in CAMERAS:
        active |= light[c] > min_light[c]
    frames = np.where(active)[0]
    groups = np.split(frames, np.where(np.diff(frames) > MAX_GAP)[0] + 1)
    return [(max(0, g[0] - PAD), g[-1] + 1 + PAD) for g in groups]


def light_per_pulse(light, pulses):
    """Total light of every pulse in every camera."""
    return {c: np.array([light[c][start:stop].sum() for start, stop in pulses])
            for c in CAMERAS}


# ------------------------------- calibration -----------------------------
def calibrate(path_h, path_v):
    """Find the spot and the threshold of each camera.
    An H pulse should reach only H_A and H_B, and a V pulse only V_A and V_B.
        mean_1 = average light of the pulses that should be read as 1
        mean_0 = average light of the pulses that should be read as 0
        threshold = mean_0 + THRESHOLD_FRACTION * (mean_1 - mean_0)"""
    spots = {"H_A": find_spot(path_h, "H_A"), "H_B": find_spot(path_h, "H_B"),
             "V_A": find_spot(path_v, "V_A"), "V_B": find_spot(path_v, "V_B")}
    light = {"H": measure_video(path_h, spots), "V": measure_video(path_v, spots)}
    min_light = {c: MIN_PULSE * light[c[0]][c].max() for c in CAMERAS}   # c[0] is "H" or "V"
    energy = {p: light_per_pulse(light[p], find_pulses(light[p], min_light)) for p in "HV"}

    f = THRESHOLD_FRACTION
    thresholds, threshold_error = {}, {}
    for c in CAMERAS:
        one, zero = energy[c[0]][c], energy["V" if c[0] == "H" else "H"][c]
        thresholds[c] = zero.mean() + f * (one.mean() - zero.mean())
        # Error of a mean is std / sqrt(n). Then the usual propagation of errors.
        error_1 = one.std(ddof=1) / np.sqrt(len(one))
        error_0 = zero.std(ddof=1) / np.sqrt(len(zero))
        threshold_error[c] = np.hypot(f * error_1, (1 - f) * error_0)
        if not zero.max() < thresholds[c] < one.min():
            raise ValueError("The calibration pulses of %s are not separated" % c)
        print("%s  mean_1: %7.0f (%d pulses)  mean_0: %5.0f (%d pulses)  threshold: %6.0f +- %.0f"
              % (c, one.mean(), len(one), zero.mean(), len(zero),
                 thresholds[c], threshold_error[c]))
    return spots, min_light, thresholds, threshold_error


# ------------------------------- measurement -----------------------------
def count_coincidences(bit, letters):
    """Number of pulses in which a camera of Alice AND a camera of Bob both read 1.
    letters is "HV" or "DA"."""
    return {a + b: int(np.sum(bit[a + "_A"] & bit[b + "_B"])) for a in letters for b in letters}


def probabilities(counts):
    total = sum(counts.values())
    return {k: counts[k] / total for k in counts}


def corner(P):
    """Real part of the corner element rho_41 = <VV|rho|HH>, from the D/A diagonal.
    Valid when P_HV = P_VH = 0 (then rho_32 = 0 and Re(rho_41) = Delta / 2)."""
    return (P["DD"] - P["DA"] - P["AD"] + P["AA"]) / 2


def measure_diagonal(path, letters, spots, min_light, thresholds, threshold_error):
    """Diagonal of the density matrix in one basis. Works the same way in both bases;
    only the names of the cameras change."""
    light = measure_video(path, spots)
    energy = light_per_pulse(light, find_pulses(light, min_light))
    names = {c: c if letters == "HV" else NAME_IN_DA[c] for c in CAMERAS}

    def read(shift=0):
        """0/1 reading of every camera; shift moves the thresholds by a number of errors."""
        return {names[c]: energy[c] > thresholds[c] + shift * threshold_error[c]
                for c in CAMERAS}

    bit = read()
    counts = count_coincidences(bit, letters)
    P = probabilities(counts)

    # Binomial error: sigma_P = sqrt(P (1 - P) / N), with N = total number of coincidences.
    N = sum(counts.values())
    error = {k: np.sqrt(P[k] * (1 - P[k]) / N) for k in P}

    # Check of the thresholds (not added to the error): count again with all thresholds
    # moved by -1 and +1 error, and find the largest change of P.
    moved = [probabilities(count_coincidences(read(shift), letters)) for shift in (-1, 1)]
    threshold_change = max(abs(m[k] - P[k]) for m in moved for k in P)
    n = len(energy[CAMERAS[0]])

    used = int(np.sum((bit[letters[0] + "_A"] | bit[letters[1] + "_A"])
                      & (bit[letters[0] + "_B"] | bit[letters[1] + "_B"])))
    print("Pulses that were read by both Alice and Bob: %d" % used)
    for k in P:
        print("P_%s = %.3f +- %.3f   (%d counts)" % (k, P[k], error[k], counts[k]))
    print("Total coincidences N = %d" % N)
    print("Change of P when the thresholds move by one error (check): %.3f" % threshold_change)

    save_csv("pulses_%s.csv" % letters,
             ["pulse"] + ["light_" + names[c] for c in CAMERAS]
             + ["bit_" + names[c] for c in CAMERAS],
             [[i + 1] + [round(energy[c][i]) for c in CAMERAS]
              + [int(bit[names[c]][i]) for c in CAMERAS] for i in range(n)])
    result = {"counts": counts, "diagonal": P, "error": error,
              "coincidences": N, "pulses_used": used,
              "threshold_check": threshold_change}
    if letters == "DA":
        # Propagation of the four errors, ignoring correlations
        result["corner"] = corner(P)
        result["corner_error"] = 0.5 * np.sqrt(sum(e ** 2 for e in error.values()))
        print("Re(rho_41) = %.3f +- %.3f" % (result["corner"], result["corner_error"]))
    return result


# --------------------------------- output --------------------------------
def save_csv(name, header, rows):
    with open(os.path.join(RESULTS_FOLDER, name), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def plot_regions(path_h, path_v, spots):
    """Brightest value of each pixel in both calibration videos, with the regions."""
    brightest = None
    for path in (path_h, path_v):
        for frame in read_frames(path):
            brightest = frame.copy() if brightest is None else cv2.max(brightest, frame)
    previews = find_previews(get_background(path_h))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, c in zip(axes.flat, CAMERAS):
        x0, y0, x1, y1 = previews[c]
        ax.imshow(brightest[y0:y1, x0:x1, ::-1])
        a, b, d, e = spots[c]
        ax.add_patch(plt.Rectangle((a, b), d - a, e - b, fill=False, edgecolor="yellow"))
        ax.set_title(c)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_FOLDER, "check_regions.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    files = {name: os.path.join(DATA_FOLDER, name + ".mp4")
             for name in ("calib_5H", "calib_5V", "run_HV", "run_DA")}

    print("--- Calibration ---")
    spots, min_light, thresholds, threshold_error = calibrate(files["calib_5H"],
                                                              files["calib_5V"])
    plot_regions(files["calib_5H"], files["calib_5V"], spots)

    results = {"thresholds": thresholds, "threshold_errors": threshold_error}
    for letters in ("HV", "DA"):
        print("\n--- %s/%s basis ---" % tuple(letters))
        results[letters] = measure_diagonal(files["run_" + letters], letters, spots, min_light,
                                            thresholds, threshold_error)

    with open(os.path.join(RESULTS_FOLDER, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("\nSaved in the folder '%s'" % RESULTS_FOLDER)


if __name__ == "__main__":
    main()
