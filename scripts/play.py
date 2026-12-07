"""Play clips with a policy: per-frame muscle activity, joint torques and ground reaction forces, and videos.

    python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test --list
    python scripts/play.py checkpoints/myodyssey_policy.pt --data data/example/test \\
        --clips 2015042_C3_04_c1 S064_StairAscent_T02_c1 --out runs/play --video

For every clip, writes <out>/<clip>.npz with the recorded quantities (see myodyssey.rollout.play) and, with
--video, <out>/<clip>.mp4 (muscles colored by activation). With --viewer, replays each clip in MuJoCo's interactive
viewer (needs a display), in a loop until its window is closed, then the next clip.
"""

import argparse
import os
import sys

# headless rendering, or the display's OpenGL with --viewer (set MUJOCO_GL=glfw on a desktop for videos too)
os.environ.setdefault("MUJOCO_GL", "glfw" if "--viewer" in sys.argv else "egl")

import numpy as np  # noqa: E402

from myodyssey.rollout import play, render, view  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="exported policy or training checkpoint")
    parser.add_argument("--data", required=True, help="folder with motions.npz and spawn_activations.npz")
    parser.add_argument("--clips", nargs="+", help="clip names (see --list)")
    parser.add_argument("--list", action="store_true", help="print the clip names of the dataset and exit")
    parser.add_argument("--out", default="runs/play")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--viewer", action="store_true", help="replay each clip in the interactive MuJoCo viewer")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    motions = os.path.join(args.data, "motions.npz")
    if args.list:
        names, lengths = np.load(motions)["clip_names"], np.load(motions)["clip_lengths"]
        for name, length in zip(names, lengths):
            print(f"{name}  {length:.1f} s")
        return
    assert args.clips, "name the clips to play (--clips), or list them (--list)"
    os.makedirs(args.out, exist_ok=True)
    recordings = play(args.checkpoint, motions, os.path.join(args.data, "spawn_activations.npz"), args.clips,
                      args.device)
    for recording in recordings:
        path = os.path.join(args.out, recording["clip"].replace("/", "_"))
        np.savez(path + ".npz", **recording)
        print(f"{recording['clip']}: {recording['time'][-1]:.1f} s, mean deviation "
              f"{1000 * recording['deviation'].mean():.0f} mm -> {path}.npz")
        if args.video:
            render(recording, path + ".mp4")
            print(f"  video -> {path}.mp4")
    if args.viewer:
        for recording in recordings:
            print(f"viewer: {recording['clip']} (close the window to go on)")
            view(recording)


if __name__ == "__main__":
    main()
