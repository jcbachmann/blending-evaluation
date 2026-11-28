#!/usr/bin/env python
import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np


def process_file(filename):
    length = 0
    depth = 0
    z = []
    with open(filename) as f:
        for line in csv.reader(f, delimiter="\t"):
            length += 1
            depth = len(line)
            z.append([float(i) for i in line])

    m = max(depth, length)
    x, y = np.meshgrid(np.arange(depth), np.arange(length))
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x, y, np.array(z), cmap="jet", rstride=5, cstride=5)
    ax.auto_scale_xyz([0, m], [0, m], [0, m])
    plt.show()


def main(args):
    process_file(args.filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="script converting height map to png visualization")
    parser.add_argument("filename", type=str, help="heightmap file to process")

    main(parser.parse_args())
