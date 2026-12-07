"""make_golden_header.py -- golden_io.txt -> board/golden.h (raw Q11.20 inputs).

    python make_golden_header.py ../export_fw/golden_io.txt ../board/golden.h
"""
import sys

from fpga_link import to_fixed


def main(src, dst):
    L = open(src).read().split("\n")
    n = int(L[0])
    X = [[float(v) for v in L[1 + 3 * i].split()] for i in range(n)]
    DK = [[float(v) for v in L[2 + 3 * i].split()] for i in range(n)]
    n_in = len(X[0])
    q = lambda v: str(to_fixed(v))  # noqa: E731
    with open(dst, "w") as f:
        f.write(f"/* generated from {src} */\n#pragma once\n#include <stdint.h>\n")
        f.write(f"#define N_GOLDEN {n}\n#define N_IN {n_in}\n")
        f.write(f"static const int32_t G_FEATS[{n}][{n_in}] = {{" +
                ",".join("{" + ",".join(q(v) for v in x) + "}" for x in X) + "};\n")
        f.write(f"static const int32_t G_DELTA[{n}][3] = {{" +
                ",".join("{" + ",".join(q(v) for v in dk[:3]) + "}" for dk in DK) + "};\n")
        f.write(f"static const int32_t G_KAPPA[{n}] = {{" + ",".join(q(dk[3]) for dk in DK) + "};\n")
    print(f"wrote {dst}: {n} vectors, {n_in} inputs")


if __name__ == "__main__":
    main(*sys.argv[1:3])
