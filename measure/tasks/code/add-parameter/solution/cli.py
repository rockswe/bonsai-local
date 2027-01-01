"""python3 cli.py NAME [GREETING]"""

import sys

from greeting import greet


def main(argv):
    if not argv:
        return "usage: cli.py NAME [GREETING]"
    return greet(*argv[:2])


if __name__ == "__main__":
    print(main(sys.argv[1:]))
