"""Copy Net6 from the installed WNTR package and check the hashes of the network files.

usage: python analysis/fetch_networks.py
"""
import hashlib
import os
import shutil
import sys

import wntr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHA256 = {"ctown/ctown_map.inp": "6A688289B796D78A75F4D2AAB9F9AE370826645763CF227A360B447AAF75D2BE",
          "net6/Net6.inp": "9A2AC6412469D4A5DC6352FC249F0C9841047AD1B908E0B7051FAF1B55DCAFAB",
          "richmond/Richmond_standard.inp": "912834FAF7A9A3556D4B9EE2B888074B69584CF44A26D434EE16B30888084E85"}


def main():
    net6 = os.path.join(ROOT, "data", "net6", "Net6.inp")
    if not os.path.exists(net6):
        os.makedirs(os.path.dirname(net6), exist_ok=True)
        shutil.copyfile(os.path.join(os.path.dirname(wntr.__file__), "library", "networks", "Net6.inp"), net6)
    wrong = 0
    for rel, want in SHA256.items():
        path = os.path.join(ROOT, "data", *rel.split("/"))
        if not os.path.exists(path):
            print(f"{rel}: missing, see data/README.md")
            continue
        with open(path, "rb") as f:
            same = hashlib.sha256(f.read()).hexdigest().upper() == want
        wrong += not same
        print(f"{rel}: {'same file as in the study' if same else 'DIFFERENT from the file used in the study'}")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
