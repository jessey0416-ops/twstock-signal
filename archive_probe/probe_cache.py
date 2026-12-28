import glob
import pandas as pd
import re

lines = open("train_target.py", encoding="utf-8").readlines()
for i in range(179, 220):
    print(i + 1, lines[i].rstrip())