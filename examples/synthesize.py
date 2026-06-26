"""Write a four-second trace to stdout with two known impulsive errors."""
import math
import random

rng = random.Random(10)
print("time_s,value")
for i in range(512):
    t = i / 128
    y = 1.2 + 2 * math.sin(2 * math.pi * 6 * t) + .35 * math.sin(2 * math.pi * 17 * t)
    y += rng.gauss(0, .02) + {83: 4, 362: -4}.get(i, 0)
    print(f"{t},{y:.6f}")
