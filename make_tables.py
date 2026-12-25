"""Tables 2 and 3 of the article. Writes three CSV files in results/."""
import csv
import os
import numpy as np
from hyperbolic import asymptotic_law, energies, frequencies, semiclassical_rule

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header] + rows)
    print(name)
    for row in [header] + rows:
        print("   " + "  ".join(str(c).rjust(11) for c in row))


levels = ["n=%d" % n for n in range(4)]
fmt = lambda values, digits=4: ["%.*f" % (digits, v) for v in values]

write("table_2.csv", ["theta*kappa=1, m=1"] + levels, [
    ["left product"] + fmt(energies(1.0, 1, 1)), ["half-sum"] + fmt(energies(1.0, 1)),
    ["right product"] + fmt(energies(1.0, 1, -1)), ["frequency"] + fmt(frequencies(1.0, 1))])

rows = []
for tk, m in ((.1, 0), (1.0, 0), (1.0, 1), (1.0, 2)):
    rows.append([tk, m, "numerical"] + fmt(energies(tk, m)))
    rows.append([tk, m, "rule"] + fmt([semiclassical_rule(tk, m, n) for n in range(4)]))
write("table_3_first_part.csv", ["theta*kappa", "|m|", "method"] + levels, rows)

ns = range(0, 16, 3)
exact = energies(1.0, 0, count=16, size=110, length=16.0)
write("table_3_second_part.csv", ["n", "numerical", "rule", "law"],
      [[n] + ["%.5g" % v for v in (exact[n], semiclassical_rule(1.0, 0, n), asymptotic_law(1.0, n))] for n in ns])

print("Largest change when the basis and the interval are modified:")
for tk, m in ((.1, 0), (1.0, 0), (1.0, 1), (1.0, 2)):
    print("   theta*kappa = %g, m = %d: %.1e" % (tk, m, np.abs(
        energies(tk, m) - energies(tk, m, size=100, length=min(18.0, 4 + 16 * np.sqrt(tk / 2)))).max()))
