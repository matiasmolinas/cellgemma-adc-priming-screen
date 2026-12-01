#!/usr/bin/env python3
"""Control quimico: ¿la similitud entre firmas se explica por la similitud de los SMILES?

    uv run --no-project --with rdkit python scripts/chemical_control.py

El SMILES de cada farmaco va dentro del prompt de CellGemma, asi que dos farmacos
de estructura parecida podrian dar firmas parecidas sin que medie nada biologico.
Este script lo testea con Tanimoto sobre fingerprints de Morgan.

Requiere rdkit (no esta en las dependencias del resto del repo).
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "data")
N_PERM = 20000
SEED = 7


def avg_ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        tie = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = tie
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = avg_ranks(x), avg_ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def main() -> int:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    sig = json.load(open(os.path.join(DATA, "signatures.json"), encoding="utf-8"))
    lib = {d["drug"]: d["smiles"]
           for d in json.load(open(os.path.join(DATA, "drug_library.json"), encoding="utf-8"))}
    U = {d["drug"]: set(d["up"]) for d in sig}
    D = {d["drug"]: set(d["down"]) for d in sig}
    CLS = {d["drug"]: d["cls"] for d in sig}
    names = sorted(U)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp = {n: gen.GetFingerprint(Chem.MolFromSmiles(lib[n])) for n in names}
    tan = lambda a, b: DataStructs.TanimotoSimilarity(fp[a], fp[b])
    J = lambda a, b: len(a & b) / max(len(a | b), 1)
    S = lambda a, b: (J(U[a], U[b]) + J(D[a], D[b])) / 2

    rows = [(a, b, tan(a, b), S(a, b), CLS[a] == CLS[b])
            for a, b in itertools.combinations(names, 2)]
    tx = [r[2] for r in rows]
    sy = [r[3] for r in rows]
    rho = spearman(tx, sy)

    random.seed(SEED)
    cnt = 0
    for _ in range(N_PERM):
        sh = sy[:]
        random.shuffle(sh)
        if spearman(tx, sh) >= rho:
            cnt += 1

    print("Tanimoto (Morgan r=2, 2048 bits) vs similitud de firmas")
    print("  pares: %d" % len(rows))
    print("  rho = %+.3f   p = %.4f  (%d permutaciones)" % (rho, (cnt + 1) / (N_PERM + 1), N_PERM))
    print("  -> si rho no es significativo, la similitud de firmas NO es similitud quimica")

    print("\ntop-5 pares por similitud QUIMICA (la prueba mas dura):")
    for a, b, t, s, same in sorted(rows, key=lambda r: -r[2])[:5]:
        print("  %-13s %-13s Tanimoto=%.3f  firma=%.3f  %s"
              % (a, b, t, s, "MISMA CLASE" if same else ""))

    print("\ntop-5 pares por similitud de FIRMA:")
    for a, b, t, s, same in sorted(rows, key=lambda r: -r[3])[:5]:
        print("  %-13s %-13s firma=%.3f  Tanimoto=%.3f  %s"
              % (a, b, s, t, "MISMA CLASE" if same else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
