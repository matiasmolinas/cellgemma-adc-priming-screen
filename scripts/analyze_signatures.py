#!/usr/bin/env python3
"""Reproduce, sin GPU, el analisis de firmas de CellGemma desde data/signatures.json.

    python3 scripts/analyze_signatures.py

Reproduce exactamente los numeros de la Parte 4.7 del articulo y del README.

Nota metodologica: las 22 firmas NO tienen la misma longitud. 14 farmacos llegaron
al tope de 2048 tokens (1024 genes emitidos) y 8 terminaron antes (427-880). El
indice de Jaccard entre conjuntos de tamanio muy distinto esta acotado por el
cociente de tamanios, asi que el analisis principal se restringe a las 14
comparables. Se reportan los dos para que se vea el efecto.
"""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, os.pardir, "data", "signatures.json")
N_PERM = 50000
SEED = 12345
CAP_GENES = 1000  # un farmaco que emitio >= esto llego al tope de 2048 tokens


def avg_ranks(v):
    """Rangos con empates promediados (lo que hace scipy.stats.rankdata)."""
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


def analyze(names, U, D, CLS, label, n_perm=N_PERM, seed=SEED):
    """Similitud intra vs entre clases + test de permutacion de las etiquetas."""
    names = sorted(names)
    cls_sizes = Counter(CLS[n] for n in names)
    ceiling = sum(v for v in cls_sizes.values() if v > 1)

    J = lambda a, b: len(a & b) / max(len(a | b), 1)
    S = lambda a, b: (J(U[a], U[b]) + J(D[a], D[b])) / 2

    pairs = [(a, b, S(a, b), CLS[a] == CLS[b])
             for a, b in itertools.combinations(names, 2)]
    within = [s for _, _, s, same in pairs if same]
    between = [s for _, _, s, same in pairs if not same]
    if not within:
        print(f"{label}: sin pares intra-clase")
        return None
    mw, mb = sum(within) / len(within), sum(between) / len(between)

    NN = {a: max([b for b in names if b != a], key=lambda b: S(a, b)) for a in names}
    obs_nn = sum(1 for a in NN if CLS[a] == CLS[NN[a]])
    obs_d = mw - mb

    random.seed(seed)
    c_nn = c_d = 0
    for _ in range(n_perm):
        v = [CLS[x] for x in names]
        random.shuffle(v)
        m = dict(zip(names, v))
        w = [s for a, b, s, _ in pairs if m[a] == m[b]]
        z = [s for a, b, s, _ in pairs if m[a] != m[b]]
        if sum(1 for a in NN if m[a] == m[NN[a]]) >= obs_nn:
            c_nn += 1
        if sum(w) / max(len(w), 1) - sum(z) / max(len(z), 1) >= obs_d:
            c_d += 1
    # (c+1)/(N+1): estimador sin sesgo, nunca reporta p=0
    p_nn, p_d = (c_nn + 1) / (n_perm + 1), (c_d + 1) / (n_perm + 1)

    n_single = sum(1 for v in cls_sizes.values() if v == 1)
    print(f"{label}  ({len(names)} farmacos, {len(cls_sizes)} clases, "
          f"{n_single} de un solo miembro)")
    print("   intra-clase  %.4f  (n=%d pares)" % (mw, len(within)))
    print("   entre-clases %.4f  (n=%d pares)" % (mb, len(between)))
    print("   razon intra/entre: %.2fx" % (mw / mb))
    print("   vecino mas cercano en su clase: %d de %d posibles   p=%.4f"
          % (obs_nn, ceiling, p_nn))
    print("   delta intra-entre: %+.4f                        p=%.4f" % (obs_d, p_d))
    return {"NN": NN, "S": S, "obs_nn": obs_nn, "ceiling": ceiling,
            "p_nn": p_nn, "p_d": p_d, "ratio": mw / mb, "pairs": pairs}


def main() -> int:
    sig = json.load(open(PATH, encoding="utf-8"))
    UP_raw = {d["drug"]: d["up"] for d in sig}
    DN_raw = {d["drug"]: d["down"] for d in sig}
    U = {d["drug"]: set(d["up"]) for d in sig}
    D = {d["drug"]: set(d["down"]) for d in sig}
    CLS = {d["drug"]: d["cls"] for d in sig}
    names = sorted(U)

    emitted = {n: len(UP_raw[n]) + len(DN_raw[n]) for n in names}
    cap = [n for n in names if emitted[n] >= CAP_GENES]
    short = [n for n in names if emitted[n] < CAP_GENES]

    print("=" * 74)
    print("DATOS")
    print("=" * 74)
    print("  %d firmas | %d clases mecanisticas" % (len(sig), len(set(CLS.values()))))
    print("  genes EMITIDOS (crudos): %d-%d" % (min(emitted.values()), max(emitted.values())))
    print("  genes UNICOS: up %d-%d, down %d-%d" % (
        min(len(U[n]) for n in names), max(len(U[n]) for n in names),
        min(len(D[n]) for n in names), max(len(D[n]) for n in names)))
    dups = sum(1 for n in names if len(UP_raw[n]) > len(U[n]) or len(DN_raw[n]) > len(D[n]))
    worst = max(names, key=lambda n: (len(UP_raw[n]) - len(U[n])) + (len(DN_raw[n]) - len(D[n])))
    print("  firmas con genes REPETIDOS: %d/%d (peor: %s, %d repeticiones)" % (
        dups, len(names), worst,
        (len(UP_raw[worst]) - len(U[worst])) + (len(DN_raw[worst]) - len(D[worst]))))
    print("  firmas con un gen en up Y down: %d" % sum(1 for n in names if U[n] & D[n]))
    print()
    print("  al tope de tokens (>=%d emitidos): %d  %s" % (CAP_GENES, len(cap), sorted(cap)))
    print("  terminaron antes:                 %d  %s" % (len(short), sorted(short)))
    print("  -> Jaccard entre conjuntos de tamanio muy distinto no es comparable;")
    print("     el analisis principal usa solo las %d del tope." % len(cap))

    print()
    print("=" * 74)
    print("A. PANEL COMPLETO (longitudes heterogeneas -- NO es el analisis principal)")
    print("=" * 74)
    full = analyze(names, U, D, CLS, "completo")

    print()
    print("=" * 74)
    print("B. SOLO LAS COMPARABLES (todas al tope) -- ANALISIS PRINCIPAL")
    print("=" * 74)
    res = analyze(cap, U, D, CLS, "comparables")
    if res is None:
        return 1
    NN, S = res["NN"], res["S"]

    print("\n   aciertos (vecino mas cercano en la misma clase):")
    for a in sorted(cap):
        if CLS[a] == CLS[NN[a]]:
            recip = " (reciproco)" if NN[NN[a]] == a else ""
            print("      %-13s -> %-13s  %s%s" % (a, NN[a], CLS[a], recip))

    print("\n   robustez: dejar una clase afuera")
    for drop in sorted({CLS[n] for n in cap}):
        sub = [n for n in cap if CLS[n] != drop]
        c = Counter(CLS[n] for n in sub)
        if not any(v > 1 for v in c.values()):
            continue
        r = analyze(sub, U, D, CLS, "      sin %s" % drop, n_perm=10000, seed=SEED + 1)

    print()
    print("=" * 74)
    print("C. CONTROLES")
    print("=" * 74)
    indeg = {a: 0 for a in names}
    NNf = full["NN"]
    for a in names:
        indeg[NNf[a]] += 1
    size = {a: len(U[a]) + len(D[a]) for a in names}
    cent = {a: sum(full["S"](a, b) for b in names if b != a) / (len(names) - 1) for a in names}
    xs = [size[a] for a in names]
    print("  confound de tamanio, a nivel de farmaco:")
    print("     rho(tamanio, in-degree)       = %+.3f" % spearman(xs, [indeg[a] for a in names]))
    print("     rho(tamanio, similitud media) = %+.3f" % spearman(xs, [cent[a] for a in names]))
    pr = full["pairs"]
    mn = [min(size[a], size[b]) for a, b, _, _ in pr]
    sm = [size[a] + size[b] for a, b, _, _ in pr]
    sv = [s for _, _, s, _ in pr]
    print("  confound de tamanio, a nivel de PAR (el que importa):")
    print("     rho(min tamanio del par, similitud) = %+.3f" % spearman(mn, sv))
    print("     rho(suma de tamanios, similitud)    = %+.3f" % spearman(sm, sv))
    both = [s for a, b, s, _ in pr if a in cap and b in cap]
    rest = [s for a, b, s, _ in pr if not (a in cap and b in cap)]
    print("     similitud media, pares ambos-al-tope: %.4f (n=%d)" % (sum(both) / len(both), len(both)))
    print("     similitud media, el resto de pares  : %.4f (n=%d)" % (sum(rest) / len(rest), len(rest)))
    print("     -> las firmas cortas tienen MAS similitud de fondo entre si:")
    print("        de ahi salen los falsos positivos, no los aciertos.")

    print("\n  par mas similar de todo el panel:")
    top = max(pr, key=lambda p: p[2])
    print("     %.3f  %s / %s  (%s)" % (
        top[2], top[0], top[1], "misma clase" if top[3] else "CLASES DISTINTAS"))
    print("     ambos en el grupo de firma corta: %s" % (top[0] in short and top[1] in short))
    return 0


if __name__ == "__main__":
    sys.exit(main())
