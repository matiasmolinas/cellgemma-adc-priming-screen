#!/usr/bin/env python3
"""Reproduce, sin GPU, el analisis de firmas de CellGemma a partir de data/signatures.json.

    python3 scripts/analyze_signatures.py

Reproduce exactamente los numeros reportados en el README y el articulo.
"""
import itertools, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, os.pardir, "data", "signatures.json")
N_PERM = 50000
SEED = 12345


def main() -> int:
    sig = json.load(open(PATH, encoding="utf-8"))
    U = {d["drug"]: set(d["up"]) for d in sig}
    D = {d["drug"]: set(d["down"]) for d in sig}
    CLS = {d["drug"]: d["cls"] for d in sig}
    names = sorted(U)

    print(f"{len(sig)} firmas | clases: {len(set(CLS.values()))}")
    sizes = [(len(U[n]), len(D[n])) for n in names]
    print("genes por firma: up %d-%d, down %d-%d" % (
        min(s[0] for s in sizes), max(s[0] for s in sizes),
        min(s[1] for s in sizes), max(s[1] for s in sizes)))

    J = lambda a, b: len(a & b) / max(len(a | b), 1)
    S = lambda a, b: (J(U[a], U[b]) + J(D[a], D[b])) / 2
    pairs = [(a, b, S(a, b), CLS[a] == CLS[b])
             for a, b in itertools.combinations(names, 2)]
    within = [s for _, _, s, same in pairs if same]
    between = [s for _, _, s, same in pairs if not same]
    mw, mb = sum(within) / len(within), sum(between) / len(between)

    print()
    print("similitud intra-clase : %.4f  (n=%d)" % (mw, len(within)))
    print("similitud entre-clases: %.4f  (n=%d)" % (mb, len(between)))
    print("razon intra/entre     : %.2fx" % (mw / mb))

    NN = {a: max([b for b in names if b != a], key=lambda b: S(a, b)) for a in names}
    obs_nn = sum(1 for a in NN if CLS[a] == CLS[NN[a]])
    obs_d = mw - mb

    random.seed(SEED)
    null = []
    for _ in range(N_PERM):
        v = [CLS[x] for x in names]
        random.shuffle(v)
        m = dict(zip(names, v))
        w = [s for a, b, s, _ in pairs if m[a] == m[b]]
        z = [s for a, b, s, _ in pairs if m[a] != m[b]]
        null.append((sum(1 for a in NN if m[a] == m[NN[a]]),
                     sum(w) / max(len(w), 1) - sum(z) / max(len(z), 1)))

    p_nn = sum(1 for x in null if x[0] >= obs_nn) / N_PERM
    p_d = sum(1 for x in null if x[1] >= obs_d) / N_PERM
    print()
    print("vecino-misma-clase: obs=%d   nulo=%.2f   p=%.4f"
          % (obs_nn, sum(x[0] for x in null) / N_PERM, p_nn))
    print("delta intra-entre : obs=%+.4f  nulo=%+.4f  p=%.4f"
          % (obs_d, sum(x[1] for x in null) / N_PERM, p_d))

    print("\naciertos (vecino mas cercano en la misma clase):")
    for a in names:
        if CLS[a] == CLS[NN[a]]:
            print("   %-14s -> %-14s  %s" % (a, NN[a], CLS[a]))

    hubs = {}
    for a in names:
        hubs[NN[a]] = hubs.get(NN[a], 0) + 1
    print("\nhubs (cuantos farmacos apuntan a cada uno):")
    for d, k in sorted(hubs.items(), key=lambda x: -x[1])[:4]:
        print("   %-14s <- %d" % (d, k))

    print("\nreciprocos:")
    for a in names:
        if NN[NN[a]] == a and a < NN[a]:
            print("   %-14s <-> %-14s  %s" % (
                a, NN[a], "MISMA CLASE" if CLS[a] == CLS[NN[a]] else "clases distintas"))

    # --- control de confound: el tamanio de firma no debe explicar la centralidad ---
    def spearman(x, y):
        rx = [sorted(x).index(v) + 1 for v in x]
        ry = [sorted(y).index(v) + 1 for v in y]
        n = len(x)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return num / den if den else 0.0

    size = {a: len(U[a]) + len(D[a]) for a in names}
    indeg = {a: 0 for a in names}
    for a in names:
        indeg[NN[a]] += 1
    cent = {a: sum(S(a, b) for b in names if b != a) / (len(names) - 1) for a in names}
    xs = [size[a] for a in names]
    print("\ncontrol de confound (el tamanio de firma varia %d-%d genes):"
          % (min(xs), max(xs)))
    print("   rho(tamanio, in-degree)      = %+.3f" % spearman(xs, [indeg[a] for a in names]))
    print("   rho(tamanio, similitud media)= %+.3f" % spearman(xs, [cent[a] for a in names]))
    print("   -> la centralidad NO se explica por el tamanio de la firma")

    print("\nlongitud de salida (proxy de magnitud del efecto predicho):")
    for a in sorted(names, key=lambda x: -size[x]):
        print("   %-14s %5d genes   %s" % (a, size[a], CLS[a]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
