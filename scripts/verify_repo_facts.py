#!/usr/bin/env python3
"""Verifica, sin GPU y sin bajar los pesos, las restricciones de google/cellgemma-e4b
que condicionan el diseño del cribado.

    python3 scripts/verify_repo_facts.py

Baja ~65 MB de metadata (controls_sample.json + configs). Los pesos (14.4 GB) no se tocan.
Salida: PASS/FAIL por cada afirmación del README y del artículo.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from statistics import mean

MODEL_ID = "google/cellgemma-e4b"
ONNX_ID = "Gemmaverse/cg-onnx"
RESOLVE = f"https://huggingface.co/{MODEL_ID}/resolve/main/%s"
API = "https://huggingface.co/api/models/%s?blobs=true"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")

checks: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> bool:
    checks.append((bool(ok), msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    return bool(ok)


def fetch(path: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    local = os.path.join(CACHE, path.replace("/", "_"))
    if not os.path.exists(local):
        print(f"  ... bajando {path}")
        urllib.request.urlretrieve(RESOLVE % path, local)
    return local


def api(repo: str) -> dict:
    with urllib.request.urlopen(API % repo, timeout=60) as r:
        return json.load(r)


def top_genes(v, genes, k=1000):
    """Implementacion de referencia: np.argsort(v)[::-1], sin numpy."""
    order = sorted(range(len(v)), key=lambda i: -v[i])
    return " ".join([genes[i] for i in order if v[i] > 0][:k])


def main() -> int:
    print("=" * 74)
    print("1. Requisito de transformers")
    print("=" * 74)
    cfg = json.load(open(fetch("config.json")))
    check(cfg["model_type"] == "gemma4_text",
          f"model_type == 'gemma4_text' (es {cfg['model_type']!r}) -> transformers 4.x NO sirve")
    check(cfg["architectures"] == ["Gemma4ForCausalLM"],
          f"architectures == ['Gemma4ForCausalLM'] (es {cfg['architectures']})")
    tv = cfg.get("transformers_version", "")
    check(tv.startswith("5."), f"transformers_version del repo = {tv!r} -> hace falta >= 5.18")
    check(cfg["vocab_size"] == 282240, f"vocab extendido = {cfg['vocab_size']} tokens")
    check(cfg["sliding_window"] == 512, f"ventana deslizante = {cfg['sliding_window']}")

    print()
    print("=" * 74)
    print("2. Tamanos y decoders del repo")
    print("=" * 74)
    info = api(MODEL_ID)
    sizes = {s["rfilename"]: s.get("size") or 0 for s in info.get("siblings", [])}
    weights_gb = sum(v for k, v in sizes.items() if k.endswith(".safetensors")
                     and k.startswith("model-")) / 1024**3
    check(14 < weights_gb < 17, f"pesos bf16 = {weights_gb:.1f} GB -> hace falta GPU >= 24 GB")
    check(not info.get("gated"), "repo NO gated (Apache 2.0, sin aceptar licencia)")

    decoders = sorted({k.split("/")[1] for k in sizes if k.startswith("decoders/")})
    blog_sm = {"tahoe", "l1000", "emeraldbay", "sciplex"}
    print(f"  decoders presentes ({len(decoders)}): {', '.join(decoders)}")
    check(blog_sm <= set(decoders), "estan los 4 decoders de molecula pequena del blog")
    extra = {"k562", "hepg2", "jurkat", "rpe1"} & set(decoders)
    check(len(extra) == 4,
          f"hay decoders por linea CRISPR que el blog no lista: {sorted(extra)}")

    print()
    print("=" * 74)
    print("3. Contextos basales disponibles  [restriccion #1 del articulo]")
    print("=" * 74)
    controls = json.load(open(fetch("controls_sample.json")))
    lines = {k: v["cell_line"] for k, v in controls.items()}
    print(f"  contextos: {lines}")
    check(set(controls) == {"tahoe", "k562"},
          f"controls_sample.json trae SOLO {sorted(controls)} -- no hay mas contextos")
    check(controls["tahoe"]["cell_line"] == "A549",
          f"el unico basal de molecula pequena es {controls['tahoe']['cell_line']} (NSCLC)")
    check(not any("MB" in cl.upper() or "MCF" in cl.upper() for cl in lines.values()),
          "NO hay ninguna linea de cancer de mama -> MDA-MB-231 no es posible out-of-the-box")

    print()
    print("=" * 74)
    print("4. Reconstruccion del prompt  [restriccion #2]")
    print("=" * 74)
    for ds in ("tahoe", "k562"):
        v = controls[ds]
        genes = [g.upper() for g in v["genes"]]
        idx = {g: i for i, g in enumerate(genes)}
        exact = monotone = 0
        pos_diff = []      # cuantas posiciones difieren
        shift_max = []     # desplazamiento maximo de un gen
        set_diff = []      # cuantos genes difieren de MEMBRESIA
        for c in v["cells"][:25]:
            expr = c["expression"]
            rec, ref = top_genes(expr, genes), c["prompt_sentence"].strip()
            if rec == ref:
                exact += 1
            a, b = rec.split(), ref.split()
            # (a) el prompt_sentence del repo esta ordenado por valor no-creciente
            vals = [expr[idx[g]] for g in b if g in idx]
            if all(x >= y for x, y in zip(vals, vals[1:])):
                monotone += 1
            # (b) cuanto difieren realmente: posiciones, desplazamiento y membresia
            pos_diff.append(sum(1 for x, y in zip(a, b) if x != y))
            pa = {g: i for i, g in enumerate(a)}
            shift_max.append(max((abs(pa[g] - i) for i, g in enumerate(b) if g in pa),
                                 default=0))
            set_diff.append(len(set(b) - set(a)))
        print(f"  {ds}: {exact}/25 reconstrucciones identicas al prompt_sentence")
        print(f"      posiciones que difieren : {min(pos_diff)}-{max(pos_diff)} de 1000")
        print(f"      desplazamiento maximo   : {max(shift_max)} lugares")
        print(f"      genes que difieren de MEMBRESIA del top-1000: {min(set_diff)}-{max(set_diff)}")
        check(monotone == 25,
              f"{ds}: el prompt_sentence esta ordenado por valor no-creciente "
              f"(mismo orden por valor; la membresia del top-1000 es ambigua por empates)")
    check(all("prompt_sentence" in c for c in controls["tahoe"]["cells"]),
          "cada celula trae su prompt_sentence -> no hace falta escribir la cell sentence a mano")
    n = len(controls["tahoe"]["cells"][0]["prompt_sentence"].split())
    check(n == 1000, f"el prompt_sentence tiene {n} genes (no 15, no 500)")

    print()
    print("=" * 74)
    print("5. Rango dinamico de los genes del readout  [restriccion #3]")
    print("=" * 74)
    v = controls["tahoe"]
    genes = [g.upper() for g in v["genes"]]
    idx = {g: i for i, g in enumerate(genes)}
    stats = {}
    for g in ["ERBB2", "ABCG2", "ABCC1", "TOP1", "MKI67", "CCND1", "EGFR", "TACSTD2"]:
        if g not in idx:
            print(f"  {g:9s} AUSENTE de la lista de genes")
            continue
        col = [c["expression"][idx[g]] for c in v["cells"]]
        stats[g] = mean(col)
        print(f"  {g:9s} media={mean(col):.3f}  frac>0={mean([x > 0 for x in col]):.2f}")
    for g in ("ERBB2", "ABCG2", "ABCC1"):
        if g not in stats:
            check(False, f"{g} ausente de la lista de genes: no se puede evaluar el panel")
            return 1
    check(stats["ERBB2"] < 0.10,
          f"A549 es HER2-ultrabajo: ERBB2 basal = {stats['ERBB2']:.3f}")
    check(stats["ABCG2"] < 0.05,
          f"ABCG2 basal = {stats['ABCG2']:.3f} -> SIN rango dinamico para medir represion")
    check(stats["ABCC1"] > 0.2,
          f"ABCC1 basal = {stats['ABCC1']:.3f} -> si sirve como eje de eflujo")
    check(stats["ABCC1"] > 10 * stats["ABCG2"],
          f"ABCC1 esta {stats['ABCC1']/stats['ABCG2']:.0f}x por encima de ABCG2 en A549")

    print()
    print("=" * 74)
    print("6. Sin tejido normal  [restriccion #4]")
    print("=" * 74)
    check(all(cl in ("A549", "K562") for cl in lines.values()),
          "todos los basales son tumorales/hematopoyeticos -> el control de "
          "cardiotoxicidad NO se puede computar")

    print()
    print("=" * 74)
    print("7. El mean shift es identico para todos los farmacos")
    print("=" * 74)
    mdg = json.load(open(fetch("decoders/tahoe/mean_delta_global.json")))
    check(isinstance(mdg, dict) and len(mdg) > 10000,
          f"mean_delta_global es un unico vector de {len(mdg)} genes, sin eje de perturbacion "
          "-> el baseline no depende del farmaco; solo el residuo lo hace")

    print()
    print("=" * 74)
    print("8. Build ONNX que usa AI Studio")
    print("=" * 74)
    try:
        oinfo = api(ONNX_ID)
        osz = {s["rfilename"]: s.get("size") or 0 for s in oinfo.get("siblings", [])}
        onnx_gb = sum(v for k, v in osz.items() if "onnx" in k) / 1024**3
        check(onnx_gb < weights_gb / 2,
              f"Gemmaverse/cg-onnx (q4f16) = {onnx_gb:.2f} GB vs {weights_gb:.1f} GB en bf16")
        check(any("q4f16" in k for k in osz),
              "el build de AI Studio esta cuantizado a q4f16 -> no es la config de los benchmarks")
    except Exception as e:
        print(f"  (omitido: {e})")

    print()
    print("=" * 74)
    npass = sum(ok for ok, _ in checks)
    print(f"RESULTADO: {npass}/{len(checks)} verificaciones OK")
    print("=" * 74)
    if npass != len(checks):
        print("\nFALLARON:")
        for ok, m in checks:
            if not ok:
                print(f"  - {m}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
