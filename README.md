# CellGemma ADC Priming Screen

Cribado virtual con [CellGemma](https://huggingface.co/google/cellgemma-e4b) (Google DeepMind, Apache 2.0) para priorizar fármacos aprobados por la FDA que podrían sensibilizar tumores **HER2-ultrabajo** a ADCs anti-HER2 (T-DXd / *Enhertu*).

> **Solo investigación.** Generación de hipótesis in-silico. CellGemma no es para diagnóstico ni decisión clínica. Toda predicción requiere validación en laboratorio húmedo.

---

## Qué hay acá

```
notebooks/CellGemma_ADC_Priming_Screen.ipynb   el cribado completo (Colab, GPU)
scripts/verify_repo_facts.py                    verifica las restricciones del repo (sin GPU)
data/drug_library.json                          22 fármacos, SMILES de PubChem + CID
article/articulo-es.md                          el artículo
results/                                        salidas del notebook
```

## Arranque rápido

1. Abrí `notebooks/CellGemma_ADC_Priming_Screen.ipynb` en Google Colab.
2. Runtime → **A100** o **L4** (ver tabla de GPU abajo).
3. Ejecutá todas las celdas. La prueba de humo (celda 5.3) falla ruidosamente si el formato de prompt está mal.

Para verificar los hechos del repo sin GPU ni descargar los pesos:

```bash
python3 scripts/verify_repo_facts.py     # ~65 MB de metadata, sin pesos
```

---

## Decisiones de diseño (y por qué)

Cuatro restricciones del repo real obligan a rediseñar el experimento "obvio":

| Supuesto habitual | Realidad | Decisión |
|---|---|---|
| Basal `MDA-MB-231` (mama) | `controls_sample.json` trae **solo A549 y K562**. Ninguna línea de mama | Correr en **A549** (NSCLC, `ERBB2`=0.031), que está *en distribución* para el decoder `tahoe` |
| *Cell sentence* escrita a mano | Se exigen los **top-1000** genes; el repo ya trae el `prompt_sentence` exacto | Usar `prompt_sentence` verbatim para `Source:` |
| Medir represión de `ABCG2` | En A549 `ABCG2`≈0.018 → **sin rango dinámico** | Eje de eflujo = **`ABCC1`/MRP1** (0.298). `ABCG2` solo como secundario |
| Control de cardiotoxicidad | No hay basal de tejido normal ni decoder cardíaco | Eliminado. Reemplazado por **dosis-respuesta** + **especificidad de contexto** |

Y dos propiedades del modelo que cambian el readout:

- **Es estocástico** (`do_sample=True, temperature=0.7`). Una generación por fármaco no es un resultado. Medimos **frecuencia de llamada** sobre `N_CELLS × N_REPLICATES` muestras.
- **El decoder solo asigna delta a los genes que el modelo nombra.** Si `ERBB2` no aparece en la salida, su LFC es exactamente el del *mean shift* global, que es **idéntico para todos los fármacos**. La señal confiable es **ordinal**, no métrica.

### Lectura

```
call_GEN = frac(muestras con +GEN) − frac(muestras con −GEN)        ∈ [−1, 1]

APS = 1.0·z(call_ERBB2) − 0.6·z(call_ABCC1) − 0.4·z(call_MKI67) + 0.4·z(call_TOP1)
```

Los pesos son un **prior explícito, no un hecho**. El notebook reporta cada componente por separado.

### Controles

| Control | Qué prueba |
|---|---|
| Metformina, dexametasona en el panel | Controles negativos mecanísticos. Si quedan arriba, el score mide ruido |
| Dosis-respuesta (0.01→10 µM) | Coherencia farmacológica. Una respuesta plana es alarma |
| Mismo fármaco en K562 | Dependencia de contexto (cualitativo: es comparación entre datasets) |
| Brazo CRISPR en K562 | Consistencia mecanística. **No valida** el brazo químico |

---

## Medido en una corrida real (L4, bf16, Colab Pro)

| Qué | Valor |
|---|---|
| Carga del modelo | 1 min (14.4 GB, bf16, sin cuantizar) |
| Generación @ `max_new_tokens=2048` | **210 s** |
| Genes emitidos @ 2048 | 512 up + 512 down (**cortado por el tope**, ~2 tokens/gen) |
| Velocidad de decodificación | ~12 tok/s |
| Entorno | `transformers` 5.25.0, `torch` 2.14.1+cu130, Python 3.13 |

**La salida alterna up/down en orden de rango:**

```
+HSPA5 -SMAD3 +SAT1 -MDM2 +HSP90B1 -CA12 +H3-3B -PTPRJ +HSP90AA1 -GRB10 +H1-0 -FNDC3B ...
```

Truncar en N tokens conserva exactamente el **top-N/2 de cada dirección**: es un corte limpio, no un sesgo de signo. Pero el modelo **no termina solo** dentro de 2048 tokens, así que el presupuesto de tokens define cuán abajo del ranking se puede mirar.

Consecuencia práctica: el cribado completo con los valores por defecto (22 fármacos × 3 células × 4 réplicas) son **horas**, no decenas de minutos. Usá el diseño en dos etapas — sonda de longitud (celda 5.4) primero, cribado después.

### Advertencia sobre genes silenciados

CellGemma emite un **ranking de residuos**. Un gen casi apagado en el basal tiene que superar en magnitud de residuo a cientos de genes que sí se mueven. En A549: `ERBB2` = 0.031, `GPNMB` = 0.001, `TACSTD2` = 0.002.

**Resultado medido con el presupuesto completo de 8192 tokens** (celda 5.4, 1 generación por fármaco):

```
[('Panobinostat', 2048, 2048, -1, -1),
 ('Vorinostat',   2048, 2048, -1, -1),
 ('Trametinib',   2048, 2048, -1, -1)]
     (farmaco, n_up, n_down, rango_ERBB2_up, rango_ERBB2_down)   -1 = no nombrado
```

Los tres emitieron 2048 genes por dirección (otra vez al tope) y **ninguno nombró `ERBB2`**. Pero sí nombraron los genes con basal más alto, y de forma biológicamente coherente:

```
Panobinostat : sube MKI67    | baja CCND1, EGFR
Vorinostat   : (nada)        | baja CCND1, EGFR
Trametinib   : sube ABCC1    | baja TOP1, CCND1, EGFR
```

| Gen | Basal A549 | ¿Entra en el ranking? |
|---|---|---|
| `EGFR` | 0.895 | sí (los 3) |
| `TOP1` | 0.475 | sí |
| `ABCC1` | 0.298 | sí |
| `MKI67` | 0.247 | sí |
| `CCND1` | 0.147 | sí (los 3) |
| **`ERBB2`** | **0.031** | **no (ninguno)** |

**La salida está gateada por expresión basal.** Hay un umbral por debajo del cual un gen no entra en la lista de residuos, por potente que sea la perturbación.

> **El modo de falla silencioso:** un cribado corrido sin este chequeo devuelve `call_ERBB2 = 0.00` para todo el panel. Ese CSV se ve **idéntico** a "ningún fármaco afecta a HER2" (conclusión biológica) cuando en realidad significa "el gen nunca entró en la salida" (artefacto del formato). **Corré siempre la celda 5.4 antes del cribado.**

### El costo de detección por gen

El presupuesto necesario para *ver* un gen es ≈ **4 × su rango** (salida alternada, ~2 tokens/gen). Medido sobre las listas de 8192 tokens:

| Gen (fármaco) | Rango | Tokens necesarios |
|---|---|---|
| `TOP1` (Trametinib) | 33 | **136** |
| `MKI67` (Panobinostat) | 79 | 320 |
| `CCND1` (Trametinib) | 442 | 1.772 |
| `EGFR` (Vorinostat) | 593 | 2.376 |
| `ABCC1` (Trametinib) | 1.770 | **7.084** |
| `CCND1` (Vorinostat) | 2.042 | 8.172 |

**50× de diferencia entre genes del mismo panel**, y el rango depende del fármaco, no solo del gen. Por eso un panel fijo de genes no es el instrumento adecuado para este modelo: reformular el cribado hacia `ABCC1` a 2048 tokens habría dado ceros igual.

## Resultado: ¿codifica CellGemma mecanismo de acción?

Lo que el modelo sí hace de forma confiable es emitir ~505 genes up y ~503 down en cada generación. Comparando **firmas completas** (Jaccard promedio de los conjuntos up y down) — 22 fármacos, 1 firma cada uno, 2048 tokens, **3.981 s (66 min) en L4**:

```
similitud intra-clase : 0.1774  (n=14 pares)
similitud entre-clases: 0.1414  (n=217 pares)
razon intra/entre     : 1.25x

vecino mas cercano en la misma clase: obs=5   nulo=1.33   p=0.018
delta similitud intra-entre        : obs=+0.0360  nulo=+0.0001  p=0.104
      (50.000 permutaciones de las etiquetas de clase)
```

Reproducible sin GPU desde los datos crudos:

```bash
python3 scripts/analyze_signatures.py     # usa data/signatures.json
```

**Hay estructura de MoA, significativa pero débil.** Los 5 aciertos:

```
Belinostat   <-> Panobinostat   HDACi (reciproco)
Entinostat    -> Vorinostat     HDACi
Selumetinib  <-> Trametinib     MEK   (reciproco)
```

Toda la señal viene de los HDACi y del par MEK: las dos clases con programas transcripcionales más distintivos.

Cautelas, medidas:

- **Las dos estatinas no se emparejan entre sí** (`Lovastatin → Lapatinib`, `Simvastatin → Dexamethasone`). Mismo mecanismo, firmas distintas.
- **Lovastatina es un hub**: 5 fármacos sin relación la tienen como vecino más cercano, lo que infla la similitud de fondo.
- **Confound descartado:** las firmas varían de 425 a 1.009 genes, pero `rho(tamaño, in-degree) = +0.011` y `rho(tamaño, similitud media) = -0.263` — la centralidad no se explica por el tamaño.
- **Observación extra:** la longitud de salida se ordena por potencia esperada. Más largas: Selumetinib 1.009, Trametinib 1.008, Vorinostat 1.004 (MEK y HDACi). Más cortas: Dexametasona 425, Simvastatina 452, Gefitinib 527. Contar tokens puede ser la lectura más barata de cuánto efecto predice el modelo.
- **El control negativo funciona**: `Metformin ↔ Fulvestrant` es recíproco — los dos fármacos sin diana efectiva en A549 (`ESR1` basal 0.001) se agrupan entre sí.

Conclusión: sirve para agrupar lo muy distintivo y descartar lo inerte. **No es un clasificador de mecanismo de acción.**

## Requisitos

**`transformers` >= 5.18.** El repo declara `model_type: "gemma4_text"` / `Gemma4ForCausalLM` y `transformers_version: 5.18.0.dev0`. **La serie 4.x no puede cargar el modelo.**

| GPU | VRAM | Modo | Viable |
|---|---|---|---|
| A100 | 40–80 GB | bf16 | sí, recomendado |
| L4 | 24 GB | bf16 | sí |
| T4 | 16 GB | 4-bit NF4 | arranca, pero lento |
| CPU / Apple Silicon | — | — | no para los pesos bf16 (14.4 GB) |

El notebook detecta la GPU y elige bf16 o 4-bit NF4 solo.

### Nota sobre AI Studio

La app [CellGemma Studio](https://aistudio.google.com/apps/bundled/cellgemma-studio) **no usa una API de Gemini**: baja un build ONNX q4f16 (`Gemmaverse/cg-onnx`, ~4.74 GB, 13 decoders, vocab 282.240) y corre **en el navegador** sobre WebGPU. Su propio diálogo de setup lo confirma: *"Pre-quantized 4-bit WebGPU ONNX"*.

Dos limitaciones medidas:

- Su UI declara `Input: 100 genes (~550 tok)` y `Predict: 256 tokens`, frente a los **1000 genes / 8192 tokens** de la model card. **No es la configuración evaluada en los benchmarks.**
- En una Mac M4 de 16 GB de RAM unificada **la carga falla** (`Status: Error` con la caché OPFS en 2.06 de 4.8 GB), al menos con otra carga de trabajo en paralelo. La vía del navegador no es confiable en equipos de 16 GB.

Sirve para explorar una perturbación suelta en una máquina con RAM holgada. Para reportar números, usá el notebook.

---

## Decoders disponibles

El repo trae más decoders de los que menciona el blog de lanzamiento:

- **Moléculas pequeñas:** `tahoe`, `l1000`, `emeraldbay`, `sciplex`
- **CRISPR:** `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc`, `norman`
- **Citoquinas / clínico:** `parse`, `dong`, `tisch`

Pero `controls_sample.json` solo trae células control para **`tahoe` (A549)** y **`k562`**. Para los demás hay que traer controles propios con la normalización correspondiente.

---

## Adaptarlo a otro antígeno

Cambiá la lista `READOUT` (celda 5.2) y los pesos `W` (celda 7.1). Candidatos naturales: `TACSTD2` (Trop-2, sacituzumab govitecan), `CLDN18`, `GPNMB`, `NECTIN4`. Verificá primero el **basal** del antígeno en A549 con el script de verificación: si está en el piso, como `ABCG2`, no vas a tener rango dinámico en esa dirección.

## Licencia

Código de este repo: MIT. CellGemma: Apache 2.0 (Google DeepMind).
Estructuras de los fármacos: PubChem (dominio público), con CID por compuesto.
