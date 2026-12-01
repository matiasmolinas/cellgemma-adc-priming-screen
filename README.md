# CellGemma ADC Priming Screen

Cribado virtual con [CellGemma](https://huggingface.co/google/cellgemma-e4b) (Google DeepMind, Apache 2.0) para intentar priorizar fármacos que sensibilicen tumores **HER2-ultrabajo** a ADCs anti-HER2 (T-DXd / *Enhertu*).

**Resultado corto: el cribado no se puede correr sobre `ERBB2` en A549, y la primera explicación de por qué resultó ser falsa.** Lo que queda es un método para saber de antemano si un gen es siquiera medible con este modelo, y un análisis de firmas completas que detecta dos clases mecanísticas.

> **Solo investigación.** Generación de hipótesis in-silico. CellGemma no es para diagnóstico ni decisión clínica.

**El artículo completo, en inglés:** [What I Learned When Google DeepMind's Cell Model Refused to Answer My Question](https://www.linkedin.com/pulse/what-i-learned-when-google-deepminds-cell-model-refused-molinas-gfb8f/) · La versión en español está en [`article/articulo-es.md`](article/articulo-es.md), con más detalle estadístico.

---

## Verificá los números vos mismo (sin GPU, ~13 s)

Cada número del artículo sale de uno de estos tres scripts. Son deterministas: dan lo mismo en cada corrida, hasta el cuarto decimal.

```bash
git clone https://github.com/matiasmolinas/cellgemma-adc-priming-screen && cd cellgemma-adc-priming-screen

python3 scripts/verify_repo_facts.py    # 24/24 restricciones del repo del modelo  (5 s, baja 65 MB la 1a vez)
python3 scripts/analyze_signatures.py   # tests de permutacion de MoA + Jaccard controlado por longitud  (2 s)
uv run --no-project --with rdkit python3 scripts/chemical_control.py   # Tanimoto vs Jaccard transcripcional  (5 s)
```

El tercero necesita `rdkit`; si ya lo tenés instalado, `python3 scripts/chemical_control.py` alcanza.

**Lo que no se puede verificar desde el repo:** los tiempos de corrida y los rangos de las generaciones de 8192 tokens salen del log de la sesión de Colab, y el notebook no trae outputs guardados. Está detallado en la tabla de trazabilidad de abajo.

---

## Trazabilidad

| Tipo de número | Dónde se verifica |
|---|---|
| Hechos del repo del modelo (basales, decoders, tamaños, config) | `scripts/verify_repo_facts.py` — **24/24**, sin GPU |
| Análisis de firmas (similitudes, p-valores, controles) | `scripts/analyze_signatures.py` — desde `data/signatures.json` |
| Control de similitud química (Tanimoto) | `scripts/chemical_control.py` (requiere `rdkit`) |
| Tiempos de corrida (210 s/generación, 66 min) | Log de la sesión de Colab. **No reproducibles desde el repo** |
| Rangos de genes en las generaciones de 8192 tokens | Log de la sesión. **No reproducibles desde el repo** |

El notebook de este repo **no trae outputs guardados**: se construyó localmente y se ejecutó en una copia de Colab. Si necesitás evidencia verificable, usá los dos scripts y `data/signatures.json`.

## Qué hay acá

```
notebooks/CellGemma_ADC_Priming_Screen.ipynb   el pipeline completo (Colab, GPU)
scripts/verify_repo_facts.py                   verifica las restricciones del modelo (sin GPU)
scripts/analyze_signatures.py                  reproduce el análisis de firmas (sin GPU)
scripts/chemical_control.py                     control de similitud química (Tanimoto, requiere rdkit)
data/signatures.json                           las 22 firmas crudas de la corrida
data/drug_library.json                         22 fármacos, SMILES de PubChem + CID
article/articulo-es.md                         el artículo
```

```bash
python3 scripts/verify_repo_facts.py     # ~65 MB de metadata, sin pesos
python3 scripts/analyze_signatures.py    # solo lee data/signatures.json
uv run --no-project --with rdkit python scripts/chemical_control.py
```

---

## Decisiones de diseño (y por qué)

Cuatro restricciones del repo real obligan a rediseñar el experimento "obvio":

| Supuesto habitual | Realidad | Decisión |
|---|---|---|
| Basal `MDA-MB-231` (mama) | `controls_sample.json` trae **solo A549 y K562** | Correr en **A549** (NSCLC, `ERBB2`=0.031) con el decoder `tahoe` |
| *Cell sentence* escrita a mano | Se exigen los **top-1000** genes; el repo ya trae el `prompt_sentence` | Usar `prompt_sentence` verbatim para `Source:` |
| Medir represión de `ABCG2` | En A549 `ABCG2`≈0.018 → sin recorrido **hacia abajo** | Eje de eflujo = **`ABCC1`/MRP1** (0.298). Ojo: `ABCG2` sí puede subir |
| Control de cardiotoxicidad | No hay basal de tejido normal ni decoder cardíaco | Eliminado |

Sobre la reconstrucción del `prompt_sentence`: el orden **por valor** coincide, pero los bloques de empate son grandes. Difieren 887–963 de las 1.000 posiciones, con desplazamientos de hasta 178 lugares, y entre 3 y 59 genes difieren de **membresía** del top-1.000 porque el corte cae dentro de un bloque de empate. Por eso se usa el `prompt_sentence` del repo y no una reconstrucción.

### Panel de fármacos

22 fármacos, 14 clases. **Veintiuno con aprobación de la FDA; Entinostat es experimental** (fase III), y **Panobinostat fue retirado del mercado estadounidense en 2021**. Todos los SMILES vienen de PubChem con CID verificable.

Nueve de las 14 clases tienen **un solo miembro**, así que en cualquier estadístico de "vecino más cercano en la misma clase" el máximo alcanzable es **13 de 22**, no 22.

---

## Medido en una corrida real (L4, bf16, Colab Pro)

| Qué | Valor |
|---|---|
| Carga del modelo | 1 min (14.4 GB, bf16) |
| Generación @ `max_new_tokens=2048` | **210 s** |
| Velocidad de decodificación | **9.8 tok/s** |
| Cribado de 22 firmas (1 por fármaco) | 3.981 s (66 min) |
| Entorno | `transformers` 5.25.0, `torch` 2.14.1+cu130, Python 3.13 |

**El cribado con réplicas no entra en una sesión de Colab.** 22 fármacos × 3 células × 4 réplicas = 264 generaciones = **15,4 h a 2048 tokens** y **~61 h a 8192**. Por eso todo lo reportado es **n=1 por fármaco**: está diagnosticado en el notebook y no se pudo evitar.

### Forma de la salida

Arranca alternando `+/-` por rango a ~2 tokens por gen, pero **la alternancia no se mantiene** y el tope es de **tokens totales**, no de 512 por dirección:

- **14 fármacos** llegaron al tope (1.024 genes emitidos); 13 con reparto 512/512 y **Decitabina con 575/447**.
- **8 terminaron antes**, con sesgo de signo fuerte: Dexametasona 306/121, Simvastatina 313/149, Gefitinib 353/183, Lapatinib 377/186, Lovastatina 406/277, Metformina 448/274, Romidepsina 523/324, Everolimus 537/343.

Además **las 22 firmas traen genes repetidos** (Erlotinib: 1.024 crudos → 845 únicos, 179 repeticiones) y en 3 de 22 un gen aparece arriba **y** abajo. Contar la longitud de una firma sin deduplicar mide repetición, no magnitud de efecto.

---

## El resultado negativo: `ERBB2` no aparece

En **25 generaciones** (3 fármacos a 8192 tokens + 22 firmas a 2048), `ERBB2` **no fue nombrado ni una vez**, ni arriba ni abajo. El cribado de priming anti-HER2 sobre A549 no es ejecutable.

### La hipótesis obvia, y por qué es falsa

Al ver que los genes de basal alto aparecen y `ERBB2` (0.031) no, la hipótesis natural es que la salida está **gateada por expresión basal**. Los datos la refutan:

```
genes únicos emitidos en las 22 firmas:   UP = 3.745    DOWN = 2.549

UP    con basal <= 0.031 (nivel de ERBB2):  1.036 de 3.745  (27,7 %)
      de esos, con basal exactamente 0:        11
DOWN  con basal <= 0.031:                     126 de 2.549  ( 4,9 %)
      de esos, con basal exactamente 0:          0

mediana de basal de los genes emitidos:   UP = 0.073    DOWN = 0.201
```

**No hay umbral en UP.** `TACSTD2` (basal 0.002) aparece en el rango 158 de Everolimus y `ABCG2` (0.018) en el 361 de Tazemetostat — ambos con basal menor que `ERBB2` y en rangos altos. Mientras tanto `ABCC1` (0.298, diez veces más alto) no aparece en ninguna firma.

Lo único que sobrevive es una asimetría chica: **hay un piso físico en DOWN** (ningún gen por debajo de 0.0016 baja nunca, lo cual es aritmética). Para `ERBB2`, que importa en la dirección UP, no explica nada.

**Por qué no aparece: no se sabe.** Con n=1 por fármaco no se distingue "el modelo predice consistentemente que no se mueve" de "no salió en estas 25 muestras".

### La lección que sí se sostiene

**Un cero en la columna de un gen no es una medición.** Puede ser que el modelo prediga que no se mueve, que el gen no haya entrado en el presupuesto de tokens, o que no haya salido en esa muestra. En el CSV los tres se ven idénticos.

---

## El presupuesto de tokens es un horizonte de detección

Como la salida es una lista ordenada con tope, un gen que existe en la predicción puede quedar fuera por presupuesto. Costo ≈ **4 × (rango + 1)**:

| Gen (fármaco) | Rango (0-based) | Tokens necesarios |
|---|---|---|
| `TOP1` (Trametinib) | 33 | **136** |
| `MKI67` (Panobinostat) | 79 | 320 |
| `CCND1` (Trametinib) | 442 | 1.772 |
| `EGFR` (Vorinostat) | 593 | 2.376 |
| `ABCC1` (Trametinib) | 1.770 | **7.084** |
| `CCND1` (Vorinostat) | 2.042 | 8.172 |

**60× de diferencia** entre genes del mismo panel, y el mismo gen cambia según el fármaco. A 2048 tokens `ABCC1` es invisible.

> **Pero los rangos no son estables entre generaciones.** `MKI67` en Panobinostat cae en el rango 79 a 8192 tokens y en el **rango 8** en su firma de 2048 — mismo fármaco, mismo prompt. La tabla sirve para elegir presupuesto, no para predecir el rango de un gen.

---

## ¿Codifica CellGemma mecanismo de acción?

Comparando **firmas completas** (Jaccard promedio de los conjuntos up y down). Jaccard entre conjuntos de tamaño muy distinto está acotado por el cociente de tamaños, así que el análisis principal usa solo las **14 firmas comparables** (todas al tope):

```
PANEL COMPLETO (22, longitudes 427-1024, no comparables)
   intra 0.1774 (n=14)  entre 0.1414 (n=217)  razon 1.25x
   vecino misma clase: 5 de 13 posibles   p=0.018
   delta intra-entre : +0.0360            p=0.104    no significativo

SOLO LAS 14 COMPARABLES  <- analisis principal
   intra 0.2141 (n=8)   entre 0.1278 (n=83)   razon 1.68x
   vecino misma clase: 5 de 8 posibles    p=0.014
   delta intra-entre : +0.0863            p=0.007    significativo
```

La heterogeneidad de longitud **diluía** la señal. Los cinco aciertos:

```
Belinostat   <-> Panobinostat   HDACi (reciproco)
Entinostat    -> Vorinostat     HDACi
Selumetinib  <-> Trametinib     MEK   (reciproco)
```

### Las cuatro cautelas, medidas

- **No es robusto a sacar una clase.** Sin HDACi, p pasa de 0,014 a **0,130**. Sin el par MEK, a **0,156**. Toda la evidencia son dos núcleos.
- **El par más similar del panel es espurio.** `Lapatinib–Lovastatina` (0,489) supera a los dos correctos, y ambos están en el grupo de firma corta, donde la similitud de fondo está inflada (0,209 entre clases distintas, contra 0,128 entre las comparables).
- **No es similitud química.** ρ(Tanimoto, similitud de firma) = +0,075 (p = 0,13) sobre los 231 pares. Los tres pares químicamente más parecidos —**Lovastatina/Simvastatina con Tanimoto 0,742**, Azacitidina/Decitabina 0,617, Erlotinib/Gefitinib 0,408— dan firmas de 0,186, 0,172 y 0,183. Dos estatinas casi idénticas y de la misma clase **no** se agrupan.
- **El control negativo preespecificado falló.** Metformina y dexametasona se declararon de antemano como controles. Ese par no se agrupa: similitud 0,161, puesto 73 de 231.

**Conclusión:** evidencia sugerente de que el modelo codifica algo de mecanismo a nivel de firma. **No es un clasificador de mecanismo de acción.** Y es n=1: sin réplicas no hay piso de ruido contra el cual comparar el 1,68×.

---

## Requisitos

**`transformers` >= 5.18.** El repo declara `model_type: "gemma4_text"` / `Gemma4ForCausalLM` y `transformers_version: 5.18.0.dev0`. **La serie 4.x no puede cargar el modelo.**

| GPU | VRAM | Modo | Viable |
|---|---|---|---|
| A100 | 40–80 GB | bf16 | sí, recomendado |
| L4 | 24 GB | bf16 | sí (es donde se corrió esto) |
| T4 | 16 GB | 4-bit NF4 | arranca, pero muy lento |
| CPU / Apple Silicon | — | — | no para los pesos bf16 (14.4 GB) |

### Nota sobre AI Studio

La app [CellGemma Studio](https://aistudio.google.com/apps/bundled/cellgemma-studio) **no usa una API de Gemini**: baja un build ONNX q4f16 (`Gemmaverse/cg-onnx`, ~4.74 GB, 13 decoders, vocab 282.240) y corre en el navegador sobre WebGPU. Su UI declara `Input: 100 genes (~550 tok)` y `Predict: 256 tokens`, frente a los **1000 genes / 8192 tokens** de la model card: **no es la configuración evaluada en los benchmarks**. En una Mac M4 de 16 GB la carga falló (`Status: Error`, caché en 2.06 de 4.8 GB) con otra carga en paralelo.

### Decoders

El repo trae 13: **moléculas pequeñas** `tahoe`, `l1000`, `emeraldbay`, `sciplex` · **CRISPR** `k562`, `hepg2`, `jurkat`, `rpe1`, `vcc`, `norman` · **citoquinas/clínico** `parse`, `dong`, `tisch`. La model card los documenta a todos (`nadig/replogle` agrupa hepg2+jurkat+k562+rpe1). Pero `controls_sample.json` solo trae células control para **`tahoe` (A549)** y **`k562`**.

---

## Qué falta

1. **3–5 réplicas por fármaco.** Es el experimento que falta y el más barato: da el Jaccard intra-fármaco, que es el piso de ruido ausente.
2. **Dosis-respuesta** sobre los dos pares que agrupan. Todo se corrió a 1 µM para fármacos cuyos rangos difieren en órdenes de magnitud.
3. **Guardar outputs y provenance** en el notebook (semilla, `cell_idx`, `max_new_tokens`, revisión del modelo).

## Licencia

Código de este repo: MIT. CellGemma: Apache 2.0 (Google DeepMind). Estructuras: PubChem (dominio público), con CID por compuesto.
