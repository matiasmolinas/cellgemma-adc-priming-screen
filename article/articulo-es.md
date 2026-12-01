# Probé CellGemma de Google DeepMind para diseñar un cribado virtual de ADCs: lo que el modelo real te obliga a cambiar

**Subtítulo:** El día que salió CellGemma diseñé un cribado in-silico para encontrar fármacos aprobados que "enciendan" HER2 en tumores HER2-ultrabajo. Después leí el repo. Cuatro de mis supuestos no sobrevivieron, y el experimento que quedó es más chico, más feo y mucho más defendible.

---

> **Trazabilidad:** todo número marcado como *medido* sale de una corrida real en GPU. Los que se
> pueden recalcular desde el repo (`data/signatures.json`) están marcados como **verificables** y los
> reproducen `scripts/verify_repo_facts.py` y `scripts/analyze_signatures.py`. Los tiempos de corrida
> vienen del log de la sesión de Colab y no son reproducibles desde el repo: están marcados como tales.

---

## El punto de partida

En oncología moderna, los **Conjugados Anticuerpo-Fármaco (ADCs)** —como *Enhertu* (trastuzumab deruxtecan, T-DXd)— funcionan como misiles teledirigidos. El anticuerpo reconoce una proteína en la superficie del tumor (el receptor **HER2**, gen `ERBB2`), se interna y libera un inhibidor de topoisomerasa I.

La frontera clínica son los tumores **HER2-ultrabajo**, donde chocamos con dos muros:

1. **Densidad antigénica insuficiente.** Hay tan pocas copias de HER2 en la membrana que el ADC no se engancha en cantidad útil.
2. **Resistencia al *payload*.** El tumor activa transportadores de eflujo que expulsan la quimioterapia antes de que actúe.

La idea de *pharmacological priming* es tratar primero con algo que suba el antígeno y después dar el ADC. Buscar ese "algo" a ciegas en el banco lleva meses.

El 1 de diciembre de 2026 DeepMind liberó **CellGemma** (Apache 2.0), un modelo fundacional sobre **Gemma 4 E4B** entrenado con más de 564 millones de estados celulares, y mostró cómo lo usaron para subir `GPNMB` en cáncer de tiroides y volverlo vulnerable a CAR-T. Me pareció la herramienta exacta para la pregunta del ADC.

Así que escribí el experimento. Y después abrí el repo.

---

## Parte 1: Cuatro supuestos que no sobrevivieron al repo

Esta es la parte útil del artículo. Si vas a usar CellGemma, estos cuatro puntos te van a pasar a vos también.

### 1.1 No hay línea celular de mama

Mi diseño original usaba **`MDA-MB-231`** (mama triple negativo). Pero `controls_sample.json`, el archivo con las células control del repo, trae exactamente **dos** contextos:

```
tahoe → A549  (CVCL_0023, adenocarcinoma de pulmón), 100 células, 19.720 genes
k562  → K562  (CVCL_0004, eritroleucemia),           100 células, 18.238 genes
```

No hay mama. No hay nada parecido.

Esto importa más de lo que parece, porque el prompt de CellGemma no acepta cualquier perfil: la expresión basal tiene que estar preprocesada **igual que los datos de entrenamiento** (pseudobulk de conteos crudos, subset a genes codificantes, normalización por tamaño de librería, `log1p`) y el `ExpressionDecoder` es **específico del dataset**. La propia model card avisa que los decoders no transfieren entre ensayos con normalizaciones distintas.

Traer `MDA-MB-231` desde DepMap/CCLE —que es bulk RNA-seq, con otra normalización— y pasarlo por el decoder `tahoe` produce números. No produce predicciones.

**Qué hice:** moví el experimento a **A549**. Resulta que no es un downgrade: A549 tiene `ERBB2` basal de **0.031** (prácticamente ausente) y los ADCs anti-HER2 ya tienen desarrollo clínico en pulmón. Y A549 es una línea de Tahoe, así que el decoder `tahoe` es el que corresponde.

Acá conviene leer bien la tabla de benchmarks de la model card, porque es fácil equivocarse: en el split `Unseen Pert./Cell` de Tahoe, CellGemma reporta Pearson Δ = 0.76 **contra 0.56 del baseline de mean-shift**. Son modelo vs baseline en el mismo split, no "en distribución vs fuera de distribución". Para un panel de fármacos que el modelo puede no haber visto, el número relevante es el de `Unseen Perturbation` / `Unseen Mechanism`: **0.56 y 0.56** (baseline 0.26 y 0.30).

Un experimento honesto en el contexto correcto le gana a un experimento lindo en el contexto equivocado.

### 1.2 La "cell sentence" no se escribe a mano

Mi primera versión armaba el estado basal con un diccionario de 15 genes elegidos a dedo. Es tentador, porque la metáfora de "oración celular" invita a eso.

El formato real exige los **top-1.000 genes** con expresión mayor a cero, ordenados de mayor a menor. Y el repo **ya trae la oración exacta** de cada célula, en el campo `prompt_sentence`.

Cuando reconstruí esa oración con `np.argsort`, obtuve 0/25 coincidencias exactas. Todas las diferencias caen dentro de bloques de genes con expresión **idéntica**, así que el orden por valor es el mismo. Pero los bloques son grandes: hay empates de 122, 116, 88 y 83 genes, difieren ~930 de las 1.000 posiciones con desplazamientos de hasta 178 lugares, y entre 3 y 59 genes del `prompt_sentence` **ni siquiera están** en el top-1.000 reconstruido, porque el corte en 1.000 cae dentro de un bloque de empate. O sea: no es "el mismo ranking con transposiciones", es **el mismo orden por valor con la membresía del top-1.000 ambigua**.

**Qué hice:** uso el `prompt_sentence` del repo verbatim para `Source:`, que resuelve los empates como en entrenamiento, y reservo la reconstrucción con `np.argsort(v)[::-1]` —la implementación de referencia— para el `Mean Global prediction:`, que no viene precalculado.

### 1.3 El eje de resistencia que elegí no tenía rango dinámico

Mi índice castigaba la subida de **`ABCG2`** (BCRP), la bomba de eflujo clásica del deruxtecan. Fui a medir el basal en A549:

| Gen | Media en A549 | Fracción de células > 0 |
|---|---|---|
| `ABCG2` | **0.018** | 0.36 |
| `ABCC1` | **0.298** | 0.99 |
| `TOP1` | 0.475 | 1.00 |
| `MKI67` | 0.247 | 0.89 |
| `ERBB2` | 0.031 | 0.54 |

`ABCG2` está en el piso. Pedirle a un modelo que prediga la **represión** de un gen que ya está esencialmente apagado no es una medición: es aritmética. Un gen en 0.018 no tiene recorrido hacia abajo, y de hecho los datos lo confirman — ningún gen con basal por debajo de 0.0016 aparece nunca en la dirección DOWN de las 22 firmas (Parte 4.4). Ojo con la simetría: `ABCG2` **sí** puede subir, y de hecho sube en una de las firmas. Lo que no es medible es su "supresión".

**Qué hice:** el eje primario de eflujo pasa a ser **`ABCC1`/MRP1**, que está expresado y tiene recorrido en ambas direcciones. `ABCG2` se sigue reportando, pero como secundario y con la advertencia.

### 1.4 El control de cardiotoxicidad era imposible

Mi diseño tenía un término elegante: penalizar los fármacos que suben `ERBB2` en **cardiomiocito sano**, para proteger la ventana terapéutica. Es la parte del índice que más me gustaba.

No existe. No hay basal de cardiomiocito en el repo y no hay decoder de tejido normal. Todos los contextos disponibles son tumorales o hematopoyéticos. Para producir ese número habría tenido que inventar un perfil de cardiomiocito a mano y pasarlo por un decoder entrenado en líneas de cáncer.

Eso habría generado una columna llamada "Seguridad" con números plausibles y sin ningún contenido. En un artículo sobre oncología, esa columna es peor que no tener nada.

**Qué hice:** la eliminé. En su lugar puse dos controles que **sí** se pueden correr, y que de hecho prueban algo:

- **Respuesta a dosis** (0.01 / 0.1 / 1 / 10 µM): si el modelo responde a farmacología real, el efecto de los candidatos debería escalar con la concentración. Una respuesta plana es una alarma.
- **Especificidad de contexto** (el mismo fármaco en K562): un hit que sube `ERBB2` en cualquier linaje es menos interesante, y más sospechoso, que uno dependiente del contexto.

---

## Parte 2: Dos cosas que casi nadie va a notar

### 2.1 CellGemma es estocástico, así que una corrida no es un resultado

La configuración de evaluación oficial es `do_sample=True, temperature=0.7`. **Muestreo, no greedy.** Corré el mismo fármaco dos veces y obtenés dos listas de genes distintas.

Casi todos los cribados que vas a ver publicados esta semana van a correr una generación por fármaco y van a reportar ese número como si fuera la predicción del modelo. No lo es: es una muestra de la distribución predictiva.

Además hay un detalle de arquitectura que lo agrava. El `ExpressionDecoder` **solo le asigna delta a los genes que el modelo nombra**. Si `ERBB2` no aparece en la salida, su residuo es exactamente 0 y su LFC queda igual al del *mean shift* —que es **idéntico para todos los fármacos**—. O sea: un fármaco que no menciona `ERBB2` no da "sin efecto", da *exactamente el promedio del dataset*, indistinguible de cualquier otro fármaco que tampoco lo mencione.

**Qué hice:** la lectura principal no es una magnitud, es una **frecuencia de llamada**:

```
call_GEN = fracción(muestras con +GEN) − fracción(muestras con −GEN)   ∈ [−1, 1]
```

sobre **N_CELLS × N_REPLICATES** muestras, aprovechando `num_return_sequences` para amortizar el prefill del prompt. También guardo el **rango** dentro de la lista, porque la model card aclara que el orden tiene significado: los genes más arriba tienen residuos más grandes.

**Y acá va la confesión que ordena todo lo que sigue:** ese readout es el que el notebook implementa y el que yo defendía, y **no es el que pude correr.** A 210 s por generación, 12 muestras por condición sobre 22 fármacos son 15 horas de GPU. Todo lo que reporto en la Parte 4 es **n=1 por fármaco**. Diagnostiqué correctamente el problema y después no tuve el presupuesto para evitarlo, lo cual es distinto de no haberlo visto — pero el efecto sobre las conclusiones es el mismo, y por eso aparece como limitación en cada sección.

La señal confiable en CellGemma es **ordinal**, no métrica. Diseñar el readout como si fuera métrica es el error silencioso más fácil de cometer con este modelo.

### 2.2 La demo oficial corre en fidelidad reducida

Entré a la app **CellGemma Studio** de Google AI Studio para comparar. Dos cosas:

Primero, el código del servidor declara sus repos permitidos:

```ts
const ALLOWED_HF_REPOS = new Set(['Gemmaverse/cg-onnx', 'google/cellgemma-4b']);
```

No hay endpoint de Gemini API para CellGemma. La app baja un build **ONNX q4f16** (`Gemmaverse/cg-onnx`, ~4.74 GB frente a los 14.4 GB de los pesos bf16) y corre **en el navegador** sobre WebGPU.

Segundo, y más importante: el pie de la app dice `Input: 100 genes (~550 tok)` y `Predict: 256 tokens`.

La model card especifica **1.000 genes** de entrada y `max_new_tokens=8192`. La demo oficial usa **una décima parte del contexto celular y 1/32 del presupuesto de salida**, más cuantización a 4 bits. Es una decisión razonable para que ande en una pestaña, pero significa que **lo que ves en AI Studio no es la configuración evaluada en los benchmarks** de la model card.

Si vas a reportar números, corré la configuración de la model card.

---

## Parte 3: El experimento que quedó

**Contexto:** A549 (`ERBB2` ultrabajo), decoder `tahoe`, que es el que corresponde a esa línea.

**Panel:** 22 fármacos, 14 clases mecanísticas. Veintiuno tienen aprobación de la FDA; **Entinostat sigue siendo experimental** (fase III). Y **Panobinostat**, que es el protagonista de varias secciones de acá abajo, fue **retirado voluntariamente del mercado estadounidense en 2021** — sigue siendo una herramienta farmacológica válida, pero llamarlo "aprobado" hoy necesita la aclaración. **Todos los SMILES vienen de PubChem con su CID**, no escritos a mano — el modelo lee la estructura molecular como contexto químico, así que un SMILES mal tipeado degrada la predicción sin dar error. (El `Panobinostat` de mi borrador original, copiado a mano, estaba mal.)

**Controles negativos mecanísticos:** metformina y dexametasona están en el panel a propósito. No deberían dar priming epigenético del antígeno. Si terminan arriba del ranking, el score mide ruido y hay que decirlo. *(Adelanto: en el análisis de firmas de la Parte 4.7 este par preespecificado **no** se agrupa. Lo reporto ahí.)*

**Score compuesto (*ADC Priming Score*),** sobre z-scores dentro del panel para que los pesos sean interpretables:

```
APS = 1.0·z(call_ERBB2) − 0.6·z(call_ABCC1) − 0.4·z(call_MKI67) + 0.4·z(call_TOP1)
```

Subir el antígeno diana, no subir la bomba de eflujo, no acelerar proliferación, y preferentemente subir la diana intracelular del payload. **Los pesos son un prior explícito, no un hecho**, y el notebook reporta cada componente por separado para que cualquiera los repondere.

**Brazo CRISPR (ortogonal):** knockdowns en K562 descritos con la frase de knowledge-graph de `kg_sentences.json`, como pide la model card, no con el símbolo del gen pelado. Es una pregunta separada en otro contexto: **no valida** el brazo químico.

---

## Parte 4: Resultados

### 4.1 El pipeline, y lo que cuesta de verdad

Corrido en Colab Pro sobre una **L4 de 24 GB** (la A100 no estaba disponible), bf16 sin cuantizar:

| Qué | Valor |
|---|---|
| Carga del modelo | 1 min (14.4 GB) |
| Generación @ `max_new_tokens=2048` | **210 s** |
| Velocidad de decodificación | **9.8 tok/s** (2048 / 210) |
| Entorno | `transformers` 5.25.0, `torch` 2.14.1+cu130, Python 3.13 |

*(Los tiempos salen del log de la sesión; no son reproducibles desde el repo.)*

Acá está el primer número que nadie publica: **el cribado completo son horas, muchas.** Con 22 fármacos × 3 células × 4 réplicas estocásticas son 264 generaciones: **15,4 h a 2048 tokens**, y con el presupuesto de 8192 de la model card, **unas 61 h**. El modelo es chico; las *salidas* no lo son. Esa es la razón por la que el cribado de este artículo terminó siendo n=1 por fármaco, y la razón por la que hay que decirlo en voz alta en vez de esconderlo.

### 4.2 Cómo es la salida de verdad

Primera generación real, Panobinostat 0,5 µM sobre A549:

```
+HSPA5 -SMAD3 +SAT1 -MDM2 +HSP90B1 -CA12 +H3-3B -PTPRJ +HSP90AA1 -GRB10 +H1-0 -FNDC3B +CALR -GBE1 …

genes up: 512 | down: 512
```

La salida **arranca** alternando up y down en orden de rango, a ~2 tokens por gen. Pero la alternancia **no se mantiene**, y esto es importante porque cambia cómo se lee un truncamiento. Sobre las 22 firmas del cribado, a 2048 tokens:

* **14 fármacos llegaron al tope**: emitieron 1.024 genes. Trece de ellos con el reparto exacto 512/512; **Decitabina lo alcanzó con 575 arriba y 447 abajo**, lo que prueba que el tope es de tokens totales, no de 512 por dirección.
* **8 fármacos terminaron antes**, y con sesgo de signo fuerte: Dexametasona 306/121, Simvastatina 313/149, Gefitinib 353/183, Lapatinib 377/186, Lovastatina 406/277, Metformina 448/274, Romidepsina 523/324, Everolimus 537/343.

Así que truncar **no** es "un corte limpio del top-N/2 de cada dirección". Es un corte del presupuesto total, y el reparto entre direcciones lo decide el modelo.

Dos detalles más que importan para cualquiera que parsee estas salidas: las listas traen **genes repetidos** (Erlotinib emite 1.024 genes crudos pero solo 845 únicos, con 179 repeticiones) y en 3 de 22 firmas **un mismo gen aparece arriba y abajo**. Si contás la longitud de una firma sin deduplicar, no estás midiendo cuánto emitió el modelo: estás midiendo cuánto repitió.

### 4.3 El test decisivo: `ERBB2` no aparece

Antes de gastar horas en un cribado, corrí la pregunta que lo condiciona todo: con el presupuesto **completo** de 8192 tokens de la model card, ¿aparece `ERBB2` en la salida? Tres fármacos mecanísticamente distintos, una generación cada uno, **889 s (14,8 min) por fármaco** en L4:

```
[('Panobinostat', 2048, 2048, -1, -1),
 ('Vorinostat',   2048, 2048, -1, -1),
 ('Trametinib',   2048, 2048, -1, -1)]
```

Los campos son `(fármaco, nº genes up, nº genes down, rango de ERBB2 en up, rango en down)`. **`-1` significa que no fue nombrado.**

Los tres emitieron 2.048 genes por dirección —otra vez al tope— y en ninguno aparece `ERBB2`. Sumando las 22 firmas del cribado a 2048 tokens, **`ERBB2` no apareció en ninguna de las 25 generaciones**, ni arriba ni abajo.

Ahora mirá qué genes **sí** salieron en esos tres, cruzados con su expresión basal en A549:

| Gen | Basal en A549 | ¿Entró en el ranking? |
|---|---|---|
| `EGFR` | 0.895 | sí, en los 3 (baja) |
| `TOP1` | 0.475 | sí (Trametinib, baja) |
| `ABCC1` | 0.298 | sí (Trametinib, sube) |
| `MKI67` | 0.247 | sí (Panobinostat, sube) |
| `CCND1` | 0.147 | sí, en los 3 (baja) |
| **`ERBB2`** | **0.031** | **no, en ninguno** |

Al ver esa tabla la hipótesis se escribe sola, y es la que cualquier bioinformático formularía: **la salida de CellGemma está gateada por expresión basal.** Un gen casi apagado no tendría residuo que rankear, y por eso `ERBB2` (0.031) nunca aparece mientras los de basal alto sí. Explicaría todo, incluido por qué el caso `GPNMB` del blog de lanzamiento (0.001 en A549) es el más difícil de todos.

### 4.4 La hipótesis dura diez líneas de Python

La tabla de arriba tiene seis genes. El cribado completo emitió miles. Así que en vez de razonar sobre seis, crucé **todos** los genes emitidos en las 22 firmas contra el basal de A549:

```
genes únicos emitidos en las 22 firmas:   UP = 3.745    DOWN = 2.549

UP    con basal <= 0.031 (nivel de ERBB2):  1.036 de 3.745  (27,7 %)
      de esos, con basal exactamente 0:        11
DOWN  con basal <= 0.031:                     126 de 2.549  ( 4,9 %)
      de esos, con basal exactamente 0:          0

mediana de basal de los genes emitidos:   UP = 0.073    DOWN = 0.201
```

**La hipótesis es falsa.** No hay ningún umbral de expresión basal en la dirección UP: **1.036 genes con basal igual o menor que `ERBB2` sí entran**, once de ellos con basal exactamente cero. Y no entran al fondo de la lista: `TACSTD2` (basal 0.002, quince veces más bajo que `ERBB2`) aparece en el **rango 158** de Everolimus, y `ABCG2` (0.018) en el **rango 361** de Tazemetostat — ambos con la cuarta parte del presupuesto de tokens que usé en el test decisivo. Mientras tanto `ABCC1`, con basal 0.298, **diez veces más alto que `ERBB2`**, no aparece en ninguna de las 22 firmas.

El orden por basal está roto en las dos direcciones. Lo que sí sobrevive del análisis es una asimetría distinta y mucho más chica: **hay un piso físico en DOWN.** Ningún gen con basal por debajo de 0.0016 baja nunca, y ninguno con basal exactamente cero aparece en DOWN, lo cual es simplemente aritmética —un gen apagado no puede apagarse más— y se ve en la mediana: 0.073 en UP contra 0.201 en DOWN.

Para `ERBB2` eso no alcanza como explicación. En la dirección UP, que es la que le importa al priming de un ADC, tuvo exactamente las mismas oportunidades que los 1.036 genes de basal igual o menor que sí fueron nombrados. **No sé por qué no aparece.** Con n=1 por fármaco no puedo distinguir entre "el modelo predice consistentemente que `ERBB2` no se mueve en A549" y "no salió en estas 25 muestras". Las dos son compatibles con los datos, y son conclusiones muy distintas.

### 4.5 Lo que esto sí deja establecido

**El cribado de priming anti-HER2 sobre A549 no se puede correr**, y eso no cambia: 25 generaciones sin una sola mención de `ERBB2` significan que no hay nada que rankear, cualquiera sea la causa.

Lo que sí cambia es la lección. No es "ojo con los antígenos silenciados", porque los genes silenciados aparecen todo el tiempo. Es ésta: **un cero en la columna de un gen no es una medición.** Puede ser que el modelo prediga que ese gen no se mueve, o que el gen no haya entrado en el presupuesto de tokens, o que no haya salido en esa muestra. En el CSV los tres se ven idénticos, y el score compuesto los trata igual. Un cribado corrido sin la sonda previa de la celda 5.4 te devuelve una tabla con `call_ERBB2 = 0.00` para los 22 fármacos, indistinguible de "ningún fármaco afecta a HER2".

### 4.6 El presupuesto de tokens es un horizonte de detección

Esta parte sí es real y es la más accionable del ejercicio. Como la salida es una lista ordenada con tope de tokens, **un gen que existe en la predicción puede quedar fuera por presupuesto**. Midiendo en qué rango cayó cada gen del readout en las generaciones de 8192 tokens, y sabiendo que cuesta ~2 tokens por gen alternando direcciones, el presupuesto para *verlo* es ≈ 4 × (rango + 1):

| Gen (fármaco) | Rango (0-based) | Tokens necesarios |
|---|---|---|
| `TOP1` (Trametinib) | 33 | **136** |
| `MKI67` (Panobinostat) | 79 | 320 |
| `CCND1` (Trametinib) | 442 | 1.772 |
| `EGFR` (Vorinostat) | 593 | 2.376 |
| `ABCC1` (Trametinib) | 1.770 | **7.084** |
| `CCND1` (Vorinostat) | 2.042 | 8.172 |

**Sesenta veces de diferencia** entre genes del mismo panel, y el mismo gen cambia según el fármaco: `CCND1` cuesta 1.772 tokens para Trametinib y 8.172 para Vorinostat. A 2048 tokens, que es un presupuesto que mucha gente va a usar porque 8192 es carísimo, `ABCC1` es sencillamente invisible.

Pero ojo con convertir esto en una regla: **los rangos no son estables entre generaciones.** `MKI67` en Panobinostat está en el rango 79 en la corrida de 8192 tokens y en el **rango 8** en su firma de 2048 — mismo fármaco, mismo prompt, dos muestras del mismo modelo estocástico. Así que la tabla sirve como orden de magnitud para decidir el presupuesto, no como predicción del rango de un gen. Con n=1 no se puede hacer mejor que eso.

### 4.7 Lo que sí se puede medir: las firmas completas

Un panel fijo de genes es el instrumento equivocado para este modelo: los genes del readout aparecen de forma esporádica, en rangos que varían un orden de magnitud entre fármacos y entre muestras. Lo que el modelo sí produce de forma masiva es la lista entera. Así que la pregunta pasa a ser una que no depende de ningún gen puntual, y que trae control interno gratis: **¿agrupa CellGemma los fármacos por clase mecanística?**

22 fármacos, una firma cada uno, 2048 tokens: **3.981 s (66 min) en L4.** Similitud = Jaccard promedio de los conjuntos up y down.

Y acá hay una decisión metodológica que cambia el resultado. Comparar con Jaccard una firma de 427 genes contra una de 1.024 no es legítimo: el índice está acotado por el cociente de tamaños. Como 14 de los 22 fármacos emitieron exactamente los mismos 1.024 genes y los otros 8 cortaron antes, el análisis correcto es **sobre las 14 comparables**. Los dos análisis:

```
PANEL COMPLETO (22 fármacos, longitudes 427-1024, no comparables)
   intra-clase 0.1774 (n=14 pares)   entre-clases 0.1414 (n=217)   razon 1.25x
   vecino mas cercano en su clase: 5 de 13 posibles    p = 0.018
   delta intra-entre: +0.0360                          p = 0.104     no significativo

SOLO LAS 14 COMPARABLES (todas emitieron 1.024 genes)
   intra-clase 0.2141 (n=8 pares)    entre-clases 0.1278 (n=83)    razon 1.68x
   vecino mas cercano en su clase: 5 de 8 posibles     p = 0.013
   delta intra-entre: +0.0863                          p = 0.006     significativo
```

*(50.000 permutaciones de las etiquetas de clase. Nueve de los 22 fármacos son el único miembro de su clase y no pueden acertar nunca; por eso el denominador es 13 y no 22, y 8 y no 14.)*

La heterogeneidad de longitud estaba **diluyendo** la señal, no fabricándola. Sobre firmas comparables la separación sube de 1,25× a 1,68×, y el delta global pasa de no significativo a p = 0,006.

Los cinco aciertos, y son siempre los mismos:

```
Belinostat   <-> Panobinostat   HDACi  (reciproco)
Entinostat    -> Vorinostat     HDACi
Selumetinib  <-> Trametinib     MEK    (reciproco)
```

Ahora las cuatro cosas que impiden leer esto como "CellGemma clasifica mecanismo de acción", y que pesan tanto como el resultado:

**No es robusto a sacar una clase.** Quitando los HDACi, p pasa de 0,014 a **0,13**. Quitando el par MEK, a **0,16**. Toda la evidencia son dos núcleos; si cualquiera de los dos no estuviera, no habría resultado.

**El par más parecido de todo el panel no tiene sentido mecanístico.** `Lapatinib–Lovastatina`, con 0,489, está por encima de los dos pares correctos. Y es coherente con lo anterior: ambos están entre los 8 fármacos de firma corta, el grupo donde la similitud de fondo está inflada (0,209 entre clases distintas, contra 0,128 entre las comparables). Jaccard entre conjuntos chicos da más alto, y de ahí salen los falsos positivos.

**No es similitud química disfrazada — pero eso también incomoda.** El SMILES va en el prompt, así que valía preguntarse si dos fármacos parecidos dan firmas parecidas por su estructura y no por su biología. No: la correlación entre Tanimoto (Morgan, radio 2) y similitud de firma sobre los 231 pares es ρ = +0,075 (p = 0,13). Los tres pares químicamente más parecidos del panel —**Lovastatina/Simvastatina con Tanimoto 0,742**, Azacitidina/Decitabina 0,617, Erlotinib/Gefitinib 0,408— dan similitudes de firma de 0,186, 0,172 y 0,183, apenas por encima del fondo. Es decir: dos estatinas casi idénticas, de la misma clase, **no** se agrupan. Eso descarta el confound químico y al mismo tiempo muestra que la especificidad es baja.

**Y el control negativo que había preespecificado no funcionó.** En la Parte 3 declaré metformina y dexametasona como controles mecanísticos. Ese par no se agrupa: su similitud es 0,161, puesto 73 de 231, y el vecino más cercano de dexametasona es Lapatinib. No hay nada que festejar ahí.

**La lectura honesta:** sobre firmas comparables, dos pares de fármacos de la misma clase producen firmas marcadamente más parecidas que el fondo, y eso es significativo. El resto del panel no se agrupa, el resultado depende de esos dos núcleos, y el par más similar es espurio. Es evidencia **sugerente de que el modelo codifica algo de mecanismo a nivel de firma**, no de que sirva para clasificarlo. Y todo esto es n=1 por fármaco: sin réplicas no existe el piso de ruido contra el cual comparar, así que no sé cuánto se parecen dos generaciones del *mismo* fármaco. Ese es el experimento que falta, y es el más barato de los que quedan.

---

## Parte 5: Qué se puede y qué no se puede concluir

**Se puede:**

* **Calcular de antemano el presupuesto de tokens** que necesita un gen para ser visible, como orden de magnitud: ≈ 4 × rango. Es lo más accionable del ejercicio, con la salvedad de que los rangos varían entre muestras.
* **Detectar que un cero no es una medición.** Antes de montar un cribado sobre un gen, verificar con el presupuesto completo que el gen aparece. Si no aparece, no hay cribado que hacer.
* **Afirmar que el priming anti-HER2 no es medible en A549 con este modelo**: 25 generaciones sin una sola mención de `ERBB2`.
* **Afirmar que dos pares de fármacos de la misma clase** (HDACi y MEK) producen firmas marcadamente más parecidas que el fondo, sobre firmas de longitud comparable, con p = 0,006.

**No se puede:**

1. **Explicar por qué `ERBB2` no aparece.** La hipótesis del gateo por expresión basal es falsa: 1.036 genes con basal igual o menor sí entran en UP. Con n=1 no se distingue "el modelo predice que no se mueve" de "no salió en estas muestras".
2. **Usar un panel fijo de genes como readout.** Los rangos varían un orden de magnitud entre fármacos y entre muestras del mismo fármaco.
3. **Tratarlo como clasificador de mecanismo de acción.** 5 de 8 posibles es significativo pero depende enteramente de dos núcleos; sacando cualquiera de los dos, p pasa de 0,013 a ~0,14. Dos estatinas con Tanimoto 0,742 no se agrupan, y el par más similar del panel no tiene relación mecanística.
4. **Interpretar la longitud de la salida.** Catorce de 22 fármacos emitieron exactamente los mismos 1.024 genes; las diferencias de "longitud" entre ellos son tasa de repetición de tokens, no magnitud de efecto.
5. **Separar señal de ruido de muestreo.** Todo lo reportado es una generación por fármaco, una célula control y una dosis única de 1 µM para fármacos cuyos rangos farmacológicos difieren en órdenes de magnitud. No hay réplica intra-fármaco.
6. **Hablar de cáncer de mama.** El basal disponible es A549 (NSCLC). Punto.
7. **Hablar de proteína de superficie.** CellGemma predice **transcripto**. El HER2 de membrana depende de traducción, tráfico y recambio.
8. **Hablar de seguridad.** No hay basal de tejido normal en el repo.
9. **Generalizar a "CellGemma".** Todo esto es A549, decoder `tahoe`, una dosis, n=1. Corresponde decir "en esta línea, a esta dosis, con una generación".
10. **Llamar a esto validación.** DeepMind validó en banco. Yo no.

**Los dos próximos pasos, en orden de valor:** primero, 3 a 5 réplicas por fármaco para tener el Jaccard intra-fármaco, que es el piso de ruido que falta y que convierte el 1,68× en interpretable o lo disuelve. Segundo, dosis-respuesta sobre los dos pares que agrupan, para ver si la separación escala con la concentración. Las dos cosas son más baratas que el cribado que intenté hacer.

---

## Cierre

Que un modelo de 4.5B parámetros efectivos pueda razonar sobre contexto celular en una sola GPU democratiza la generación de hipótesis en oncología traslacional. Eso es real y es importante.

Pero la facilidad de generar números también democratiza la generación de números sin contenido. Las cuatro restricciones de la Parte 1 no aparecen en el blog de lanzamiento: aparecen cuando abrís `controls_sample.json` y contás las líneas celulares. El modelo abierto es la parte fácil; leerlo antes de usarlo es la parte que decide si lo que publicás significa algo.

Y si me tengo que quedar con una sola cosa, es ésta: **el cribado que vine a hacer no se pudo hacer, y la primera explicación que se me ocurrió para por qué era falsa.** Sobrevivió media hora, hasta que crucé los genes emitidos contra el basal en diez líneas de Python. Lo que queda es más chico y menos satisfactorio: no sé por qué `ERBB2` no aparece. Pero sé que un cero en esa columna no es una medición, y ése es el riesgo real de los modelos fundacionales abiertos en biología. No que mientan: que su silencio se parezca demasiado a una respuesta, y que la explicación que uno le pone encima se parezca demasiado a un hallazgo.

*Disclaimer: simulación estrictamente computacional (in-silico), con fines de investigación bioinformática y generación de hipótesis preclínicas. CellGemma no es para diagnóstico ni decisión clínica. Toda predicción de un modelo fundacional requiere validación experimental en laboratorio húmedo.*

**Código:** notebook completo (37 celdas), panel de 22 fármacos con CIDs de PubChem, y un script que verifica sin GPU las restricciones del repo (24/24 chequeos). Si querés adaptarlo a otro antígeno —`TACSTD2`/Trop-2, `CLDN18`, `GPNMB`— **corré primero la celda 5.4** y confirmá que tu gen aparece en la salida con el presupuesto completo. Si no aparece, cambiar la lista `READOUT` no te va a servir de nada: no hay cribado que hacer sobre un gen que el modelo no nombra.

**¿Colaboramos?** Si dirigís un laboratorio de oncología traslacional o trabajás en terapias dirigidas (ADCs, CAR-T, biespecíficos) y querés adaptar este pipeline a tus propias líneas o datos de scRNA-seq, escribime por mensaje directo.
