# Probé CellGemma de Google DeepMind para diseñar un cribado virtual de ADCs: lo que el modelo real te obliga a cambiar

**Subtítulo:** El día que salió CellGemma diseñé un cribado in-silico para encontrar fármacos aprobados que "enciendan" HER2 en tumores HER2-ultrabajo. Después leí el repo. Cuatro de mis supuestos no sobrevivieron, y el experimento que quedó es más chico, más feo y mucho más defendible.

---

> **Estado de este artículo:** el diseño, el código y las restricciones son definitivos y reproducibles.
> La sección de resultados está marcada como pendiente hasta correr el notebook en GPU.
> No vas a encontrar acá un número que no haya salido del modelo.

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

**Qué hice:** moví el experimento a **A549**. Resulta que no es un downgrade: A549 tiene `ERBB2` basal de **0.031** (prácticamente ausente) y los ADCs anti-HER2 ya tienen desarrollo clínico en pulmón. Y lo más importante: A549 es una línea de Tahoe, así que la predicción cae **dentro de la distribución** del modelo, el régimen donde reporta Pearson Δ ≈ 0.76 en lugar de ≈ 0.56.

Un experimento honesto en el contexto correcto le gana a un experimento lindo en el contexto equivocado.

### 1.2 La "cell sentence" no se escribe a mano

Mi primera versión armaba el estado basal con un diccionario de 15 genes elegidos a dedo. Es tentador, porque la metáfora de "oración celular" invita a eso.

El formato real exige los **top-1.000 genes** con expresión mayor a cero, ordenados de mayor a menor. Y el repo **ya trae la oración exacta** de cada célula, en el campo `prompt_sentence`.

Cuando reconstruí esa oración con `np.argsort`, obtuve 0/25 coincidencias exactas. Al mirar las diferencias, eran todas **transposiciones adyacentes** entre genes con expresión idéntica: el desempate. El ranking era el mismo.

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

`ABCG2` está en el piso. Pedirle a un modelo que prediga la **represión** de un gen que ya está esencialmente apagado no es una medición: es ruido con unidades. Cualquier "supresión de la bomba de resistencia" que reportara sobre `ABCG2` en A549 sería un artefacto.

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

sobre **N_CELLS × N_REPLICATES** muestras (3 × 4 = 12 por condición por defecto), aprovechando `num_return_sequences` para amortizar el prefill del prompt. También guardo el **rango** dentro de la lista, porque la model card aclara que el orden tiene significado: los genes más arriba tienen residuos más grandes.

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

**Contexto:** A549 (`ERBB2` ultrabajo), decoder `tahoe`, en distribución.

**Panel:** 22 fármacos aprobados, 14 clases mecanísticas. **Todos los SMILES vienen de PubChem con su CID**, no escritos a mano — el modelo lee la estructura molecular como contexto químico, así que un SMILES mal tipeado degrada la predicción sin dar error. (El `Panobinostat` de mi borrador original, copiado a mano, estaba mal.)

**Controles negativos mecanísticos:** metformina y dexametasona están en el panel a propósito. No deberían dar priming epigenético del antígeno. Si terminan arriba del ranking, el score mide ruido y hay que decirlo.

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
| Velocidad de decodificación | ~12 tok/s |
| Entorno | `transformers` 5.25.0, `torch` 2.14.1+cu130, Python 3.13 |

Acá está el primer número que nadie publica: **el cribado completo son horas, no "decenas de minutos en una sola GPU"**. Con 22 fármacos × 3 células × 4 réplicas estocásticas, hablamos de 6 a 11 horas en L4. El modelo es chico; las *salidas* no lo son.

### 4.2 Cómo es la salida de verdad

Primera generación real, Panobinostat 0.5 µM sobre A549:

```
+HSPA5 -SMAD3 +SAT1 -MDM2 +HSP90B1 -CA12 +H3-3B -PTPRJ +HSP90AA1 -GRB10 +H1-0 -FNDC3B +CALR -GBE1 …

genes up: 512 | down: 512
primeros up  : HSPA5, SAT1, HSP90B1, H3-3B, HSP90AA1, H1-0, CALR, ARL6IP1, EXT1 …
primeros down: SMAD3, MDM2, CA12, PTPRJ, GRB10, FNDC3B, GBE1, NDRG1, SPTBN1 …
```

Dos observaciones estructurales:

* **La salida alterna** up y down en orden de rango, a ~2 tokens por gen. Truncar en N tokens conserva exactamente el top-N/2 de cada dirección: es un corte limpio, no un sesgo de signo. Útil, porque hace que recortar el presupuesto sea una decisión defendible.
* **512 + 512 = 1024 genes = exactamente el tope de 2048 tokens.** El modelo **no terminó solo**. El presupuesto de tokens no es un límite de seguridad: *define* cuán abajo del ranking podés mirar.

Y el resultado que importa:

> **`ERBB2` nombrado? up=False down=False**

El HDACi más potente del panel —el fármaco de ejemplo de la propia model card, de la clase con la que DeepMind subió `GPNMB`— **no pone `ERBB2` en su top-512 de residuos** en A549.

### 4.3 El problema estructural que esto destapa

Esto no es un bug del pipeline, y vale más que cualquier ranking que hubiera podido publicar.

CellGemma emite un **ranking de residuos diferenciales**. Para que un gen aparezca, su residuo tiene que ser más grande que el de los cientos de genes que sí se están moviendo. Ahora mirá los basales en A549:

| Antígeno | Expresión basal |
|---|---|
| `ERBB2` (HER2) | 0.031 |
| `TACSTD2` (Trop-2) | 0.002 |
| `GPNMB` | 0.001 |

Un gen prácticamente apagado casi no tiene residuo que rankear. Es decir: **la pregunta "¿qué fármaco despierta un antígeno silenciado?" es estructuralmente difícil de hacerle a este formato de salida** — y es justo la pregunta que más gente le va a querer hacer, porque es la que DeepMind mostró en el blog.

Esto no contradice el resultado de `GPNMB` de DeepMind: ellos corrieron un cribado genome-wide, usaron la salida completa y validaron en banco con líneas de tiroides. Pero sí significa que, con el presupuesto de tokens que la mayoría va a usar y sobre un basal donde el antígeno está apagado, el índice te va a dar **cero para todo el panel**. Y un cero que viene de "el gen nunca entró en el ranking" **no es lo mismo** que un cero que viene de "el fármaco no hace nada" — aunque en la tabla se vean idénticos.

Esa confusión es el modo de falla silencioso de este modelo, y por eso el notebook trae la celda **5.4**: antes de montar un cribado sobre un antígeno, verificá con el presupuesto completo de 8192 tokens que el gen aparece en la salida y en qué rango. Si nunca aparece, no tenés un cribado: tenés una columna de ceros con nombre científico.

### 4.4 El test decisivo: `ERBB2` no aparece, y se puede decir por qué

Antes de gastar horas en un cribado de 22 fármacos, corrí la pregunta que lo condiciona todo: con el presupuesto **completo** de 8192 tokens de la model card, ¿aparece `ERBB2` en la salida? Tres fármacos mecanísticamente distintos, una generación cada uno, ~14 min por fármaco en L4:

```
[('Panobinostat', 2048, 2048, -1, -1),
 ('Vorinostat',   2048, 2048, -1, -1),
 ('Trametinib',   2048, 2048, -1, -1)]
```

Los campos son `(fármaco, nº genes up, nº genes down, rango de ERBB2 en up, rango en down)`. **`-1` significa que no fue nombrado.**

Los tres fármacos emitieron 2048 genes hacia arriba y 2048 hacia abajo —otra vez llegando al tope— y en **ninguno** aparece `ERBB2`. Es decir: ni entre el ~21% más movido del transcriptoma de A549, para un HDACi potente, otro HDACi, y un inhibidor de MEK.

Ahora mirá qué genes **sí** salieron, cruzados con su expresión basal:

```
Panobinostat : sube MKI67        | baja CCND1, EGFR
Vorinostat   : (nada)            | baja CCND1, EGFR
Trametinib   : sube ABCC1        | baja TOP1, CCND1, EGFR
```

| Gen | Basal en A549 | ¿Entró en el ranking? |
|---|---|---|
| `EGFR` | 0.895 | sí, en los 3 |
| `TOP1` | 0.475 | sí |
| `ABCC1` | 0.298 | sí |
| `MKI67` | 0.247 | sí |
| `CCND1` | 0.147 | sí, en los 3 |
| **`ERBB2`** | **0.031** | **no, en ninguno** |

El patrón es limpio: **la salida de CellGemma está gateada por expresión basal.** Hay un umbral por debajo del cual un gen no entra en la lista de residuos, por potente que sea la perturbación. Y lo que sí sale no es ruido: que Trametinib —un inhibidor de MEK— baje `TOP1`, `CCND1` y `EGFR` es exactamente lo que uno espera de un arresto del ciclo celular por bloqueo de MAPK. El modelo está haciendo biología correcta; simplemente no sobre el gen que yo quería medir.

### 4.5 La conclusión incómoda

**El cribado que diseñé no se puede correr.** No porque el código falle —anda perfecto— sino porque la pregunta "¿qué fármaco sube un antígeno silenciado?" no es contestable desde un ranking de residuos cuando el antígeno está por debajo del umbral de expresión.

Y acá está la parte que me parece importante decir en voz alta: si yo hubiera corrido el cribado completo sin este test previo, habría obtenido una tabla con `call_ERBB2 = 0.00` para los 22 fármacos. Esa tabla se ve **exactamente igual** a "ningún fármaco tiene efecto sobre HER2" — una conclusión biológica — cuando en realidad significa "el gen nunca entró en la salida" — un artefacto del formato. Las dos cosas son indistinguibles en el CSV.

Ese es el modo de falla silencioso de este modelo, y es especialmente traicionero porque **la pregunta del antígeno silenciado es justo la que el blog de lanzamiento destaca**, con `GPNMB`. (Que en A549 tiene basal 0.001, todavía más bajo que `ERBB2`.) No contradice el resultado de DeepMind: ellos corrieron genome-wide, en líneas de tiroides, y validaron en banco. Pero cualquiera que repita el ejercicio sobre su propia línea, con su propio antígeno apagado, se va a comer este muro — y si no sabe que existe, va a publicar la tabla de ceros como si fuera un hallazgo.

### 4.6 El panel fijo de genes es el instrumento equivocado

Antes de reformular el cribado hacia otro gen, medí **en qué rango** aparece cada gen del readout. Esto sale gratis: las listas de 8192 tokens ya estaban en memoria.

```
Panobinostat   ABCC1 ausente   TOP1 ausente   MKI67 ↑79     CCND1 ↓1207  EGFR ↓1601
Vorinostat     ABCC1 ausente   TOP1 ausente   MKI67 ausente CCND1 ↓2042  EGFR ↓593
Trametinib     ABCC1 ↑1770     TOP1 ↓33       MKI67 ausente CCND1 ↓442   EGFR ↓589
```

Como la salida alterna `+/-` a ~2 tokens por gen, el presupuesto necesario para *ver* un gen es ≈ **4 × su rango**. Convertido a costo:

| Gen | Rango observado | Tokens necesarios |
|---|---|---|
| `TOP1` (Trametinib) | 33 | **136** |
| `MKI67` (Panobinostat) | 79 | 320 |
| `CCND1` (Trametinib) | 442 | 1.772 |
| `EGFR` (Vorinostat) | 593 | 2.376 |
| `CCND1` (Vorinostat) | 2.042 | 8.172 |
| `ABCC1` (Trametinib) | 1.770 | **7.084** |

**Un rango de 50× en el costo de detección entre genes del mismo panel.** Y el rango depende del fármaco, no solo del gen: `CCND1` cuesta 1.772 tokens para Trametinib y 8.172 para Vorinostat.

Esto mata también el cribado reformulado: medir `ABCC1` a 2048 tokens habría dado ceros, el mismo muro un gen más abajo. Ningún gen del panel aparece en los tres fármacos salvo `CCND1` y `EGFR`. **Un panel fijo de genes no es el instrumento adecuado para este modelo.**

### 4.7 Lo que sí se puede medir: las firmas completas

En vez de preguntar por genes elegidos a dedo, comparé las **firmas completas** entre fármacos, con una pregunta que trae control interno gratis: **¿agrupa CellGemma los fármacos por clase mecanística?**

22 fármacos, una firma cada uno, 2048 tokens: **3.981 s (66 min) en L4.** Similitud = Jaccard promedio de los conjuntos up y down.

```
similitud intra-clase : 0.1774  (n=14 pares)
similitud entre-clases: 0.1414  (n=217 pares)
razon intra/entre     : 1.25x

vecino mas cercano en la misma clase: obs=5   nulo=1.33   p=0.018
delta similitud intra-entre        : obs=+0.0360  nulo=+0.0001  p=0.104
      (50.000 permutaciones de las etiquetas de clase)
```

**Hay estructura de mecanismo de acción, y es estadísticamente significativa — pero es débil.** 5 de 22 fármacos tienen su vecino más cercano en su misma clase, contra 1,33 esperados por azar (p = 0,018). La diferencia global de similitud intra- vs entre-clases es marginal (p = 0,10).

Y lo interesante está en *quiénes* son esos 5:

```
Belinostat    -> Panobinostat   <<< HDACi
Panobinostat  -> Belinostat     <<< HDACi
Entinostat    -> Vorinostat     <<< HDACi
Selumetinib   -> Trametinib     <<< MEK
Trametinib    -> Selumetinib    <<< MEK
```

Toda la señal viene de **los inhibidores de HDAC y del par de inhibidores de MEK** — justo las dos clases con los programas transcripcionales más distintivos. El par MEK es recíproco, que es la forma más fuerte de la evidencia.

**Un confound que había que descartar.** Las firmas **no** tienen todas el mismo largo: van de 425 a 1.009 genes. Un conjunto más chico tiene Jaccard estructuralmente menor con todos, así que el tamaño podría estar fabricando la estructura. No es el caso:

```
rho(tamano_firma, in-degree)       = +0.011
rho(tamano_firma, similitud media) = -0.263
```

La centralidad no se explica por el tamaño. De hecho Belinostat y Panobinostat —el par recíproco de HDACi— están entre los **menos** centrales del panel pese a tener firmas grandes (~975 genes): son genuinamente distintivos, no simplemente voluminosos.

**Y un hallazgo que no buscaba: la longitud de la salida se ordena por potencia.** El modelo no siempre llega al tope de tokens; para algunos fármacos corta antes.

| Más largas | genes | | Más cortas | genes |
|---|---|---|---|---|
| Selumetinib (MEK) | 1.009 | | Dexametasona (corticoide) | 425 |
| Trametinib (MEK) | 1.008 | | Simvastatina (estatina) | 452 |
| Vorinostat (HDACi) | 1.004 | | Gefitinib (EGFR TKI) | 527 |
| Entinostat (HDACi) | 1.001 | | Lapatinib (EGFR/HER2) | 554 |
| Bortezomib (proteasoma) | 983 | | Metformina (AMPK) | 697 |

Los extremos superiores son inhibidores de MEK, HDAC y proteasoma: las perturbaciones con efecto transcripcional más fuerte. Los inferiores son un corticoide, una estatina y dos TKI de EGFR en una línea `KRAS`-mutante donde los TKI de EGFR no funcionan. **La cantidad de genes que el modelo se molesta en emitir parece ser en sí misma una lectura de cuánto efecto predice** — y es la más barata de todas, porque sale de contar tokens. No tengo verdad de referencia de potencia para cuantificarlo, así que lo dejo como observación, no como resultado.

Tres cosas más, que son las que me harían desconfiar de sobreinterpretar esto:

* **Las dos estatinas no se emparejan entre sí.** `Lovastatin → Lapatinib`, `Simvastatin → Dexamethasone`. Mismo mecanismo, firmas distintas.
* **Lovastatina es un hub**: cinco fármacos sin relación entre sí (Decitabina, Erlotinib, Gefitinib, Lapatinib, Romidepsina) la tienen como vecino más cercano. Una firma demasiado central atrae a todo el mundo, y eso infla la similitud de fondo. (Y no es por tamaño: su firma tiene 668 genes, de las más chicas.)
* **Pero el control negativo funciona**: `Metformin ↔ Fulvestrant` es recíproco. Son exactamente los dos fármacos que *menos* deberían hacer en A549 — metformina como control mecanístico, y fulvestrant porque A549 es `ESR1`-negativo (basal 0.001), así que un degradador del receptor de estrógeno no tiene sustrato. Que los dos fármacos sin diana en este contexto se agrupen entre sí es la clase de coherencia que uno quiere ver.

**La lectura honesta:** CellGemma codifica mecanismo de acción a nivel de firma, de forma detectable pero modesta, y concentrada en las clases de efecto transcripcional más fuerte. No es un clasificador de MoA. Sirve para agrupar lo muy distintivo y para descartar lo inerte; no para afirmar que dos fármacos comparten mecanismo porque sus firmas se parecen.

---

## Parte 5: Qué se puede y qué no se puede concluir

**Se puede:**

* Agrupar fármacos de clases con programas transcripcionales muy distintivos (HDACi, MEK), con significancia estadística y controles negativos que se comportan como deben.
* Descartar compuestos inertes en un contexto dado: metformina y fulvestrant se agrupan entre sí porque ninguno tiene diana efectiva en A549.
* **Calcular de antemano** si un gen de interés es siquiera medible: rango observado × 4 = tokens necesarios. Esto es lo más accionable de todo el ejercicio.

**No se puede:**

1. **Preguntar por un antígeno silenciado.** `ERBB2` (0.031) no aparece en 4.096 genes emitidos, para tres fármacos distintos, con el presupuesto completo de la model card. Y es justo el caso que el blog de lanzamiento destaca con `GPNMB` (0.001 en A549).
2. **Usar un panel fijo de genes.** El costo de detección varía 50× entre genes del panel, y depende del fármaco además del gen.
3. **Leer un cero como "sin efecto".** Un cero puede significar "el gen no entró en la salida". En el CSV se ven idénticos. Es el modo de falla silencioso de este modelo.
4. **Tratarlo como clasificador de mecanismo de acción.** 5/22 vecinos correctos es significativo (p = 0,0165) pero no es una herramienta de clasificación. Las dos estatinas ni siquiera se emparejan entre sí.
5. **Hablar de cáncer de mama.** El basal disponible es A549 (NSCLC). Punto.
6. **Hablar de proteína de superficie.** CellGemma predice **transcripto**. El HER2 de membrana depende de traducción, tráfico y recambio.
7. **Hablar de seguridad.** No hay basal de tejido normal en el repo.
8. **Llamar a esto validación.** DeepMind validó en banco. Yo no.

**El próximo paso honesto** no es otro gráfico: es tomar las dos clases donde sí hay señal —HDACi y MEK— y testear en banco si sus firmas predichas se corresponden con RNA-seq real en A549. Eso es lo que convertiría una estructura estadística en un resultado.

---

## Cierre

Que un modelo de 4.5B parámetros efectivos pueda razonar sobre contexto celular en una sola GPU democratiza la generación de hipótesis en oncología traslacional. Eso es real y es importante.

Pero la facilidad de generar números también democratiza la generación de números sin contenido. Las cuatro restricciones de la Parte 1 no aparecen en el blog de lanzamiento: aparecen cuando abrís `controls_sample.json` y contás las líneas celulares. El modelo abierto es la parte fácil; leerlo antes de usarlo es la parte que decide si lo que publicás significa algo.

Y si me tengo que quedar con una sola cosa de todo esto, es ésta: **el cribado que vine a hacer no se pudo hacer, y descubrirlo costó tres chequeos previos que en total son menos de una hora de GPU.** Sin esos chequeos habría publicado una tabla de 22 ceros con un nombre científico encima, perfectamente indistinguible de un resultado. Ese es el riesgo real de los modelos fundacionales abiertos en biología: no que mientan, sino que su silencio se parezca demasiado a una respuesta.

*Disclaimer: simulación estrictamente computacional (in-silico), con fines de investigación bioinformática y generación de hipótesis preclínicas. CellGemma no es para diagnóstico ni decisión clínica. Toda predicción de un modelo fundacional requiere validación experimental en laboratorio húmedo.*

**Código:** notebook completo (37 celdas), panel de 22 fármacos con CIDs de PubChem, y un script que verifica sin GPU las restricciones del repo (24/24 chequeos). Si querés adaptarlo a otro antígeno —`TACSTD2`/Trop-2, `CLDN18`, `GPNMB`— **corré primero la celda 5.4** y confirmá que tu gen aparece en la salida con el presupuesto completo. Si no aparece, cambiar la lista `READOUT` no te va a servir de nada: no hay cribado que hacer sobre un gen que el modelo no nombra.

**¿Colaboramos?** Si dirigís un laboratorio de oncología traslacional o trabajás en terapias dirigidas (ADCs, CAR-T, biespecíficos) y querés adaptar este pipeline a tus propias líneas o datos de scRNA-seq, escribime por mensaje directo.
