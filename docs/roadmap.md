# Hoja de ruta: phoenix, colibri entero en Rust

Aprobada el 2026-12-20. Fase 1 terminada el mismo día. Al día el 2026-12-27.

**Meta:** todo lo que hace colibri, en un solo programa en Rust, más rápido y con más capacidades.
**La regla que no cambia:** primero el límite de memoria (4 GB como caso de referencia), después los
tokens por segundo.

## Qué hay que recrear

colibri `ee60884e`, sin sus tests ni documentos, son unas 410.000 líneas:

| Parte | Líneas | Hecho en phoenix |
|---|---|---|
| Motores y código común de CPU: 15 familias, tokenizadores, formatos de pesos | 200.000 | Qwen3, Qwen3-Coder, Qwen3.5 y Qwen3.6 (solo texto); además Gemma 4, que colibri no tiene |
| GPU: CUDA, Vulkan, Metal | 131.000 | Metal, para leer y con cuatro tipos de pesos |
| Importar, convertir y medir modelos | 43.000 | importar los GGUF de esas familias, y el Gemma 4 de Google para móviles |
| Servidor, chat, instalador, planificador, diagnóstico, clúster, MCP | 35.000 | API, chat y diagnóstico |

Además hay 6.600 líneas de interfaz web y aplicación de escritorio. phoenix tiene 15.181.

No se traduce línea a línea. colibri repite caché, lectura, atención y GPU en cada motor; phoenix
tiene un núcleo común y cada familia aporta solo lo que la distingue.

## Fases

Cada una termina en algo que se usa, y ninguna empieza hasta que la anterior cumple su prueba.

1. ✅ **Independiente.** `phoenix import`, `chat`, `serve` y `doctor` para Qwen3-Coder, sin Python ni
   colibri. Prueba: mismas respuestas HTTP que `openai_server.py` y misma memoria.
   **Resultado:** el archivo importado es idéntico byte a byte al de colibri (11,3 GB, 27 s). Siete
   peticiones, cada una entera y en streaming, dan el mismo texto y las mismas llamadas a
   herramientas en los dos servidores, a temperatura 0. Con herramientas el prompt cambia en 3
   tokens: phoenix usa la plantilla del propio modelo y colibri una copia de la oficial. Pico de
   2,62 GB con `--ram 2.8`.
   **Aparte, para la fase 6:** `/metrics`, `/experts`, `/profile` y `/power` (paneles web),
   `/v1/systemone`, resumen automático de conversaciones largas y probabilidades por token.
2. 🔶 **Núcleo común y x86.** AVX2, Linux y Windows; todos los formatos GGUF (Q2 a Q8, IQ, ternarios).
   Prueba: CI en los tres sistemas y una ejecución en 4 GB reales.
   **Hecho (2026-12-20):** 28 formatos, idénticos bit a bit a colibri; los 83 tests pasan en Linux
   ARM, Linux x86 (con AVX2 y sin él), macOS y Windows, en la CI de GitHub. `Q4_K` calcula 2,5 veces más
   rápido que antes en un hilo del M1.
   **4 GB (2026-12-21):** en un Linux de 3,8 GB en total (la máquina virtual de Docker), el modelo de
   30B usa 2,58 GB como máximo, también con 2291 tokens, y deja más de 900 MB disponibles sin usar
   swap. La velocidad, de 3 a 6 tokens por segundo, es la de una máquina virtual. Detalles en
   [benchmark.md](benchmark.md).
   **Falta:** medir un modelo real en un x86, en Windows y en un equipo físico de 4 GB.
   Quedan fuera `MXFP8` y `F8_E4M3`: solo los usan las tablas de DeepSeek y Hy4 (fase 5).
3. **Familias que caben en equipos normales.** Resto de Qwen3.6 (con visión), OLMoE, Inkling-2-Mini,
   Flint, Bonsai. Prueba: los mismos logits que el motor C en su modelo diminuto, y uno real.
   **Hecho (2026-12-20):** `qwen3`, `qwen35` y `qwen35moe` (DeltaNet, experto compartido, atención
   con puerta), razonamiento aparte y llamadas a herramientas en JSON. En los modelos diminutos,
   los logits coinciden con el motor C a la millonésima durante 9 pasos o más, hasta el primer
   empate de redondeo; en Mac y en Linux x86.
   Con Qwen3-0.6B y Qwen3.5-0.8B reales (Q4_K_M), tres de seis textos de 80 tokens son idénticos a
   los del motor C; los otros tres se separan donde dos tokens casi empatan (0,003, 0,04 y 0,06 de
   diferencia). Herramientas, razonamiento y la API de Anthropic funcionan con los dos.
   **Qwen3.6-35B-A3B real (2026-12-22 y 23):** UD-Q3_K_M, con los expertos en IQ3_XXS e IQ4_XS, y
   Q6_K en tres capas. Funciona con `phoenix serve`, y el motor pide al menos 3,12 GB. En el M1, con
   `--ram 3.5` y 19 expertos por capa, leía un prompt de 2338 tokens en unos 40 s y escribía de 7,5
   a 7,8 tokens por segundo, esperando al disco. Desde que respeta el límite, con 3.5 tiene 16
   expertos por capa y escribe un 4 % más lento; con 3.65 vuelve a los 19 y a la misma velocidad, y
   sirviendo no pasa de 3,60 GB. En el examen saca 45/60 y 15/21. Detalles en
   [benchmark.md](benchmark.md).
   **Gemma 4 E4B (2026-12-23 y 24):** una familia que colibri no tiene, comparada con llama.cpp
   b13660. Los mismos tokens y la misma plantilla; las capas locales guardan solo su ventana, y una
   copia de ella al final de cada prompt para que el turno siguiente no relea la conversación tras
   una respuesta larga; las 18 últimas usan las claves de otras y calculan solo lo que hace falta, y
   la tabla de 1,94 GB de embeddings por capa se queda en el disco. Paso a paso elige lo mismo que
   llama.cpp en la GPU, que no redondea las activaciones, y queda la mitad de lejos de ella que
   llama.cpp en la CPU, porque redondea en bloques de 32 y no de 256. Con `--ram 3.8` no pasa de
   3,64 GB sirviendo 7384 tokens, y en el examen saca 38/60 y 11/21, donde llama.cpp saca 36/60 y
   11/21. En la CPU, con 4 hilos, lee el prompt largo en un
   5 % menos de tiempo que llama.cpp (129 tokens por segundo frente a 122; 77 antes de los núcleos
   nuevos), y después escribe a 16,4 (12 antes de reordenar los pesos de ocho en ocho filas al
   cargarlos, como llama.cpp), donde llama.cpp escribe a 13,5; una petición corta, a 18 tokens por
   segundo. Guarda en BF16 los pesos F32 que lo son, y ocupa 110 MB menos. Al escribir, los hilos
   recorren juntos las capas de cada token, como los de llama.cpp: con otros programas ocupando los
   núcleos escribe la mitad más rápido que repartiendo cada producto con rayon. Detalles en
   [benchmark.md](benchmark.md).
   **Gemma 4 escribe el mismo texto de 1,4 a 2,2 veces más rápido (2026-12-26):** con el modelo ayudante que
   publica Google, que adivina hasta tres tokens, y Gemma los comprueba en el paso del siguiente. De 18 a entre
   25 y 39 tokens por segundo en ocho peticiones, y de 16,5 a 26,3 tras el prompt largo; ocupa 85 MB dentro de
   `--ram`. Para eso, un paso de hasta cuatro tokens recorre los pesos una sola vez: cuatro tardan 88 ms donde
   tardaban 119, y uno, 57. El texto sale idéntico, también sirviendo, con temperatura y semilla o con un
   esquema ([medidas](benchmark.md#with-its-drafter)).
   **Y un poco más, con el mismo texto (2026-12-27):** cada fila de un paso la prepara un solo hilo, y el núcleo
   de cálculo para pocas filas aprovecha mejor el procesador: las ocho peticiones pasan a entre 28 y 45 tokens por
   segundo, de un 6 a un 12 % más, y un 4 % tras el prompt largo. Al copiar o corregir un archivo comprueba hasta
   95 tokens de una vez si el ayudante propone lo mismo: un 10 % más de media en 25 peticiones, de un 9 % menos a
   un 35 % más. Sin más memoria ([medidas](benchmark.md#few-tokens-at-once-again)).
   **Gemma 4 en 2,9 GB (2026-12-27):** Google volvió a entrenar el E4B para móviles, con pesos de 4 bits enteros y
   su vocabulario de 2. `phoenix import` toma esa carpeta sin pasar por un GGUF. Ocupa 0,57 GB menos, lee 1,5 veces
   más rápido y escribe entre 30 y 51 tokens por segundo, un 18 % más de media en las ocho peticiones y un 24 % más
   tras el prompt largo. No da las mismas respuestas que el Q4_K_M: en las 81 tareas del
   [examen](benchmark.md#the-exam) acierta 46, y el otro 49, que puede ser azar; y en 25 cortas, 21 y 22
   ([medidas](benchmark.md#googles-mobile-format)). **Falta** un núcleo para x86.
   **Su ayudante, ajustado a él (2026-12-27):** Google lo entrenó con el otro Gemma, y acertaba menos. phoenix lleva
   1,4 MB de correcciones, hechas con 173 respuestas del Gemma móvil. En 24 peticiones que no se usaron para
   ajustarlo escribe el mismo texto un 10 % más rápido de media, de un 6 % menos a un 32 % más; con la mejora de
   abajo, entre 36 y 61 tokens por segundo, 1,3 veces lo que el Q4_K_M
   ([medidas](benchmark.md#the-drafter-fitted-to-the-mobile-version)).
   **La memoria que nadie usaba (2026-12-27):** el examen enseñó que el motor retenía hasta 280 MB vacíos y pasaba
   su `--ram` en 35. Ahora lee el vocabulario directamente en su sitio, en la mitad de tiempo y de memoria, y
   devuelve antes lo que libera. Los Qwen guardan más margen, y aun así escriben un 1 o un 2 % más rápido: mientras
   no leen, sus expertos usan la memoria de leer ([medidas](benchmark.md#what-loading-and-reading-leave)).
   **Entre producto y producto (2026-12-27):** en cada paso los hilos se esperan un tercio menos de veces, la atención
   aprovecha mejor la memoria rápida del procesador, lo que suma a cada capa una palabra reciente se guarda, y el
   tope de las puntuaciones solo se calcula para las que se usan. Los dos Gemma 4 escriben el mismo texto entre un 2
   y un 6 % más rápido, y un 8 % tras 7381 tokens ([medidas](benchmark.md#between-the-products)).
   **Conversaciones largas (2026-12-28):** cuanto más larga, más tarda cada paso en repasar lo anterior, y ese trabajo
   dejaba hilos parados. Repartido por posiciones, el Gemma móvil escribe el mismo texto un 6 % más rápido tras 7381
   tokens y un 3 % tras 3300 ([medidas](benchmark.md#the-attention-of-a-few-tokens)).
   **La conversación en 8 bits (2026-12-28):** el Gemma móvil guarda en la mitad de memoria lo que recuerda de una
   conversación. Con 2,9 GB y su ayudante cabe una de 23.000 tokens, y antes de 8900. Tras 7381 tokens escribe un 14 %
   más rápido, y lee un 4 % antes. Cambia el texto, pero no la nota: 46 de las 81 tareas del examen, como antes
   ([medidas](benchmark.md#the-mobile-gemmas-conversation-in-int8)).
   **La de Qwen3-Coder, también (2026-12-29):** con 16.384 tokens de contexto necesita 2,5 GB, y antes 3,2; y con 3,5
   GB escribe un 16 % más rápido, porque el sitio que deja es para los expertos. En el examen hace 51 de las 81
   tareas y antes 52, dos ganadas y tres perdidas: lo que da el azar
   ([medidas](benchmark.md#qwen3-coders-conversation-in-int8)). **Falta** decidirlo en Qwen3.6 y en el Gemma Q4_K_M.
   **Qwen3.6 escribe un 27 % más rápido, y cabe en 2,8 GB (2026-12-29):** sus matrices de 8 bits están en memoria en
   6, y sus enrutadores en 16 y no en 32: con `--ram 3.5` caben 23 expertos por capa, y antes 16. Adivina mejor qué
   expertos leer, porque espera a saber qué aportan los de la capa anterior, y los multiplica sin pasar por la
   memoria. Con 3,5 GB sube de 7,2 a 9,2 tokens por segundo, y lee en un 25 % menos de tiempo, porque ahora le ayuda
   la gráfica; con 2,8 GB, donde no cabía, escribe a unos 8, como antes con 3,5. En el examen hace 61 de las 81
   tareas, y antes 60: cinco ganadas y cuatro perdidas ([medidas](benchmark.md#qwen36-all-together)).
   **Y copia pasajes de golpe (2026-12-29):** cuando la respuesta repite algo que ya está en el texto, como al corregir
   código, comprueba hasta 32 tokens en un paso, y en ocho encargos así escribe un 38 % más rápido, a 11,6 tokens por
   segundo, con el mismo texto. Su memoria recurrente no se podía rebobinar: ahora solo entra en ella lo seguro, y lo
   adivinado, en una copia. Gemma 4 sin ayudante copia antes, en cuanto se repiten dos tokens
   ([medidas](benchmark.md#copying-passages-again)).
   **Falta en estas familias:** comparar ese Qwen3.6 con el motor C; imágenes; la cabeza MTP
   de Qwen3.6; y los otros tamaños de Gemma 4, con sus ayudantes.
4. 🔶 **GPU.** Metal, después Vulkan (sirve para todas las marcas) y al final CUDA. Metal pasa delante porque es
   la que se puede medir en este equipo.
   **Hecho (2026-12-26):** en los Mac con chip de Apple la gráfica hace, al leer, parte de los productos con
   pesos Q4_K, Q6_K y BF16, que son los de Gemma 4, a la vez que el procesador hace los demás, y con los mismos
   bits. Gemma 4 lee el prompt largo 2,5 veces más rápido, en unos 8 s donde tardaba 20, lo mismo que llama.cpp
   con la gráfica, y sin más memoria ([medidas](benchmark.md#reading-it-with-every-core-and-the-gpu)).
   **El Gemma móvil, un 14 % menos de tiempo (2026-12-28):** la gráfica y el procesador se reparten las filas de texto, y
   cada uno lleva las suyas por las tres matrices de cada capa, en vez de esperarse en cada matriz; y el procesador
   desempaqueta los pesos de 4 bits una vez para 128 filas, no cada cuatro. El prompt largo baja de 5,9 a 5,1 s, y los
   de 200 a 500 tokens, un 13 % de media, con los mismos bits y la misma memoria
   ([medidas](benchmark.md#the-mobile-gemma-whole-rows-at-a-time)).
   **También en Qwen3.6 (2026-12-29):** su parte densa era Q8_0, que la gráfica no hace, y ahora está en memoria como
   Q6_K.
   **Falta:** los pesos Q2_K de Qwen3-Coder; los expertos; y escribir, que en este equipo espera a la memoria y al
   disco.
5. **Familias gigantes.** DeepSeek V4 y V4.1, GLM-5.x, Kimi K3, MiMo, Qwen3.8, Hy4, Ergo.
6. **Lo demás.** Imágenes (Qwen-Image), modelos de decisión, clúster, MCP, interfaz web, escritorio,
   instalador, entrenamiento de borradores.

## Mejoras sobre colibri

Hechas en Qwen3-Coder y aplicables a las demás familias MoE: cálculo a la vez que lectura, expertos
leídos por adelantado, desalojo por frecuencia, varios tokens a la vez al copiar texto.
Nuevas en el camino: un solo ejecutable sin Python, un límite de memoria que se respeta, Gemma 4, y
claves de API que phoenix genera (`phoenix key`, 2026-12-25), se crean y se anulan con el servidor en
marcha y sirven desde otro equipo o desde internet por un túnel: [guía](api-keys.md). Quien no tiene
clave ya no puede ocupar memoria: 64 conexiones con 16 MB cada una la suben 4 MB, donde antes 20 la
subían 329.
**Falta:** probarlas con un túnel de verdad; límites y consumo por clave.

**Modelos propios para agentes y chatbots (2026-12-25):** [guía](agents.md), en inglés. Lo que envían
esos programas, y que antes se rechazaba o se perdía:

- Mensajes de sistema en cualquier sitio, `top_k`, `min_p`, penalizaciones y los parámetros de NVIDIA.
- Lo que se pide se cumple siempre, no depende de que el modelo obedezca: JSON que sigue un esquema,
  llamadas a herramientas que existen y con sus argumentos, y un tope para lo que piensa.
- Varias conversaciones por turnos sin releerlas: las que esperan se guardan en disco (`--saved`), y las
  instrucciones y herramientas de un agente se leen una vez para todas sus sesiones.
- La API Responses de OpenAI, que sus bibliotecas nuevas usan por defecto.
- Gemma 4 lee lo que dijo antes de una llamada en su sitio, y no después del resultado, donde lo pone su
  plantilla (2026-12-30): ya no repite la llamada, lo que hacía [más de la mitad de las
  veces](benchmark.md#what-gemma-said-before-a-call). Y lo que escribe antes de ella y su plantilla quita no
  obliga a [leerla otra vez](benchmark.md#the-calls-that-were-read-again).

Probado con las bibliotecas de OpenAI y de Anthropic para Python y con opencode, que con Gemma 4,
Qwen3.6 y Qwen3-Coder, en 3,2 a 3,5 GB, encontró un fallo en un programa, lo corrigió y lo ejecutó
([medidas](benchmark.md#an-agent-for-code)).
**Textos largos más rápidos en los Mac con chip de Apple (2026-12-25):** al leer, la atención va a su unidad
de matrices, que solo usa la biblioteca de Apple. Los 5000 tokens con que empieza un agente tardan un 30 %
menos en Qwen3-Coder y un 7 % menos en Qwen3.6 y en Gemma 4; una conversación de 16.000, un 49, un 18 y un
27 % menos, sin pasar de `--ram` ([medidas](benchmark.md#reading-it-on-the-matrix-unit)). Al escribir sigue en
los núcleos, con los mismos bits. Cambia los últimos decimales, y con ellos más de la mitad de las respuestas
del examen, donde Qwen3.6 y Gemma 4 resuelven tantas de las 60 tareas como antes y una más de las 21
([notas](benchmark.md#the-exam)).
**Leer con todos los núcleos (2026-12-26):** los cuatro lentos del M1 ayudan ya a leer, y los tres modelos tardan
de un 12 a un 17 % menos; al escribir siguen solo los rápidos, porque ahí un núcleo lento frena a los demás. Gemma 4
tiene además la gráfica (fase 4).
**Siguiente:** las conversaciones de Qwen3.6 y del Gemma Q4_K_M en 8 bits, como las otras dos: dejan más sitio a los
expertos cuando son largas, y piden repetir el examen. Y escribir más rápido con Gemma 4: en un paso de cuatro tokens
los productos de Q4_K y Q6_K son el 81 %, y su núcleo va ya al 87 % de lo que permite el procesador.
**Falta:** probar los kits de agentes de cada empresa y sus bibliotecas para Node; `/v1/embeddings`, que
necesita otro modelo; probabilidades por token; que las conversaciones sobrevivan a un reinicio.

## Lo que no se puede comprobar en este equipo

Mac M1, 8 GB, 117 GB libres:

- **CUDA:** hace falta una tarjeta NVIDIA.
- **Modelos gigantes:** ocupan de 80 a 430 GB. Aquí solo sus versiones diminutas, que prueban que el
  cálculo es correcto, no la velocidad.
- **x86, Windows y 4 GB reales:** hacen falta esos equipos, o CI para lo que no mide velocidad.

## Riesgo principal

colibri recibió 988 commits en 30 días. phoenix fija una versión de referencia por fase y se compara
con ella; perseguir cada cambio impediría terminar.
