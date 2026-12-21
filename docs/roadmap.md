# Hoja de ruta: phoenix, colibri entero en Rust

Propuesta del 2026-12-20, pendiente de aprobación.

**Meta:** todo lo que hace colibri, en un solo programa en Rust, más rápido y con más capacidades.
**La regla que no cambia:** primero el límite de memoria (4 GB como caso de referencia), después los
tokens por segundo.

## Qué hay que recrear

colibri `ee60884e`, sin sus tests ni documentos, son unas 410.000 líneas:

| Parte | Líneas | Hecho en phoenix |
|---|---|---|
| Motores y código común de CPU: 15 familias, tokenizadores, formatos de pesos | 200.000 | Qwen3-Coder (1 modelo de 1 familia) |
| GPU: CUDA, Vulkan, Metal | 131.000 | nada |
| Importar, convertir y medir modelos | 43.000 | nada |
| Servidor, chat, instalador, planificador, diagnóstico, clúster, MCP | 35.000 | nada: usa los de colibri |

Además hay 6.600 líneas de interfaz web y aplicación de escritorio. phoenix tiene 2.900.

No se traduce línea a línea. colibri repite caché, lectura, atención y GPU en cada motor; phoenix
tiene un núcleo común y cada familia aporta solo lo que la distingue.

## Fases

Cada una termina en algo que se usa, y ninguna empieza hasta que la anterior cumple su prueba.

1. **Independiente.** `phoenix import`, `chat`, `serve` y `doctor` para Qwen3-Coder, sin Python ni
   colibri. Prueba: mismas respuestas HTTP que `openai_server.py` y misma memoria.
2. **Núcleo común y x86.** AVX2, Linux y Windows; todos los formatos GGUF (Q2 a Q8, IQ, ternarios).
   Prueba: CI en los tres sistemas y una ejecución en 4 GB reales.
3. **Familias que caben en equipos normales.** Resto de Qwen3.6 (con visión), OLMoE, Inkling-2-Mini,
   Flint, Bonsai. Prueba: los mismos logits que el motor C en su modelo diminuto, y uno real.
4. **GPU.** Vulkan (sirve para todas las marcas), después Metal y al final CUDA.
5. **Familias gigantes.** DeepSeek V4 y V4.1, GLM-5.x, Kimi K3, MiMo, Qwen3.8, Hy4, Ergo.
6. **Lo demás.** Imágenes (Qwen-Image), modelos de decisión, clúster, MCP, interfaz web, escritorio,
   instalador, entrenamiento de borradores.

## Mejoras sobre colibri

Hechas en Qwen3-Coder y aplicables a las demás familias MoE: cálculo a la vez que lectura, expertos
leídos por adelantado, desalojo por frecuencia, varios tokens a la vez al copiar texto.
Nuevas en el camino: un solo ejecutable sin Python, y un límite de memoria que se respeta siempre.

## Lo que no se puede comprobar en este equipo

Mac M1, 8 GB, 117 GB libres:

- **CUDA:** hace falta una tarjeta NVIDIA.
- **Modelos gigantes:** ocupan de 80 a 430 GB. Aquí solo sus versiones diminutas, que prueban que el
  cálculo es correcto, no la velocidad.
- **x86, Windows y 4 GB reales:** hacen falta esos equipos, o CI para lo que no mide velocidad.

## Riesgo principal

colibri recibió 988 commits en 30 días. phoenix fija una versión de referencia por fase y se compara
con ella; perseguir cada cambio impediría terminar.
