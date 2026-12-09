# LLM X-Ray

Laboratorio universitario de **Sistemas Operativos Distribuidos y en Red (SODX), Universitat Politècnica de Catalunya**. Observa la generación de SmolLM2-135M-Instruct en CPU y distribuye el Transformer por capas entre dos procesos conectados por TCP. El navegador recibe eventos de la ejecución por WebSocket.

## Inicio rápido

Necesitas CPython **3.12 o 3.13 de 64 bits**, con el lanzador `py` en Windows o el módulo `venv` disponible en Linux. El nodo A también requiere **Node.js 22.12 o posterior** con npm. La instalación descarga PyTorch para CPU, los pesos y las dependencias del frontend. Reserva unos 5 GiB libres por equipo para la instalación, según el tamaño de las cachés de paquetes. La ejecución posterior usa los archivos locales.

Clona el repositorio y ejecuta los comandos de tu sistema desde la carpeta del proyecto.

```bash
git clone https://github.com/n-upc/LLM-XRay.git
cd LLM-XRay
```

**Windows**

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

**Linux**

```bash
bash install.sh
bash run.sh
```

Abre [LLM X-Ray](http://127.0.0.1:8000). Espera a que se identifique el nodo B, selecciona **Dist. localhost** y pulsa **Ejecutar inferencia**. Puedes limitar los hilos de PyTorch con `-Threads 2` en PowerShell o `bash run.sh web --threads 2` en Linux.

### Pesos del modelo

El instalador descarga automáticamente unos **270 MB** de pesos en formato Safetensors y los archivos del tokenizador. Usa la revisión fijada de SmolLM2-135M-Instruct, así que ambos ordenadores reciben el mismo checkpoint. Si ya tienes las dependencias y necesitas volver a descargar únicamente el modelo, usa el comando de tu sistema.

```powershell
.\.venv\Scripts\python.exe -m xray.checkpoint
```

```bash
.venv/bin/python -m xray.checkpoint
```

## Modos de ejecución

| Modo | Ejecución |
| --- | --- |
| **Local** | A ejecuta las 30 capas, la normalización final y la proyección a logits. |
| **Distributed localhost** | A y B usan dos procesos del mismo equipo y una conexión TCP por loopback. El servidor inicia B al arrancar. |
| **Distributed LAN** | A usa la IPv4 y el puerto configurados para conectarse al proceso B del otro equipo. |
| **Replay** | El navegador reproduce una traza registrada respetando su línea temporal. Puedes pausar, cambiar la velocidad o buscar una posición. |

Cada ejecución, incluidas las interrumpidas, guarda una traza en `traces/`. El botón **Exportar** descarga el JSON completo o el CSV de eventos y métricas. El JSON conserva el prompt, la salida, la identidad de los nodos y los mapas de atención capturados.

## Dos ordenadores por LAN

1. Conecta A y B a la misma red privada. Para un cable Ethernet directo puedes asignar, por ejemplo, `192.168.42.1/24` a A y `192.168.42.2/24` a B en sus interfaces Ethernet. Deja vacías la puerta de enlace y la configuración DNS de ese enlace.
2. Instala el proyecto en ambos equipos. En B puedes omitir Node.js y el frontend con `powershell -ExecutionPolicy Bypass -File .\install.ps1 -WorkerOnly` o `bash install.sh --worker-only`.
3. En B inicia el worker enlazado a su IPv4 privada. El programa solicita la clave compartida al arrancar. Usa una clave aleatoria de al menos 16 caracteres.

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\run.ps1 -Mode worker -Bind 192.168.42.2 -Port 8765
   ```

   ```bash
   bash run.sh worker --bind 192.168.42.2 --port 8765
   ```

4. En A abre la interfaz, elige **Dist. LAN**, introduce la IP, el puerto y la misma clave. **Diagnosticar conexión** valida la autenticación y la revisión, y muestra la identidad de B y el RTT. Un heartbeat TCP comprueba periódicamente la disponibilidad entre ejecuciones.
5. Ejecuta un prompt. Comprueba los nombres de host y los PID en la topología. El navegador solo necesita acceso al coordinador local en `127.0.0.1`.

### Firewall del nodo B

Si el firewall bloquea la conexión, limita la excepción a la interfaz, el puerto, la IPv4 de B y la IPv4 de A. Aplica la regla en la red privada de la demostración. En Windows, usa una consola elevada para crear la regla en el perfil **Private**. Sustituye el nombre de la interfaz y las direcciones según tu configuración.

```powershell
New-NetFirewallRule -DisplayName 'LLM X-Ray LAN' -Direction Inbound -Action Allow `
  -Profile Private -InterfaceAlias 'Ethernet' -Protocol TCP -LocalPort 8765 `
  -LocalAddress 192.168.42.2 -RemoteAddress 192.168.42.1
```

En Linux con UFW activo, el equivalente para una interfaz llamada `enp3s0` es el siguiente.

```bash
sudo ufw allow in on enp3s0 proto tcp from 192.168.42.1 to 192.168.42.2 port 8765
```

Consulta la referencia de tu firewall para adaptar los nombres y los ámbitos. [Windows Firewall](https://learn.microsoft.com/en-us/powershell/module/netsecurity/new-netfirewallrule) · [UFW](https://manpages.ubuntu.com/manpages/noble/man8/ufw.8.html)

Si los equipos están en eduroam y el diagnóstico falla aun con IP y puerto correctos, puede haber aislamiento entre clientes. Comprueba el proceso de B, su dirección de escucha y la ruta con `Test-NetConnection 192.168.42.2 -Port 8765` en Windows o `nc -vz 192.168.42.2 8765` en Linux. Una red privada compartida o un enlace Ethernet directo permite ensayar sin depender de la política de eduroam.

## Demostración

1. **Presentación** activa pantalla completa, amplía la topología y las métricas y mantiene la salida visible al desplazarte.
2. Selecciona una capa para capturar su mapa de atención. El inspector muestra sus dimensiones, duración y RMS. Puedes consultar tanto el mapa de prefill como la última captura de esa capa cuando ambas estén disponibles. Las pestañas vecinas muestran los IDs de la plantilla de chat tokenizada y una muestra del vector de embeddings real.
3. Para observar los pasos en directo, comienza, por ejemplo, con **150 ms** de retardo y un prompt que produzca una respuesta larga. Mueve el control hasta **500 ms** mientras se ejecuta. El valor se toma antes de cada envío de A a B. El intercambio TCP y el retardo añadido aparecen como eventos distintos.
4. **Detener B** envía una orden autenticada al worker por otra conexión. En la topología y en la traza aparecerá el error de la inferencia interrumpida. Para recuperar B en LAN, vuelve a ejecutar el comando de B. Para recuperar B en localhost, reinicia el coordinador.
5. **Comparar** usa el mismo prompt, límite, precisión FP32, revisión y selección greedy en LOCAL y en el modo distribuido elegido. La tabla muestra los tiempos, los bytes y si coinciden los IDs. Para comparar el coste del reparto sin retardo adicional, usa **0 ms**.
6. **Replay** permite presentar una inferencia registrada a **0,25×** para ver el prefill y las iteraciones de decoding en detalle. La animación indica actividad observada y usa una duración visual. La línea temporal conserva las marcas de tiempo medidas.

## Implementación

```mermaid
flowchart LR
    U[Navegador]
    A["A · tokenizer, embeddings, capas 0–14"]
    B["B · capas 15–29, RMSNorm, logits, argmax"]
    U -->|Prompt y controles HTTP| A
    A -->|Eventos WebSocket| U
    A -->|"TCP · activaciones FP32 [1, T, 576]"| B
    B -->|ID greedy, top 5 y telemetría| A
```

- **Checkpoint.** `huggingface_hub` obtiene una lista cerrada de seis archivos en `models/SmolLM2-135M-Instruct/`. El manifiesto `xray-revision.json` registra `12fd25f77366fa6b3b4b768ec3050bf629380bac`. La carga posterior usa exclusivamente Safetensors y archivos de configuración locales. [Checkpoint fijado](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)
- **Particiones.** Cada proceso carga únicamente los parámetros necesarios para su mitad. Ambos usan las capas Llama de Transformers 4.55.4 con atención eager, posiciones absolutas y la misma implementación de máscara causal y RoPE. B indexa localmente su caché del 0 al 14 y reporta las capas globales 15–29. La matriz compartida de embeddings se carga en A para los embeddings y en B para la proyección final. [Implementación de referencia Llama](https://github.com/huggingface/transformers/blob/v4.55.4/src/transformers/models/llama/modeling_llama.py)
- **Autoregresión.** El prefill procesa toda la plantilla de chat. Cada paso de decoding procesa solo el último ID seleccionado. A y B mantienen sus propias cachés dinámicas K/V. La caché por partición ocupa **23.040 bytes por posición** en FP32, correspondientes a 15 capas, 2 tensores, 3 cabezas KV y 64 componentes por cabeza.
- **Protocolo.** Una conexión persiste durante toda la generación. Las tramas tienen prefijo de tamaños en orden de red, cabecera JSON y payload binario FP32 little-endian. Se verifican tamaños, forma, posición y revisión. Un desafío con nonces y una clave compartida autentica los dos extremos. HMAC-SHA256 y secuencias por dirección protegen la integridad de las tramas. El tráfico TCP es legible en la red, por lo que la demostración requiere un enlace privado de confianza.
- **Instrumentación.** Las capas emiten duración y RMS al completar su cálculo. Un hook extrae la cabeza 0 de la capa seleccionada para el siguiente paso, con una ventana de hasta 24 consultas y 48 claves. La probabilidad del top 5 usa `logsumexp` del vocabulario completo. El navegador puede recibir varios eventos dentro de un mismo fotograma.
- **Límites de la demostración.** Batch 1, CPU FP32, hasta 256 tokens de entrada incluida la plantilla de chat y hasta 128 tokens nuevos. Los pesos se promocionan desde el formato del checkpoint. Se usa una sola inferencia activa por coordinador y por worker.

### Definición de las métricas

| Métrica | Medición |
| --- | --- |
| TTFT | Tiempo desde el comienzo de la tokenización hasta el primer ID, con pesos cargados y enlace inicializado. Incluye la instrumentación y el retardo introducido. |
| TPOT | Tiempo entre primer y último token dividido por el número de intervalos. Disponible desde el segundo token. |
| Tok/s | Tokens generados divididos por el tiempo desde el comienzo de la tokenización. |
| Latencia TCP | El diagnóstico mide un RTT autenticado. En generación se muestra el tiempo medio de intercambio completo visto por A menos el servicio medido en B. Incluye framing y observación del coordinador, y excluye la espera artificial previa al envío. |
| Cómputo | En cada nodo se muestra la duración del último paso. El JSON registra también la suma por nodo. B descuenta el tiempo consumido al emitir sus eventos. |
| Bytes | Envío y recepción de las tramas de pasos completados, incluidos encabezados, firmas y telemetría. El JSON conserva también los bytes del tensor por separado. |
| CPU y RAM | Porcentaje de CPU del proceso respecto a todos los procesadores lógicos del equipo, y RAM residente del proceso. |
| KV cache | Suma de elementos de los tensores K/V multiplicados por el tamaño de cada elemento. |

## Pruebas y resultados

Usa el entorno virtual instalado por los scripts.

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Mode reference
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Mode validate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```bash
bash run.sh reference
bash run.sh validate
.venv/bin/python -m unittest discover -s tests -v
```

La validación usa `AutoModelForCausalLM` como referencia independiente y comprueba la salida de `generate`, los logits de todo el vocabulario y los hashes SHA-256 de los tensores K/V de cada capa en cada paso. El informe local se escribe en `traces/validation.json`.

En el equipo de desarrollo, un **Intel Core 7 150U con 15,7 GiB de RAM y Windows 11**, la inferencia de referencia devolvió **“The capital of France is Paris.”**. La validación en localhost comparó tres prompts y 40 pasos con 49.152 logits por paso. El error absoluto máximo observado fue **0** para LOCAL y para DISTRIBUTED LOCALHOST. Todos los IDs greedy y hashes de la caché coincidieron. [Informe medido](docs/validation-localhost.json)

En **Ubuntu 24.04 bajo WSL**, se instaló el worker con CPython 3.12 y se compiló el frontend con Node.js 24. La validación repitió los 40 pasos con error absoluto máximo **0** y coincidencia de IDs y cachés. [Informe medido en Linux](docs/validation-linux-wsl.json)

Las tres pruebas de integración pasaron en Windows y en Ubuntu/WSL. Cubren el WebSocket, la comparación, la traza JSON, el CSV, un mapa real de atención y la detención del worker con cambio de retardo durante la inferencia. Define `XRAY_TEST_LAN_IP` con una IPv4 privada **local** para incluir la prueba de conectividad por una interfaz no loopback. Esta prueba usa dos procesos en el mismo ordenador. El ensayo entre dos ordenadores físicos queda pendiente.
