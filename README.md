# Manna Naikan

Sistema de biofeedback para o bem-estar cognitivo 

Autoras: Giovanna M. e Mariana M.

Uma pulseira (ESP32-C3: GSR, MAX30102, MPU-6050) envia sinais por Wi-Fi a um
Raspberry Pi 5, via protocolo TCP. Combina fisiologia e visão computacional em lógica fuzzy
e devolve o estado (Relaxado, Focado, Distraído, Estressado, Fatigado) por luz e voz.

## Estrutura
- `firmware/` — pulseira (PlatformIO)
- `pi/` — estação base (Python)
- `offline/` — reprocessamento das sessões
