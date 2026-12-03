// O ESP32-C3 Super Mini lê os sensores e envia as amostras ao Raspberry Pi.
//
// A tarefa de sensores roda a 100 Hz e lê as amostras disponíveis na FIFO
// do MAX30102 (infravermelho e vermelho). O MPU-6050 é lido a 50 Hz.
// Cada amostra de GSR reúne a média de 10 leituras, com saída a 20 Hz.
//
// A aquisição tem prioridade sobre o envio. As amostras entram em uma fila,
// e o loop() as envia em lotes por TCP. O diagnóstico registra descartes.

// Cada linha de texto contém uma amostra ou um pacote de diagnóstico.
//   P,seq,t_ms,ir,red                 PPG (seq conta amostras a 100 Hz)
//   M,seq,t_ms,ax,ay,az,gx,gy,gz      movimento (g e graus/s)
//   G,seq,t_ms,mv                     GSR em mV no pino, após o divisor
//   S,t_ms,fila_cheia,ppg_sobrescritas,sem_conexao   status a cada 5 s

// Pinagem: SDA GPIO8, SCL GPIO9 e GSR GPIO0 (ADC1)

#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include "MAX30105.h"

// Crie segredos.h com os dados da rede usando segredos_exemplo.h como modelo.
#include "segredos.h"   // WIFI_SSID, WIFI_SENHA, SERVER_IP

#define SDA_PIN 8
#define SCL_PIN 9
#define GSR_PIN 0

const uint16_t SERVER_PORT = 5000;

// Taxas
const uint32_t TICK_MS = 10;        // ciclo da tarefa de sensores (100 Hz)
const uint8_t  MPU_DIV = 2;         // 100/2  = 50 Hz
const uint8_t  GSR_DIV = 5;         // 100/5  = 20 Hz
const uint8_t  GSR_LEITURAS_POR_TICK = 2;   // 2 x 5 = média de 10 leituras

// Fila
enum : uint8_t { T_PPG = 0, T_MOV = 1, T_GSR = 2 };

struct Amostra {
    uint8_t  tipo;
    uint32_t seq;
    uint32_t t_ms;
    int32_t  a;        // PPG: IR
    int32_t  b;        // PPG: RED
    float    f[6];     // MOV: ax ay az gx gy gz | GSR: f[0] = mV
};

const UBaseType_t TAMANHO_FILA = 400;   // cerca de 2,3 s nas taxas nominais
QueueHandle_t fila;

// Sensores
Adafruit_MPU6050 mpu;
MAX30105 ppg;
WiFiClient client;

bool mpuOK = false;
bool ppgOK = false;

// Diagnóstico
volatile uint32_t descartesFila = 0;       // amostras descartadas por fila cheia
volatile uint32_t ppgSobrescritas = 0;     // amostras sobrescritas no buffer da biblioteca
uint32_t descartesSemConexao = 0;          // amostras descartadas sem conexão TCP

uint32_t seqPPG = 0, seqMOV = 0, seqGSR = 0;

// Aquisição dos sensores

static inline void enfileirar(const Amostra& s) {
    if (xQueueSend(fila, &s, 0) != pdTRUE) {
        descartesFila++;
    }
}

void tarefaSensores(void*) {
    TickType_t ultimo = xTaskGetTickCount();
    uint8_t tick = 0;
    uint32_t somaGsr = 0;
    uint16_t nGsr = 0;

    for (;;) {
        vTaskDelayUntil(&ultimo, pdMS_TO_TICKS(TICK_MS));
        uint32_t agora = millis();
        tick++;

        if (ppgOK) {
            uint16_t novas = ppg.check();
#ifdef STORAGE_SIZE
            // A biblioteca guarda só STORAGE_SIZE amostras;
            // se chegaram mais, as antigas foram sobrescritas.
            if (novas > STORAGE_SIZE) {
                ppgSobrescritas += novas - STORAGE_SIZE;
            }
#endif
            while (ppg.available()) {
                Amostra s = {};
                s.tipo = T_PPG;
                s.seq  = seqPPG++;
                s.t_ms = agora;
                s.a    = (int32_t)ppg.getFIFOIR();
                s.b    = (int32_t)ppg.getFIFORed();
                ppg.nextSample();
                enfileirar(s);
            }
        }

        // MPU-6050 a 50 Hz
        if (mpuOK && (tick % MPU_DIV) == 0) {
            sensors_event_t a, g, temp;
            if (mpu.getEvent(&a, &g, &temp)) {
                Amostra s = {};
                s.tipo = T_MOV;
                s.seq  = seqMOV++;
                s.t_ms = agora;
                s.f[0] = a.acceleration.x / 9.80665f;
                s.f[1] = a.acceleration.y / 9.80665f;
                s.f[2] = a.acceleration.z / 9.80665f;
                s.f[3] = g.gyro.x * 180.0f / PI;
                s.f[4] = g.gyro.y * 180.0f / PI;
                s.f[5] = g.gyro.z * 180.0f / PI;
                enfileirar(s);
            }
        }

        // Acumula as leituras de GSR até fechar uma amostra de 20 Hz.
        for (uint8_t i = 0; i < GSR_LEITURAS_POR_TICK; i++) {
            somaGsr += analogReadMilliVolts(GSR_PIN);
            nGsr++;
        }

        if ((tick % GSR_DIV) == 0 && nGsr > 0) {
            Amostra s = {};
            s.tipo = T_GSR;
            s.seq  = seqGSR++;
            s.t_ms = agora;
            s.f[0] = (float)somaGsr / (float)nGsr;
            enfileirar(s);
            somaGsr = 0;
            nGsr = 0;
        }

        if (tick >= 100) tick = 0;
    }
}

// Rede

uint32_t ultimaTentativaWiFi = 0;
uint32_t ultimaTentativaTCP = 0;

void gerenciarConexao() {
    uint32_t agora = millis();

    if (WiFi.status() != WL_CONNECTED) {
        if (agora - ultimaTentativaWiFi >= 10000) {
            ultimaTentativaWiFi = agora;
            WiFi.reconnect();
        }
        return;
    }

    if (!client.connected() && agora - ultimaTentativaTCP >= 3000) {
        ultimaTentativaTCP = agora;
        if (client.connect(SERVER_IP, SERVER_PORT, 1000)) {
            client.setNoDelay(true);
            Serial.println("# TCP conectado");
        }
    }
}

size_t formatar(const Amostra& s, char* dst, size_t cap) {
    int n = 0;
    switch (s.tipo) {
        case T_PPG:
            n = snprintf(dst, cap, "P,%lu,%lu,%ld,%ld\n",
                         (unsigned long)s.seq, (unsigned long)s.t_ms,
                         (long)s.a, (long)s.b);
            break;
        case T_MOV:
            n = snprintf(dst, cap,
                         "M,%lu,%lu,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f\n",
                         (unsigned long)s.seq, (unsigned long)s.t_ms,
                         s.f[0], s.f[1], s.f[2], s.f[3], s.f[4], s.f[5]);
            break;
        case T_GSR:
            n = snprintf(dst, cap, "G,%lu,%lu,%.1f\n",
                         (unsigned long)s.seq, (unsigned long)s.t_ms, s.f[0]);
            break;
    }
    if (n < 0 || (size_t)n >= cap) return 0;
    return (size_t)n;
}

// Inicialização e envio

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("\n# NAIKAN - PULSEIRA v2");

    Wire.begin(SDA_PIN, SCL_PIN);
    Wire.setClock(400000);
    Wire.setTimeOut(100);

    mpuOK = mpu.begin(0x68, &Wire);
    if (mpuOK) {
        mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
        mpu.setGyroRange(MPU6050_RANGE_500_DEG);
        mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);   // 50 Hz de amostragem
        Serial.println("# MPU6050 OK");
    } else {
        Serial.println("# MPU6050 ERRO");
    }

    ppgOK = ppg.begin(Wire, I2C_SPEED_FAST);
    if (ppgOK) {
        // Parâmetros usados nos testes com o MAX30102.
        ppg.setup(0x1F, 1, 2, 100, 411, 4096);
        ppg.clearFIFO();
        Serial.println("# MAX30102 OK");
    } else {
        Serial.println("# MAX30102 ERRO");
    }

    analogReadResolution(12);
    pinMode(GSR_PIN, INPUT);

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);          // Mantém o rádio ativo para reduzir atrasos no envio.
    WiFi.begin(WIFI_SSID, WIFI_SENHA);
    Serial.println("# Conectando Wi-Fi");

    fila = xQueueCreate(TAMANHO_FILA, sizeof(Amostra));

    // A prioridade permite à tarefa dos sensores interromper a tarefa de envio.
    xTaskCreate(tarefaSensores, "sensores", 4096, nullptr, 3, nullptr);
}

void loop() {
    gerenciarConexao();

    static char lote[1400];
    size_t len = 0;
    uint32_t geradas = 0;
    Amostra s;

    while (len < sizeof(lote) - 80 &&
           xQueueReceive(fila, &s, 0) == pdTRUE) {
        len += formatar(s, lote + len, sizeof(lote) - len);
        geradas++;
    }

    // Envia os contadores de diagnóstico a cada 5 s.
    static uint32_t ultimoStatus = 0;
    uint32_t agora = millis();
    if (agora - ultimoStatus >= 5000) {
        ultimoStatus = agora;
        int n = snprintf(lote + len, sizeof(lote) - len,
                         "S,%lu,%lu,%lu,%lu\n",
                         (unsigned long)agora,
                         (unsigned long)descartesFila,
                         (unsigned long)ppgSobrescritas,
                         (unsigned long)descartesSemConexao);
        if (n > 0 && (size_t)n < sizeof(lote) - len) len += n;

        Serial.printf("# fila=%u descartes=%lu ppg_sobrescritas=%lu sem_conexao=%lu wifi=%d tcp=%d\n",
                      (unsigned)uxQueueMessagesWaiting(fila),
                      (unsigned long)descartesFila,
                      (unsigned long)ppgSobrescritas,
                      (unsigned long)descartesSemConexao,
                      WiFi.status() == WL_CONNECTED,
                      client.connected());
    }

    if (len > 0) {
        if (client.connected()) {
            client.write((const uint8_t*)lote, len);
        } else {
            descartesSemConexao += geradas;
        }
    }

    // Se a fila estiver vazia, libera a CPU antes de verificar de novo.
    if (uxQueueMessagesWaiting(fila) == 0) {
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}
