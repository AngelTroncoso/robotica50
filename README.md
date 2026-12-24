# 🤖 Robotica — Simulated Decoupled Body for AI Integration

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![Tests](https://img.shields.io/badge/tests-13%20passed-22C55E?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![License](https://img.shields.io/badge/license-MIT-6366F1?style=flat-square)](LICENSE)
[![Repo](https://img.shields.io/badge/GitHub-AngelTroncoso%2Frobotica50-181717?style=flat-square&logo=github)](https://github.com/AngelTroncoso/robotica50)

> Un esqueleto de cuerpo simulado y desacoplado para IA — inspirado en los principios de *embodiment*, enacción y transferibilidad del documento **50 Years of Artificial Intelligence** (LNAI 4850).

---

![Arquitectura Robotica](assets/architecture.svg)

---

## ¿Qué es esto?

```
┌─────────────────────────────────────────────────────────────────┐
│                         CEREBRO / IA                            │
│          LLM · RL Policy · Red neuronal · Híbrido               │
│                                                                 │
│   perceive(obs) ──► decide() ──► learn_step(obs,a,r,obs',done)  │
└───────────────────────────┬─────────────────────────────────────┘
                            │  BrainAdapter  (contrato único)
┌───────────────────────────▼─────────────────────────────────────┐
│                        CUERPO / SIMULADOR                       │
│                                                                 │
│  ┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐ │
│  │  Morphology  │   │  Sensors &      │   │   Homeostasis    │ │
│  │  Joint DOF   │──►│  Actuators      │──►│  energy · temp   │ │
│  │  limits      │   │  noise · clamp  │   │  stress · integ  │ │
│  └──────────────┘   └─────────────────┘   └──────────────────┘ │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                   World / Simulator                       │  │
│  │  physics (numpy) · sim_loop · watchdog · rate-limiter    │  │
│  │  Scenario: péndulo invertido 1-DOF (seed determinista)   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                      Telemetry                           │  │
│  │  JSONL logs · loop profiler · trajectory novelty         │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

El cuerpo expone **observaciones sensoriales** (posición, velocidad, torques, señales homeostáticas) y recibe **acciones motoras**. Cualquier IA se conecta implementando tres métodos — sin tocar física ni sensores.

---

## Inicio rápido

```bash
# 1. Instalar (editable, con dependencias de desarrollo)
pip install -e ".[dev]"

# 2. Correr el experimento de validación
#    3 episodios · péndulo 1-DOF · DummyBrain (política aleatoria)
python experiments/validate_balance.py
```

Salida esperada:

```
Episode 0: steps=200, total_reward=-92.43,  mean_latency_ms=0.79
Episode 1: steps=200, total_reward=-128.43, mean_latency_ms=0.99
Episode 2: steps=200, total_reward=-48.34,  mean_latency_ms=0.90
Aggregate: total_steps=600, mean_total_reward=-89.74
Log written to: logs/validate_balance.jsonl
```

```bash
# 3. Correr los tests
python -m pytest tests/ -v
# → 13 passed in ~2.7s
```

---

## Estructura del proyecto

```
robotica/
├── body/                        # Cuerpo físico (sin IA)
│   ├── morphology/              # Joint, BodyConfig, Constraints
│   ├── sensors_actuators/       # Sensor (ruido), Actuator (clamping), Observation
│   └── homeostasis/             # VitalSigns, Regulator (energía, temperatura, estrés)
├── world/                       # Simulador
│   ├── physics.py               # Semi-implicit Euler (puro numpy)
│   ├── sim_loop.py              # Bucle principal + watchdog + rate limiter
│   ├── perturbations.py         # Impulsos periódicos o estocásticos
│   └── scenarios/
│       └── balance_1dof.py      # Péndulo invertido (escenario de validación)
├── brain_interface/             # Contrato de IA
│   ├── brain_adapter.py         # ABC: perceive · decide · learn_step
│   ├── dummy_brain.py           # Política aleatoria (baseline)
│   └── external_stub.py        # Punto de entrada para IA real ← empieza aquí
├── telemetry/                   # Logs y métricas
│   ├── episode_logger.py        # JSONL por paso: obs, action, reward, flags
│   ├── loop_profiler.py         # Latencia por fase (perceive/decide/step/learn/log)
│   └── trajectory_store.py     # Historial + novedad L2 (señal intrínseca)
├── experiments/
│   └── validate_balance.py      # Experimento mínimo ejecutable
├── tests/                       # 13 tests (pytest)
└── specs/                       # Arquitectura, interfaces, plan
```

---

## Conectar un LLM real

Subclasifica `ExternalBrainStub` e impleméntala en tres pasos:

```python
# brain_interface/my_llm_brain.py
from brain_interface.external_stub import ExternalBrainStub
from body.sensors_actuators.observation import Observation, Action
from typing import Any
import openai  # o anthropic, google.generativeai, llama_cpp, etc.

class LLMBrain(ExternalBrainStub):
    def __init__(self):
        self._last_obs: Observation | None = None
        self._client = openai.OpenAI()          # ← tu proveedor aquí

    def perceive(self, obs: Observation,
                 symbolic_context: dict[str, Any] | None = None) -> None:
        """El cuerpo entrega la observación. El LLM la recibirá en decide()."""
        self._last_obs = obs

    def decide(self) -> Action:
        """Preguntarle al LLM qué torque aplicar dado el estado actual."""
        obs = self._last_obs
        prompt = f"""
Eres el controlador de un péndulo invertido.
Estado actual:
  - ángulo θ = {obs.joint_positions[0]:.4f} rad  (0 = vertical)
  - velocidad ω = {obs.joint_velocities[0]:.4f} rad/s
  - energía = {obs.vital_signs.energy:.2f}
  - viabilidad = {obs.vital_signs.viability:.2f}

Responde SOLO con un número entre -5.0 y 5.0: el torque a aplicar.
"""
        response = self._client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )
        torque = float(response.choices[0].message.content.strip())
        return Action(joint_torques=[torque])

    def learn_step(self, obs, action, reward, next_obs, done) -> None:
        """Opcional: guardar transiciones para fine-tuning o memoria."""
        pass
```

Luego en `validate_balance.py`, cambia:

```python
# Antes:
brain = DummyBrain.from_body_config(body_config, rng=np.random.default_rng(42))

# Después:
from brain_interface.my_llm_brain import LLMBrain
brain = LLMBrain()
```

**No toques `body/` ni `world/`.** El contrato `BrainAdapter` aisla completamente la IA del cuerpo.

---

## Qué puede aprender/capturar un LLM

Cada paso le llega al LLM un vector de observación con:

| Campo | Descripción |
|---|---|
| `joint_positions` | Ángulo del péndulo (rad) |
| `joint_velocities` | Velocidad angular (rad/s) |
| `joint_torques` | Torque medido (con ruido gaussiano) |
| `contact_forces` | Proxy de fuerzas de contacto |
| `proprioception` | `sin_theta`, `cos_theta` |
| `vital_signs.energy` | Energía restante [0,1] |
| `vital_signs.viability` | Señal compuesta de salud [0,1] |
| `symbolic_context` | Dict abierto para contexto simbólico externo |

Y en cada `learn_step` recibe la tripleta `(obs, action, reward, next_obs, done)` — suficiente para construir memoria episódica, fine-tuning o análisis post-hoc.

---

## Opciones de deploy para conectar una IA

| Opción | Cuándo usarla | Coste |
|---|---|---|
| **Local** | Desarrollo, experimentación | Gratis |
| **[Railway](https://railway.app)** | API Python con estado, fácil CI/CD | ~$5/mes |
| **[Render](https://render.com)** | FastAPI wrapper del simulador | Gratis (tier) |
| **[Fly.io](https://fly.io)** | Contenedor Docker, latencia baja | ~$3/mes |
| **Vercel** | Solo si añades un frontend/API serverless | Gratis (tier) |

> Para exponer el simulador como API: envuelve `SimLoop.run_episode()` en un endpoint FastAPI (`POST /episode`). El cuerpo del request es `SimConfig` + el nombre del brain. Eso sí es desplegable en cualquiera de los servicios anteriores.

---

## Dependencias

| Paquete | Versión mínima | Uso |
|---|---|---|
| Python | 3.11+ | Type hints modernos, `match` |
| pydantic | 2.0+ | Modelos de datos tipados |
| numpy | 1.24+ | Física, RNG determinista |
| pytest | 7.0+ | Tests (dev) |
| pytest-cov | cualquiera | Cobertura (dev) |

---

## Fundamentos teóricos

Este proyecto implementa los principios de **50 Years of Artificial Intelligence** (LNAI 4850):

- **Embodiment** (Lungarella et al.): el cuerpo define DOF, límites articulares, fricción e inercia
- **Enacción** (Vernon & Furlong): ciclo síncrono con variables internas de viabilidad/homeostasis
- **Puente sub-simbólico/simbólico** (Nilsson, Steels): flujos sensoriales continuos + `symbolic_context` para anclar símbolos
- **Curiosidad y transferibilidad** (Schmidhuber): historial `(x_t, a_t, r_t)` y novedad L2 como señal intrínseca opcional

---

*Construido con Kiro · Python 3.11 · Pydantic v2 · NumPy*
