# 🧭 From Curiosity to Discovery: A Reinforcement Learning Approach to Treasure Hunting

---

## 🏆 Project Overview

**From Curiosity to Discovery** is an interactive AI project that demonstrates how a reinforcement learning (RL) agent learns to survive and succeed in a **Treasure Hunt environment** filled with static and dynamic traps, lifelines, and hidden treasures.  

Built using **Gymnasium** and **Pygame**, this simulation bridges **game design** and **artificial intelligence** — showing how agents can adapt in uncertain and partially observable worlds.

---

## 🎮 Environment Description

### Browser dashboard

From the repository root, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn index:app --port 8127
```

Open <http://127.0.0.1:8127>. Choose a difficulty and controller, then **Start new round**.
Use WASD, arrows or touch controls for manual play. For a demo, choose **Pathfinding guide**,
then **Play** or **Single step**. Saved rounds support resume, slow-motion replay, seeking,
and per-step CSV export (actions 0/1/2/3 mean up/down/left/right).
Rounds are saved in this browser (IndexedDB); the server keeps no round state or database.
Use **Back up all rounds** / **Restore backup** to keep or move them, or **Delete** rounds you
no longer need. Clearing site data removes local rounds, and records are not shared between
devices. Training history reads the episode summaries in `analysis/logs/`.

**Vercel:** Import this repository with its root as the project directory and deploy using
the FastAPI preset. No database or environment variables are required. `pyproject.toml`
defines Python 3.12, the web dependencies, and `index:app`; `.vercelignore` excludes the
desktop-only requirements. A newly started round is sent to `/api/rounds/step` only when a
move is made, and the resulting state is returned to the browser for local storage.

**Trained agent:** The pathfinding guide works without model weights. To enable DQN for a
level, export a project checkpoint in your local PyTorch training environment, for example:

```bash
python -m dashboard.export_model easy analysis/models/dqn_model_easy_best.pth
```

Include the resulting `analysis/models/dqn_easy.npz` in the deployment. The dashboard uses
the same normalized inputs as training and runs inference with NumPy, without shipping PyTorch.
Historical training CSVs contain episode totals; move-by-move replays are available for
rounds captured by the dashboard.

### Game rules

The environment is a **2D grid world** where the agent explores to collect treasures while avoiding traps and managing lifelines.

| Element | Description | Reward / Penalty |
|----------|--------------|------------------|
| 🧱 **Wall** | Blocks movement | –2 |
| 🟫 **Road** | Safe path (pitch brown) | –1 per move |
| 💎 **Treasure (♢)** | Increases score | +30 |
| 🎁 **Final Treasure (♢)** | Increases score | +70 |
| ☠️ **Static Trap (⊗)** | Old hidden traps, 50% chance of life loss | –6 |
| ⚡ **Dynamic Trap (Hunters)** | Appears randomly; always decreases life | –12 |
| ❤️ **Lifeline (♡)** | Restores 1 life | +5 |
| 🧍 **Agent** | Learns via RL | — |

- **Visibility:** limited to 4 cells; walls block view.  
- **Dynamic traps** appear every few steps to simulate unpredictable danger.  
- The agent starts with **3 lifelines** and can gain up to **5**.  

---

## 🧠 Algorithms Implemented

| Algorithm | Type | Description |
|------------|------|--------------|
| **DQ-N** | - | Learns from expected future rewards (exploitative) |

Algorithms are trained and evaluated under the same environment for performance comparison.

---

## ⚙️ Project Structure

```text
TreasureHuntRL/
│
├── env/                               # Environment module
│   ├── treasure_env.py                # Main Gymnasium + Pygame environment
│   │
│   ├── map_layouts/
│   │   ├── map_easy.json
│   │   ├── map_medium.json
│   │   └── map_hard.json
│   │
│   ├── assets/
│   │   ├── wall.png
│   │   ├── road.png
│   │   ├── treasure.png
│   │   ├── trap_static.png
│   │   ├── trap_dynamic.png
│   │   ├── heart.png
│   │   └── agent.png
│   │
│   └── __init__.py
│
├── agents/
│   ├── dqn_agent.py                   # DQN implementation
│   ├── base_agent.py                  # Shared utilities
│   └── __init__.py
│
├── training/
│   ├── train_dqn.py                   # Train DQN agent
│   └── hyperparams.json               # Training parameters
│
├── analysis/
│   ├── evaluation.py                  # Performance evaluation
│   │
│   ├── logs/
│   │   ├── dqn_training_easy.csv
│   │   ├── dqn_training_medium.csv
│   │   └── dqn_training_hard.csv
│   │
│   └── plots/
│       ├── rewards_vs_episodes.png
│       ├── steps_vs_episodes.png
│       └── traps_vs_treasures.png
│
├── manual_run.py                      # Manual gameplay
├── test_env_run.py                    # Environment testing
├── test_dqn.py                        # Test trained agent
│
├── requirements.txt
├── README.md
└── .gitignore
---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/Ananyo-Sen-B2530066/TreasureHunt-RL.git
cd TreasureHuntRL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Run environment manually

```bash
python manual_run.py
```

### Test environment

```bash
python test_env_run.py
```

### Train DQN agent

```bash
python training/train_dqn.py
```

### Test trained DQN agent

```bash
python test_dqn.py
```

---

## 📊 Evaluation and Results

The project records various metrics during training:

- Episode rewards
- Number of steps taken
- Lifeline usage
- Treasure collection statistics
- Trap encounters
- Agent performance trends

Generated plots include:

- Reward vs Episodes
- Steps vs Episodes
- Trap vs Treasure analysis
- Training performance comparison

Results are saved under:

```text
analysis/
│
├── logs/
└── plots/
```

---

## 🔬 Future Improvements

Possible future enhancements:

- Add multiple RL algorithms for comparison
- Introduce larger and procedurally generated maps
- Add multi-agent collaboration
- Implement advanced Deep RL approaches
- Add richer visual effects and environment dynamics

---

## 👨‍💻 Author

**Ananyo Sen**

B.Tech CSE (AI & ML)

---

## ⭐ Acknowledgements

Libraries and tools used:

- Gymnasium
- Pygame
- NumPy
- Matplotlib
- Python Reinforcement Learning ecosystem

---

If you find this project useful, consider giving the repository a ⭐
