# NAML — Riproduzione del metodo Deep BSDE

Progetto di riproduzione del paper di Han, Jentzen ed E, *"Solving High-Dimensional Partial Differential Equations Using Deep Learning"* (PNAS 2018), incluso nel repository come [`paper.pdf`](paper.pdf).

L'obiettivo è implementare da zero il metodo deep BSDE e riprodurre i risultati del paper:

- equazione HJB in dimensione 100 (Fig. 2)
- equazione di Allen–Cahn (Fig. 3)
- Black–Scholes non lineare con rischio di default (Fig. 1)
- studio sul numero di layer nascosti (Tabella 1)

## Stato attuale

Il progetto è nella fase iniziale (basi di calcolo stocastico). Per ora c'è:

- `examples/brownian_motion.py`: simula M = 1000 traiettorie di un moto browniano su [0, 1] con N = 100 passi (incrementi ΔW ~ N(0, Δt)), stampa media e varianza di W_T (attese ≈ 0 e ≈ 1) e disegna le prime 5 traiettorie.

Il piano di lavoro completo, con i valori di riferimento da raggiungere a ogni passo, è in [`PLAN.md`](PLAN.md).

## Struttura

```
.
├── paper.pdf                  # paper originale
├── PLAN.md                    # piano di lavoro e target numerici
├── requirements.txt           # dipendenze Python
└── examples/
    └── brownian_motion.py     # simulazione del moto browniano
```

## Installazione ed esecuzione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python examples/brownian_motion.py
```

## Riferimenti

- J. Han, A. Jentzen, W. E, *Solving high-dimensional partial differential equations using deep learning*, PNAS 115(34), 2018.
- Codice originale degli autori: <https://github.com/frankhan91/DeepBSDE>
