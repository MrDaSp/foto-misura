# DRONE CLEARANCE ANALYZER
### Software Desktop di Misurazione 3D Cavo-Edificio da Fotografie Georeferenziate (Senza Modello 3D Denso)

Sviluppato per verificare le distanze minime di sicurezza tra linee elettriche aeree (MT 15 kV) ed edifici civili (tetti, spigoli, terrazze, balconi, camini) conformemente alle prescrizioni tecniche di E-Distribuzione.

---

## 🚀 Come Avviare il Software

```bash
# Avvio interfaccia grafica desktop PyQt6
python main.py

# Esecuzione automatica dei test di validazione geometrica e metrologica
python main.py --test
```

---

## 📸 Protocollo di Acquisizione in Campo: Quante e Quali Foto Servono

Per misurare con accuratezza garantita ($\le 30\text{ cm}$) senza fare modelli 3D densi, servono **4 o 5 fotografie** scattate con **DJI Mavic 3 Enterprise RTK** con focale originale fissa (1x, **senza zoom digitale**) e otturatore meccanico:

### 1. FOTO 1 — Nadirale (Gimbal −90°)
* **Posizione**: Il drone vola sopra l'area di interferenza (quota circa 10–15 metri sopra il cavo).
* **Inquadratura**: Mostra sia il conduttore che la porzione di edificio più vicina.
* **Scopo**: Fissa con precisione assoluta le coordinate planimetriche $(X, Y)$ e permette all'operatore di individuare il tratto critico.

### 2. FOTO 2 — Orizzontale a Quota Tetto (Gimbal 0°)
* **Posizione**: Drone posizionato a distanza di sicurezza (15–25 metri), alla stessa quota del colmo o dello spigolo dell'edificio.
* **Inquadratura**: Guarda verso l'edificio con il gimbal orizzontale a $0^\circ$.
* **Scopo**: Vincolo altimetrico ($Z$) netto dell'ostacolo civile.

### 3. FOTO 3 — Orizzontale a Quota Conduttore (Gimbal 0°)
* **Posizione**: Drone posizionato a distanza di sicurezza, alla stessa quota del cavo elettrico.
* **Inquadratura**: Guarda verso il conduttore con il gimbal a $0^\circ$.
* **Scopo**: Vincolo altimetrico ($Z$) netto del conduttore.

### 4. FOTO 4 & 5 — Due Foto Oblique Convergenti (Gimbal −25° a −45°)
* **Posizione**: Scattate lateralmente rispetto alla congiungente cavo-edificio, con un angolo di convergenza di almeno **$20^\circ - 40^\circ$**.
* **Inquadratura**: Inquadrano contemporaneamente sia il conduttore che lo spigolo/tetto dell'edificio.
* **Scopo FONDAMENTALE**: Creano la parallasse stereoscopica che "chiude" i raggi nello spazio 3D ed elimina le ambiguità di profondità.

---

## 🛠️ Come Utilizzare il Tool in 5 Semplici Passaggi

1. **Carica il Rilievo**: Premi `Carica Rilievo` e seleziona la cartella con le 4–5 foto JPG del Mavic 3E (oppure il file `descr.csv`).
2. **Traccia il Conduttore**: Attiva la modalità arancione `Conduttore` e clicca 2 o più punti lungo il cavo su almeno 2 foto (es. sulla foto nadirale e su una foto obliqua).
3. **Marca l'Edificio**: Attiva la modalità azzurra `Edificio` e clicca sullo spigolo/punto più vicino del tetto su almeno 2 foto.
4. **Calcola Franco 3D**: Premi il pulsante verde `CALCOLA FRANCO 3D`. Il software in pochi millisecondi:
   - Triangola lo spigolo dell'edificio;
   - Ricostruisce la retta/curva spaziale del conduttore;
   - Calcola la distanza minima 3D esatta detraendo il raggio del cavo;
   - Calcola l'incertezza metrologica $U_{95}$ ($k=2$);
   - Emette il verdetto normativo (`CONFORME`, `NON CONFORME` o `INDETERMINATO`).
5. **Esporta Report**: Premi `Esporta Report PDF` per generare il documento ufficiale pronto per E-Distribuzione.
