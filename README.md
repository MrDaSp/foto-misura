# DISTIX
### Software Desktop Deterministico per la Misurazione 3D Cavo-Edificio da Fotografie Georeferenziate

Sviluppato per misurare in modalità **offline** la distanza minima 3D tra conduttori elettrici aerei ed elementi di edifici (spigoli, tetti, pareti, terrazze, camini) senza ricostruzione fotogrammetrica densa e senza algoritmi AI/Computer Vision automatici.

---

## Principi e Vincoli Operativi

1. **Almeno 2 fotografie per misurazione** (nessun limite massimo al numero di foto caricabili; nessuna calibrazione manuale richiesta al pilota).
2. **Solo dati reali, estratti o calibrati in modo documentato**: nessuna sostituzione con `0.0`, nessun `rtk_fix=True` forzato, nessuna focale/FOV predefinita assunta come dato reale, nessun campo fittizio nei report.
3. **Calibrazione ottica DJI automatica (`DewarpData` / `DewarpFlag`)**:
   - `DewarpFlag=0`: applica e inverte la distorsione Brown-Conrady (`fx, fy, cx, cy, k1, k2, p1, p2, k3`).
   - `DewarpFlag=1`: immagine già rettificata in camera (nessuna doppia distorsione).
   - Profili esterni opzionali in `config/documented_calibrations.json`.
4. **Compatibilità RTK e PPK tracciabile**:
   - Lettura reale di `RtkFlag` (`50=FIX`, `34=FLOAT`, `16=SINGLE`, `0=NONE`) e `RtkStdLat/Lon/Hgt`.
   - Importazione tracciabile da `.MRK`, RTKLIB `.pos` o `.csv` con verifica SHA-256, tolleranza temporale, controllo datum altimetrico e audit pre/post PPK.
5. **Interoperabilità Sistema Brasile (`descr.csv`)**: importazione ed esportazione complete di `X, Y, Z, FrontX..Z, UpX..Z, VFOV, HFOV, FocalLength, Timestamp, AlignmentMode, Filename`.
6. **Validazione ed Esiti Formali**:
   - Stato validità esplicito (`VALIDATA` / `NON VALIDATA`).
   - Tre esiti rispetto alla soglia configurabile `S` e al relativo riferimento tecnico:
     - `SUPERIORE ALLA SOGLIA` (`D - U95 >= S` e misura validata)
     - `INFERIORE ALLA SOGLIA` (`D + U95 < S` e misura validata)
     - `INDETERMINATO` (intervallo sovrapposto alla soglia oppure controlli di validità falliti)
   - L'obiettivo progettuale di incertezza `U95 <= 0.30 m` **non** viene dichiarato raggiunto in campo finché non supportato da validazione sperimentale topografica indipendente (vedi [docs/VALIDAZIONE.md](docs/VALIDAZIONE.md)).

---

## Avvio e Test

```bash
# Avvio interfaccia grafica desktop PyQt6
python main.py

# Esecuzione suite completa di test (unittest / pytest)
python main.py --test
python -m pytest -v
```

Su Windows è inoltre disponibile `Avvia Tool.bat` per l'avvio automatico in ambiente virtuale locale.

---

## Struttura del Workflow Operativo

1. **Caricamento Rilievo**: seleziona le fotografie DJI originali (`.JPG`) o un file `descr.csv`. Se necessario, importa il file di traiettoria/eventi `PPK` (`.pos` / `.MRK` / `.csv`).
2. **Marcatura Multi-Vista (Offline)**:
   - **Cavo**: clicca `>= 2` punti lungo il conduttore (`>= 3` punti se visibile freccia parabolica) su almeno 2 foto attive.
   - **Edificio**: scegli `Punto Singolo`, `Spigolo/Segmento (2 pt)` o `Superficie Piana (3+ pt)` seguendo le guide epipolari gialle.
   - **Tie-Point (`TP_1`..`TP_8`)**: opzionale su punti statici dell'edificio per attivare il Bundle Adjustment vincolato sugli orientamenti gimbal.
3. **Calcolo & Report**: verifica l'incertezza estesa direzionale `U95 (k=2)` sulla distanza `D`, i controlli di validità metrologica, la scena 3D ed esporta in **PDF**, **Excel (.xlsx)**, **JSON** o **descr.csv**.
