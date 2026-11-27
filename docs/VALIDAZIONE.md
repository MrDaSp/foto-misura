# Distix — Documento di Validazione Metodologica e Metrologica

**Data:** 10 novembre 2026  
**Oggetto:** Specifica tecnica dell'architettura Distix, evidenze dei test sintetici e su campione reale, limiti d'impiego e protocollo di validazione topografica indipendente.

---

## 1. Principi Fondamentali e Vincoli Operativi

Distix implementa un motore fotogrammetrico **offline, deterministico e privo di assunzioni silenziose**, progettato per il flusso di rilievo aereo multi-vista (a partire da almeno **2 fotografie**, senza limite massimo al numero di scatti caricabili) e senza procedure di calibrazione manuale sul campo per il pilota.

Regole architetturali applicate in tutto il codice:
1. **Divieto di sostituzione con valori presunti**: nessuna coordinata geografica, quota (`AbsoluteAltitude`), focale, campo visivo, stato `rtk_fix`, deviazione standard GNSS, angolo gimbal o timestamp mancante viene mai sostituito con `0.0`, `RelativeAltitude` o valori di default fittizi.
2. **Separazione tra geometria grezza e misura validata**: se manca un requisito metrologico o geometrico, il software dichiara esplicitamente **`NON VALIDATA`** e restituisce esito formale **`INDETERMINATO`**.
3. **Invalidazione automatica su modifica**: qualsiasi variazione dei clic sul canvas, delle foto attive, dei parametri di soglia/riferimento, del modello con/senza freccia (`sag`) o dell'import PPK invalida immediatamente eventuali risultati precedenti fino a un nuovo calcolo completo.

---

## 2. Architettura Implementata

### 2.1 Lettura Automatica Metadati DJI (`acquisition/metadata_reader.py`)
- Estrazione XMP (`drone-dji`, `tiff`, `xmp`, `exif`, `Camera`) ed EXIF/GPSInfo da immagini DJI (riferimento **Mavic 3 Enterprise / M3E** e **Matrice 4E / M4E**).
- Estrazione di latitudine/longitudine, `AbsoluteAltitude` e `AltitudeType` (senza mescolare `RelativeAltitude` in assenza di quota assoluta), `RtkFlag`, `RtkStdLat/Lon/Hgt`, `RtkDiffAge`, `SurveyingMode`, `FlightYaw/Pitch/RollDegree`, `GimbalYaw/Pitch/RollDegree`, dimensioni reali sensore `(width, height)`, `FocalLength`, `FocalLengthIn35mmFilm`, `DigitalZoomRatio`, `UTCAtExposure` / `CreateDate` (+ subsecondi).
- Rifiuto esplicito di fotogrammi privi di posizione 3D, con coordinate `(0.0, 0.0)` o con orientamento gimbal incompleto.

### 2.2 Calibrazione Ottica Automatica (`acquisition/calibration_manager.py`, `core/camera_model.py`)
La funzione `resolve_dji_calibration()` applica la seguente gerarchia deterministica:
1. Verifica `DigitalZoomRatio`: se diverso da `1.0` (`|ratio - 1.0| > 0.01`), la calibrazione è marcata non validata (`is_validated = False`).
2. **`DewarpFlag == 0` con `DewarpData` valido**: attiva il modello completo pinhole + distorsione Brown-Conrady (`fx, fy, cx, cy, k1, k2, p1, p2, k3`), gestendo sia l'offset rispetto al centro `(W/2, H/2)` sia l'eventuale convenzione in pixel assoluti. In `CameraModel`, la proiezione raggio-sensore (`pixel_to_ray`) inverte analiticamente la distorsione con metodo Newton-Raphson e Jacobiano esatto $2\times 2$.
3. **`DewarpFlag == 1`**: immagine già rettificata geometricamente in camera — applica il modello pinhole puro con coefficienti di distorsione nulli, **evitando doppie correzioni**.
4. **`DewarpData` presente con `DewarpFlag` assente**: caso ambiguo marcato `DJI_DEWARP_DATA_MISSING_FLAG` (`is_validated = False`).
5. **Assenza di `DewarpData`/`DewarpFlag`**: consulta profili certificati opzionali in `config/documented_calibrations.json` (`match_documented_profile`); se assenti, l'eventuale presenza della sola `CalibratedFocalLength` (`DJI_CALIBRATED_FOCAL_PARTIAL`) consente comunque l'uso della focale XMP calibrata per il calcolo 3D.

### 2.3 Compatibilità RTK e PPK Tracciabile (`acquisition/rtk_validator.py`, `acquisition/ppk_importer.py`)
- Lettura fedele dello stato `RtkFlag` (`50=FIX`, `34=FLOAT`, `16=SINGLE`, `0=NONE`) senza alcun `rtk_fix=True` forzato.
- Importazione PPK tracciabile (`apply_ppk_to_cameras`) da file **`.MRK`**, **RTKLIB `.pos`** e **`.csv`**, con:
  - Calcolo dell'impronta **`SHA-256`** del file importato;
  - Associazione rigorosa per nome file esatto o corrispondenza temporale deterministica entro tolleranza (`max_time_diff_s = 0.05 s`, con distinzione tra `UTCAtExposure` GPS-continuous e `CreateDate` UTC, e controllo opzionale sul numero di sequenza DJI);
  - Controllo compatibilità del datum altimetrico tra foto e PPK (es. blocco della validazione se si tenta di applicare quote `Orthometric` a pose etichettate `RtkAlt`/`Ellipsoidal` senza conversione geoidica);
  - Audit completo pre/post PPK con registrazione dello shift ENU applicato a ciascuna camera (`ppk_shift_enu_m`).

### 2.4 Interoperabilità Sistema Brasile (`descr.csv`)
- Supporto completo in import (`DatasetImporter.load_from_descr_csv`) ed export (`DatasetImporter.export_to_descr_csv`) per lo schema:
  `X, Y, Z, FrontX, FrontY, FrontZ, UpX, UpY, UpZ, VFOV, HFOV, FocalLength, Timestamp, AlignmentMode, Filename`.
- Controlli di finitudine numerica, positività ottica, ortogonalità dei vettori `Front`/`Up` (`|dot| <= 0.05`), aspect ratio vs immagini reali su disco e assenza di `rtk_fix=True` fittizi (se mancano colonne opzionali `RtkFlag`/`RtkStd*` e timestamp, il sistema non inventa `0.0` né stato `FIX`).

### 2.5 Triangolazione, Modello del Conduttore, Distanza su Poligoni e Bundle Adjustment
- **Triangolazione (`core/triangulation.py`)**: intersezione multi-vista ai minimi quadrati con controllo obbligatorio di **cheirality** (profondità positiva davanti a tutte le camere), angolo massimo di convergenza ($\ge 15^\circ$), numero di condizionamento, residuo 3D, errore di riproiezione 2D (`<= 10.0 px`) e stima della matrice di covarianza 3D anisotropa.
- **Conduttore 3D (`core/conductor_geometry.py`)**:
  - Inizializzazione tramite intersezione **SVD dei piani di vista**, completamente **indipendente dall'ordine di marcatura dei clic** e robusta anche quando foto diverse inquadrano porzioni differenti della campata.
  - Raffinamento non lineare sull'errore di riproiezione 2D della curva proiettata (compatibile con `DewarpFlag=0`).
  - Controllo di condizionamento sull'angolo diedro tra i piani di vista ($\ge 20^\circ$), cheirality e residui (metrici e in pixel su sensori 20+ MP).
  - Stima condizionale della curvatura / freccia parabolica (`PARABOLIC_SAG`) attivabile solo con $\ge 3$ punti per foto su $\ge 2$ foto, con stima di incertezza $\sigma_{\text{sag}}$ dalla covarianza dei minimi quadrati (fallback automatico a modello `LINEAR` in caso contrario).
- **Distanza Minima 3D (`core/distance_engine.py`)**: calcolo su `POINT`, `SEGMENT` e **`POLYGON`** (superficie piana dell'edificio), includendo le intersezioni 2D/3D del conduttore sopra l'area interna del poligono e non soltanto i lati perimetrali. Fornisce inoltre il versore di minima distanza $n_{CB}$.
- **Bundle Adjustment Vincolato (`core/bundle_adjustment.py`)**: raffina i soli orientamenti gimbal (`Yaw, Pitch, Roll`, entro $\pm 3^\circ$) mantenendo fissi i centri GNSS RTK/PPK e utilizzando la distorsione reale; stima l'incertezza angolare residua post-BA (`post_ba_attitude_std_deg`) dallo Jacobiano invece di assumere valori ottimistici in assenza di tie-point.

### 2.6 Bilancio d'Incertezza GUM su $D$, Gate di Validazione ed Esiti Formali (`core/uncertainty_engine.py`)
L'incertezza composta standard $u_c(D)$ sulla distanza netta $D$ lungo il versore $n_{CB}$ combina cinque contributi:
$$u_c = \sqrt{u_{\text{gnss}}^2 + u_{\text{attitude}}^2 + u_{\text{pixel}}^2 + u_{\text{triangulation}}^2 + u_{\text{conductor}}^2}, \qquad U_{95} = 2\,u_c$$
- **$u_{\text{gnss}}$**: usa le deviazioni standard reali (`std_lat/lon/hgt`) proiettate su planimetria/quota secondo $(n_{xy}, n_z)$ di $n_{CB}$; applica floor conservativi se il flag non è `FIX`.
- **$u_{\text{attitude}}$**: distingue esplicitamente l'incertezza residua **post-BA** ($\ge 0.05^\circ$) da quella **IMU/gimbal nominale senza BA** ($\pm 0.40^\circ$).
- **$u_{\text{pixel}}$**: usa la focale effettiva in pixel della camera (`GSD = d / f_pix`) con $\sigma_{\text{click}} = 1.5\text{ px}$.
- **$u_{\text{triangulation}}$**: proietta la covarianza 3D anisotropa dell'elemento edificio lungo $n_{CB}$.
- **$u_{\text{conductor}}$**: combina residuo di fitting sui piani di vista e componente verticale dell'incertezza sulla freccia ($n_z \cdot \sigma_{\text{sag}}$).

Tutte le misurazioni devono superare i controlli di validazione (`MIN_PHOTOS`, `OPTICAL_CALIBRATION` se applicabile, `GNSS_FIX`, `TRIANGULATION_GEOM`, `CONDUCTOR_GEOM`) per ottenere `VALIDATA`. In base alla soglia configurabile $S$ e al riferimento tecnico applicabile:
- **`SUPERIORE ALLA SOGLIA`**: misura `VALIDATA` e $D - U_{95} \ge S$.
- **`INFERIORE ALLA SOGLIA`**: misura `VALIDATA` e $D + U_{95} < S$.
- **`INDETERMINATO`**: intervallo $[D - U_{95}, D + U_{95}]$ sovrapposto a $S$, oppure misura **`NON VALIDATA`**.

---

## 3. Evidenze Sperimentali e Test Eseguiti

### 3.1 Verifica su Campione Reale `DJI_202611091340_001` (Matrice 4E)
- Caricate `6` immagini JPG reali (`5280x3956 px`, `fx = 3725.15 px`).
- Rilevamento reale di **`RtkFlag = 16`** (`SINGLE / GPS Autonomo`), `rtk_fix = False` e assenza dei tag `DewarpData` / `DewarpFlag` (`DJI_CALIBRATED_FOCAL_PARTIAL`).
- Importazione tracciabile del file reale `DJI_20261109134325_0002_D.MRK`: `6/6` scatti abbinati con scarto temporale $\le 10^{-4}\text{ s}$, `SHA-256` registrato e `fix_count = 0` confermato (nessuna promozione fittizia a `FIX`).
- **Esito atteso e verificato**: qualsiasi elaborazione su questo set grezzo viene marcata **`NON VALIDATA`** / **`INDETERMINATO`** (manca RTK/PPK FIX).

### 3.2 Verifica Modello Ottico, `descr.csv` e Reportistica
- **Brown-Conrady (`DewarpFlag=0` vs `1`)**: round-trip `pixel -> ray -> world -> project_point` inferiore a $10^{-5}\text{ px}$ su centro e bordi sensore ($5280\times 3956$); separazione netta (> 10 px agli angoli) rispetto al caso rettificato `DewarpFlag=1`.
- **Import `descr.csv` reale (193 righe)**: caricato con `rtk_fix = False`, rifiuto automatico di righe con `Front/Up` non ortogonali e round-trip export/reload coerente (con rifiuto esplicito di export in assenza di timestamp reali).
- **Reportistica PDF / Excel / JSON**: assenza verificata di campi fittizi (`CASSIOPEA`, `M4E` hardcoded, `RTK_FIX=True` forzato) e presenza completa di budget GUM, controlli di validazione e audit SHA-256 PPK.

### 3.3 Simulazione Monte Carlo (50 Rilievi Sintetici con Fotografie DJI)
Configurazione simulata (`tests/test_geometry_and_uncertainty.py::test_08_monte_carlo_5_photo_validation`):
- **Camere**: 5 viste convergenti (`5280x3956 px`, $f_x = 3715\text{ px}$), `DewarpFlag = 0` con distorsione Brown-Conrady attiva (`k1=-0.08, k2=0.05, ...`).
- **Disturbi iniettati ad ogni prova**: rumore posizione camera RTK FIX ($\sigma_{xy} = 1.5\text{ cm}, \sigma_z = 2.5\text{ cm}$), errore assetto gimbal IMU ($\sigma = 0.25^\circ$ per asse), errore manuale operatore su tutti i clic ($\sigma_{\text{click}} = 1.2\text{ px}$), compensati tramite Bundle Adjustment vincolato su 4 tie-point statici.
- **Target**: campata curva reale con freccia `sag = 0.45 m` sopra spigolo edificio.

Risultati misurati su 50 rilievi indipendenti:
- **RMSE distanza netta**: **`0.76 cm`**
- **Errore 95° percentile (`P95`)**: **`1.41 cm`**
- **Incertezza estesa `U95` stimata dal modello**: media **`12.70 cm`**, massima **`13.86 cm`**
- **Tasso di copertura / conservatività**: in tutti i 50 rilievi sintetici l'errore reale è risultato ampiamente contenuto entro la $U_{95}$ stimata, a sua volta entro i `30 cm`.

---

## 4. Stato dell'Obiettivo "Entro 30 cm" e Limiti d'Impiego

> **DICHIARAZIONE DI STATO VALIDAZIONE:**  
> I risultati numerici finora raccolti dimostrano la correttezza geometrica, l'assenza di bias sistematici da doppia distorsione e la conservatività di `U95` in **ambiente sintetico controllato** (con RTK FIX simulato, calibrazione completa `DewarpFlag=0`, viste ben convergenti e 4 tie-point per BA).  
> **L'obiettivo operativo di incertezza entro `30 cm` in condizioni di rilievo reale NON può ancora essere dichiarato raggiunto in esercizio**, poiché mancano prove sperimentali su voli reali confrontate con misurazioni topografiche indipendenti.

### 4.1 Condizioni Operative Limite per l'Affidabilità del Modello
1. **Numero e geometria delle viste**: almeno **2 fotografie** attive; angolo di convergenza su elemento edificio $\ge 15^\circ$; angolo diedro tra piani di vista sul conduttore $\ge 20^\circ$.
2. **Posizionamento GNSS**: soluzione **RTK FIX** (`RtkFlag = 50`) oppure **PPK FIX** verificata da log `.MRK` / `.pos` / `.csv` con `StdLat/Lon/Hgt` registrate e coerenza di datum altimetrico.
3. **Calibrazione ottica**: `DewarpData` + `DewarpFlag` (`0` o `1`), focale XMP calibrata o profilo di laboratorio certificato in `config/documented_calibrations.json`; nessun zoom digitale attivo.
4. **Bundle Adjustment consigliato**: per distanze camera-oggetto superiori a 15–20 m o in presenza di drift IMU del gimbal non trascurabile, la marcatura di almeno 3–4 tie-point statici sull'edificio riduce significativamente `u_attitude`.

### 4.2 Fattori di Incertezza Reali Non Ancora Verificati in Campo
- Deformazione dinamica o oscillazione del conduttore (vento/carico termico) tra scatti acquisiti in istanti successivi (fino a decine di secondi di volo).
- Precisione effettiva di sincronizzazione otturatore-evento GNSS e compensazione braccio di leva antenna-camera (`lever arm`) sui diversi firmware M3E / M4E.
- Qualità effettiva del puntamento manuale su conduttori sottili in condizioni di basso contrasto, controluce o vibrazione.
- Eventuale deriva sistematica tra quota ellissoidica GNSS/PPK e modelli geoidici locali se mischiate sorgenti eterogenee.

---

## 5. Piano di Validazione Topografica Indipendente (Prossima Fase Campo)

Prima di certificare operativamente la soglia dei `30 cm`, eseguire la seguente campagna sperimentale:
1. **Acquisizione su 10–15 scenari reali** (facciate, terrazze, spigoli e camini a distanze 10–35 m) con DJI M3E / M4E in configurazione **RTK FIX** e **PPK** (`Obs/Nav/MRK`).
2. **Riferimento topografico indipendente**: rilievo contemporaneo del conduttore (almeno 5 punti lungo la campata) e degli elementi dell'edificio mediante **Stazione Totale reflectorless** o **Laser Scanner TLS** (incertezza di riferimento $\le 1\text{ cm}$), registrato sullo stesso frame o tramite almeno 4 punti di controllo indipendenti.
3. **Analisi statistica richiesta**:
   - Confronto tra distanza netta da Distix ($D_{\text{foto}}$) e distanza di riferimento topografica ($D_{\text{ref}}$);
   - Calcolo di bias medio, RMSE, errore massimo ed errore $95^\circ$ percentile;
   - Verifica che almeno il **95% delle prove reali** soddisfi $|D_{\text{foto}} - D_{\text{ref}}| \le U_{95,\text{foto}}$ e che $U_{95,\text{foto}} \le 0.30\text{ m}$ nelle condizioni operative definite nel manuale di volo.
