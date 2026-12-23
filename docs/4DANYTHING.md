# Il prior di 4DAnything

Branch `4danything-prior`. Tutto è facoltativo: senza `--prior` il training è
quello di `main`.

## A che cosa serve

Con poche camere tutte davanti, niente dice com'è fatta la persona da dietro e
di lato. Il training è libero di metterci qualsiasi cosa, e infatti da lì si
vedono macchie e doppioni.

[4DAnything](https://github.com/nathalie000/4DAnything) (Carnegie Mellon,
dicembre 2026) ricostruisce un soggetto **completo** in movimento dal video di
**una sola** camera, in un passaggio. Il lato nascosto però non è misurato: è
un'ipotesi plausibile. Qui quindi fa solo da suggeritore. Dove una camera vera
vede la persona comandano le riprese, dove non vede nessuno pesa il prior.

Conseguenza da tenere presente: la schiena ricavata così è **verosimile, non
documentale**. Se una camera riprende quel lato, va usata quella.

## Come funziona

1. `mister4d prior export` sceglie la camera che vede meglio la persona intera,
   raddrizza l'immagine se la camera è montata di lato, e scrive una clip per
   ogni spezzone di training. La profondità è quella del visual hull, già in
   metri: così non serve VGGT-Omega, che ha una licenza non commerciale.
2. 4DAnything lavora sulle clip, dentro Linux (WSL2).
3. `mister4d prior import` porta il risultato nel sistema del rig. Scala,
   posizione e orientamento vengono corretti sulle sagome di tutte le camere
   di training. I frame che non combaciano (IoU sotto 0,6) vengono scartati.
   Poi disegna la persona da punti di vista ad almeno 25° da ogni camera, con
   una mappa che dice quanto fidarsi di ogni pixel: 15% dove una camera vera
   già vede quella superficie, 100% dove non la vede nessuna.
4. `mister4d train --prior` parte dalla superficie completa e usa quelle
   immagini come camere deboli. Il loro peso cala durante il training.

La camera di verifica non entra in nessun passo. Se il prior è stato fatto
anche con una camera che ora è di verifica, il training si ferma.

## Altre correzioni di questo branch

Trovate studiando `ripresa01`. Valgono anche senza 4DAnything.

- **Gambe mancanti.** `init` chiede che un punto sia visto da tutte le camere
  meno una. Con ALTA, DX, SX e TERRA sono 3, ma le gambe le vedono solo ALTA e
  TERRA. Al fotogramma 200 i punti di partenza coprivano il 50% della sagoma
  di TERRA. Con `--min-views 2` si arriva al 99,9%. Ora `init` avvisa quando succede.
- **Gambe a cuneo.** Con `--min-views 2` le gambe ci sono, ma le camere che le
  vedono sono allineate e la profondità resta incerta: veniva fuori una gonna
  lunga più di due metri. `--body-radius 0.3` tiene, dove la profondità è
  incerta, solo quello che sta vicino all'asse del corpo. Serve anche a
  4DAnything: con la profondità sbagliata ricostruiva la persona inclinata, e
  l'errore prima dell'allineamento era di 10–11 cm invece di 2,5–3,4.
- **Camere davanti e dietro.** Con `ripresa02` (front, phone e insta vedono le
  gambe, ma da davanti e da dietro) i 25° di `--body-radius` non bastavano: le
  tre camere risultavano abbastanza diverse e di profilo restava una sporgenza
  di 40 cm. `--sure-angle 70` alza la soglia. Ora il limite vale lungo la
  direzione in cui guardano le camere, di lato ci pensano già le sagome:
  `--body-radius 0.22 --sure-angle 70`, sia in `init` sia in `prior export`.
- **Maschere.** Il confronto con il set vuoto prendeva anche la porta e
  l'operatore. `masks --sam2` segue solo la persona. La trova da solo: è
  l'unica cosa cambiata nello stesso punto dello spazio per tutte le camere.
  I punti di partenza vanno dai capelli ai piedi: con i soli punti sul busto
  SAM 2 lasciava fuori i pantaloni. Le camere montate di lato (TERRA) vengono
  raddrizzate prima, altrimenti si perdevano i capelli.
- **Camere di risoluzione diversa** (una HD tra le 4K): `prepare` le porta
  alla stessa misura.
- **Colori.** Le camere di `ripresa01` rendono colori molto diversi. Lo script
  attiva `learn_camera_colors`.

## Uso

Serve WSL2 con Ubuntu 22.04 o successivo, una scheda NVIDIA con almeno 24 GB e
spazio su disco per l'ambiente e i pesi.

Una volta sola, dentro WSL:

```bash
bash scripts/4danything/installa.sh
```

I pesi di SAM 3D Objects sono ad accesso controllato: va accettata la licenza
su [Hugging Face](https://huggingface.co/facebook/sam-3d-objects) con il
proprio account. Lo script si ferma e lo spiega.

Una ripresa, da Windows. Prima una prova su 120 fotogrammi, poi tutta:

```bat
scripts\4danything\ripresa.bat C:\...\sessions\ripresa01 cam_BACK 1 120
```

```bat
scripts\4danything\ripresa.bat C:\...\sessions\ripresa01 cam_BACK 2 120
```

La fase 1 fa anche il training senza prior, che è il termine di paragone. Tra
le due fasi vanno guardati `data\masks_preview.jpg` e, dopo l'importazione,
`data\prior\prior_preview.jpg`. I risultati stanno in
`<sessione>\4danything\`: niente di quello che c'era prima viene toccato.

Gli stessi passi a mano:

```bash
mister4d masks data/take01 --sam2
```

```bash
mister4d init data/take01 --exclude cam_BACK --min-views 2 --body-radius 0.3
```

```bash
mister4d prior export data/take01 --exclude cam_BACK
```

```bash
bash scripts/4danything/esegui.sh data/take01
```

```bash
mister4d prior import data/take01
```

```bash
mister4d train data/take01 --out runs/prior --prior --holdout cam_BACK --set learn_camera_colors=true
```

Per il risultato finale si rifà tutto senza `--exclude` e `--holdout`: la
schiena vera ripresa da BACK vale più di quella immaginata.

## Che cosa è verificato e che cosa no

4DAnything è stato eseguito su `ripresa01` (120 fotogrammi, partendo da TERRA,
due RTX 6000 Ada): circa 7 minuti per due clip da 32 fotogrammi. Dopo
l'allineamento la persona combacia con le sagome delle 4 camere di training
entro 1,6 cm, IoU media 0,84–0,87. I capelli visti da dietro vengono biondi:
quel lato è inventato.

Risultato visto da `cam_BACK`, che non è mai entrata nel training (4 camere,
120 fotogrammi, valori nel riquadro della persona):

| | Senza prior | Con prior |
|---|---|---|
| PSNR persona | 9,8 dB | 14,2 dB |
| IoU della sagoma | 0,58 | 0,90 |
| sfarfallio | 9,2 | 6,8 |
| camere di training, PSNR persona | 35,1 dB | 35,2 dB |

Attenzione: il training senza prior è partito prima di `--body-radius`, quindi
una parte del miglioramento (la gonna intorno alle gambe che sparisce) viene da
lì e non da 4DAnything. Per separare i due effetti va rifatto il training senza
prior. I 14,2 dB pagano soprattutto i capelli biondi e i colori della schiena.

Prima della prova vera il percorso è stato misurato con un **sostituto** di
4DAnything (`tests/fake4danything.py`), che scrive gli stessi file partendo
dalla superficie vera della persona sintetica, con scala sbagliata del 7%,
12 cm di errore in profondità e 8 mm di rumore.

Prova su CPU: disposizione simile a `ripresa01` (4 camere davanti in 74°),
192×144, 8 frame, 900 passi. Due camere mai usate nel training. Valori nel
riquadro del soggetto.

| Camera | Senza prior: PSNR / IoU | Con prior: PSNR / IoU |
|---|---|---|
| dietro (169°) | 18,0 dB / 0,96 | 24,2 dB / 0,97 |
| di lato (100°) | 11,3 dB / 0,58 | 16,0 dB / 0,85 |
| media delle 4 di training | 32,1 dB / 0,99 | 32,5 dB / 0,99 |

Il sostituto conosce la schiena vera, 4DAnything la inventa: **questi numeri
sono un limite superiore**, non una previsione. Il numero che conta è quello di
`cam_BACK` su `ripresa01`, nella tabella sopra.

Verificati sulle riprese vere (`ripresa01`, 120 fotogrammi): la calibrazione,
le maschere di SAM 2, buone in tutte e 5 le camere, `installa.sh`,
`esegui.sh` e `ripresa.bat` nelle due fasi, fino a video e player.

## Limiti

- Un soggetto per volta. Il prior riguarda la persona, non il set. Con
  `--full-scene` funziona, ma il set non migliora.
- Ogni clip ha la sua ricostruzione: la schiena può cambiare un po' tra uno
  spezzone e l'altro.
- `decoder.pt` è un file pickle: 4DAnything lo apre senza protezioni. Lo script
  del progetto ne controlla l'impronta SHA-256, che garantisce che sia quello
  pubblicato dagli autori. Resta il fatto che ci si fida di loro.
