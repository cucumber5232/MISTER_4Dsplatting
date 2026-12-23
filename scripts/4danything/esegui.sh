#!/usr/bin/env bash
# Esegue 4DAnything su tutte le clip scritte da "mister4d prior export".
#   esegui.sh <cartella dati>      es. /mnt/c/.../data/take01
# Salta le clip gia' fatte. Con due schede ne lavora due alla volta.
set -uo pipefail

DATA="$(cd "${1:?manca la cartella dei dati}" && pwd)"
DIR="${A4D_DIR:-$HOME/4DAnything}"
CLIPS="$DATA/prior/clips"
[ -d "$CLIPS" ] || { echo "ERRORE: non c'e' $CLIPS (prima: mister4d prior export)"; exit 1; }
[ -f "$DIR/checkpoints/4danything/decoder.pt" ] || { echo "ERRORE: 4DAnything non e' installato (prima: installa.sh)"; exit 1; }
cd "$DIR"
GPUS="$(nvidia-smi -L | wc -l)"

lavora() {  # $1 = scheda: fa le clip 1 ogni GPUS
  local n=0 esito=0
  for clip in "$CLIPS"/*/; do
    clip="${clip%/}"
    if [ $((n % GPUS)) -eq "$1" ] && [ ! -f "$clip/recon/meta.json" ]; then
      echo "[4danything] scheda $1: $(basename "$clip") ..."
      if ! CUDA_VISIBLE_DEVICES="$1" .venv/bin/python inference/infer.py --out "$clip" > "$clip/registro.txt" 2>&1; then
        echo "[4danything] ERRORE nella clip $(basename "$clip"), dettagli in $clip/registro.txt:"
        tail -n 5 "$clip/registro.txt"
        esito=1
      fi
    fi
    n=$((n + 1))
  done
  return $esito
}

pids=()
for ((g = 0; g < GPUS; g++)); do lavora "$g" & pids+=($!); done
esito=0
for p in "${pids[@]}"; do wait "$p" || esito=1; done
fatte="$(ls "$CLIPS"/*/recon/meta.json 2>/dev/null | wc -l)"
echo "[4danything] clip fatte: $fatte di $(ls -d "$CLIPS"/*/ | wc -l)"
exit $esito
