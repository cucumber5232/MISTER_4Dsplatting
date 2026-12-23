#!/usr/bin/env bash
# Prepara 4DAnything dentro Linux (WSL2 su Windows, Ubuntu 22.04 o successivo), in ~/4DAnything.
# Si puo' rilanciare: riparte da dove era arrivato. Non tocca l'ambiente di MISTER 4D.
set -euo pipefail

COMMIT=991f843e801118d13b226ad2b7a6b761d79027e9   # la versione studiata per questa integrazione
DIR="${A4D_DIR:-$HOME/4DAnything}"

command -v nvidia-smi >/dev/null || { echo "ERRORE: la scheda NVIDIA non e' visibile da qui. Aggiorna i driver NVIDIA su Windows e riavvia WSL (wsl --shutdown)."; exit 1; }
if ! command -v git >/dev/null || ! command -v g++ >/dev/null || ! command -v curl >/dev/null; then
  sudo apt-get update && sudo apt-get install -y git build-essential curl libgl1 libglib2.0-0
fi
if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d "$DIR/.git" ]; then git clone https://github.com/nathalie000/4DAnything.git "$DIR"; fi
cd "$DIR"
git checkout -q "$COMMIT"
git submodule update --init --recursive

[ -x .venv/bin/python ] || uv venv --python 3.11 --seed .venv
if [ ! -f .venv/.installato ]; then
  # VGGT-Omega ha una licenza di sola ricerca non commerciale: non si installa. La profondita'
  # la fornisce MISTER 4D, dalle camere calibrate.
  grep -v -i '^vggt-omega' requirements.txt > .venv/requisiti.txt
  .venv/bin/pip install -r .venv/requisiti.txt
  .venv/bin/pip install -e . --no-deps
  touch .venv/.installato
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print('GPU:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

if [ ! -f checkpoints/4danything/decoder.pt ] || [ ! -f checkpoints/sam3d_objscale/pipeline.yaml ]; then
  if ! .venv/bin/hf auth whoami 2>/dev/null | grep -qv -i 'not logged'; then
    echo
    echo "Mancano i pesi del modello. Servono due cose, da fare di persona:"
    echo "  1. con un account Hugging Face, chiedere l'accesso a https://huggingface.co/facebook/sam-3d-objects"
    echo "     (si accetta la SAM License di Meta)"
    echo "  2. qui: cd $DIR && .venv/bin/hf auth login   (chiede un token di sola lettura)"
    echo "Poi rilanciare questo script."
    exit 2
  fi
  PATH="$DIR/.venv/bin:$PATH" bash scripts/download_checkpoints.sh
fi
echo "4DAnything e' pronto in $DIR"
