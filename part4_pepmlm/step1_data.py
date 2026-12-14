"""Step 1: download BHRF1 target data into ./data (UniProt FASTA, PDB 8SM5/1Q59, AlphaFold model)."""
import json
import os
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url, dest):
    req = urllib.request.Request(url, headers=UA)
    data = urllib.request.urlopen(req, timeout=120).read()
    with open(dest, "wb") as f:
        f.write(data)
    print(dest, len(data), "bytes")


def main():
    os.makedirs(DATA, exist_ok=True)
    fetch("https://rest.uniprot.org/uniprotkb/P03182.fasta", os.path.join(DATA, "P03182.fasta"))
    fetch("https://files.rcsb.org/download/8SM5.pdb", os.path.join(DATA, "8SM5.pdb"))
    fetch("https://files.rcsb.org/download/1Q59.pdb", os.path.join(DATA, "1Q59.pdb"))
    # AlphaFold DB: resolve the current model entity for P03182 via its API
    req = urllib.request.Request("https://alphafold.ebi.ac.uk/api/prediction/P03182", headers=UA)
    entry = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())[0]
    entity = entry["modelEntityId"]
    ver = entry["latestVersion"]
    fetch(f"https://alphafold.ebi.ac.uk/files/{entity}-model_v{ver}.pdb",
          os.path.join(DATA, f"AF-P03182-F1-model_v{ver}.pdb"))


if __name__ == "__main__":
    main()
