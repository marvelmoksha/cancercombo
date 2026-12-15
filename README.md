# CancerCombo Inference REST API (Scenario 1)

Flask REST inference service for CancerCombo (`Scenario 1: combination split`), adapted from `drugparadigm/sample-project` without Docker.

## Directory Layout

- `api.py` — Flask service exposing `GET`/`POST /health/hi` and `POST /score`
- `requirements.txt` — Pip inference dependencies (`rdkit==2025.9.4` pinned)
- `environment.yaml` — Conda environment definition (`cancercombo-inference`, Python `3.13`)
- `src/data.py` — Scenario 1 inference entrypoint (`run_cancercombo_inference` / `main`)
- `src/checkpoints/scenario1/` — Scenario 1 checkpoint (`cancercombo_best.ckpt`), TRAIN-only scaler (`descriptor_scaler_s1.npz`), and `preprocessing_config.json`
- `src/assets/` — Static inference lookup tables outside `src/data/` (`NCI-60_landmark_gex.csv`, `nci60_landmark_genes_976.txt`, `drug_target_embeddings_2048.xlsx`, `drug_pathway_embeddings.xlsx`, `nsc_doses.json`)
- `src/data/input/` — Ephemeral request staging directory (`{reqId}-input.json`, safe for Docker volume mounts/cleanup)

## Environment Setup

Using Conda (`environment.yaml`):
```bash
conda env create -f environment.yaml
conda activate cancercombo-inference
```

Or using `pip` (`requirements.txt` on Python 3.13):
```bash
pip install -r requirements.txt
```

## Running the API

Linux / DGX:
```bash
gunicorn api:app -b 0.0.0.0:5000 --workers=1 --threads=5 --access-logfile -
```

Local Python:
```bash
python api.py
```

## Endpoints

### `GET` or `POST /health/hi`
```python
import requests

resp = requests.get("http://localhost:5000/health/hi")
print(resp.status_code, resp.text)
```

### `POST /score`
Required form fields:
- `reqId`: unique request identifier
- `nsc_a`: Drug A NSC ID (e.g. `"740"`)
- `nsc_b`: Drug B NSC ID (e.g. `"750"`)
- `cell_line`: NCI-60 cell line identifier (e.g. `"A549"`, `"MCF7"`, `"786-0"`)

Optional form fields (defaults automatically to each NSC's modal experimental `uM` dose schedule from `src/assets/nsc_doses.json`, or `[0.0, 0.1, 1.0, 10.0]` / `[0.0, 0.2, 2.0, 20.0]` `uM` fallback if absent):
- `doses_a`: custom 1D concentrations for Drug A
- `doses_b`: custom 1D concentrations for Drug B
- `doses_unit`: `"uM"` or `"M"` (defaults to `"uM"` when omitted; required if custom `doses_a`/`doses_b` are provided)
- `device`: `"cpu"`, `"cuda"`, or `"auto"`

```python
import requests

url = "http://localhost:5000/score"
data = {
    "reqId": "req-001",
    "nsc_a": "740",
    "nsc_b": "750",
    "cell_line": "A549",
}
resp = requests.post(url, data=data)
print(resp.status_code)
print(resp.json())
```

The JSON response is flat (no nested JSON objects) and returns `message`, `reqId`, `nsc_a`, `nsc_b`, `drug_a_name`, `drug_b_name`, `drug_a_smiles`, `drug_b_smiles`, `cell_line`, `doses_unit`, `doses_a`, `doses_b`, and `predicted_dose_response_matrix` (`4×4` grid).
