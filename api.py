from datetime import datetime
import json
import os
import shutil
import sys
import traceback

from flask import Flask, Response, jsonify, request

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from precompute_molecular_features import InvalidSMILESError
from predictor import ConflictingInferenceNSCSMILESError
from src.data import UPLOAD_FOLDER, run_cancercombo_inference, validate_req_id

app = Flask(__name__)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def _cleanup_request_artifacts(req_id: str) -> None:
    """Remove staged request JSON and any request-prefixed artifacts."""
    if not req_id or not os.path.isdir(UPLOAD_FOLDER):
        return
    json_name = f"{req_id}-input.json"
    prefix = f"{req_id}_"
    for entry in os.listdir(UPLOAD_FOLDER):
        if entry == json_name or entry.startswith(prefix):
            target = os.path.join(UPLOAD_FOLDER, entry)
            if os.path.isfile(target):
                os.remove(target)
            elif os.path.isdir(target):
                shutil.rmtree(target)


@app.route("/score", methods=["POST"])
def score() -> Response:
    clean_req_id = ""
    try:
        form_data = dict(request.form)
        if not form_data and request.is_json:
            json_body = request.get_json(silent=True)
            if isinstance(json_body, dict):
                form_data = dict(json_body)

        clean_req_id = validate_req_id(form_data.get("reqId"))

        required_fields = ("reqId", "cell_line")
        missing_fields = [
            field
            for field in required_fields
            if field not in form_data or not str(form_data.get(field, "")).strip()
        ]
        if missing_fields:
            raise ValueError(f"Missing required fields in form data: {', '.join(missing_fields)}")

        for side in ("a", "b"):
            if not any(
                form_data.get(key) is not None and str(form_data.get(key)).strip()
                for key in (f"smiles_{side}", f"nsc_{side}")
            ):
                raise ValueError(f"Provide 'smiles_{side}' (or legacy 'nsc_{side}').")

        staged_input_path = os.path.join(UPLOAD_FOLDER, f"{clean_req_id}-input.json")
        with open(staged_input_path, "w", encoding="utf-8") as f:
            json.dump(form_data, f)

        result = run_cancercombo_inference(req_id=clean_req_id, input_dir=UPLOAD_FOLDER)

        response_body = {"message": "Inference completed successfully"}
        response_body.update(result)
        return jsonify(response_body), 200

    except (ValueError, KeyError, InvalidSMILESError, ConflictingInferenceNSCSMILESError) as exc:
        traceback.print_exc()
        return jsonify({"message": "Inference failed", "error": str(exc)}), 400
    except (FileNotFoundError, RuntimeError) as exc:
        traceback.print_exc()
        return jsonify({"message": "Inference failed", "error": str(exc)}), 500
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"message": "Inference failed", "error": str(exc)}), 500
    finally:
        if clean_req_id:
            _cleanup_request_artifacts(clean_req_id)


@app.route("/health/<sample>", methods=["GET", "POST"])
def samplescore(sample: str) -> Response:
    if sample == "hi":
        date = datetime.now().strftime("%H:%M:%S")
        return Response(f"Hello {date}", status=200, mimetype="text/plain")
    return jsonify({"error": "Unauthorized access"}), 401


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
