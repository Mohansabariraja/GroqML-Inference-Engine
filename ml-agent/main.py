# main.py
import os
import re
import json
import time
from typing import Optional

# Groq client
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except Exception:
    Groq = None
    GROQ_AVAILABLE = False

# Local ML tool (try structured predictor first, fallback to simple)
try:
    from tools.ml_tools import ensure_models_exist, predict_with_model_structured as predict_struct
except Exception:
    try:
        from tools.ml_tools import ensure_models_exist, predict_with_model as predict_simple
        predict_struct = None
    except Exception:
        raise RuntimeError("Couldn't import prediction tool from tools/ml_tools.py. Please ensure that file exists.")

# --- Model candidates (order: try first working one) ---
MODEL_CANDIDATES = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "openai/gpt-oss-120b",
    "qwen/qwen3-32b"
]

# Parser prompt — braces escaped so .format() won't break
PARSER_PROMPT = """
You are a strict parser. Given a user's natural language request to predict with a local ML model,
output EXACTLY one JSON object and nothing else. The JSON MUST contain:
- model_name: "linear" or "random_forest"
- features: a string of comma-separated numeric values, e.g. "1,2,3"

If the input does not contain numbers return {{ "error": "no_numbers_found" }}.

Examples:
User: "Predict linear model for 1,2,3"
Output: {{ "model_name":"linear","features":"1,2,3" }}

User: "Please predict random forest for 5 10 15"
Output: {{ "model_name":"random_forest","features":"5,10,15" }}

Now parse this user input (output JSON only):
\"\"\"{user_input}\"\"\"
"""

def build_groq_client():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        # prompt once (safer than hardcoding)
        key = input("Enter your GROQ API key (or press Enter to skip LLM parsing): ").strip()
        if key:
            os.environ["GROQ_API_KEY"] = key
    if not key:
        return None
    if not GROQ_AVAILABLE:
        print("[WARN] 'groq' Python package not installed; LLM parsing disabled.")
        return None
    try:
        return Groq(api_key=key)
    except Exception as e:
        print("[WARN] Could not create Groq client:", e)
        return None

CLIENT = build_groq_client()

def try_parse_with_model(client, model_id: str, user_input: str, timeout_secs: float = 8.0) -> (Optional[dict], Optional[str]):
    """
    Try to parse user_input using Groq model_id. Returns (parsed_dict, error_string)
    """
    if client is None:
        return None, "Groq client not available"

    prompt = PARSER_PROMPT.format(user_input=user_input)
    try:
        # Use chat completion endpoint
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role":"user","content": prompt}],
            temperature=0.0,
            max_output_tokens=512,
        )
    except Exception as e:
        # e may contain decommission or model_not_found text
        return None, str(e)

    # Extract text content
    try:
        if isinstance(resp, dict) and resp.get("messages"):
            content = resp["messages"][-1].get("content", "")
        else:
            # many SDKs put it in choices
            content = ""
            if hasattr(resp, "choices") and len(resp.choices) > 0:
                # new groq sdk structure
                try:
                    content = resp.choices[0].message.content
                except Exception:
                    content = str(resp)
            else:
                content = str(resp)
    except Exception:
        content = str(resp)

    content = content.strip()
    # extract JSON object substring
    m = re.search(r"\{.*\}", content, re.DOTALL)
    json_text = m.group(0) if m else content

    try:
        parsed = json.loads(json_text)
        return parsed, None
    except Exception as e:
        return None, f"Failed to decode JSON from model output: {e}. Raw output: {content}"

# Local fallback parser if LLM unavailable or fails
def local_parse(user_input: str) -> Optional[dict]:
    s = user_input.lower()
    model_name = "linear"
    if "random forest" in s or "random_forest" in s or "forest" in s:
        model_name = "random_forest"
    # extract numbers (integers/floats)
    nums = re.findall(r"-?\d+\.?\d*", user_input)
    if not nums:
        return None
    return {"model_name": model_name, "features": ",".join(nums)}

def pretty_print_report(report):
    # report may be dict or string
    if isinstance(report, str):
        print("\n" + report + "\n")
        return
    # we accept either structured keys from predict_struct or predict_simple dict
    # handle different key names
    prediction = report.get("prediction") or report.get("prediction_value") or report.get("pred") or report.get("Prediction")
    confidence = report.get("confidence_text") or report.get("confidence") or report.get("confidence_value")
    explanation = report.get("explanation") or report.get("explain") or report.get("Explanation", "")
    model_name = report.get("model_name") or report.get("model") or report.get("model_type", "")
    r2 = report.get("r2")
    rmse = report.get("rmse")
    internals = report.get("internals") or report.get("feature_importances")

    print("\n" + "="*60)
    print(" " * 12 + "✅ AGENT OUTPUT")
    print("="*60)
    print(f"Model Used: {model_name}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence}")
    print(f"Explanation: {explanation}")
    print("")
    print("---- Model Summary ----")
    if r2 is not None:
        print(f"- R² (test): {r2:.4f}")
    else:
        print("- R² (test): (not available)")
    if rmse is not None:
        print(f"- RMSE (test): {rmse:.6f}")
    if internals:
        print("- Internals:")
        if isinstance(internals, (list, tuple)):
            for it in internals:
                print(f"  • {it}")
        else:
            print(f"  • {internals}")
    print(f"- Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print("="*60 + "\n")

def run_interactive():
    # ensure models exist locally (demo)
    try:
        ensure_models_exist()
    except Exception:
        # if ensure_models_exist not present, ignore
        pass

    print("[INFO] ML Agent Ready — parsing with Groq (fallback to local parser).")
    print("Examples:")
    print("  Predict linear model for 1,2,3")
    print("  Predict random forest for 5,10,15")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input(">> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n[INFO] Exiting.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        parsed = None
        parse_err = None

        # If Groq client available, try models in order
        if CLIENT is not None:
            for m in MODEL_CANDIDATES:
                parsed, parse_err = try_parse_with_model(CLIENT, m, user_input)
                if parsed:
                    # success
                    break
                # If parse_err mentions decommission or not found, try next model
                if parse_err and ("decommission" in parse_err or "model_not_found" in parse_err or "decommissioned" in parse_err or "not found" in parse_err):
                    # try next
                    # print a short warn (optional)
                    #print(f"[WARN] Model {m} failed: {parse_err} — trying next model.")
                    parsed = None
                    continue
                # if parse_err is other error (rate limit, invalid api key...), stop trying LLM
                if parse_err:
                    #print(f"[WARN] LLM parse error for model {m}: {parse_err}")
                    parsed = None
                    break

        # If parsed is still None, use local parser
        if not parsed:
            parsed = local_parse(user_input)
            if not parsed:
                print("[ERROR] Could not parse numeric features. Example: 'Predict linear model for 1,2,3'")
                continue
            else:
                print("[WARN] Using local parser (Groq LLM unavailable or parsing failed).")

        model_name = parsed.get("model_name") or parsed.get("model")
        features = parsed.get("features")
        # If features is list, convert to CSV string
        if isinstance(features, list):
            features_str = ",".join([str(x) for x in features])
        else:
            features_str = str(features)

        # Call local prediction tool
        try:
            if 'predict_struct' in globals() and predict_struct is not None:
                report = predict_struct(model_name=model_name, features=features_str)
            else:
                # predict_simple expects features as list/array; convert
                if 'predict_simple' in globals() and predict_simple is not None:
                    # split features_str to float list
                    fl = [float(x) for x in re.findall(r"-?\d+\.?\d*", features_str)]
                    report = predict_simple(model_name, fl)
                else:
                    raise RuntimeError("No prediction function available in tools/ml_tools.py")
        except Exception as e:
            print("[ERROR] Prediction failed:", e)
            continue

        # pretty print
        pretty_print_report(report)

if __name__ == "__main__":
    run_interactive()
