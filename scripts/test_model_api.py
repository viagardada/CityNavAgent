"""Send one bounded image request using local .env; never print credentials."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm.query_llm import OpenAI_LLM_v2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is not configured locally")
    image = args.image.resolve()
    if not image.is_file():
        parser.error("Image file does not exist")
    os.chdir(ROOT)
    report = {"passed": False, "image": str(image), "max_tokens": 256}
    client = OpenAI_LLM_v2(model_name=os.environ.get("CITYNAV_LLM_MODEL", "gpt-4o"),
                          api_key=os.environ["OPENAI_API_KEY"], max_tokens=256,
                          cache_name="native_api_smoke")
    start = time.perf_counter()
    try:
        response = client.query_api("用一句简短中文描述图片中最显著的场景。", image_path=image, show_response=False)
        if not response.strip():
            raise RuntimeError("The model returned no text")
        report.update(passed=True, response=response, elapsed_seconds=time.perf_counter() - start)
    except Exception as error:
        report["error"] = str(error) if isinstance(error, RuntimeError) else type(error).__name__
    finally:
        client.client.close()
    destination = ROOT / "output/data-setup/model-api-smoke.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
