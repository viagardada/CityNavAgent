"""Offline checks for configured model, image MIME, and bounded failures."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm.query_llm import OpenAI_LLM_v2

client = OpenAI_LLM_v2(model_name="offline-vision-model", api_key="offline-test", max_tokens=64,
                       cache_name="adapter-check")
client.client.close()
fake = Mock()
fake.base_url = "https://api.deepseek.com"
fake.chat.completions.create.return_value = SimpleNamespace(
    choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
client.client = fake
picture = Path(__file__).resolve().parents[1] / "output/native-smoke/20261201T094644Z/rgb.png"
assert client.query_api("describe", image_path=picture, show_response=False) == "ok"
request = fake.chat.completions.create.call_args.kwargs
assert request["model"] == "offline-vision-model" and request["max_tokens"] == 64
assert request["extra_body"] == {"thinking": {"type": "disabled"}}
assert request["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
assert client.query_viewpoint_api("describe", {"front": picture}, show_response=False) == "ok"
assert fake.chat.completions.create.call_args.kwargs["model"] == "offline-vision-model"
fake.chat.completions.create.reset_mock()
fake.chat.completions.create.side_effect = ValueError("synthetic failure")
try:
    client.query_api("fail", show_response=False)
except RuntimeError:
    assert fake.chat.completions.create.call_count == 1
else:
    raise AssertionError("Expected a bounded failure")
print("LLM adapter offline checks passed")
