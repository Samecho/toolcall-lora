# toolcall-lora

A local inventory benchmark for deciding when to look up stock, when to look up product specs, and when to make no tool call.

The training and evaluation sets use different inventories, tool names, item and location argument names, and request wording. The evaluator checks the actual call against the request and runs it in a local simulator. That makes it possible to distinguish a valid JSON object from a correct result.

~~~sh
docker compose run --build --rm experiment python -m pytest -q
~~~
